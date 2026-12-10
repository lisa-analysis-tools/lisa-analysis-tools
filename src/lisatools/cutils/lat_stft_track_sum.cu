// lat_stft_track_sum.cu: see lat_stft_track_sum.hh. One source for the CPU and GPU backends.

#include <cmath>
#include <limits>
#include "lat_stft_track_sum.hh"

// One (component, channel, segment): normalise the track, then add its band to the output.
static CUDA_DEVICE void stft_track_sum_point(STFTFresnel &fresnel, const STFTTrackSumArgs &args,
                                             int component, int channel, int segment,
                                             int lane, int lanes) {
  int half_width = args.half_width[(size_t)component * args.num_segments + segment];
  if (half_width < 0) return;

  size_t index = ((size_t)component * args.num_channels + channel) * args.num_segments + segment;
  double amp = args.amp[index];
  double phase = args.phase[index];
  double f = args.f[index];
  double fdot = args.fdot[index];
  double slope = (args.slope != nullptr) ? args.slope[index] : 0.0;
  const bool signed_moment = args.absolute_derivative && slope != 0.0;
  if ((amp == 0.0 && !signed_moment) || !std::isfinite(amp) || !std::isfinite(phase) || !std::isfinite(f) ||
      !std::isfinite(fdot))
    return;

  if (amp < 0.0 && !signed_moment) {
    amp = -amp;
    phase += M_PI;
  }
  // Frequency at mid-segment, the centre of the band: the anchor itself, or half a window later.
  double f_centre = fresnel.use_midpoint ? f : f + 0.5 * fdot * fresnel.dt;
  if (f_centre < 0.0) {  // amp cos(phase) = amp cos(-phase)
    f = -f;
    fdot = -fdot;
    phase = -phase;
    f_centre = -f_centre;
  }
  if (std::fabs(fdot) < STFT_TRACK_FDOT_FLOOR)
    fdot = (fdot < 0.0) ? -STFT_TRACK_FDOT_FLOOR : STFT_TRACK_FDOT_FLOOR;

  const double nearest = std::floor((f_centre - args.f_min) / fresnel.df + 0.5) - args.first_bin;
  // Clip the rounded bin so cropping commutes with the projection. Check before narrowing.
  if (!(nearest + half_width >= 0.0 && nearest - half_width < args.num_freqs)) return;
  long long bin_centre = (long long)nearest;
  long long bin_lo = bin_centre - half_width;
  long long bin_hi = bin_centre + half_width + 1;
  if (bin_lo < 0) bin_lo = 0;
  if (bin_hi > args.num_freqs) bin_hi = args.num_freqs;

  int row = args.component_row[component];
  double *out = reinterpret_cast<double *>(args.out) +
                2 * ((((size_t)row * args.num_channels + channel) * args.num_segments + segment) *
                     args.num_freqs);
  // A given bin always belongs to the same lane, even when two bands start at different bins.
  const long long first = bin_lo + (lane + lanes - bin_lo % lanes) % lanes;
  for (long long bin = first; bin < bin_hi; bin += lanes) {
    // * Segment start at time zero: only times relative to the Fourier origin enter the value.
    const double bin_f = args.f_min + (args.first_bin + bin) * fresnel.df;
    cmplx value;
    if (signed_moment) {
      // Both coefficients are signed in the original cosine convention. This
      // includes A=0, A'!=0 and never requires a logarithmic derivative.
      cmplx kernel, moment;
      if (fresnel.window_alpha > 0.0)
        fresnel.get_windowed_fourier_core(f, fdot, 0.0, bin_f, &kernel, &moment);
      else
        fresnel.get_phase_kernel_core(bin_f, fresnel.use_midpoint ? 0.5 * fresnel.dt : 0.0,
                                      f, fdot, 0.0, fresnel.dt, 0.0, &kernel, &moment);
      value = fresnel.get_fourier_prefactor(1.0, phase, fdot, 1.0) * (amp * kernel + slope * moment);
    } else {
      value = fresnel.get_fourier_value(amp, phase, f, fdot, 0.0, bin_f, 1.0, slope);
    }
    out[2 * bin] += args.scale * value.real();
    out[2 * bin + 1] += args.scale * value.imag();
  }
}

#ifdef __CUDACC__
CUDA_KERNEL
void stft_track_sum_kernel(STFTFresnel fresnel, STFTTrackSumArgs args) {
  const long long per_row = (long long)args.num_channels * args.num_segments;
  const long long total = (long long)args.num_rows * per_row;
  // One block owns a row/channel/segment. Each lane adds in the singleton component order.
  for (long long j = blockIdx.x; j < total; j += gridDim.x) {
    int row = (int)(j / per_row);
    long long rest = j % per_row;
    int channel = (int)(rest / args.num_segments);
    int segment = (int)(rest - (long long)channel * args.num_segments);
    for (int component = 0; component < args.num_components; ++component) {
      if (args.component_row[component] == row)
        stft_track_sum_point(fresnel, args, component, channel, segment, threadIdx.x, blockDim.x);
    }
  }
}
#endif

void stft_track_sum_wrap(STFTFresnel &fresnel, STFTTrackSumArgs args) {
  if ((args.num_components <= 0) || (args.num_segments <= 0) || (args.num_channels <= 0)) return;
  // On an FFT lattice, round before subtracting the band's first bin. Subtracting
  // floating-point frequencies first can change the support of a half-bin tie.
  const double offset = std::round(args.f_min / fresnel.df);
  args.first_bin = 0.0;
  if (std::abs(args.f_min - offset * fresnel.df) <=
      2.0 * std::numeric_limits<double>::epsilon() * std::abs(args.f_min)) {
    args.first_bin = offset;
    args.f_min = 0.0;
  }
#ifdef __CUDACC__
  long long blocks = (long long)args.num_rows * args.num_channels * args.num_segments;
  int threads = 128;
  if (blocks > (1LL << 20)) blocks = 1LL << 20;
  stft_track_sum_kernel<<<(int)blocks, threads>>>(fresnel, args);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  for (int component = 0; component < args.num_components; component += 1)
    for (int channel = 0; channel < args.num_channels; channel += 1)
      for (int segment = 0; segment < args.num_segments; segment += 1)
        stft_track_sum_point(fresnel, args, component, channel, segment, 0, 1);
#endif
}
