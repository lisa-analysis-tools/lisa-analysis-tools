// lat_emri_mode_sum.cu: see lat_emri_mode_sum.hh. One source for the CPU and GPU backends.

#include <cmath>
#include "lat_emri_mode_sum.hh"

// a * b rounded on its own: never contracted with the following sum into a multiply-add.
static CUDA_DEVICE inline double emri_mode_sum_mul(double a, double b) {
#ifdef __CUDA_ARCH__  // device pass only (__dmul_rn is __device__, never merged into an FMA)
  return __dmul_rn(a, b);
#else
  volatile double product = a * b;  // stored and reloaded: the sum cannot fuse with it
  return product;
#endif
}

// One sample: h_plus[i], h_cross[i].
static CUDA_DEVICE void emri_mode_sum_point(const EMRIModeSumArgs &args, int i) {
  // Largest |index| of each fundamental phase: the extent of its power table (0: phase unused).
  int u_max[3] = {0, 0, 0};
  bool in_range = true;
  for (int j = 0; j < args.num_harmonics; j += 1) {
    for (int p = 0; p < 3; p += 1) {
      int q = args.mkn[3 * j + p];
      if ((q > EMRI_MODE_SUM_MAX_INDEX) || (q < -EMRI_MODE_SUM_MAX_INDEX)) {
        in_range = false;
      } else {
        if (q < 0) q = -q;
        if (q > u_max[p]) u_max[p] = q;
      }
    }
  }
  if (!in_range) {
    args.h_plus[i] = NAN;
    args.h_cross[i] = NAN;
    return;
  }

  double t = args.t[i];
  const double *tk = args.t_knots;
  // ! Negated comparisons: a NaN time has no signal either, as in the reference.
  if ((args.num_knots < 2) || !(t >= tk[0]) || !(t <= args.t_stop)) {
    args.h_plus[i] = 0.0;
    args.h_cross[i] = 0.0;
    return;
  }
  // Knot interval g: t_k[g] <= t < t_k[g + 1], the last one at or past t_k[K - 1]
  // (TDDenseTDIWaveform::segment).
  int g = 0;
  int hi = args.num_knots - 1;
  while (hi - g > 1) {
    int mid = (g + hi) / 2;
    if (tk[mid] <= t) g = mid;
    else hi = mid;
  }
  double dx = t - tk[g];
  double s = dx / (tk[g + 1] - tk[g]);
  double s1 = 1.0 - s;

  // Power tables exp(-i q Phi_p), q = 0 .. u_max[p], of the phases in use.
  double tab_re[3][EMRI_MODE_SUM_MAX_INDEX + 1];
  double tab_im[3][EMRI_MODE_SUM_MAX_INDEX + 1];
  for (int p = 0; p < 3; p += 1) {
    if (u_max[p] == 0) continue;
    // FEW DOPR853 dense output, innermost first (TDDenseTDIWaveform::phases):
    // c0 + s (c1 + s1 (c2 + s (c3 + s1 (c4 + s (c5 + s1 (c6 + s c7))))))
    const double *c = &args.phase_coeffs[((size_t)g * 3 + p) * 8];
    double v = c[6] + emri_mode_sum_mul(s, c[7]);
    v = c[5] + emri_mode_sum_mul(s1, v);
    v = c[4] + emri_mode_sum_mul(s, v);
    v = c[3] + emri_mode_sum_mul(s1, v);
    v = c[2] + emri_mode_sum_mul(s, v);
    v = c[1] + emri_mode_sum_mul(s1, v);
    double phase = c[0] + emri_mode_sum_mul(s, v);
    double e_re = cos(phase);
    double e_im = -sin(phase);
    tab_re[p][0] = 1.0;
    tab_im[p][0] = 0.0;
    for (int q = 1; q <= u_max[p]; q += 1) {
      double prev_re = tab_re[p][q - 1];
      double prev_im = tab_im[p][q - 1];
      tab_re[p][q] = prev_re * e_re - prev_im * e_im;
      tab_im[p][q] = prev_re * e_im + prev_im * e_re;
    }
  }

  // Z = sum_s c_s exp(-i (m Phi_phi + k Phi_theta + n Phi_r))
  int intervals = args.num_knots - 1;
  double z_re = 0.0;
  double z_im = 0.0;
  for (int j = 0; j < args.num_harmonics; j += 1) {
    // product of the powers of the phases in use, in the reference's order
    double w_re = 1.0;
    double w_im = 0.0;
    bool first = true;
    for (int p = 0; p < 3; p += 1) {
      if (u_max[p] == 0) continue;
      int q = args.mkn[3 * j + p];
      double f_re = tab_re[p][(q < 0) ? -q : q];
      double f_im = (q < 0) ? -tab_im[p][-q] : tab_im[p][q];
      if (first) {
        w_re = f_re;
        w_im = f_im;
        first = false;
      } else {
        double r = w_re * f_re - w_im * f_im;
        w_im = w_re * f_im + w_im * f_re;
        w_re = r;
      }
    }
    // complex amplitude c_s(t) (TDDenseTDIWaveform::strain_term)
    const double *ar = &args.amp_re[((size_t)j * intervals + g) * 4];
    const double *ai = &args.amp_im[((size_t)j * intervals + g) * 4];
    double c_re = ar[0] + dx * (ar[1] + dx * (ar[2] + dx * ar[3]));
    double c_im = ai[0] + dx * (ai[1] + dx * (ai[2] + dx * ai[3]));
    z_re += c_re * w_re - c_im * w_im;
    z_im += c_re * w_im + c_im * w_re;
  }
  args.h_plus[i] = args.a_plus_re * z_re - args.a_plus_im * z_im;
  args.h_cross[i] = args.a_cross_re * z_re - args.a_cross_im * z_im;
}

#ifdef __CUDACC__
CUDA_KERNEL
void emri_mode_sum_kernel(EMRIModeSumArgs args) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < args.num_samples;
       i += (long long)gridDim.x * blockDim.x)
    emri_mode_sum_point(args, (int)i);
}
#endif

void emri_mode_sum_wrap(EMRIModeSumArgs args) {
  if (args.num_samples <= 0) return;
#ifdef __CUDACC__
  int threads = 128;
  long long blocks = ((long long)args.num_samples + threads - 1) / threads;
  if (blocks > (1LL << 20)) blocks = 1LL << 20;
  emri_mode_sum_kernel<<<(int)blocks, threads>>>(args);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  for (int i = 0; i < args.num_samples; i += 1) emri_mode_sum_point(args, i);
#endif
}
