#ifndef __LAT_DFFR_KERNELS_HH__
#define __LAT_DFFR_KERNELS_HH__

// lat_dffr_kernels.hh -- the Direct Fast Fresnel Response (DFFR) of the STFT likelihood: settings,
// source contract, windowed chirp transform, TDI weights, segment table, the tile that hands the
// pixels to the consumers of lat_stft_kernels.hh (get_ll, fill_global, swap_ll, the F-statistic and
// both gradients), the F-statistic of a galactic binary from two templates, and two diagnostics of
// a batch of sources (compact template, segment table).
// Ported from the standalone package direct-fast-fresnel-response at commit 01530a5
// (src/dffr/cutils/dffr.cu). A source package (GBGPU for galactic binaries) instantiates the tile
// and the diagnostics with its source model. docs/response/dffr/README.md describes the response
// and its integration.
//
// * Response. Within one segment the signal that reaches spacecraft s is a linear chirp under a
// * slowly varying envelope, expanded about the segment midpoint, so its windowed transform is a
// * sum of bounded Fresnel integrals at any frequency. A pixel evaluates three such reception
// * states, each a kernel K_s and its first moment M_s, and sums
// *     value_c = sum_s (w_{c,s} K_s + v_{c,s} M_s),   c = X, Y, Z,
// * with eighteen weights per segment. The weights fold the six links and the TDI combination:
// * each emission state is the reception state of its sender, rotated by the delay, so it needs no
// * transform of its own. The moment carries the antenna and amplitude slopes (linear_envelope) and
// * the first-order change of every delay across the segment (first_order_delays).
// *
// * Conventions, those of GBTDIonTheFly and STFTFresnel: a value is h * rfft(w * x) of the real
// * TDI x sampled at the spacing h, at f = f_min + j df, with the Fourier origin at the segment
// * start and w the Tukey window of taper fraction window_alpha: the periodic window (scipy's
// * sym=False), or, when STFTFresnel holds the N samples and the spacing h of a segment, the
// * symmetric window of LAT's tukey() (scipy's sym=True), zero on the first and the last sample
// * and (N - 1) h long. A value is the positive-frequency half, so it compares with the transform
// * of a real time series directly. Strain of LAT, -2 times the strain of the derivation
// * (DFFR_LAT_STRAIN_FACTOR). Links in the order 12, 23, 31, 13, 32, 21 of Orbits, link ij
// * received by spacecraft i and sent by spacecraft j.
// *
// * Accuracy of the standalone package against a time-domain TDI 2.0 truth (lisagwresponse,
// * lisainstrument without noise, pytdi; 30 one-day segments on the ESA orbits, Tukey 0.116,
// * sources from 3 to 40 mHz): median error per segment 3.2e-5 to 4.7e-5 of the segment's peak,
// * largest 4.8e-4, template mismatch 6.5e-10 to 1.2e-9. The Fresnel functions of lat_fresnel.hh
// * contribute at most 1.6e-10. Each window reaches this on data windowed the same way; on data
// * with the other window the mismatch grows to 3.5e-8 to 3.9e-8.
// ! Assumptions, checked on the host by dffr_make_settings and dffr_check_table:
// !   df * dt = 1 to within 1e-12 (contiguous segments); otherwise the band-bin phases of the
// !   window endpoints are wrong without any sign of it.
// !   N h = dt to within 1e-12 for the symmetric window, so that its samples fill the segment.
// !   The kinematics table holds the midpoints of the grid's segments, in the time frame of the
// !   orbits, the frame of t_ref.
// !   XYZ channels, with the combinations of TDIConfig("1st generation") or ("2nd generation").
// ! The chirp-rate floor, STFT_FDOT_FLOOR of the existing response (1e-22 Hz/s), changes the
// ! phase by at most pi floor (dt / 2)^2, 6e-13 rad on a one-day segment.
// * Speed: everything that does not depend on the bin is in the segment table, built once per
// * pass by all threads of a block. A pixel then costs three windowed transforms, of six bounded
// * integrals each (one on a boxcar), and 18 complex multiply-adds that apply the weights.

#include "gbt_global.h"        // cmplx, gcmplx, CUDA_* macros, THREAD_START_X, BLOCK_INCR_X
#include "Detector.hpp"        // KinematicsTable
#include "domains.hpp"         // STFTFresnel, STFTDomain
#include "lat_dffr_dual.hh"    // dffr_mul, dffr_polar_unit and the dual numbers of the build
#include "lat_fresnel.hh"      // lat_fresnel_series, lat_fresnel_aux, LAT_FRESNEL_SEAM
#include "lat_stft_kernels.hh" // StftBandBinMap, stft_tile_arena, the launch helpers

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#define DFFR_NUM_SPACECRAFT 3
#define DFFR_NUM_LINKS 6
#define DFFR_NUM_CHANNELS 3
#define DFFR_TDI_WEIGHTS 18
#define DFFR_LIGHT_SPEED 299792458.0
#define DFFR_TWO_PI 6.283185307179586476925286766559
#define DFFR_LAT_STRAIN_FACTOR (-2.0)

// ===========================================================================
// Links
// ===========================================================================
// ! Receivers, senders and channels are packed two bits per link, because a local array indexed
// ! at run time lands in local memory whenever a loop fails to unroll.
#define DFFR_LINK_RECEIVERS 0x624
#define DFFR_LINK_SENDERS 0x189
// The two TDI channels a link feeds: arm 12 (links 0 and 5) feeds X and Y, arm 23 (links 1 and 4)
// Y and Z, arm 31 (links 2 and 3) X and Z.
#define DFFR_LINK_CHANNELS_FIRST 0x104
#define DFFR_LINK_CHANNELS_SECOND 0x6A9

// * The sender of a link is the receiver of the reverse link, which checks the two tables.
static_assert(((DFFR_LINK_SENDERS >> 0) & 3) == ((DFFR_LINK_RECEIVERS >> 10) & 3) &&
                  ((DFFR_LINK_SENDERS >> 2) & 3) == ((DFFR_LINK_RECEIVERS >> 8) & 3) &&
                  ((DFFR_LINK_SENDERS >> 4) & 3) == ((DFFR_LINK_RECEIVERS >> 6) & 3),
              "The sender table disagrees with the receiver table.");

// Zero-based receiving spacecraft of a link.
CUDA_CALLABLE_MEMBER
inline int dffr_link_receiver(int link_index) {
  return (DFFR_LINK_RECEIVERS >> (2 * link_index)) & 3;
}

// Zero-based sending spacecraft of a link.
CUDA_CALLABLE_MEMBER
inline int dffr_link_sender(int link_index) {
  return (DFFR_LINK_SENDERS >> (2 * link_index)) & 3;
}

CUDA_CALLABLE_MEMBER
inline int dffr_link_channel_first(int link_index) {
  return (DFFR_LINK_CHANNELS_FIRST >> (2 * link_index)) & 3;
}

CUDA_CALLABLE_MEMBER
inline int dffr_link_channel_second(int link_index) {
  return (DFFR_LINK_CHANNELS_SECOND >> (2 * link_index)) & 3;
}

// ===========================================================================
// Settings
// ===========================================================================

struct DFFRSettings {
  int num_time_segments;
  double segment_duration;  // Delta T, the dt of the STFT grid, 1 / df [s]
  double half_duration;

  double f_min;  // frequency of active bin zero [Hz]
  double df;     // bin spacing [Hz]
  int num_bins;  // active bins of the grid

  double window_taper;        // Tukey taper fraction rho, STFTFresnel::window_alpha; 0 is a boxcar
  double plateau_half_width;  // tau_0 = (W / 2) (1 - rho), W the window span
  double taper_frequency;     // 1 / (rho W), the shift of the taper sidebands
  double taper_phase_offset;  // theta_rho = pi (1 / rho - 1)
  cmplx taper_phasor;         // exp(i theta_rho)
  cmplx origin_phasor_base;   // exp(-i pi f_min Delta T), the Fourier origin at the segment start

  bool linear_envelope;     // carry the antenna and amplitude slopes through the moment
  bool first_order_delays;  // carry every delay to first order across the segment
  int tdi_generation;       // 1 or 2
  int num_side_bins;        // half-width of a row's band around its carrier bin

  // * The window edges about the segment midpoint. The periodic window spans the segment,
  // * W = Delta T; the symmetric one is zero on the first and the last of N samples spaced by h,
  // * so W = (N - 1) h, centred at c = -h / 2.
  bool sampled_window;         // the symmetric window; never set without a taper
  int window_samples;          // N; zero for the periodic window
  double sample_cadence;       // h [s]; zero for the periodic window
  double outer_lower;          // window start, -Delta T / 2
  double outer_upper;          // window end, Delta T / 2, or Delta T / 2 - h when symmetric
  double inner_lower;          // plateau start, c - tau_0
  double inner_upper;          // plateau end, c + tau_0
  cmplx taper_phasor_left;     // exp(i (theta_rho + chi)), chi = pi h / (rho W)
  cmplx taper_phasor_right;    // exp(i (theta_rho - chi))
  double end_bin_phase;        // 2 pi h df: band-bin phase of the window end beyond (-1)^j
  double plateau_bin_phase;    // pi rho h df: band-bin phase of the plateau start beyond h = 0
};

// Settings of a launch: the grid and window of an STFTFresnel and the DFFR settings. Host only.
// ! Raises std::invalid_argument for a setup DFFR cannot represent.
inline DFFRSettings dffr_make_settings(const STFTFresnel &fresnel, bool linear_envelope,
                                       bool first_order_delays, int tdi_generation,
                                       int num_side_bins) {
  const double segment_duration = fresnel.dt;
  const double window_taper = fresnel.window_alpha;
  if (!(segment_duration > 0.0))
    throw std::invalid_argument("dffr: the segment duration dt must be positive.");
  if (!(window_taper >= 0.0 && window_taper <= 1.0))
    throw std::invalid_argument("dffr: window_alpha must lie in [0, 1], got " +
                                std::to_string(window_taper) + ".");
  // ! The band-bin phases of the window endpoints reduce to signs only when df * dt = 1.
  if (!(std::fabs(fresnel.df * segment_duration - 1.0) <= 1.0e-12))
    throw std::invalid_argument("dffr: df * dt must equal one to within 1e-12, got " +
                                std::to_string(fresnel.df * segment_duration) + ".");
  if (fresnel.num_times < 1 || fresnel.num_freqs < 1)
    throw std::invalid_argument("dffr: the grid needs at least one segment and one bin.");
  if (tdi_generation != 1 && tdi_generation != 2)
    throw std::invalid_argument("dffr: tdi_generation must be 1 or 2, got " +
                                std::to_string(tdi_generation) + ".");
  if (num_side_bins < 0)
    throw std::invalid_argument("dffr: n_side_bins must not be negative.");
  // ! The symmetric window spans (N - 1) h only if its N samples fill the segment exactly.
  const int window_samples = fresnel.window_samples;
  const double sample_cadence = fresnel.sample_cadence;
  if (window_samples != 0 &&
      (window_samples < 2 || !(sample_cadence > 0.0) ||
       !(std::fabs(window_samples * sample_cadence - segment_duration) <=
         1.0e-12 * segment_duration)))
    throw std::invalid_argument("dffr: the N = " + std::to_string(window_samples) +
                                " samples of the window do not fill the segment of " +
                                std::to_string(segment_duration) + " s.");

  DFFRSettings settings;
  settings.num_time_segments = fresnel.num_times;
  settings.segment_duration = segment_duration;
  settings.half_duration = 0.5 * segment_duration;
  settings.f_min = fresnel.f_min;
  settings.df = fresnel.df;
  settings.num_bins = fresnel.num_freqs;
  settings.window_taper = window_taper;
  settings.plateau_half_width = 0.5 * segment_duration * (1.0 - window_taper);
  if (window_taper > 0.0) {
    settings.taper_frequency = 1.0 / (window_taper * segment_duration);
    settings.taper_phase_offset = M_PI * ((1.0 / window_taper) - 1.0);
  } else {
    settings.taper_frequency = 0.0;
    settings.taper_phase_offset = 0.0;
  }
  // * Built from the phase offset, never from 2 pi f_taper tau_0: only this form makes the taper
  // * sidebands collapse exactly to +-1 at the window edges.
  settings.taper_phasor = dffr_polar_unit(settings.taper_phase_offset);
  settings.origin_phasor_base = dffr_polar_unit(-M_PI * settings.f_min * segment_duration);
  settings.linear_envelope = linear_envelope;
  settings.first_order_delays = first_order_delays;
  settings.tdi_generation = tdi_generation;
  settings.num_side_bins = num_side_bins;

  // * The periodic window: edges symmetric about the midpoint, both tapers share one phasor.
  // * Without a taper both windows are the same boxcar, so only a tapered window is symmetric.
  settings.sampled_window = (window_samples != 0) && (window_taper > 0.0);
  settings.window_samples = window_samples;
  settings.sample_cadence = sample_cadence;
  settings.outer_lower = -settings.half_duration;
  settings.outer_upper = settings.half_duration;
  settings.inner_lower = -settings.plateau_half_width;
  settings.inner_upper = settings.plateau_half_width;
  settings.taper_phasor_left = settings.taper_phasor;
  settings.taper_phasor_right = settings.taper_phasor;
  settings.end_bin_phase = 0.0;
  settings.plateau_bin_phase = 0.0;
  if (settings.sampled_window) {
    const double window_span = fresnel.window_span;
    const double window_centre = -0.5 * sample_cadence;
    settings.plateau_half_width = 0.5 * window_span * (1.0 - window_taper);
    settings.taper_frequency = 1.0 / (window_taper * window_span);
    settings.outer_upper = settings.half_duration - sample_cadence;
    settings.inner_lower = window_centre - settings.plateau_half_width;
    settings.inner_upper = window_centre + settings.plateau_half_width;
    // * chi = -2 pi f_rho c turns the sidebands of each taper about the window centre.
    const double taper_turn = M_PI * sample_cadence * settings.taper_frequency;
    settings.taper_phasor_left = dffr_polar_unit(settings.taper_phase_offset + taper_turn);
    settings.taper_phasor_right = dffr_polar_unit(settings.taper_phase_offset - taper_turn);
    settings.end_bin_phase = DFFR_TWO_PI * sample_cadence * settings.df;
    settings.plateau_bin_phase = M_PI * window_taper * sample_cadence * settings.df;
  }
  return settings;
}

// Check that a kinematics table holds the midpoints t0 + (i + 1/2) dt of the grid. Host only.
// ! Raises std::invalid_argument otherwise.
inline void dffr_check_table(const DFFRSettings &settings, const KinematicsTable &table,
                             double grid_t0) {
  if (table.num_time_segments != settings.num_time_segments)
    throw std::invalid_argument("dffr: the kinematics table has " +
                                std::to_string(table.num_time_segments) +
                                " segments, the grid " +
                                std::to_string(settings.num_time_segments) + ".");
  // * One microsecond: the table is built from the same t0 and dt, so the two agree to rounding.
  const double expected_midpoint = grid_t0 + 0.5 * settings.segment_duration;
  if (!(std::fabs(table.first_segment_midpoint - expected_midpoint) <= 1.0e-6))
    throw std::invalid_argument("dffr: the kinematics table starts at the midpoint " +
                                std::to_string(table.first_segment_midpoint) +
                                " s, the grid at " + std::to_string(expected_midpoint) + " s.");
  if (!(std::fabs(table.segment_time - settings.segment_duration) <=
        1.0e-12 * settings.segment_duration))
    throw std::invalid_argument("dffr: the kinematics table has a segment spacing of " +
                                std::to_string(table.segment_time) + " s, the grid dt " +
                                std::to_string(settings.segment_duration) + " s.");
}

// ===========================================================================
// Quadratic phase
// ===========================================================================

// Quadratic phase expansion of one state at a retarded time, in double or dual numbers.
template <class Real>
struct DFFRQuadPhaseExpansionOf {
  Real reference_phase;
  Real instantaneous_frequency;  // in retarded time [Hz]
  Real frequency_rate;           // d f / d T [Hz/s]
  Real amplitude_ratio;          // A(T) over the amplitude that enters the link amplitude
};
using DFFRQuadPhaseExpansion = DFFRQuadPhaseExpansionOf<double>;

// Sign-preserving floor on the local chirp rate, STFT_FDOT_FLOOR of the existing response. The
// transform carries 1 / sqrt(2 |alpha|) and a stationary offset (f_eff - f) / alpha, and the
// Doppler-dominated alpha crosses zero twice a year.
// * A floored rate is a constant, so its tangents are zero.
template <class Real>
CUDA_DEVICE inline Real dffr_apply_chirp_rate_floor(const Real &chirp_rate) {
  if (dffr_fabs(chirp_rate) < STFT_FDOT_FLOOR)
    return Real((chirp_rate < 0.0) ? -STFT_FDOT_FLOOR : STFT_FDOT_FLOOR);
  return chirp_rate;
}

// What a sub-interval needs from the chirp rate, formed once per reception state and segment.
struct DFFRQuadPhaseScalars {
  double chirp_rate;
  double scale_factor;      // sqrt(2 |alpha|)
  double inverse_scale;     // 1 / scale_factor
  double reciprocal_chirp;  // 1 / alpha, signed
  double moment_prefactor;  // scale_factor / (2 pi alpha)
  double chirp_sign;
};

CUDA_DEVICE
inline DFFRQuadPhaseScalars dffr_make_quad_phase_scalars(double chirp_rate) {
  DFFRQuadPhaseScalars scalars;
  scalars.chirp_rate = chirp_rate;
  scalars.scale_factor = std::sqrt(2.0 * std::fabs(chirp_rate));
  scalars.inverse_scale = 1.0 / scalars.scale_factor;
  scalars.reciprocal_chirp = 1.0 / chirp_rate;
  scalars.moment_prefactor = scalars.scale_factor * scalars.reciprocal_chirp / DFFR_TWO_PI;
  scalars.chirp_sign = (chirp_rate > 0.0) ? 1.0 : -1.0;
  return scalars;
}

// ===========================================================================
// The bounded sub-interval integral and its first moment
// ===========================================================================
//   I(a, b) = int_a^b exp(i [2 pi detuning tau + pi alpha tau^2]) dtau,
// and the same integrand weighted by tau for the moment.
//
// The stationary point zeta = detuning / alpha and the phase exp(-i pi alpha zeta^2) diverge as
// alpha tends to zero; zeta reaches 1e17 s. The same phase appears with the opposite sign inside
// the auxiliary form and cancels analytically, which leaves the bounded endpoint phase
// psi(tau) = pi alpha tau^2 + 2 pi detuning tau. The constant term that still carries the large
// phase vanishes whenever both endpoints lie on one side of the stationary point, which is
// exactly where that phase is large.
//
// The endpoint phasors exp(i psi) arrive precomputed and already carry the window weight and the
// taper sideband phase; outer_weight is the window weight alone, which the bounded branch needs
// because it does not attach to an endpoint.

CUDA_DEVICE
inline void dffr_accumulate_sub_interval(const DFFRQuadPhaseScalars &scalars, double lower_bound,
                                         double upper_bound, double detuning,
                                         double stationary_offset, const cmplx &rotation_lower,
                                         const cmplx &rotation_upper, const cmplx &outer_weight,
                                         bool with_moment, cmplx *total, cmplx *total_moment) {
  if (!(upper_bound > lower_bound)) return;

  cmplx oscillating_part(0.0, 0.0);
  cmplx oscillating_moment(0.0, 0.0);
  cmplx series_part(0.0, 0.0);
  double constant_weight = 0.0;
  bool needs_stationary = false;

  // * Index 0 is the upper endpoint with weight +1, index 1 the lower with weight -1.
  const double endpoint_time[2] = {upper_bound, lower_bound};
  const double endpoint_weight[2] = {1.0, -1.0};

#pragma unroll
  for (int which = 0; which < 2; which += 1) {
    const double tau = endpoint_time[which];
    const double weight = endpoint_weight[which];
    const cmplx rotation = (which == 0) ? rotation_upper : rotation_lower;

    const double fresnel_argument = scalars.scale_factor * (tau + stationary_offset);
    const double absolute_argument = std::fabs(fresnel_argument);
    const double argument_sign = (fresnel_argument >= 0.0) ? 1.0 : -1.0;

    if (absolute_argument > LAT_FRESNEL_SEAM) {
      double auxiliary_f, auxiliary_g, slope_f, slope_g;
      lat_fresnel_aux(&auxiliary_f, &auxiliary_g, absolute_argument,
                      with_moment ? &slope_f : nullptr, with_moment ? &slope_g : nullptr);
      const cmplx auxiliary_complex(auxiliary_g, scalars.chirp_sign * auxiliary_f);
      const double signed_weight = weight * argument_sign;
      oscillating_part = oscillating_part - signed_weight * dffr_mul(rotation, auxiliary_complex);
      constant_weight += signed_weight;
      if (with_moment) {
        // * (1 / 2 pi i) d/d(detuning) of this endpoint term, with the bounded phase.
        const cmplx auxiliary_slope(slope_g, scalars.chirp_sign * slope_f);
        const cmplx bracket = dffr_mul(cmplx(0.0, scalars.moment_prefactor), auxiliary_slope) -
                              (argument_sign * tau) * auxiliary_complex;
        oscillating_moment = oscillating_moment + weight * dffr_mul(rotation, bracket);
      }
    } else {
      // * Inside the seam the series is used directly; the stationary factor applied below is
      // * then bounded, because |zeta| <= |tau| + 1.6 / sqrt(2 |alpha|).
      double cosine_value, sine_value;
      lat_fresnel_series(&cosine_value, &sine_value, fresnel_argument);
      series_part = series_part + weight * cmplx(cosine_value, scalars.chirp_sign * sine_value);
      needs_stationary = true;
    }
  }

  // ! The stationary factor is formed only near the stationary point or where the two constant
  // ! terms fail to cancel; everywhere else the large phase never appears.
  const bool bounded = needs_stationary || (constant_weight != 0.0);

  cmplx kernel = oscillating_part;
  if (bounded) {
    const cmplx stationary_factor =
        dffr_polar_unit(-M_PI * scalars.chirp_rate * stationary_offset * stationary_offset);
    const cmplx flat_part = series_part + constant_weight * cmplx(0.5, 0.5 * scalars.chirp_sign);
    kernel = kernel + dffr_mul(outer_weight, dffr_mul(stationary_factor, flat_part));
  }
  *total = *total + scalars.inverse_scale * kernel;

  if (!with_moment) return;

  cmplx moment = oscillating_moment;
  if (bounded) {
    // ! Near the stationary point the endpoint difference is written as
    // ! 2 i sin(dpsi / 2) exp(i (psi_a + dpsi / 2)), because both cosines round to one.
    const double phase_upper = M_PI * scalars.chirp_rate * upper_bound * upper_bound +
                               DFFR_TWO_PI * detuning * upper_bound;
    const double phase_lower = M_PI * scalars.chirp_rate * lower_bound * lower_bound +
                               DFFR_TWO_PI * detuning * lower_bound;
    const double half_difference = 0.5 * (phase_upper - phase_lower);
    const cmplx phase_difference = dffr_mul(cmplx(0.0, 2.0 * std::sin(half_difference)),
                                            dffr_polar_unit(phase_lower + half_difference));
    moment = dffr_mul(outer_weight,
                      dffr_mul(cmplx(0.0, -scalars.moment_prefactor), phase_difference)) -
             stationary_offset * kernel;
  }
  *total_moment = *total_moment + scalars.inverse_scale * moment;
}

// ===========================================================================
// The windowed chirp transform
// ===========================================================================
// A centred Tukey window splits into six bounded integrals: the full span and the plateau at the
// unshifted detuning, plus two sidebands on each taper with the phases exp(+-i theta_rho).
// Anchoring at the segment midpoint makes those phases constant.
//
// The twelve endpoint phases take four values of tau and three detunings, and each factorises into
// a per-segment piece, a per-band-bin piece and a constant. The per-segment and per-band-bin
// products arrive as outer_plus, outer_minus, inner_plus and inner_minus.
// * With f_taper = 1 / (rho Delta T) and tau_0 = (Delta T / 2)(1 - rho), each sideband's weight
// * times its own shift phasor is exactly +1 at the plateau edge and -1 at the outer edge, so both
// * sidebands of one taper share endpoint phasors.

// * The six integrals before the overall phasor: the sums that the stencil variants of the Fisher
// * matrix share when their reception states agree. SymmetricWindow selects the window at compile
// * time, so the periodic window's kernels compile from the lines they had before.
// * The symmetric window ends one sample early and is centred half a sample before the midpoint:
// * its edges come from the settings, and the sidebands of its left and right taper turn by +chi
// * and -chi. The pairing of weights and endpoint phasors holds as for the periodic window, with
// * f_taper = 1 / (rho W) and the plateau edges c -+ (W / 2)(1 - rho).
template <bool SymmetricWindow>
CUDA_DEVICE
inline void dffr_windowed_sums(const DFFRSettings &settings, const DFFRQuadPhaseScalars &scalars,
                               double effective_frequency, double frequency,
                               const cmplx &outer_plus, const cmplx &outer_minus,
                               const cmplx &inner_plus, const cmplx &inner_minus, bool with_moment,
                               cmplx *total_out, cmplx *moment_out) {
  const double detuning_base = effective_frequency - frequency;
  const double offset_base = detuning_base * scalars.reciprocal_chirp;
  const double half_duration = settings.half_duration;
  const double plateau = settings.plateau_half_width;
  const cmplx unit_weight(1.0, 0.0);

  cmplx total(0.0, 0.0);
  cmplx total_moment(0.0, 0.0);

  if constexpr (SymmetricWindow) {
    const double window_start = settings.outer_lower;
    const double window_end = settings.outer_upper;
    const double plateau_start = settings.inner_lower;
    const double plateau_end = settings.inner_upper;
    const cmplx half_weight(0.5, 0.0);
    dffr_accumulate_sub_interval(scalars, window_start, window_end, detuning_base, offset_base,
                                 0.5 * outer_minus, 0.5 * outer_plus, half_weight, with_moment,
                                 &total, &total_moment);
    dffr_accumulate_sub_interval(scalars, plateau_start, plateau_end, detuning_base, offset_base,
                                 0.5 * inner_minus, 0.5 * inner_plus, half_weight, with_moment,
                                 &total, &total_moment);

    const double detuning_plus = detuning_base + settings.taper_frequency;
    const double detuning_minus = detuning_base - settings.taper_frequency;
    const double offset_plus = detuning_plus * scalars.reciprocal_chirp;
    const double offset_minus = detuning_minus * scalars.reciprocal_chirp;
    const cmplx left_weight_plus = 0.25 * settings.taper_phasor_left;
    const cmplx left_weight_minus = 0.25 * gcmplx::conj(settings.taper_phasor_left);
    const cmplx right_weight_plus = 0.25 * gcmplx::conj(settings.taper_phasor_right);
    const cmplx right_weight_minus = 0.25 * settings.taper_phasor_right;

    const cmplx left_lower = -0.25 * outer_minus;
    const cmplx left_upper = 0.25 * inner_minus;
    dffr_accumulate_sub_interval(scalars, window_start, plateau_start, detuning_plus, offset_plus,
                                 left_lower, left_upper, left_weight_plus, with_moment, &total,
                                 &total_moment);
    dffr_accumulate_sub_interval(scalars, window_start, plateau_start, detuning_minus,
                                 offset_minus, left_lower, left_upper, left_weight_minus,
                                 with_moment, &total, &total_moment);

    const cmplx right_lower = 0.25 * inner_plus;
    const cmplx right_upper = -0.25 * outer_plus;
    dffr_accumulate_sub_interval(scalars, plateau_end, window_end, detuning_plus, offset_plus,
                                 right_lower, right_upper, right_weight_plus, with_moment, &total,
                                 &total_moment);
    dffr_accumulate_sub_interval(scalars, plateau_end, window_end, detuning_minus, offset_minus,
                                 right_lower, right_upper, right_weight_minus, with_moment, &total,
                                 &total_moment);
  } else if (settings.window_taper <= 0.0) {
    // * A boxcar keeps only the full span.
    dffr_accumulate_sub_interval(scalars, -half_duration, half_duration, detuning_base,
                                 offset_base, outer_minus, outer_plus, unit_weight, with_moment,
                                 &total, &total_moment);
  } else {
    const cmplx half_weight(0.5, 0.0);
    dffr_accumulate_sub_interval(scalars, -half_duration, half_duration, detuning_base,
                                 offset_base, 0.5 * outer_minus, 0.5 * outer_plus, half_weight,
                                 with_moment, &total, &total_moment);
    dffr_accumulate_sub_interval(scalars, -plateau, plateau, detuning_base, offset_base,
                                 0.5 * inner_minus, 0.5 * inner_plus, half_weight, with_moment,
                                 &total, &total_moment);

    const double detuning_plus = detuning_base + settings.taper_frequency;
    const double detuning_minus = detuning_base - settings.taper_frequency;
    // * One stationary offset per detuning, not per sub-interval: half the divisions.
    const double offset_plus = detuning_plus * scalars.reciprocal_chirp;
    const double offset_minus = detuning_minus * scalars.reciprocal_chirp;
    const cmplx weight_positive = 0.25 * settings.taper_phasor;
    const cmplx weight_negative = 0.25 * gcmplx::conj(settings.taper_phasor);

    const cmplx left_lower = -0.25 * outer_minus;
    const cmplx left_upper = 0.25 * inner_minus;
    dffr_accumulate_sub_interval(scalars, -half_duration, -plateau, detuning_plus, offset_plus,
                                 left_lower, left_upper, weight_positive, with_moment, &total,
                                 &total_moment);
    dffr_accumulate_sub_interval(scalars, -half_duration, -plateau, detuning_minus, offset_minus,
                                 left_lower, left_upper, weight_negative, with_moment, &total,
                                 &total_moment);

    const cmplx right_lower = 0.25 * inner_plus;
    const cmplx right_upper = -0.25 * outer_plus;
    dffr_accumulate_sub_interval(scalars, plateau, half_duration, detuning_plus, offset_plus,
                                 right_lower, right_upper, weight_negative, with_moment, &total,
                                 &total_moment);
    dffr_accumulate_sub_interval(scalars, plateau, half_duration, detuning_minus, offset_minus,
                                 right_lower, right_upper, weight_positive, with_moment, &total,
                                 &total_moment);
  }

  *total_out = total;
  *moment_out = total_moment;
}

// The windowed transform of one reception state: its windowed sums times the overall phasor.
template <bool SymmetricWindow>
CUDA_DEVICE
inline void dffr_evaluate_windowed_kernel(const DFFRSettings &settings,
                                          const DFFRQuadPhaseScalars &scalars,
                                          double effective_frequency, double frequency,
                                          const cmplx &outer_plus, const cmplx &outer_minus,
                                          const cmplx &inner_plus, const cmplx &inner_minus,
                                          const cmplx &overall, bool with_moment,
                                          cmplx *kernel_out, cmplx *moment_out) {
  cmplx total, total_moment;
  dffr_windowed_sums<SymmetricWindow>(settings, scalars, effective_frequency, frequency,
                                      outer_plus, outer_minus, inner_plus, inner_minus,
                                      with_moment, &total, &total_moment);
  *kernel_out = dffr_mul(overall, total);
  *moment_out = with_moment ? dffr_mul(overall, total_moment) : cmplx(0.0, 0.0);
}

// ===========================================================================
// The windowed moments from the midpoint series
// ===========================================================================
// M_k = sum_p w_p int tau^k exp(i [2 pi (f_c - f + s_p) tau + pi alpha tau^2]) dtau, k = 0 to 3, over the
// six window pieces of dffr_windowed_sums. M_0 and M_1 are the windowed sum and first moment; the
// analytic Fisher matrix needs M_2 for dK/dalpha = i pi M_2 and dM_1/df_c = 2 pi i M_2, and M_3 for
// dM_1/dalpha = i pi M_3.
// * No anchors: the detunings stay within the band, so every phase stays below about 1e2 rad.
#define DFFR_NUM_WINDOWED_MOMENTS 4

// x = pi |alpha| tau_max^2 of the midpoint series over the whole window.
CUDA_CALLABLE_MEMBER
inline double dffr_midpoint_series_phase(const DFFRSettings &settings, double chirp_rate) {
  const double max_offset = std::fmax(std::fabs(settings.outer_lower), std::fabs(settings.outer_upper));
  return lat_midpoint_series_phase(chirp_rate, max_offset);
}

// Whether the midpoint series holds for a chirp rate over the whole window (x <= LAT_MIDPOINT_SERIES_LIMIT).
CUDA_CALLABLE_MEMBER
inline bool dffr_midpoint_series_holds(const DFFRSettings &settings, double chirp_rate) {
  return dffr_midpoint_series_phase(settings, chirp_rate) <= LAT_MIDPOINT_SERIES_LIMIT;
}

// ! The caller checks dffr_midpoint_series_holds; beyond it the truncation grows as x^Terms / Terms!.
// * The two sidebands of each taper share its interval and so one shift and series
// * (lat_accumulate_midpoint_moments).
template <bool SymmetricWindow, int Terms = LAT_MIDPOINT_SERIES_TERMS>
CUDA_DEVICE inline void dffr_windowed_moments(const DFFRSettings &settings, double chirp_rate,
                                              double effective_frequency, double frequency,
                                              cmplx (&moments)[DFFR_NUM_WINDOWED_MOMENTS]) {
  constexpr int top_power = DFFR_NUM_WINDOWED_MOMENTS - 1;
  constexpr int terms = Terms;
#pragma unroll
  for (int power = 0; power < DFFR_NUM_WINDOWED_MOMENTS; power += 1) moments[power] = cmplx(0.0, 0.0);
  const double detuning_base = effective_frequency - frequency;

  if (!SymmetricWindow && settings.window_taper <= 0.0) {
    // * A boxcar keeps only the full span.
    lat_accumulate_midpoint_moments<top_power, terms>(-settings.half_duration, settings.half_duration,
                                                      detuning_base, chirp_rate, cmplx(1.0, 0.0), moments);
    return;
  }
  // * The edges and taper phasors of both windows; the periodic window's are symmetric about zero.
  const double window_start = SymmetricWindow ? settings.outer_lower : -settings.half_duration;
  const double window_end = SymmetricWindow ? settings.outer_upper : settings.half_duration;
  const double plateau_start = SymmetricWindow ? settings.inner_lower : -settings.plateau_half_width;
  const double plateau_end = SymmetricWindow ? settings.inner_upper : settings.plateau_half_width;
  const cmplx left_phasor = SymmetricWindow ? settings.taper_phasor_left : settings.taper_phasor;
  const cmplx right_phasor = SymmetricWindow ? settings.taper_phasor_right : settings.taper_phasor;
  const double sidebands[2] = {detuning_base + settings.taper_frequency, detuning_base - settings.taper_frequency};
  const cmplx left_weights[2] = {0.25 * left_phasor, 0.25 * gcmplx::conj(left_phasor)};
  const cmplx right_weights[2] = {0.25 * gcmplx::conj(right_phasor), 0.25 * right_phasor};

  lat_accumulate_midpoint_moments<top_power, terms>(window_start, window_end, detuning_base, chirp_rate,
                                                    cmplx(0.5, 0.0), moments);
  lat_accumulate_midpoint_moments<top_power, terms>(plateau_start, plateau_end, detuning_base, chirp_rate,
                                                    cmplx(0.5, 0.0), moments);
  lat_accumulate_midpoint_moments<top_power, terms, 2>(window_start, plateau_start, sidebands, chirp_rate,
                                                       left_weights, moments);
  lat_accumulate_midpoint_moments<top_power, terms, 2>(plateau_end, window_end, sidebands, chirp_rate,
                                                       right_weights, moments);
}

// The windowed moments with a term count of lat_midpoint_series_terms, known at run time only.
template <bool SymmetricWindow>
CUDA_DEVICE inline void dffr_windowed_moments_with_terms(const DFFRSettings &settings, int terms, double chirp_rate,
                                                         double effective_frequency, double frequency,
                                                         cmplx (&moments)[DFFR_NUM_WINDOWED_MOMENTS]) {
  if (terms == LAT_MIDPOINT_SERIES_FEW_TERMS)
    dffr_windowed_moments<SymmetricWindow, LAT_MIDPOINT_SERIES_FEW_TERMS>(settings, chirp_rate, effective_frequency,
                                                                          frequency, moments);
  else if (terms == LAT_MIDPOINT_SERIES_MID_TERMS)
    dffr_windowed_moments<SymmetricWindow, LAT_MIDPOINT_SERIES_MID_TERMS>(settings, chirp_rate, effective_frequency,
                                                                          frequency, moments);
  else
    dffr_windowed_moments<SymmetricWindow, LAT_MIDPOINT_SERIES_TERMS>(settings, chirp_rate, effective_frequency,
                                                                      frequency, moments);
}

// ===========================================================================
// Source-model contract
// ===========================================================================
// A source type SourceT supplies, all as CUDA_DEVICE static members, templates on the number type
// Real (double, or the dual numbers of lat_dffr_dual.hh) where they take source constants:
//   ConstantsOf<Real>               POD, one per template in shared memory, with a
//                                   DFFRSourceGeometryOf<Real> member named geometry
//   Constants                       ConstantsOf<double>
//   num_components                  compile-time number of components (phase expansions)
//   load(ConstantsOf<Real>*, model, const Real *params)
//                                   fill the constants from the parameters; one thread calls it
//   time_reference(c)               epoch of the phase model, in the time frame of the orbits [s],
//                                   a double for every Real
//   amplitude(c)                    amplitude shared by the components
//   plus_weight(c, k)               weights of the plus and cross projections of component k in
//   cross_weight(c, k)                the link amplitude, LAT's strain factor -2 included
//   expand(c, k, T)                 DFFRQuadPhaseExpansionOf<Real> of component k at retarded
//                                   time T (a Real), counted from time_reference
//   amplitude_log_slope(c, k, T)    d ln A_k / dt at the segment midpoint T (a double), also from
//                                   the epoch
// * The analytic Fisher matrix loads the parameters as dual numbers, so the model needs no
// * derivative of its own: the build carries them through every table.
//   reception_invariant_params      bit mask, bit k set when parameter k changes no reception
//                                   state (effective frequency, chirp rate, band start) but only
//                                   the reference phasors and the TDI weights; the Fisher matrix
//                                   evaluates the reception sums of such variants once
// ! The segment table and the pixel evaluate component 0 only, and a row's band follows its
// ! carrier: components belong in one source only if they share that band. Harmonics, hundreds of
// ! bins apart, belong in separate templates.

// Sky basis and polarisation of one source, shared by its components; the basis of
// LISATDIonTheFly::get_sky_vectors. In double or dual numbers.
template <class Real>
struct DFFRSourceGeometryOf {
  Real propagation_vector[3];  // from the source towards the barycentre
  Real u_vector[3];
  Real v_vector[3];
  Real cos_two_polarization;
  Real sin_two_polarization;
};
using DFFRSourceGeometry = DFFRSourceGeometryOf<double>;

template <class Real>
CUDA_DEVICE inline void dffr_fill_source_geometry(DFFRSourceGeometryOf<Real> *geometry, const Real &polarization,
                                                  const Real &longitude, const Real &latitude) {
  const Real cos_latitude = dffr_cos(latitude);
  const Real sin_latitude = dffr_sin(latitude);
  const Real cos_longitude = dffr_cos(longitude);
  const Real sin_longitude = dffr_sin(longitude);

  // * The wave travels from the source towards the barycentre; the minus sign makes the
  // * propagation delay enter as t + d_A(t).
  geometry->propagation_vector[0] = -cos_latitude * cos_longitude;
  geometry->propagation_vector[1] = -cos_latitude * sin_longitude;
  geometry->propagation_vector[2] = -sin_latitude;

  geometry->u_vector[0] = sin_longitude;
  geometry->u_vector[1] = -cos_longitude;
  geometry->u_vector[2] = 0.0;

  geometry->v_vector[0] = -sin_latitude * cos_longitude;
  geometry->v_vector[1] = -sin_latitude * sin_longitude;
  geometry->v_vector[2] = cos_latitude;

  geometry->cos_two_polarization = dffr_cos(2.0 * polarization);
  geometry->sin_two_polarization = dffr_sin(2.0 * polarization);
}

// ===========================================================================
// The segment table
// ===========================================================================
// Everything in a segment that does not depend on the frequency bin, for Rows segments. Reception
// states 0..2 are those of spacecraft 1..3, at slot row * 3 + spacecraft; per link only what the
// sender delay changes, at slot row * 6 + link. Complex arrays first, so that a 16-byte aligned
// table keeps all of them aligned. Fixed sizes keep every offset a compile-time constant.

template <int Rows>
struct DFFRSegmentTable {
  static_assert(Rows >= 1, "a segment table holds at least one row");
  cmplx reference_phasor[Rows * DFFR_NUM_SPACECRAFT];    // amplitude ratio times exp(i phase)
  cmplx anchor_outer_plus[Rows * DFFR_NUM_SPACECRAFT];   // endpoint phasor at the window end
  cmplx anchor_outer_minus[Rows * DFFR_NUM_SPACECRAFT];  // at the window start
  cmplx anchor_inner_plus[Rows * DFFR_NUM_SPACECRAFT];   // at the plateau end
  cmplx anchor_inner_minus[Rows * DFFR_NUM_SPACECRAFT];  // at the plateau start
  cmplx link_amplitude[Rows * DFFR_NUM_LINKS];
  cmplx envelope_slope[Rows * DFFR_NUM_LINKS];
  cmplx emission_phasor[Rows * DFFR_NUM_LINKS];
  cmplx tdi_weights[Rows * DFFR_TDI_WEIGHTS];  // per channel and spacecraft: kernel, then moment
  double effective_frequency[Rows * DFFR_NUM_SPACECRAFT];
  double chirp_rate[Rows * DFFR_NUM_SPACECRAFT];
  double scale_factor[Rows * DFFR_NUM_SPACECRAFT];
  double inverse_scale[Rows * DFFR_NUM_SPACECRAFT];
  double reciprocal_chirp[Rows * DFFR_NUM_SPACECRAFT];
  double moment_prefactor[Rows * DFFR_NUM_SPACECRAFT];
  double emission_frequency[Rows * DFFR_NUM_LINKS];  // carrier of the emission state
  int start_freq_ind[Rows];                          // carrier bin - num_side_bins
};

// * Per row: 3 reception states of 5 complex and 6 double, 6 links of 3 complex and one double,
// * 18 complex weights and one int.
#define DFFR_SEGMENT_TABLE_BYTES_PER_ROW 1012
static_assert(sizeof(DFFRSegmentTable<32>) == 32 * DFFR_SEGMENT_TABLE_BYTES_PER_ROW,
              "the segment table no longer holds 1012 bytes per row");

// The bin-independent scalars of one reception state, in double or dual numbers; its reference
// phasor is the dffr_expansion_phasor of the same expansion.
template <class Real>
struct DFFRReceptionScalars {
  Real effective_frequency;
  Real chirp_rate;  // floored by dffr_apply_chirp_rate_floor
};

template <class Real>
CUDA_DEVICE inline DFFRReceptionScalars<Real> dffr_make_reception_scalars(
    const DFFRQuadPhaseExpansionOf<Real> &expansion, const Real &first_derivative,
    const Real &second_derivative) {
  DFFRReceptionScalars<Real> state;
  state.chirp_rate = dffr_apply_chirp_rate_floor(
      expansion.frequency_rate * first_derivative * first_derivative +
      expansion.instantaneous_frequency * second_derivative);
  state.effective_frequency = expansion.instantaneous_frequency * first_derivative;
  return state;
}

// The phasor of a state at its epoch, amplitude ratio times exp(i phase).
// * The amplitude ratio multiplies the kernel and its moment alike, so it folds into the phasor
// * together with the phase.
template <class Real>
CUDA_DEVICE inline typename DFFRComplexOf<Real>::type dffr_expansion_phasor(
    const DFFRQuadPhaseExpansionOf<Real> &expansion) {
  return expansion.amplitude_ratio * dffr_polar_unit(expansion.reference_phase);
}

// Store the scalars of a reception state in a DFFRSegmentTable or a DFFRFisherReception, which
// share their names, with the quad-phase scalars of the endpoint form made from its chirp rate.
template <class StatesT>
CUDA_DEVICE inline void dffr_store_reception_scalars(StatesT &states, int slot,
                                                     const DFFRReceptionScalars<double> &state) {
  const DFFRQuadPhaseScalars quad_phase = dffr_make_quad_phase_scalars(state.chirp_rate);
  states.effective_frequency[slot] = state.effective_frequency;
  states.chirp_rate[slot] = quad_phase.chirp_rate;
  states.scale_factor[slot] = quad_phase.scale_factor;
  states.inverse_scale[slot] = quad_phase.inverse_scale;
  states.reciprocal_chirp[slot] = quad_phase.reciprocal_chirp;
  states.moment_prefactor[slot] = quad_phase.moment_prefactor;
}

// ===========================================================================
// Where a build stores its rows
// ===========================================================================
// The build (dffr_build_rows) runs over the rows of one or more variants of a source, and reaches
// every field through a storage type. The tile's table is the storage of one variant
// (DFFRTableStorage); the Fisher matrix stores a wave of its stencil templates
// (DFFRFisherWaveStorage). Each field is the same function of the same inputs in both, only
// stored elsewhere, so both hold the same values bit for bit.
// A storage type supplies, as CUDA_DEVICE members:
//   Real                              number type of the build: double, or DFFRDual<Tangents> for a
//                                     build that carries derivatives; complex fields are
//                                     DFFRComplexOf<Real>::type
//   single_variant                    static constexpr bool, true when it holds one variant
//   num_variants()                    variants of the build
//   source(v)                         source constants of variant v
//   writes_states(v)                  whether v stores its reception scalars and band starts; a
//                                     variant that does not reads equal ones stored by another
//   store_reception(v, slot, scalars) the scalars of a reception state
//   effective_frequency(v, slot), chirp_rate(v, slot)
//                                     read back, at slot row * 3 + spacecraft
//   reference_phasor(v, slot)         reference, at slot row * 3 + spacecraft
//   emission_phasor(v, slot), emission_frequency(v, slot), link_amplitude(v, slot),
//   envelope_slope(v, slot)           references, at slot row * 6 + link
//   start_freq_ind(v, row)            reference to the band start of a row
//   tdi_weights(v, row)               pointer to the eighteen weights of a row

// The complex type of the fields of a storage.
template <class StorageT>
using DFFRStorageComplex = typename DFFRComplexOf<typename StorageT::Real>::type;

// The tile's segment table as the storage of a build of one variant.
template <class SourceT, int Rows>
struct DFFRTableStorage {
  DFFRSegmentTable<Rows> &table;
  const typename SourceT::Constants &constants;

  using Real = double;
  static constexpr bool single_variant = true;
  CUDA_DEVICE int num_variants() const { return 1; }
  CUDA_DEVICE const typename SourceT::Constants &source(int) const { return constants; }
  CUDA_DEVICE bool writes_states(int) const { return true; }
  CUDA_DEVICE void store_reception(int, int slot, const DFFRReceptionScalars<double> &state) const {
    dffr_store_reception_scalars(table, slot, state);
  }
  CUDA_DEVICE double effective_frequency(int, int slot) const {
    return table.effective_frequency[slot];
  }
  CUDA_DEVICE double chirp_rate(int, int slot) const { return table.chirp_rate[slot]; }
  CUDA_DEVICE cmplx &reference_phasor(int, int slot) const { return table.reference_phasor[slot]; }
  CUDA_DEVICE cmplx &emission_phasor(int, int slot) const { return table.emission_phasor[slot]; }
  CUDA_DEVICE double &emission_frequency(int, int slot) const {
    return table.emission_frequency[slot];
  }
  CUDA_DEVICE cmplx &link_amplitude(int, int slot) const { return table.link_amplitude[slot]; }
  CUDA_DEVICE cmplx &envelope_slope(int, int slot) const { return table.envelope_slope[slot]; }
  CUDA_DEVICE int &start_freq_ind(int, int row) const { return table.start_freq_ind[row]; }
  CUDA_DEVICE cmplx *tdi_weights(int, int row) const {
    return table.tdi_weights + row * DFFR_TDI_WEIGHTS;
  }
};

// The emission phasor of a link over the reception phasor of its sender: their exact amplitude
// ratio and phase difference at the segment anchor.
template <class StorageT>
CUDA_DEVICE inline DFFRStorageComplex<StorageT> dffr_emission_rotation(const StorageT &storage, int variant,
                                                                       int link_slot, int sender_slot) {
  using Real = typename StorageT::Real;
  using Complex = DFFRStorageComplex<StorageT>;
  const Complex sender_reference = storage.reference_phasor(variant, sender_slot);
  const Real sender_norm = sender_reference.real() * sender_reference.real() +
                           sender_reference.imag() * sender_reference.imag();
  // ! A sender without signal has no ratio; zero keeps NaN out of the weights and of the global
  // ! grid that the atomics share between sources.
  if (!(sender_norm > 0.0)) return Complex(0.0, 0.0);
  return (1.0 / sender_norm) *
         dffr_mul(storage.emission_phasor(variant, link_slot), dffr_conj(sender_reference));
}

// Add one link's term, with its channel coefficient, to the six weights of that channel: the sender's state rotated
// to the emission epoch, the receiver's state subtracted.
template <class Complex>
CUDA_DEVICE inline void dffr_add_link_weight(Complex *channel_weights, const Complex &coefficient, const Complex &antenna,
                                             const Complex &slope, const Complex &rotation,
                                             const Complex &moment_factor, int sender_index, int receiver_index) {
  const Complex link_weight = dffr_mul(coefficient, antenna);
  const Complex sender_weight = dffr_mul(link_weight, rotation);
  channel_weights[2 * sender_index] = channel_weights[2 * sender_index] + sender_weight;
  channel_weights[2 * sender_index + 1] =
      channel_weights[2 * sender_index + 1] + dffr_mul(sender_weight, moment_factor);
  channel_weights[2 * receiver_index] = channel_weights[2 * receiver_index] - link_weight;
  channel_weights[2 * receiver_index + 1] =
      channel_weights[2 * receiver_index + 1] - dffr_mul(link_weight, slope);
}

// The moment factor of a link's sender term: the carrier offset shifts the rebuilt state by 2 pi i offset times its
// first moment; switched off, the sender keeps only its exact phase at the anchor.
template <class StorageT>
CUDA_DEVICE inline DFFRStorageComplex<StorageT> dffr_link_moment_factor(const StorageT &storage, int variant,
                                                                        int link_slot, int sender_slot,
                                                                        const DFFRStorageComplex<StorageT> &slope,
                                                                        bool sender_delay_moment) {
  using Complex = DFFRStorageComplex<StorageT>;
  return sender_delay_moment
             ? Complex(0.0, DFFR_TWO_PI * (storage.emission_frequency(variant, link_slot) -
                                           storage.effective_frequency(variant, sender_slot))) +
                   slope
             : slope;
}

// Add one link's two channel coefficients to the eighteen weights of its row. Each link difference
// becomes a combination of the three reception kernels and moments.
template <class StorageT>
CUDA_DEVICE inline void dffr_fold_link_weights(const StorageT &storage, int variant, int row,
                                               int link_index,
                                               const DFFRStorageComplex<StorageT> &first_coefficient,
                                               const DFFRStorageComplex<StorageT> &second_coefficient,
                                               bool sender_delay_moment, DFFRStorageComplex<StorageT> *weights) {
  using Complex = DFFRStorageComplex<StorageT>;
  const int link_slot = row * DFFR_NUM_LINKS + link_index;
  const int sender_index = dffr_link_sender(link_index);
  const int receiver_index = dffr_link_receiver(link_index);
  const int sender_slot = row * DFFR_NUM_SPACECRAFT + sender_index;
  const Complex antenna = 0.5 * dffr_conj(storage.link_amplitude(variant, link_slot));
  const Complex slope = storage.envelope_slope(variant, link_slot);
  const Complex rotation = dffr_emission_rotation(storage, variant, link_slot, sender_slot);
  const Complex moment_factor =
      dffr_link_moment_factor(storage, variant, link_slot, sender_slot, slope, sender_delay_moment);

  const int channel_of[2] = {dffr_link_channel_first(link_index),
                             dffr_link_channel_second(link_index)};
  const Complex coefficient_of[2] = {first_coefficient, second_coefficient};
#pragma unroll
  for (int which = 0; which < 2; which += 1)
    dffr_add_link_weight(weights + 6 * channel_of[which], coefficient_of[which], antenna, slope, rotation,
                         moment_factor, sender_index, receiver_index);
}

// The two TDI coefficients of every link at zeroth order in the delays: link l enters channel
// dffr_link_channel_first(l) with first[l] and dffr_link_channel_second(l) with second[l].
// Channel X of the 2nd generation is
//   (1 - R_13 R_12) [(1 - R_12)(eta_13 + z_13 eta_31) - (1 - R_13)(eta_12 + z_12 eta_21)],
// with round trips R_ij = z_ij z_ji; the 1st generation drops the factor (1 - R_13 R_12), and Y
// and Z follow by cyclic permutation. Both are the combinations of LAT's TDIConfig.
template <class Complex>
CUDA_CALLABLE_MEMBER inline void dffr_link_coefficients(const Complex *delay_phasor, int generation,
                                                        Complex *first, Complex *second) {
  const Complex one(1.0, 0.0);
  const Complex round_trip_121 = dffr_mul(delay_phasor[0], delay_phasor[5]);
  const Complex round_trip_232 = dffr_mul(delay_phasor[1], delay_phasor[4]);
  const Complex round_trip_313 = dffr_mul(delay_phasor[2], delay_phasor[3]);

  const Complex complement_121 = one - round_trip_121;
  const Complex complement_232 = one - round_trip_232;
  const Complex complement_313 = one - round_trip_313;

  // * The factor that turns the 1st generation into the 2nd.
  const bool second_generation = (generation == 2);
  const Complex second_x = second_generation ? one - dffr_mul(round_trip_313, round_trip_121) : one;
  const Complex second_y = second_generation ? one - dffr_mul(round_trip_121, round_trip_232) : one;
  const Complex second_z = second_generation ? one - dffr_mul(round_trip_232, round_trip_313) : one;

  const Complex x_on_131 = dffr_mul(second_x, complement_121);
  const Complex x_on_121 = dffr_mul(second_x, complement_313);
  const Complex y_on_212 = dffr_mul(second_y, complement_232);
  const Complex y_on_232 = dffr_mul(second_y, complement_121);
  const Complex z_on_323 = dffr_mul(second_z, complement_313);
  const Complex z_on_313 = dffr_mul(second_z, complement_232);

  first[0] = -x_on_121;
  second[0] = dffr_mul(y_on_212, delay_phasor[5]);
  first[1] = -y_on_232;
  second[1] = dffr_mul(z_on_323, delay_phasor[4]);
  first[2] = dffr_mul(x_on_131, delay_phasor[3]);
  second[2] = -z_on_313;
  first[3] = x_on_131;
  second[3] = -dffr_mul(z_on_313, delay_phasor[2]);
  first[4] = -dffr_mul(y_on_232, delay_phasor[1]);
  second[4] = z_on_323;
  first[5] = -dffr_mul(x_on_121, delay_phasor[0]);
  second[5] = y_on_212;
}

// The eighteen weights of one row at zeroth order in the delays.
template <class StorageT>
CUDA_DEVICE inline void dffr_store_channel_weights(const StorageT &storage, int variant, int row,
                                                   const DFFRStorageComplex<StorageT> *delay_phasor,
                                                   bool sender_delay_moment, int generation) {
  using Complex = DFFRStorageComplex<StorageT>;
  Complex first[DFFR_NUM_LINKS];
  Complex second[DFFR_NUM_LINKS];
  dffr_link_coefficients(delay_phasor, generation, first, second);

  // ? One thread owns a row here, so the weights accumulate without atomics.
  Complex *weights = storage.tdi_weights(variant, row);
  for (int entry = 0; entry < DFFR_TDI_WEIGHTS; entry += 1) weights[entry] = Complex(0.0, 0.0);
#pragma unroll
  for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1)
    dffr_fold_link_weights(storage, variant, row, link_index, first[link_index],
                           second[link_index], sender_delay_moment, weights);
}

// ===========================================================================
// TDI delays to first order across the segment
// ===========================================================================
// A delayed copy carries the carrier offset df = -(f dl/dt + alpha l) and the antenna factor of an
// earlier epoch, F(t - D) = F (1 - kappa D). Through the product rule each TDI coefficient W gains
// a rate W', on the link moment, and a delay-weighted part E, which the antenna slope turns into
// -kappa E.

// In cmplx or complex dual numbers.
template <class Complex>
struct DFFRTDIChainExpansionOf {
  Complex value;     // the phasor product
  Complex rate;      // its derivative across the segment
  Complex weighted;  // each phasor-product term times its total delay
};
using DFFRTDIChainExpansion = DFFRTDIChainExpansionOf<cmplx>;

template <class Complex>
CUDA_DEVICE inline DFFRTDIChainExpansionOf<Complex> dffr_chain_mul(const DFFRTDIChainExpansionOf<Complex> &first,
                                                                   const DFFRTDIChainExpansionOf<Complex> &second) {
  DFFRTDIChainExpansionOf<Complex> product;
  product.value = dffr_mul(first.value, second.value);
  product.rate = dffr_mul(first.rate, second.value) + dffr_mul(first.value, second.rate);
  product.weighted =
      dffr_mul(first.weighted, second.value) + dffr_mul(first.value, second.weighted);
  return product;
}

template <class Complex>
CUDA_DEVICE inline DFFRTDIChainExpansionOf<Complex> dffr_chain_complement(
    const DFFRTDIChainExpansionOf<Complex> &jet) {
  DFFRTDIChainExpansionOf<Complex> complement;
  complement.value = Complex(1.0, 0.0) - jet.value;
  complement.rate = -jet.rate;
  complement.weighted = -jet.weighted;
  return complement;
}

template <class Complex>
CUDA_DEVICE inline DFFRTDIChainExpansionOf<Complex> dffr_chain_negate(const DFFRTDIChainExpansionOf<Complex> &jet) {
  DFFRTDIChainExpansionOf<Complex> negated;
  negated.value = -jet.value;
  negated.rate = -jet.rate;
  negated.weighted = -jet.weighted;
  return negated;
}

// One delay at the segment midpoint as a jet.
template <class Real>
CUDA_DEVICE inline DFFRTDIChainExpansionOf<typename DFFRComplexOf<Real>::type> dffr_make_chain_expansion(
    const KinematicsTable &kinematics, int link_index, int segment_index, const Real &carrier_frequency,
    const Real &delay_chirp) {
  using Complex = typename DFFRComplexOf<Real>::type;
  const int table_slot = link_index * kinematics.num_time_segments + segment_index;
  const double light_travel_time = kinematics.light_travel_time[table_slot];
  const Complex phasor = dffr_polar_unit(-DFFR_TWO_PI * carrier_frequency * light_travel_time);
  // * Carrier offset of the delayed copy: the breathing arm and the chirp across the delay.
  const Real delay_offset = -(carrier_frequency * kinematics.light_travel_time_rate[table_slot] +
                              delay_chirp * light_travel_time);
  DFFRTDIChainExpansionOf<Complex> jet;
  jet.value = phasor;
  jet.rate = dffr_mul(Complex(0.0, DFFR_TWO_PI * delay_offset), phasor);
  jet.weighted = light_travel_time * phasor;
  return jet;
}

// Add one link's first-order terms to a channel's six increments, held by place relative to the
// channel's vertex (i, j, k at places 0, 1, 2); rotation is the link's dffr_emission_rotation.
template <class StorageT>
CUDA_DEVICE inline void dffr_fold_first_order_link(
    const StorageT &storage, int variant, int row, int link_index, int sender_place, int receiver_place,
    const DFFRTDIChainExpansionOf<DFFRStorageComplex<StorageT>> &coefficient,
    const DFFRStorageComplex<StorageT> &rotation, DFFRStorageComplex<StorageT> *increment) {
  using Complex = DFFRStorageComplex<StorageT>;
  const int link_slot = row * DFFR_NUM_LINKS + link_index;
  const int sender_slot = row * DFFR_NUM_SPACECRAFT + dffr_link_sender(link_index);
  const Complex antenna = 0.5 * dffr_conj(storage.link_amplitude(variant, link_slot));
  const Complex slope = storage.envelope_slope(variant, link_slot);
  const Complex moment_factor =
      Complex(0.0, DFFR_TWO_PI * (storage.emission_frequency(variant, link_slot) -
                                  storage.effective_frequency(variant, sender_slot))) +
      slope;

  const Complex link_change = -dffr_mul(antenna, dffr_mul(slope, coefficient.weighted));
  const Complex link_rate = dffr_mul(antenna, coefficient.rate);
  increment[2 * sender_place] = increment[2 * sender_place] + dffr_mul(link_change, rotation);
  increment[2 * sender_place + 1] =
      increment[2 * sender_place + 1] +
      dffr_mul(rotation, dffr_mul(link_change, moment_factor) + link_rate);
  increment[2 * receiver_place] = increment[2 * receiver_place] - link_change;
  increment[2 * receiver_place + 1] =
      increment[2 * receiver_place + 1] - (dffr_mul(link_change, slope) + link_rate);
}

// The first-order increments of one channel of one row from the delay jets of its four links (ij, ji, ik and ki of
// dffr_first_order_delay_increments) and rotation_of(link), the link's dffr_emission_rotation.
template <class StorageT, class RotationT>
CUDA_DEVICE inline void dffr_first_order_increments_from_jets(
    const StorageT &storage, int variant, int row, int channel, int generation,
    const DFFRTDIChainExpansionOf<DFFRStorageComplex<StorageT>> &delay_ij,
    const DFFRTDIChainExpansionOf<DFFRStorageComplex<StorageT>> &delay_ji,
    const DFFRTDIChainExpansionOf<DFFRStorageComplex<StorageT>> &delay_ik,
    const DFFRTDIChainExpansionOf<DFFRStorageComplex<StorageT>> &delay_ki, const RotationT &rotation_of,
    DFFRStorageComplex<StorageT> *increment) {
  using Complex = DFFRStorageComplex<StorageT>;
  using Jet = DFFRTDIChainExpansionOf<Complex>;
  const int link_ij = channel;
  const int link_ji = 5 - channel;
  const int link_ki = (channel + 2) % 3;
  const int link_ik = 5 - link_ki;

  const Jet round_trip_ij = dffr_chain_mul(delay_ij, delay_ji);
  const Jet round_trip_ik = dffr_chain_mul(delay_ik, delay_ki);
  Jet on_iki = dffr_chain_complement(round_trip_ij);
  Jet on_iji = dffr_chain_negate(dffr_chain_complement(round_trip_ik));
  if (generation == 2) {
    const Jet second = dffr_chain_complement(dffr_chain_mul(round_trip_ik, round_trip_ij));
    on_iki = dffr_chain_mul(second, dffr_chain_complement(round_trip_ij));
    on_iji = dffr_chain_negate(dffr_chain_mul(second, dffr_chain_complement(round_trip_ik)));
  }

#pragma unroll
  for (int entry = 0; entry < 6; entry += 1) increment[entry] = Complex(0.0, 0.0);
  // * Link ij is received by i and sent by j: places (receiver 0, sender 1). Likewise ji sits at
  // * (1, 0), ik at (0, 2) and ki at (2, 0).
  dffr_fold_first_order_link(storage, variant, row, link_ik, 2, 0, on_iki, rotation_of(link_ik), increment);
  dffr_fold_first_order_link(storage, variant, row, link_ki, 0, 2, dffr_chain_mul(on_iki, delay_ik),
                             rotation_of(link_ki), increment);
  dffr_fold_first_order_link(storage, variant, row, link_ij, 1, 0, on_iji, rotation_of(link_ij), increment);
  dffr_fold_first_order_link(storage, variant, row, link_ji, 0, 1, dffr_chain_mul(on_iji, delay_ij),
                             rotation_of(link_ji), increment);
}

// The first-order increments of one channel of one row. Channel c is the combination at vertex
// i = c + 1 with arms to j = i + 1 and k = i - 1:
//   X_i = (1 - a)(1 - b a) eta_iki - (1 - b)(1 - a b) eta_iji,  a = z_ij z_ji,  b = z_ik z_ki,
// and the 1st generation drops the factors (1 - b a) and (1 - a b).
template <class StorageT>
CUDA_DEVICE inline void dffr_first_order_delay_increments(const StorageT &storage, int variant,
                                                          const KinematicsTable &kinematics,
                                                          int row, int segment_index, int channel,
                                                          int generation,
                                                          DFFRStorageComplex<StorageT> *increment) {
  using Real = typename StorageT::Real;
  using Complex = DFFRStorageComplex<StorageT>;
  using Jet = DFFRTDIChainExpansionOf<Complex>;
  // ? Link order 12, 23, 31, 13, 32, 21: the forward link of vertex i is i, its reverse 5 - i,
  // ? and the arm to k = i - 1 is ki = (i + 2) mod 3 with ik = 5 - ki.
  const int link_ij = channel;
  const int link_ji = 5 - channel;
  const int link_ki = (channel + 2) % 3;
  const int link_ik = 5 - link_ki;

  // * The carrier of the zeroth-order phasors, recomputed, and the mean reception chirp.
  Real carrier_sum = 0.0;
  for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1) {
    const int receiver_index = dffr_link_receiver(link_index);
    carrier_sum +=
        0.5 * (storage.effective_frequency(variant, row * DFFR_NUM_SPACECRAFT + receiver_index) +
               storage.emission_frequency(variant, row * DFFR_NUM_LINKS + link_index));
  }
  const Real carrier_frequency = carrier_sum / (double)DFFR_NUM_LINKS;
  Real chirp_sum = 0.0;
  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1)
    chirp_sum += storage.chirp_rate(variant, row * DFFR_NUM_SPACECRAFT + spacecraft_index);
  const Real delay_chirp = chirp_sum / (double)DFFR_NUM_SPACECRAFT;

  const Jet delay_ij =
      dffr_make_chain_expansion(kinematics, link_ij, segment_index, carrier_frequency, delay_chirp);
  const Jet delay_ji =
      dffr_make_chain_expansion(kinematics, link_ji, segment_index, carrier_frequency, delay_chirp);
  const Jet delay_ik =
      dffr_make_chain_expansion(kinematics, link_ik, segment_index, carrier_frequency, delay_chirp);
  const Jet delay_ki =
      dffr_make_chain_expansion(kinematics, link_ki, segment_index, carrier_frequency, delay_chirp);
  dffr_first_order_increments_from_jets(
      storage, variant, row, channel, generation, delay_ij, delay_ji, delay_ik, delay_ki,
      [&](int link_index) {
        return dffr_emission_rotation(storage, variant, row * DFFR_NUM_LINKS + link_index,
                                      row * DFFR_NUM_SPACECRAFT + dffr_link_sender(link_index));
      },
      increment);
}

// Add a channel's increments to its six weights, mapping places back to spacecraft.
template <class StorageT>
CUDA_DEVICE inline void dffr_add_first_order_increments(const StorageT &storage, int variant,
                                                        int row, int channel,
                                                        const DFFRStorageComplex<StorageT> *increment) {
  DFFRStorageComplex<StorageT> *channel_weights = storage.tdi_weights(variant, row) + 6 * channel;
#pragma unroll
  for (int place = 0; place < DFFR_NUM_SPACECRAFT; place += 1) {
    const int spacecraft_index = (channel + place) % DFFR_NUM_SPACECRAFT;
    channel_weights[2 * spacecraft_index] =
        channel_weights[2 * spacecraft_index] + increment[2 * place];
    channel_weights[2 * spacecraft_index + 1] =
        channel_weights[2 * spacecraft_index + 1] + increment[2 * place + 1];
  }
}

// ===========================================================================
// Building the rows
// ===========================================================================

// The segment of row `row` of a build from row_base: consecutive segments.
struct DFFRConsecutiveSegments {
  CUDA_DEVICE int operator()(int row_base, int row) const { return row_base + row; }
};

// One item of each of the first three stages of dffr_build_rows, for any storage: the reception state of one
// spacecraft, the emission state of one link, and the link amplitude with its envelope slope, of one row of one
// variant at segment segment_index.
template <class SourceT, class StorageT>
CUDA_DEVICE inline void dffr_build_reception_state(const StorageT &storage, const KinematicsTable &kinematics,
                                                   int variant, int row, int spacecraft_index, int segment_index) {
  using Real = typename StorageT::Real;
  const auto &source = storage.source(variant);
  const DFFRSourceGeometryOf<Real> &geometry = source.geometry;
  const double segment_midpoint = kinematics.segment_midpoint(segment_index);

  Real projection_delay = 0.0;
  Real projection_delay_rate = 0.0;
  Real projection_delay_acceleration = 0.0;
  for (int xyz = 0; xyz < 3; xyz += 1) {
    const int slot = (spacecraft_index * 3 + xyz) * kinematics.num_time_segments + segment_index;
    projection_delay -= geometry.propagation_vector[xyz] * kinematics.position_receiver[slot];
    projection_delay_rate -=
        geometry.propagation_vector[xyz] * kinematics.velocity_receiver[slot];
    projection_delay_acceleration -=
        geometry.propagation_vector[xyz] * kinematics.acceleration_receiver[slot];
  }
  projection_delay /= DFFR_LIGHT_SPEED;
  projection_delay_rate /= DFFR_LIGHT_SPEED;
  projection_delay_acceleration /= DFFR_LIGHT_SPEED;

  const Real retarded_time =
      (segment_midpoint - SourceT::time_reference(source)) + projection_delay;
  const DFFRQuadPhaseExpansionOf<Real> expansion = SourceT::expand(source, 0, retarded_time);
  const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
  storage.reference_phasor(variant, slot) = dffr_expansion_phasor(expansion);
  if (storage.writes_states(variant))
    storage.store_reception(variant, slot,
                            dffr_make_reception_scalars(expansion, Real(1.0 + projection_delay_rate),
                                                        projection_delay_acceleration));
}

template <class SourceT, class StorageT>
CUDA_DEVICE inline void dffr_build_emission_state(const StorageT &storage, const KinematicsTable &kinematics,
                                                  int variant, int row, int link_index, int segment_index) {
  using Real = typename StorageT::Real;
  const auto &source = storage.source(variant);
  const DFFRSourceGeometryOf<Real> &geometry = source.geometry;
  const double segment_midpoint = kinematics.segment_midpoint(segment_index);
  const int link_slot = link_index * kinematics.num_time_segments + segment_index;

  const double light_travel_time = kinematics.light_travel_time[link_slot];
  const double light_travel_time_rate = kinematics.light_travel_time_rate[link_slot];
  const double emission_time = segment_midpoint - light_travel_time;

  Real projection_delay = 0.0;
  Real projection_delay_rate = 0.0;
  for (int xyz = 0; xyz < 3; xyz += 1) {
    const int slot = (link_index * 3 + xyz) * kinematics.num_time_segments + segment_index;
    projection_delay -= geometry.propagation_vector[xyz] * kinematics.position_sender[slot];
    projection_delay_rate -= geometry.propagation_vector[xyz] * kinematics.velocity_sender[slot];
  }
  projection_delay /= DFFR_LIGHT_SPEED;
  projection_delay_rate /= DFFR_LIGHT_SPEED;

  const Real retarded_time =
      (emission_time - SourceT::time_reference(source)) + projection_delay;
  const DFFRQuadPhaseExpansionOf<Real> expansion = SourceT::expand(source, 0, retarded_time);

  // * The emission epoch advances at (1 - dL/dt), which rescales the sender's Doppler factor.
  const Real first_derivative = (1.0 - light_travel_time_rate) * (1.0 + projection_delay_rate);
  const int slot = row * DFFR_NUM_LINKS + link_index;
  storage.emission_phasor(variant, slot) = dffr_expansion_phasor(expansion);
  storage.emission_frequency(variant, slot) =
      expansion.instantaneous_frequency * first_derivative;
}

template <class SourceT, class StorageT>
CUDA_DEVICE inline void dffr_build_link_amplitude(const StorageT &storage, const DFFRSettings &settings,
                                                  const KinematicsTable &kinematics, int variant, int row,
                                                  int link_index, int segment_index) {
  using Real = typename StorageT::Real;
  using Complex = DFFRStorageComplex<StorageT>;
  const auto &source = storage.source(variant);
  const DFFRSourceGeometryOf<Real> &geometry = source.geometry;

  double unit_direction[3], unit_direction_rate[3];
  for (int xyz = 0; xyz < 3; xyz += 1) {
    const int slot = (link_index * 3 + xyz) * kinematics.num_time_segments + segment_index;
    unit_direction[xyz] = kinematics.unit_direction[slot];
    unit_direction_rate[xyz] = kinematics.unit_direction_rate[slot];
  }

  Real propagation_dot_beam = 0.0, u_dot_beam = 0.0, v_dot_beam = 0.0;
  Real propagation_dot_rate = 0.0, u_dot_rate = 0.0, v_dot_rate = 0.0;
  for (int xyz = 0; xyz < 3; xyz += 1) {
    propagation_dot_beam += unit_direction[xyz] * geometry.propagation_vector[xyz];
    u_dot_beam += unit_direction[xyz] * geometry.u_vector[xyz];
    v_dot_beam += unit_direction[xyz] * geometry.v_vector[xyz];
    propagation_dot_rate += unit_direction_rate[xyz] * geometry.propagation_vector[xyz];
    u_dot_rate += unit_direction_rate[xyz] * geometry.u_vector[xyz];
    v_dot_rate += unit_direction_rate[xyz] * geometry.v_vector[xyz];
  }

  // * The obliquity denominator comes from integrating the null geodesic along the arm.
  const Real denominator = 2.0 * (1.0 - propagation_dot_beam);
  const Real inverse_denominator = 1.0 / denominator;

  const Real numerator_plus = u_dot_beam * u_dot_beam - v_dot_beam * v_dot_beam;
  const Real numerator_cross = 2.0 * u_dot_beam * v_dot_beam;
  const Real antenna_plus = numerator_plus * inverse_denominator;
  const Real antenna_cross = numerator_cross * inverse_denominator;

  const Real amplitude_plus = antenna_plus * geometry.cos_two_polarization +
                              antenna_cross * geometry.sin_two_polarization;
  const Real amplitude_cross = -antenna_plus * geometry.sin_two_polarization +
                               antenna_cross * geometry.cos_two_polarization;

  const Real amplitude = SourceT::amplitude(source);
  const Real plus_weight = SourceT::plus_weight(source, 0);
  const Real cross_weight = SourceT::cross_weight(source, 0);
  const int slot = row * DFFR_NUM_LINKS + link_index;
  const Complex factor(amplitude * plus_weight * amplitude_plus,
                       amplitude * cross_weight * amplitude_cross);
  storage.link_amplitude(variant, slot) = factor;

  if (settings.linear_envelope) {
    const Real numerator_plus_rate = 2.0 * (u_dot_beam * u_dot_rate - v_dot_beam * v_dot_rate);
    const Real numerator_cross_rate = 2.0 * (u_dot_rate * v_dot_beam + u_dot_beam * v_dot_rate);
    // * d(1 / denominator)/dt = 2 (k . ndot) / denominator^2.
    const Real antenna_plus_rate =
        numerator_plus_rate * inverse_denominator +
        2.0 * numerator_plus * propagation_dot_rate * inverse_denominator * inverse_denominator;
    const Real antenna_cross_rate =
        numerator_cross_rate * inverse_denominator +
        2.0 * numerator_cross * propagation_dot_rate * inverse_denominator * inverse_denominator;

    const Real amplitude_plus_rate = antenna_plus_rate * geometry.cos_two_polarization +
                                     antenna_cross_rate * geometry.sin_two_polarization;
    const Real amplitude_cross_rate = -antenna_plus_rate * geometry.sin_two_polarization +
                                      antenna_cross_rate * geometry.cos_two_polarization;

    const Complex factor_rate(amplitude * plus_weight * amplitude_plus_rate,
                              amplitude * cross_weight * amplitude_cross_rate);
    // ! Where the link amplitude vanishes the slope multiplies a zero term; dividing would give
    // ! NaN, which the reductions and atomics would spread.
    const Real factor_magnitude_squared =
        factor.real() * factor.real() + factor.imag() * factor.imag();
    // ! The response pairs the kernel with conj(F), so the slope is the conjugate of the
    // ! logarithmic derivative. The source amplitude slope adds to it.
    const Real amplitude_slope = SourceT::amplitude_log_slope(
        source, 0, kinematics.segment_midpoint(segment_index) - SourceT::time_reference(source));
    storage.envelope_slope(variant, slot) = ((factor_magnitude_squared > 0.0)
                                                 ? dffr_conj(factor_rate / factor)
                                                 : Complex(0.0, 0.0)) +
                                            Complex(amplitude_slope, 0.0);
  } else {
    storage.envelope_slope(variant, slot) = Complex(0.0, 0.0);
  }
}

// Fill rows row_base .. row_base + rows_here - 1 of every variant of a storage: the reception
// states, emission states, link amplitudes, band starts and the eighteen weights. The anchors are
// not part of it (dffr_store_anchors), because the Fisher matrix builds them after all its
// variants. Items run variant by variant, each over the rows, so neighbouring threads take
// neighbouring rows of one variant. Every thread of the block must enter: the body has barriers
// between stages that read what an earlier stage wrote. The caller separates it from earlier
// readers of the storage and from later readers by barriers of its own.
// * SegmentsT gives the segment of each row: consecutive segments from row_base by default, the
// * node segments of a panel for the time nodes, which then build in one call.
template <class SourceT, class StorageT, class SegmentsT = DFFRConsecutiveSegments>
CUDA_DEVICE inline void dffr_build_rows(const StorageT &storage, const DFFRSettings &settings,
                                        const KinematicsTable &kinematics, int row_base,
                                        int rows_here, const SegmentsT &segments = SegmentsT()) {
  // * The number types of the storage: double, or dual numbers that carry the derivatives.
  using Real = typename StorageT::Real;
  using Complex = DFFRStorageComplex<StorageT>;
  const int num_variants = storage.num_variants();

  // --- reception events, three per segment -------------------------------------------------------
  // ? With one variant the index is a constant, so the tile keeps the item arithmetic of one table.
  const int reception_items = rows_here * DFFR_NUM_SPACECRAFT;
  for (int item = THREAD_START_X; item < num_variants * reception_items; item += BLOCK_INCR_X) {
    const int variant = StorageT::single_variant ? 0 : item / reception_items;
    const int variant_item = item - variant * reception_items;
    const int spacecraft_index = variant_item / rows_here;
    const int row = variant_item - spacecraft_index * rows_here;
    const int segment_index = segments(row_base, row);
    dffr_build_reception_state<SourceT>(storage, kinematics, variant, row, spacecraft_index, segment_index);
  }

  // --- emission events, one per link ------------------------------------------------------------
  // * Only what the delay changes is kept: the emission state's phasor and carrier.
  const int link_items = rows_here * DFFR_NUM_LINKS;
  for (int item = THREAD_START_X; item < num_variants * link_items; item += BLOCK_INCR_X) {
    const int variant = StorageT::single_variant ? 0 : item / link_items;
    const int variant_item = item - variant * link_items;
    const int link_index = variant_item / rows_here;
    const int row = variant_item - link_index * rows_here;
    const int segment_index = segments(row_base, row);
    dffr_build_emission_state<SourceT>(storage, kinematics, variant, row, link_index, segment_index);
  }

  // --- link amplitude and its logarithmic slope -------------------------------------------------
  for (int item = THREAD_START_X; item < num_variants * link_items; item += BLOCK_INCR_X) {
    const int variant = StorageT::single_variant ? 0 : item / link_items;
    const int variant_item = item - variant * link_items;
    const int link_index = variant_item / rows_here;
    const int row = variant_item - link_index * rows_here;
    const int segment_index = segments(row_base, row);
    dffr_build_link_amplitude<SourceT>(storage, settings, kinematics, variant, row, link_index, segment_index);
  }

  CUDA_SYNC_THREADS;

  // --- segment carrier, band start, delay phasors -----------------------------------------------
  for (int item = THREAD_START_X; item < num_variants * rows_here; item += BLOCK_INCR_X) {
    const int variant = StorageT::single_variant ? 0 : item / rows_here;
    const int row = item - variant * rows_here;
    const int segment_index = segments(row_base, row);
    Real carrier_sum = 0.0;
    for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1) {
      const int receiver_index = dffr_link_receiver(link_index);
      // * The two states of a link differ only by inter-spacecraft Doppler.
      carrier_sum +=
          0.5 * (storage.effective_frequency(variant, row * DFFR_NUM_SPACECRAFT + receiver_index) +
                 storage.emission_frequency(variant, row * DFFR_NUM_LINKS + link_index));
    }
    const Real carrier_frequency = carrier_sum / (double)DFFR_NUM_LINKS;

    // * The band start is an integer: it follows the value and carries no derivative.
    const int carrier_bin =
        (int)std::floor((dffr_value(carrier_frequency) - settings.f_min) / settings.df + 0.5);
    // ? A variant that reads the reception states of another has that variant's band start.
    if (storage.writes_states(variant))
      storage.start_freq_ind(variant, row) = carrier_bin - settings.num_side_bins;

    Complex delay_phasor[DFFR_NUM_LINKS];
    for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1) {
      const int slot = link_index * kinematics.num_time_segments + segment_index;
      const double light_travel_time = kinematics.light_travel_time[slot];
      delay_phasor[link_index] = (1.0 - kinematics.light_travel_time_rate[slot]) *
          dffr_polar_unit(-DFFR_TWO_PI * carrier_frequency * light_travel_time);
    }
    dffr_store_channel_weights(storage, variant, row, delay_phasor, settings.first_order_delays,
                               settings.tdi_generation);
  }

  CUDA_SYNC_THREADS;

  // --- first-order delay terms, one channel of one row per thread -------------------------------
  if (settings.first_order_delays) {
    const int channel_items = rows_here * DFFR_NUM_CHANNELS;
    for (int item = THREAD_START_X; item < num_variants * channel_items; item += BLOCK_INCR_X) {
      const int variant = StorageT::single_variant ? 0 : item / channel_items;
      const int variant_item = item - variant * channel_items;
      const int channel = variant_item / rows_here;
      const int row = variant_item - channel * rows_here;
      Complex increment[6];
      dffr_first_order_delay_increments(storage, variant, kinematics, row, segments(row_base, row),
                                        channel, settings.tdi_generation, increment);
      dffr_add_first_order_increments(storage, variant, row, channel, increment);
    }
  }
}

// First item of the calling thread in an item loop that follows `offset` items of earlier loops of the same stage:
// consecutive loops then spread their items over the threads as one loop would.
CUDA_DEVICE inline int dffr_first_item(int offset) {
#ifdef __CUDACC__
  return ((int)threadIdx.x - offset % (int)blockDim.x + (int)blockDim.x) % (int)blockDim.x;
#else
  (void)offset;
  return 0;
#endif
}

// A jet or a complex number with its value kept and its derivatives dropped.
template <class Complex>
CUDA_DEVICE inline DFFRTDIChainExpansionOf<Complex> dffr_values_only(const DFFRTDIChainExpansionOf<Complex> &jet) {
  DFFRTDIChainExpansionOf<Complex> values;
  values.value = Complex(dffr_value(jet.value));
  values.rate = Complex(dffr_value(jet.rate));
  values.weighted = Complex(dffr_value(jet.weighted));
  return values;
}

// dffr_build_rows for a storage of several variants, with its last two stages taken apart and the reception side
// built once. Per link (6 per row) the delay as a jet, whose value is the zeroth-order delay phasor, and the emission
// rotation go to the storage's scratch; per channel (3 per row) the channel's six weights at zeroth order and its
// first-order increments follow from them, adding in the link order of dffr_store_channel_weights, so every weight sums
// the same terms in the same order (the rows equal those of dffr_build_rows up to the contraction of multiply-adds).
// The rows of dffr_build_rows formed each delay phasor up to three times and each rotation up to three times, in
// items of a whole row or channel, too few to fill a block.
// A variant with reception_source(variant) >= 0 builds no reception side of its own: its direction moves no reception
// state, so it copies that variant's values of the reception and emission states and reads its delay jets and
// rotations, all without derivatives. Every thread of the block must enter; the barriers are as in dffr_build_rows.
// * The storage adds to the contract of dffr_build_rows:
// *   num_computing(), computing_variant(k)   the variants that build their reception side;
// *   reception_source(variant)                -1 for those, else the variant whose values it takes;
// *   copy_reception_values(variant, source, slot), copy_emission_values(variant, source, link_slot),
// *   copy_band_start(variant, source, row)    the copies, values only;
// *   link_jet(variant, row, link), link_rotation(variant, row, link)   scratch of the computing variants.
template <class SourceT, class StorageT>
CUDA_DEVICE inline void dffr_build_rows_split(const StorageT &storage, const DFFRSettings &settings,
                                              const KinematicsTable &kinematics, int row_base, int rows_here) {
  using Real = typename StorageT::Real;
  using Complex = DFFRStorageComplex<StorageT>;
  using Jet = DFFRTDIChainExpansionOf<Complex>;
  const int num_variants = storage.num_variants();
  const int num_computing = storage.num_computing();
  const int reception_items = rows_here * DFFR_NUM_SPACECRAFT;
  const int link_items = rows_here * DFFR_NUM_LINKS;

  // --- reception and emission events of the computing variants --------------------------------------------------
  int offset = 0;
  for (int item = dffr_first_item(offset); item < num_computing * reception_items; item += BLOCK_INCR_X) {
    const int computing = item / reception_items;
    const int variant_item = item - computing * reception_items;
    const int spacecraft_index = variant_item / rows_here;
    const int row = variant_item - spacecraft_index * rows_here;
    dffr_build_reception_state<SourceT>(storage, kinematics, storage.computing_variant(computing), row,
                                        spacecraft_index, row_base + row);
  }
  offset += num_computing * reception_items;
  for (int item = dffr_first_item(offset); item < num_computing * link_items; item += BLOCK_INCR_X) {
    const int computing = item / link_items;
    const int variant_item = item - computing * link_items;
    const int link_index = variant_item / rows_here;
    const int row = variant_item - link_index * rows_here;
    dffr_build_emission_state<SourceT>(storage, kinematics, storage.computing_variant(computing), row, link_index,
                                       row_base + row);
  }
  CUDA_SYNC_THREADS;

  // --- link amplitudes of every variant, the copies of the others, the delay jets and rotations ------------------
  // ? None of these reads another's output; the barrier after them publishes all three.
  offset = 0;
  for (int item = dffr_first_item(offset); item < num_variants * link_items; item += BLOCK_INCR_X) {
    const int variant = item / link_items;
    const int variant_item = item - variant * link_items;
    const int link_index = variant_item / rows_here;
    const int row = variant_item - link_index * rows_here;
    dffr_build_link_amplitude<SourceT>(storage, settings, kinematics, variant, row, link_index, row_base + row);
  }
  offset += num_variants * link_items;
  for (int item = dffr_first_item(offset); item < num_variants * rows_here; item += BLOCK_INCR_X) {
    const int variant = item / rows_here;
    const int row = item - variant * rows_here;
    const int source = storage.reception_source(variant);
    if (source < 0) continue;
    for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1)
      storage.copy_reception_values(variant, source, row * DFFR_NUM_SPACECRAFT + spacecraft_index);
    for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1)
      storage.copy_emission_values(variant, source, row * DFFR_NUM_LINKS + link_index);
  }
  offset += num_variants * rows_here;
  for (int item = dffr_first_item(offset); item < num_computing * link_items; item += BLOCK_INCR_X) {
    const int computing = item / link_items;
    const int variant = storage.computing_variant(computing);
    const int variant_item = item - computing * link_items;
    const int link_index = variant_item / rows_here;
    const int row = variant_item - link_index * rows_here;
    // * The carrier and the mean chirp of the row, as dffr_build_rows and dffr_first_order_delay_increments form them.
    Real carrier_sum = 0.0;
    for (int other_link = 0; other_link < DFFR_NUM_LINKS; other_link += 1) {
      const int receiver_index = dffr_link_receiver(other_link);
      carrier_sum +=
          0.5 * (storage.effective_frequency(variant, row * DFFR_NUM_SPACECRAFT + receiver_index) +
                 storage.emission_frequency(variant, row * DFFR_NUM_LINKS + other_link));
    }
    const Real carrier_frequency = carrier_sum / (double)DFFR_NUM_LINKS;
    Real chirp_sum = 0.0;
    for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1)
      chirp_sum += storage.chirp_rate(variant, row * DFFR_NUM_SPACECRAFT + spacecraft_index);
    const Real delay_chirp = chirp_sum / (double)DFFR_NUM_SPACECRAFT;
    storage.link_jet(variant, row, link_index) =
        dffr_make_chain_expansion(kinematics, link_index, row_base + row, carrier_frequency, delay_chirp);
    storage.link_rotation(variant, row, link_index) =
        dffr_emission_rotation(storage, variant, row * DFFR_NUM_LINKS + link_index,
                               row * DFFR_NUM_SPACECRAFT + dffr_link_sender(link_index));
    if (link_index == 0 && storage.writes_states(variant)) {
      // * The band start is an integer: it follows the value and carries no derivative.
      const int carrier_bin =
          (int)std::floor((dffr_value(carrier_frequency) - settings.f_min) / settings.df + 0.5);
      storage.start_freq_ind(variant, row) = carrier_bin - settings.num_side_bins;
    }
  }
  CUDA_SYNC_THREADS;

  // --- per channel: its six weights at zeroth order, then its first-order increments ----------------------------
  const int channel_items = rows_here * DFFR_NUM_CHANNELS;
  for (int item = THREAD_START_X; item < num_variants * channel_items; item += BLOCK_INCR_X) {
    const int variant = item / channel_items;
    const int variant_item = item - variant * channel_items;
    const int channel = variant_item / rows_here;
    const int row = variant_item - channel * rows_here;
    const int source = storage.reception_source(variant);
    const int reader = (source < 0) ? variant : source;
    const bool values_only = (source >= 0);
    if (values_only && channel == 0) storage.copy_band_start(variant, source, row);
    // ? Read from the scratch on demand: copies in arrays indexed by the channel's links would go to local memory.
    auto jet_of = [&](int link_index) {
      const Jet jet = storage.link_jet(reader, row, link_index);
      return values_only ? dffr_values_only(jet) : jet;
    };
    auto rotation_of = [&](int link_index) {
      const Complex rotation = storage.link_rotation(reader, row, link_index);
      return values_only ? Complex(dffr_value(rotation)) : rotation;
    };

    Complex delay_phasor[DFFR_NUM_LINKS];
#pragma unroll
    for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1)
      delay_phasor[link_index] = jet_of(link_index).value;
    Complex first[DFFR_NUM_LINKS], second[DFFR_NUM_LINKS];
    dffr_link_coefficients(delay_phasor, settings.tdi_generation, first, second);

    Complex *channel_weights = storage.tdi_weights(variant, row) + 6 * channel;
    for (int entry = 0; entry < 6; entry += 1) channel_weights[entry] = Complex(0.0, 0.0);
#pragma unroll
    for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1) {
      const bool is_first = (dffr_link_channel_first(link_index) == channel);
      if (!is_first && dffr_link_channel_second(link_index) != channel) continue;
      const int link_slot = row * DFFR_NUM_LINKS + link_index;
      const int sender_index = dffr_link_sender(link_index);
      const int sender_slot = row * DFFR_NUM_SPACECRAFT + sender_index;
      const Complex antenna = 0.5 * dffr_conj(storage.link_amplitude(variant, link_slot));
      const Complex slope = storage.envelope_slope(variant, link_slot);
      const Complex moment_factor =
          dffr_link_moment_factor(storage, variant, link_slot, sender_slot, slope, settings.first_order_delays);
      dffr_add_link_weight(channel_weights, is_first ? first[link_index] : second[link_index], antenna, slope,
                           rotation_of(link_index), moment_factor, sender_index, dffr_link_receiver(link_index));
    }
    if (!settings.first_order_delays) continue;
    const int link_ij = channel;
    const int link_ji = 5 - channel;
    const int link_ki = (channel + 2) % 3;
    const int link_ik = 5 - link_ki;
    Complex increment[6];
    dffr_first_order_increments_from_jets(storage, variant, row, channel, settings.tdi_generation, jet_of(link_ij),
                                          jet_of(link_ji), jet_of(link_ik), jet_of(link_ki), rotation_of, increment);
    dffr_add_first_order_increments(storage, variant, row, channel, increment);
  }
}

// The four endpoint anchors of the reception state at slot, in a row whose band starts at
// start_freq_ind. AnchorsT holds them under the names of DFFRSegmentTable.
// * Anchored on the row's band start, so that both phases of the later split stay near 1e2 rad.
template <bool SymmetricWindow, class AnchorsT>
CUDA_DEVICE inline void dffr_store_anchors(AnchorsT &anchors, const DFFRSettings &settings,
                                           int slot, int start_freq_ind,
                                           double effective_frequency, double chirp_rate) {
  const double band_anchor = settings.f_min + (double)start_freq_ind * settings.df;
  const double delta_anchor = effective_frequency - band_anchor;

  if constexpr (SymmetricWindow) {
    // * One phase per edge: the symmetric window's edges are not symmetric about the midpoint.
    const double window_end = settings.outer_upper;
    const double window_start = settings.outer_lower;
    const double plateau_end = settings.inner_upper;
    const double plateau_start = settings.inner_lower;
    anchors.anchor_outer_plus[slot] = dffr_polar_unit(
        M_PI * chirp_rate * window_end * window_end + DFFR_TWO_PI * delta_anchor * window_end);
    anchors.anchor_outer_minus[slot] =
        dffr_polar_unit(M_PI * chirp_rate * window_start * window_start +
                        DFFR_TWO_PI * delta_anchor * window_start);
    anchors.anchor_inner_plus[slot] = dffr_polar_unit(
        M_PI * chirp_rate * plateau_end * plateau_end + DFFR_TWO_PI * delta_anchor * plateau_end);
    anchors.anchor_inner_minus[slot] =
        dffr_polar_unit(M_PI * chirp_rate * plateau_start * plateau_start +
                        DFFR_TWO_PI * delta_anchor * plateau_start);
    return;
  }

  const double outer = settings.half_duration;
  const double quadratic_outer = M_PI * chirp_rate * outer * outer;
  const double linear_outer = DFFR_TWO_PI * delta_anchor * outer;
  const cmplx outer_plus = dffr_polar_unit(quadratic_outer + linear_outer);
  const cmplx outer_minus = dffr_polar_unit(quadratic_outer - linear_outer);
  anchors.anchor_outer_plus[slot] = outer_plus;
  anchors.anchor_outer_minus[slot] = outer_minus;

  if (settings.window_taper > 0.0) {
    const double inner = settings.plateau_half_width;
    const double quadratic_inner = M_PI * chirp_rate * inner * inner;
    const double linear_inner = DFFR_TWO_PI * delta_anchor * inner;
    anchors.anchor_inner_plus[slot] = dffr_polar_unit(quadratic_inner + linear_inner);
    anchors.anchor_inner_minus[slot] = dffr_polar_unit(quadratic_inner - linear_inner);
  } else {
    // ? The boxcar never reads these; they are set so that no NaN can reach them.
    anchors.anchor_inner_plus[slot] = outer_plus;
    anchors.anchor_inner_minus[slot] = outer_minus;
  }
}

// Fill the tile's table for rows_here segments from row_base on: the rows of its one variant, then
// the anchors. Every thread of the block must enter; the caller separates it from earlier readers
// of the table and from later readers by barriers of its own.
template <bool SymmetricWindow, class SourceT, int Rows>
CUDA_DEVICE inline void dffr_build_segment_table(DFFRSegmentTable<Rows> &table,
                                                 const DFFRSettings &settings,
                                                 const KinematicsTable &kinematics,
                                                 const typename SourceT::Constants &source,
                                                 int row_base, int rows_here) {
  const DFFRTableStorage<SourceT, Rows> storage{table, source};
  dffr_build_rows<SourceT>(storage, settings, kinematics, row_base, rows_here);

  // --- endpoint phasor anchors, three per segment -----------------------------------------------
  // ? The band starts they read were published by the barrier before the first-order terms.
  for (int item = THREAD_START_X; item < rows_here * DFFR_NUM_SPACECRAFT; item += BLOCK_INCR_X) {
    const int spacecraft_index = item / rows_here;
    const int row = item - spacecraft_index * rows_here;
    const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
    dffr_store_anchors<SymmetricWindow>(table, settings, slot, table.start_freq_ind[row],
                                        table.effective_frequency[slot], table.chirp_rate[slot]);
  }
}

// ===========================================================================
// One pixel: three windowed chirp transforms and the eighteen weights
// ===========================================================================

// Per-band-bin phase factors that every reception state of a pixel shares.
struct DFFRBandBinPhasors {
  double outer_sign;  // (-1)^band_bin for the outer endpoints
  cmplx inner;        // exp(-i pi (1 - rho) band_bin) for the plateau endpoints
  cmplx inner_conj;   // its conjugate; for the symmetric window, the plateau start's own phasor
  cmplx end_shift = cmplx(1.0, 0.0);  // exp(2 pi i band_bin h df), the symmetric window's end
};

// * The outer endpoints sit at +-Delta T / 2 and df Delta T = 1, so their band-bin phase is
// * pi band_bin: a sign. The plateau phase pi (1 - rho) band_bin is split into that sign and
// * -pi rho band_bin, folded to its nearest even multiple so the argument stays bounded. Negative
// * band bins, below the band start, come out right as well.
// * The symmetric window moves its end by -h and its plateau edges by -rho h / 2 and
// * -(2 - rho) h / 2, which adds the phases 2 pi j h df, pi j rho h df and their difference.
template <bool SymmetricWindow>
CUDA_DEVICE
inline DFFRBandBinPhasors dffr_make_band_bin_phasors(const DFFRSettings &settings, int band_bin) {
  DFFRBandBinPhasors band_bin_phasors;
  band_bin_phasors.outer_sign = (band_bin & 1) ? -1.0 : 1.0;
  if (settings.window_taper > 0.0) {
    const double product = (double)band_bin * settings.window_taper;
    const double folded = product - 2.0 * std::floor(0.5 * product + 0.5);
    const double residual = std::fma((double)band_bin, settings.window_taper, -product);
    band_bin_phasors.inner =
        band_bin_phasors.outer_sign * dffr_polar_unit(M_PI * (folded + residual));
  } else {
    band_bin_phasors.inner = cmplx(band_bin_phasors.outer_sign, 0.0);
  }
  band_bin_phasors.inner_conj = gcmplx::conj(band_bin_phasors.inner);
  if constexpr (SymmetricWindow) {
    const cmplx end_shift = dffr_polar_unit((double)band_bin * settings.end_bin_phase);
    const cmplx plateau_shift = dffr_polar_unit((double)band_bin * settings.plateau_bin_phase);
    band_bin_phasors.end_shift = end_shift;
    band_bin_phasors.inner_conj = dffr_mul(band_bin_phasors.inner_conj, plateau_shift);
    band_bin_phasors.inner =
        dffr_mul(band_bin_phasors.inner, dffr_mul(end_shift, gcmplx::conj(plateau_shift)));
  }
  return band_bin_phasors;
}

// The windowed sums of one reception state at one pixel, before its reference phasor and the
// origin phasor. StatesT holds the bin-independent scalars of the states at slot
// row * 3 + spacecraft and AnchorsT their endpoint anchors: both a DFFRSegmentTable, or those of a
// Fisher variant (DFFRFisherReception, DFFRFisherAnchors).
template <bool SymmetricWindow, class StatesT, class AnchorsT>
CUDA_DEVICE inline void dffr_reception_sums(const StatesT &states, const AnchorsT &anchors,
                                            const DFFRSettings &settings, int slot,
                                            double frequency,
                                            const DFFRBandBinPhasors &band_bin_phasors,
                                            cmplx *total_out, cmplx *moment_out) {
  DFFRQuadPhaseScalars scalars;
  scalars.chirp_rate = states.chirp_rate[slot];
  scalars.scale_factor = states.scale_factor[slot];
  scalars.inverse_scale = states.inverse_scale[slot];
  scalars.reciprocal_chirp = states.reciprocal_chirp[slot];
  scalars.moment_prefactor = states.moment_prefactor[slot];
  scalars.chirp_sign = (scalars.chirp_rate > 0.0) ? 1.0 : -1.0;

  cmplx outer_plus = band_bin_phasors.outer_sign * anchors.anchor_outer_plus[slot];
  if constexpr (SymmetricWindow) outer_plus = dffr_mul(outer_plus, band_bin_phasors.end_shift);
  const cmplx outer_minus = band_bin_phasors.outer_sign * anchors.anchor_outer_minus[slot];
  const cmplx inner_plus = dffr_mul(anchors.anchor_inner_plus[slot], band_bin_phasors.inner);
  const cmplx inner_minus = dffr_mul(anchors.anchor_inner_minus[slot], band_bin_phasors.inner_conj);

  dffr_windowed_sums<SymmetricWindow>(settings, scalars, states.effective_frequency[slot],
                                      frequency, outer_plus, outer_minus, inner_plus, inner_minus,
                                      true, total_out, moment_out);
}

template <bool SymmetricWindow, int Rows>
CUDA_DEVICE inline void dffr_evaluate_reception_state(const DFFRSegmentTable<Rows> &table,
                                                      const DFFRSettings &settings, int row,
                                                      int spacecraft_index, double frequency,
                                                      const DFFRBandBinPhasors &band_bin_phasors,
                                                      const cmplx &origin_phasor, cmplx *kernel_out,
                                                      cmplx *moment_out) {
  const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
  cmplx total, total_moment;
  dffr_reception_sums<SymmetricWindow>(table, table, settings, slot, frequency, band_bin_phasors,
                                       &total, &total_moment);
  const cmplx overall = dffr_mul(table.reference_phasor[slot], origin_phasor);
  *kernel_out = dffr_mul(overall, total);
  *moment_out = dffr_mul(overall, total_moment);
}

// Add the kernel and moment of one reception state to the three channels through the row's
// eighteen weights.
CUDA_DEVICE inline void dffr_add_reception_state(const cmplx *weights, int spacecraft_index,
                                                 const cmplx &kernel, const cmplx &moment,
                                                 cmplx *channels) {
#pragma unroll
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) {
    const int entry = 6 * channel + 2 * spacecraft_index;
    channels[channel] = channels[channel] + dffr_mul(weights[entry], kernel) +
                        dffr_mul(weights[entry + 1], moment);
  }
}

// The three channels of one pixel: band_bin counts from the row's band start, bin_index from the
// grid's f_min, and frequency = f_min + bin_index df. The row's eighteen weights carry the six
// links and the whole TDI combination, so each reception state feeds the channels directly.
template <bool SymmetricWindow, int Rows>
CUDA_DEVICE inline void dffr_evaluate_pixel(const DFFRSegmentTable<Rows> &table,
                                            const DFFRSettings &settings, int row, int band_bin,
                                            int bin_index, double frequency, cmplx *channels) {
  const DFFRBandBinPhasors band_bin_phasors =
      dffr_make_band_bin_phasors<SymmetricWindow>(settings, band_bin);

  // ? exp(-i pi f Delta T) moves the origin to the segment start; with df Delta T = 1 it is a
  // ? launch constant times (-1)^j.
  const double bin_sign = (bin_index & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;

  const cmplx *weights = table.tdi_weights + row * DFFR_TDI_WEIGHTS;
#pragma unroll
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
    channels[channel] = cmplx(0.0, 0.0);

  // ! Not unrolled: each iteration inlines a whole reception state, and copies of it cost more.
  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
    cmplx expansion_kernel, expansion_moment;
    dffr_evaluate_reception_state<SymmetricWindow>(table, settings, row, spacecraft_index,
                                                   frequency, band_bin_phasors, origin_phasor,
                                                   &expansion_kernel, &expansion_moment);
    dffr_add_reception_state(weights, spacecraft_index, expansion_kernel, expansion_moment,
                             channels);
  }
}

// ===========================================================================
// The DFFR tile of the STFT consumers
// ===========================================================================
// * The tile builds the segment table of Rows segments per pass in its template's dynamic shared
// * memory, with all threads of the block, and maps the pixels band bin first (StftBandBinMap).
// * On the GPU Rows is the warp size, 32, so that a warp takes one band bin of 32 segments. One
// * template, 32 rows of 1012 bytes plus the source constants and the settings, takes 32 768
// * bytes, within the 49 152 a launch gets. The consumers that hold two templates (swap_ll, its
// * gradient and the F-statistic) take 65 536 bytes through the opt-in launch path, or 33 152 at
// * Rows = 16 (DFFR_ROWS_PER_PASS_HALF); both are instantiated, and the A100 benchmarks of the
// * integration choose. On the CPU a block is one thread and Rows is 1, which evaluates the pixels
// * in the order of the standalone package's CPU backend.
// * values() doubles DFFR's pixel: the consumers halve every value, the positive-frequency half of
// * a real signal, and a DFFR pixel is that half already. Doubling and halving are exact.
// * SymmetricWindow is the window of the tile's kernels; DFFR_WINDOW_DISPATCH takes the one of
// * the launch's settings.

#ifdef __CUDACC__
#define DFFR_ROWS_PER_PASS 32
#define DFFR_ROWS_PER_PASS_HALF 16
#else
#define DFFR_ROWS_PER_PASS 1
#define DFFR_ROWS_PER_PASS_HALF 1
#endif

// * The two windows run separate instantiations of every DFFR kernel, so that the periodic
// * window's kernels compile from the lines they had before the symmetric window existed. The
// * statements, launches of a DFFRTile or of a kernel of this header, see the window of the
// * settings as the compile-time constant symmetric_window.
#define DFFR_WINDOW_DISPATCH(sampled_window, ...) \
  do {                                            \
    if (sampled_window) {                         \
      constexpr bool symmetric_window = true;     \
      __VA_ARGS__;                                \
    } else {                                      \
      constexpr bool symmetric_window = false;    \
      __VA_ARGS__;                                \
    }                                             \
  } while (0)

// Launch inputs of the DFFR tile, passed by value to the kernels: the settings, the kinematics
// table of the grid (its arrays on the device of the launch) and the source model's own inputs.
template <class SourceT>
struct DFFRTileInputs {
  DFFRSettings settings;
  KinematicsTable kinematics;
  typename SourceT::Model model;
};

template <class SourceT, int Rows, bool SymmetricWindow>
struct DFFRTile {
  static_assert(SourceT::num_components == 1,
                "the DFFR tile evaluates component 0 only; see the source-model contract");
  using Map = StftBandBinMap<Rows>;
  using Inputs = DFFRTileInputs<SourceT>;

  struct BlockShared {
    typename Map::Shared bands;
    typename SourceT::Model model;
  };

  // * One template's dynamic shared memory: its source constants, the settings its pixels read and
  // * its segment table, so that a template keeps one pointer in registers.
  struct Arena {
    typename SourceT::Constants source;
    DFFRSettings settings;
    DFFRSegmentTable<Rows> table;
  };

  CUDA_CALLABLE_MEMBER static size_t table_bytes() { return sizeof(Arena); }

  struct Context {
    BlockShared *shared;

    // * Thread 0 publishes the source model; every consumer synchronises after the context.
    CUDA_DEVICE Context(const Inputs &inputs, STFTDomain *stft, BlockShared &shared_in)
        : shared(&shared_in) {
      (void)stft;
      if (THREAD_START_X == 0) shared->model = inputs.model;
    }

    CUDA_DEVICE int rows_per_pass() const { return Rows; }
    CUDA_DEVICE typename Map::Shared *band_shared() const { return &shared->bands; }
  };

  struct Template {
    Arena *arena;

    CUDA_DEVICE Template(Context &context, unsigned char *table)
        : arena(reinterpret_cast<Arena *>(table)) {
      (void)context;
    }

    // * One thread fills the constants; build() starts with the barrier that publishes them.
    CUDA_DEVICE void load(Context &context, double *params, int bin_i) {
      (void)bin_i;
      if (THREAD_START_X == 0) SourceT::load(&arena->source, context.shared->model, params);
    }

    CUDA_DEVICE void build(Context &context, const Inputs &inputs, int row_base, int rows_here) {
      (void)context;
      CUDA_SYNC_THREADS;
      if (THREAD_START_X == 0) arena->settings = inputs.settings;
      dffr_build_segment_table<SymmetricWindow, SourceT, Rows>(
          arena->table, inputs.settings, inputs.kinematics, arena->source, row_base, rows_here);
      CUDA_SYNC_THREADS;
    }

    CUDA_DEVICE int carrier_bin(int row) const {
      return arena->table.start_freq_ind[row] + arena->settings.num_side_bins;
    }

    CUDA_DEVICE STFT_TILE_PIXEL_INLINE void values(int row, int freq_j_here, double freq_here,
                                                   cmplx *out) const {
      dffr_evaluate_pixel<SymmetricWindow>(arena->table, arena->settings, row,
                                           freq_j_here - arena->table.start_freq_ind[row],
                                           freq_j_here, freq_here, out);
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        out[channel] = 2.0 * out[channel];
    }
  };
};

// Launch inputs of the tile from the bound grid, the kinematics table and the settings;
// *stft_launch receives the domain pointer the consumers read, the device copy on the GPU. Host
// only.
// ! Raises std::invalid_argument for a setup DFFR cannot represent.
template <class SourceT>
inline DFFRTileInputs<SourceT> dffr_tile_inputs(STFTFresnel *fresnel, STFTDomain *stft,
                                               const KinematicsTable *kinematics,
                                               const typename SourceT::Model &model,
                                               int n_side_bins, int tdi_generation,
                                               bool linear_envelope, bool first_order_delays,
                                               STFTDomain **stft_launch) {
  if (stft->tdi_type != TDI_XYZ || stft->num_channels != DFFR_NUM_CHANNELS)
    throw std::invalid_argument("dffr: the response computes the X, Y and Z channels; the domain "
                                "holds another TDI set.");
  // * The Fresnel object carries the window and the domain the grid; both must be one grid.
  if (fresnel->num_times != stft->num_times || fresnel->num_freqs != stft->num_freqs ||
      fresnel->t0 != stft->t0 || fresnel->f_min != stft->f_min || fresnel->dt != stft->dt ||
      fresnel->df != stft->df)
    throw std::invalid_argument(
        "dffr: the STFTFresnel and the STFTDomain describe different grids.");
  DFFRTileInputs<SourceT> inputs;
  inputs.settings = dffr_make_settings(*fresnel, linear_envelope, first_order_delays,
                                       tdi_generation, n_side_bins);
  dffr_check_table(inputs.settings, *kinematics, stft->t0);
  inputs.kinematics = *kinematics;
  inputs.model = model;
#ifdef __CUDACC__
  *stft_launch = stft_device_domain(stft);
#else
  *stft_launch = stft;
#endif
  return inputs;
}

// ===========================================================================
// The Fisher matrix
// ===========================================================================
//   F_ij = 4 df Re sum_{t,f,c,d} conj(dh_i,c) invC_cd dh_j,d,
// with dh_i the four-point central difference (two-point with easy_central_difference) of the
// template over parameter inds[i]: the estimator of stft_information_matrix_kernel
// (lat_stft_kernels.hh), with its parameter shifts, stencil weights, common support of the
// templates of one derivative, contraction and reduction. The output is exactly symmetric, and a
// step of zero or less freezes a parameter (zero row and column).
//
// Each stencil template, a variant, keeps what its pixels read: its reference phasors and TDI
// weights, and its reception states unless the source model lists its parameter in
// reception_invariant_params. Those variants read the reception states of the unperturbed source,
// so a pixel evaluates their windowed sums once. The rows of every variant are built straight into
// these tables by dffr_build_rows, the build of the tile, a wave of variants at a time
// (dffr_information_build).
// * Each variant applies its own reference phasors and weights to its windowed sums in the order
// * of dffr_evaluate_pixel, so it equals the template that fill_global writes for the shifted
// * parameters bit for bit, and only the contraction separates this kernel from a reference built
// * from fill_global templates. For a galactic binary on 8 parameters a pixel evaluates 17 sets of
// * windowed sums (the unperturbed states and 4 for each of f0, fdot, lam and beta) for 32 variants.
// ! XYZ channels only, as the tile, so the contraction is the cross-channel one.
// * Rows per pass: the tables of every variant of one segment take about 16.5 kB on 8 parameters
// * and 19.2 kB on 9, so a pass holds 4 segments on the GPU (DFFR_FISHER_ROWS_PER_PASS), or 8
// * (its double), instead of the warp of the tile. Both are instantiated, and the A100 benchmarks
// * of the integration choose. On the CPU a block is one thread and a pass one segment.

#ifdef __CUDACC__
#define DFFR_FISHER_ROWS_PER_PASS 4
#define DFFR_FISHER_ROWS_PER_PASS_DOUBLE 8
#else
#define DFFR_FISHER_ROWS_PER_PASS 1
#define DFFR_FISHER_ROWS_PER_PASS_DOUBLE 1
#endif

// The bin-independent scalars of the reception states of one variant at slot
// row * 3 + spacecraft, and the band start of each row, under the names of DFFRSegmentTable, for
// dffr_reception_sums.
template <int Rows>
struct DFFRFisherReception {
  double effective_frequency[Rows * DFFR_NUM_SPACECRAFT];
  double chirp_rate[Rows * DFFR_NUM_SPACECRAFT];
  double scale_factor[Rows * DFFR_NUM_SPACECRAFT];
  double inverse_scale[Rows * DFFR_NUM_SPACECRAFT];
  double reciprocal_chirp[Rows * DFFR_NUM_SPACECRAFT];
  double moment_prefactor[Rows * DFFR_NUM_SPACECRAFT];
  int start_freq_ind[Rows];
};

// The endpoint anchors of the same states. They have an array of their own: until the anchors are
// built, after every variant, the build keeps the intermediates of its waves in their space.
template <int Rows>
struct DFFRFisherAnchors {
  cmplx anchor_outer_plus[Rows * DFFR_NUM_SPACECRAFT];
  cmplx anchor_outer_minus[Rows * DFFR_NUM_SPACECRAFT];
  cmplx anchor_inner_plus[Rows * DFFR_NUM_SPACECRAFT];
  cmplx anchor_inner_minus[Rows * DFFR_NUM_SPACECRAFT];
};

// What a variant applies to the windowed sums of its reception states.
template <int Rows>
struct DFFRFisherAmplitude {
  cmplx reference_phasor[Rows * DFFR_NUM_SPACECRAFT];
  cmplx tdi_weights[Rows * DFFR_TDI_WEIGHTS];
};

// Which parameter each variant shifts and which reception states it reads, built on the host from
// inds and the steps and passed to the kernel by value. Variants run derivative by derivative, in
// stencil order: +eps, -eps, +2 eps, -2 eps.
struct DFFRFisherLayout {
  int num_derivs;
  int num_stencil;    // 4, or 2 with easy_central_difference
  int num_variants;   // num_stencil per derivative with a positive step
  int num_states;     // sets of reception states per pass
  int shared_states;  // the set of the unperturbed source, -1 when no variant reads it
  double step[STFT_FISHER_NDERIV_MAX];  // eps of each derivative; zero or less freezes it
  int first_variant[STFT_FISHER_NDERIV_MAX];
  int variant_param[STFT_FISHER_NTEMPLATE_MAX];
  double variant_shift[STFT_FISHER_NTEMPLATE_MAX];
  int variant_states[STFT_FISHER_NTEMPLATE_MAX];
  bool variant_writes_states[STFT_FISHER_NTEMPLATE_MAX];  // its build fills its set of states
};

// The layout of one launch, from host copies of inds and the steps. Host only.
// ! Raises std::invalid_argument for a derivative count or a parameter index out of range.
template <class SourceT>
inline DFFRFisherLayout dffr_information_layout(const int *inds, const double *param_eps,
                                                int nparams, int num_derivs,
                                                bool easy_central_difference) {
  if (num_derivs < 1 || num_derivs > STFT_FISHER_NDERIV_MAX)
    throw std::invalid_argument("dffr_information_matrix: num_derivs must lie in [1, " +
                                std::to_string(STFT_FISHER_NDERIV_MAX) + "], got " +
                                std::to_string(num_derivs) + ".");
  if (nparams < 1 || nparams > N_PARAMS_MAX)
    throw std::invalid_argument("dffr_information_matrix: nparams must lie in [1, " +
                                std::to_string(N_PARAMS_MAX) + "], got " +
                                std::to_string(nparams) + ".");
  DFFRFisherLayout layout;
  layout.num_derivs = num_derivs;
  layout.num_stencil = easy_central_difference ? 2 : 4;
  layout.num_variants = 0;
  layout.num_states = 0;
  layout.shared_states = -1;
  for (int derivative = 0; derivative < num_derivs; derivative += 1) {
    const int param = inds[derivative];
    if (param < 0 || param >= nparams)
      throw std::invalid_argument("dffr_information_matrix: inds must lie in [0, " +
                                  std::to_string(nparams) + "), got " + std::to_string(param) +
                                  ".");
    const double eps = param_eps[param];
    layout.step[derivative] = eps;
    layout.first_variant[derivative] = layout.num_variants;
    if (!(eps > 0.0)) continue;
    // * The shifts of stft_eval_block_information, which repeat the reference's p[ind] += eps,
    // * -= eps, += 2 eps and -= 2 eps exactly.
    const double shift[STFT_FISHER_NSTENCIL_MAX] = {eps, -eps, 2.0 * eps, -(2.0 * eps)};
    const bool invariant = ((SourceT::reception_invariant_params >> param) & 1u) != 0u;
    for (int point = 0; point < layout.num_stencil; point += 1) {
      const int variant = layout.num_variants;
      layout.num_variants += 1;
      layout.variant_param[variant] = param;
      layout.variant_shift[variant] = shift[point];
      if (invariant) {
        layout.variant_writes_states[variant] = (layout.shared_states < 0);
        if (layout.shared_states < 0) {
          layout.shared_states = layout.num_states;
          layout.num_states += 1;
        }
        layout.variant_states[variant] = layout.shared_states;
      } else {
        layout.variant_writes_states[variant] = true;
        layout.variant_states[variant] = layout.num_states;
        layout.num_states += 1;
      }
    }
  }
  return layout;
}

// Dynamic shared memory of the Fisher kernel, each section at a 16-byte boundary: the settings
// that the pixels read, the reception states, the amplitude parts and the anchors. While a pass is
// built, the anchor space holds the intermediates of a wave instead (DFFRFisherWave), and it is
// made large enough for one variant where the anchors take less. After a source's last pass the
// final reduction stages its sums where the states and amplitude parts were, so that region holds
// at least those sums.
CUDA_CALLABLE_MEMBER inline size_t dffr_information_align(size_t bytes) {
  return (bytes + 15) & ~static_cast<size_t>(15);
}

CUDA_CALLABLE_MEMBER inline size_t dffr_information_states_offset() {
  return dffr_information_align(sizeof(DFFRSettings));
}

template <int Rows>
CUDA_CALLABLE_MEMBER inline size_t dffr_information_amplitudes_offset(
    const DFFRFisherLayout &layout) {
  return dffr_information_states_offset() +
         dffr_information_align((size_t)layout.num_states * sizeof(DFFRFisherReception<Rows>));
}

template <int Rows>
CUDA_CALLABLE_MEMBER inline size_t dffr_information_anchors_offset(
    const DFFRFisherLayout &layout) {
  return dffr_information_amplitudes_offset<Rows>(layout) +
         dffr_information_align((size_t)layout.num_variants * sizeof(DFFRFisherAmplitude<Rows>));
}

// The intermediates of a build wave in the anchor space: the source constants of each variant,
// and its emission states and link amplitudes at [variant * Rows * 6 + row * 6 + link].
template <class SourceT, int Rows>
struct DFFRFisherWave {
  typename SourceT::Constants *constants;
  cmplx *emission_phasor;
  cmplx *link_amplitude;
  cmplx *envelope_slope;
  double *emission_frequency;
};

template <class SourceT, int Rows>
CUDA_CALLABLE_MEMBER inline size_t dffr_information_wave_bytes(int wave_variants) {
  const size_t link_slots = (size_t)wave_variants * Rows * DFFR_NUM_LINKS;
  return dffr_information_align((size_t)wave_variants * sizeof(typename SourceT::Constants)) +
         link_slots * (3 * sizeof(cmplx) + sizeof(double));
}

template <class SourceT, int Rows>
CUDA_DEVICE inline DFFRFisherWave<SourceT, Rows> dffr_information_wave(unsigned char *space,
                                                                       int wave_variants) {
  const size_t link_slots = (size_t)wave_variants * Rows * DFFR_NUM_LINKS;
  cmplx *link_fields = reinterpret_cast<cmplx *>(
      space + dffr_information_align((size_t)wave_variants * sizeof(typename SourceT::Constants)));
  DFFRFisherWave<SourceT, Rows> wave;
  wave.constants = reinterpret_cast<typename SourceT::Constants *>(space);
  wave.emission_phasor = link_fields;
  wave.link_amplitude = link_fields + link_slots;
  wave.envelope_slope = link_fields + 2 * link_slots;
  wave.emission_frequency = reinterpret_cast<double *>(link_fields + 3 * link_slots);
  return wave;
}

// Variants per build wave: the most whose intermediates fit in the anchor space, at least one,
// then spread evenly over the waves that this count needs. Host and device compute it alike.
template <class SourceT, int Rows>
CUDA_CALLABLE_MEMBER inline int dffr_information_wave_variants(const DFFRFisherLayout &layout) {
  if (layout.num_variants < 1) return 0;
  const size_t anchor_bytes = (size_t)layout.num_states * sizeof(DFFRFisherAnchors<Rows>);
  int fitting = layout.num_variants;
  while (fitting > 1 && dffr_information_wave_bytes<SourceT, Rows>(fitting) > anchor_bytes)
    fitting -= 1;
  const int num_waves = (layout.num_variants + fitting - 1) / fitting;
  return (layout.num_variants + num_waves - 1) / num_waves;
}

template <class SourceT, int Rows>
inline size_t dffr_information_bytes(const DFFRFisherLayout &layout) {
  const size_t anchor_bytes = (size_t)layout.num_states * sizeof(DFFRFisherAnchors<Rows>);
  const size_t wave_bytes = dffr_information_wave_bytes<SourceT, Rows>(
      dffr_information_wave_variants<SourceT, Rows>(layout));
  const size_t tables_end =
      dffr_information_anchors_offset<Rows>(layout) +
      dffr_information_align((anchor_bytes > wave_bytes) ? anchor_bytes : wave_bytes);
  const size_t staging_end =
      dffr_information_states_offset() +
      dffr_information_align((size_t)NUM_THREADS_HERE * layout.num_derivs * sizeof(double));
  return (tables_end > staging_end) ? tables_end : staging_end;
}

// A wave of variants as the storage of dffr_build_rows: reception scalars, band starts, reference
// phasors and weights go straight to the Fisher tables, the rest to the wave's intermediates. A
// variant that does not write its set of reception states reads the one its layout names.
template <class SourceT, int Rows>
struct DFFRFisherWaveStorage {
  const DFFRFisherLayout &layout;
  int first_variant;  // layout index of the wave's variant 0
  int wave_size;
  DFFRFisherReception<Rows> *states;
  DFFRFisherAmplitude<Rows> *amplitudes;
  DFFRFisherWave<SourceT, Rows> wave;

  using Real = double;
  static constexpr bool single_variant = false;
  CUDA_DEVICE int num_variants() const { return wave_size; }
  CUDA_DEVICE const typename SourceT::Constants &source(int variant) const {
    return wave.constants[variant];
  }
  CUDA_DEVICE bool writes_states(int variant) const {
    return layout.variant_writes_states[first_variant + variant];
  }
  CUDA_DEVICE DFFRFisherReception<Rows> &reception(int variant) const {
    return states[layout.variant_states[first_variant + variant]];
  }
  CUDA_DEVICE void store_reception(int variant, int slot, const DFFRReceptionScalars<double> &state) const {
    dffr_store_reception_scalars(reception(variant), slot, state);
  }
  CUDA_DEVICE double effective_frequency(int variant, int slot) const {
    return reception(variant).effective_frequency[slot];
  }
  CUDA_DEVICE double chirp_rate(int variant, int slot) const {
    return reception(variant).chirp_rate[slot];
  }
  CUDA_DEVICE cmplx &reference_phasor(int variant, int slot) const {
    return amplitudes[first_variant + variant].reference_phasor[slot];
  }
  CUDA_DEVICE cmplx &emission_phasor(int variant, int slot) const {
    return wave.emission_phasor[variant * Rows * DFFR_NUM_LINKS + slot];
  }
  CUDA_DEVICE double &emission_frequency(int variant, int slot) const {
    return wave.emission_frequency[variant * Rows * DFFR_NUM_LINKS + slot];
  }
  CUDA_DEVICE cmplx &link_amplitude(int variant, int slot) const {
    return wave.link_amplitude[variant * Rows * DFFR_NUM_LINKS + slot];
  }
  CUDA_DEVICE cmplx &envelope_slope(int variant, int slot) const {
    return wave.envelope_slope[variant * Rows * DFFR_NUM_LINKS + slot];
  }
  CUDA_DEVICE int &start_freq_ind(int variant, int row) const {
    return reception(variant).start_freq_ind[row];
  }
  CUDA_DEVICE cmplx *tdi_weights(int variant, int row) const {
    return amplitudes[first_variant + variant].tdi_weights + row * DFFR_TDI_WEIGHTS;
  }
};

// Fill the reception states, amplitude parts and anchors of every variant for rows_here segments
// from row_base. The variants are built in waves (dffr_information_wave_variants): the wave's
// shifted sources are loaded, then dffr_build_rows fills their rows straight into the tables,
// with the wave's intermediates in the anchor space. The anchors of every set of states follow
// the last wave. Every thread of the block enters; the caller's next barrier publishes the anchors.
template <bool SymmetricWindow, class SourceT, int Rows>
CUDA_DEVICE inline void dffr_information_build(DFFRFisherReception<Rows> *states,
                                               DFFRFisherAmplitude<Rows> *amplitudes,
                                               DFFRFisherAnchors<Rows> *anchors,
                                               const DFFRTileInputs<SourceT> &inputs,
                                               const DFFRFisherLayout &layout, int wave_variants,
                                               const double *params, int nparams, int row_base,
                                               int rows_here) {
  const DFFRFisherWave<SourceT, Rows> wave =
      dffr_information_wave<SourceT, Rows>(reinterpret_cast<unsigned char *>(anchors),
                                           wave_variants);
  for (int first_variant = 0; first_variant < layout.num_variants;
       first_variant += wave_variants) {
    const int remaining = layout.num_variants - first_variant;
    const int wave_size = (remaining < wave_variants) ? remaining : wave_variants;
    // * One thread per variant loads its shifted source. The barrier after the loads also keeps
    // * this wave from overwriting intermediates that the last stage of the previous wave reads.
    for (int variant = THREAD_START_X; variant < wave_size; variant += BLOCK_INCR_X) {
      double shifted[N_PARAMS_MAX];
      for (int index = 0; index < nparams; index += 1) shifted[index] = params[index];
      const int param = layout.variant_param[first_variant + variant];
      shifted[param] = params[param] + layout.variant_shift[first_variant + variant];
      SourceT::load(&wave.constants[variant], inputs.model, shifted);
    }
    CUDA_SYNC_THREADS;
    const DFFRFisherWaveStorage<SourceT, Rows> storage{layout,     first_variant, wave_size,
                                                       states,     amplitudes,    wave};
    dffr_build_rows<SourceT>(storage, inputs.settings, inputs.kinematics, row_base, rows_here);
  }
  CUDA_SYNC_THREADS;

  // --- endpoint anchors of every set of states, once no wave reads the anchor space -------------
  const int anchor_items = rows_here * DFFR_NUM_SPACECRAFT;
  for (int item = THREAD_START_X; item < layout.num_states * anchor_items; item += BLOCK_INCR_X) {
    const int state_set = item / anchor_items;
    const int set_item = item - state_set * anchor_items;
    const int spacecraft_index = set_item / rows_here;
    const int row = set_item - spacecraft_index * rows_here;
    const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
    const DFFRFisherReception<Rows> &reception = states[state_set];
    dffr_store_anchors<SymmetricWindow>(anchors[state_set], inputs.settings, slot,
                                        reception.start_freq_ind[row],
                                        reception.effective_frequency[slot],
                                        reception.chirp_rate[slot]);
  }
}

// The derivatives dh[d][c] of the three channels at one pixel of row `row`, on the common support
// of each derivative's variants and zero outside it. freq_j_here counts from the grid's f_min and
// frequency = f_min + freq_j_here df, as in the consumers.
template <bool SymmetricWindow, int Rows>
CUDA_DEVICE inline void dffr_information_derivatives(
    const DFFRFisherReception<Rows> *states, const DFFRFisherAnchors<Rows> *anchors,
    const DFFRFisherAmplitude<Rows> *amplitudes, const int *carrier_lo, const int *carrier_hi,
    const DFFRSettings &settings, const DFFRFisherLayout &layout, int row, int freq_j_here,
    double frequency, cmplx dh[STFT_FISHER_NDERIV_MAX][DFFR_NUM_CHANNELS]) {
  const double bin_sign = (freq_j_here & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;

  // * The sums of the unperturbed states, formed at the first variant that reads them.
  bool shared_ready = false;
  cmplx shared_total[DFFR_NUM_SPACECRAFT], shared_moment[DFFR_NUM_SPACECRAFT];
  // * The band-bin phasors depend on a set's band start only, which differs between sets only
  // * where a shifted carrier crosses a bin.
  int phasor_band_start = 0;
  bool phasor_ready = false;
  DFFRBandBinPhasors band_bin_phasors;

  for (int derivative = 0; derivative < layout.num_derivs; derivative += 1) {
    const double step = layout.step[derivative];
    if (!(step > 0.0)) continue;
    const int support_lo = carrier_lo[derivative * Rows + row] - settings.num_side_bins;
    const int support_hi = carrier_hi[derivative * Rows + row] + settings.num_side_bins;
    const bool inside = (freq_j_here >= support_lo) && (freq_j_here <= support_hi);

    cmplx values[STFT_FISHER_NSTENCIL_MAX][DFFR_NUM_CHANNELS];
    for (int point = 0; point < layout.num_stencil; point += 1) {
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        values[point][channel] = cmplx(0.0, 0.0);
      if (!inside) continue;
      const int variant = layout.first_variant[derivative] + point;
      const int set = layout.variant_states[variant];
      const bool shared = (set == layout.shared_states);

      cmplx total[DFFR_NUM_SPACECRAFT], moment[DFFR_NUM_SPACECRAFT];
      if (shared && shared_ready) {
        for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT;
             spacecraft_index += 1) {
          total[spacecraft_index] = shared_total[spacecraft_index];
          moment[spacecraft_index] = shared_moment[spacecraft_index];
        }
      } else {
        const DFFRFisherReception<Rows> &reception = states[set];
        const int band_start = reception.start_freq_ind[row];
        if (!phasor_ready || band_start != phasor_band_start) {
          band_bin_phasors =
              dffr_make_band_bin_phasors<SymmetricWindow>(settings, freq_j_here - band_start);
          phasor_band_start = band_start;
          phasor_ready = true;
        }
        // ! Not unrolled, as in dffr_evaluate_pixel: each iteration inlines a reception state.
        for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT;
             spacecraft_index += 1)
          dffr_reception_sums<SymmetricWindow>(reception, anchors[set], settings,
                                               row * DFFR_NUM_SPACECRAFT + spacecraft_index,
                                               frequency, band_bin_phasors,
                                               &total[spacecraft_index],
                                               &moment[spacecraft_index]);
        if (shared) {
          for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT;
               spacecraft_index += 1) {
            shared_total[spacecraft_index] = total[spacecraft_index];
            shared_moment[spacecraft_index] = moment[spacecraft_index];
          }
          shared_ready = true;
        }
      }

      // * The order of dffr_evaluate_reception_state and dffr_evaluate_pixel.
      const DFFRFisherAmplitude<Rows> &amplitude = amplitudes[variant];
      const cmplx *weights = amplitude.tdi_weights + row * DFFR_TDI_WEIGHTS;
      for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT;
           spacecraft_index += 1) {
        const cmplx overall = dffr_mul(
            amplitude.reference_phasor[row * DFFR_NUM_SPACECRAFT + spacecraft_index],
            origin_phasor);
        dffr_add_reception_state(weights, spacecraft_index,
                                 dffr_mul(overall, total[spacecraft_index]),
                                 dffr_mul(overall, moment[spacecraft_index]), values[point]);
      }
    }

    for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) {
      if (layout.num_stencil == 2)
        dh[derivative][channel] = (values[0][channel] - values[1][channel]) / (2.0 * step);
      else
        dh[derivative][channel] = (-values[2][channel] + values[3][channel] +
                                   8.0 * (values[0][channel] - values[1][channel])) /
                                  (12.0 * step);
    }
  }
}

// The bands of a pass for a pixel map, which reads them through a context.
template <class MapT>
struct DFFRMapBands {
  typename MapT::Shared *shared;
  CUDA_DEVICE typename MapT::Shared *band_shared() const { return shared; }
};

template <int Rows>
using DFFRFisherBands = DFFRMapBands<StftBandBinMap<Rows>>;

// One block per source. Writes info_out[(bin * num_derivs + i) * num_derivs + j].
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_KERNEL void dffr_information_matrix_kernel(double *info_out, DFFRTileInputs<SourceT> inputs,
                                                STFTDomain *stft, const double *params_all,
                                                const int *noise_index_all,
                                                DFFRFisherLayout layout, int num_bin, int nparams,
                                                const int *start_freq_inds,
                                                unsigned char *host_arena) {
  using Map = StftBandBinMap<Rows>;

  CUDA_SHARED double params[N_PARAMS_MAX];
  CUDA_SHARED typename Map::Shared bands;
  // * Lowest and highest carrier of each derivative's variants per row of the pass.
  CUDA_SHARED int carrier_lo[STFT_FISHER_NDERIV_MAX * Rows];
  CUDA_SHARED int carrier_hi[STFT_FISHER_NDERIV_MAX * Rows];
#ifdef __CUDACC__
  const int thread_index = threadIdx.x;
#endif

  unsigned char *arena = stft_tile_arena(host_arena);
  DFFRSettings *shared_settings = reinterpret_cast<DFFRSettings *>(arena);
  DFFRFisherReception<Rows> *states =
      reinterpret_cast<DFFRFisherReception<Rows> *>(arena + dffr_information_states_offset());
  DFFRFisherAmplitude<Rows> *amplitudes = reinterpret_cast<DFFRFisherAmplitude<Rows> *>(
      arena + dffr_information_amplitudes_offset<Rows>(layout));
  DFFRFisherAnchors<Rows> *anchors = reinterpret_cast<DFFRFisherAnchors<Rows> *>(
      arena + dffr_information_anchors_offset<Rows>(layout));
  const DFFRSettings &settings = *shared_settings;
  const DFFRFisherBands<Rows> band_context{&bands};
  const int wave_variants = dffr_information_wave_variants<SourceT, Rows>(layout);

  const int num_derivs = layout.num_derivs;
  const int num_times = inputs.settings.num_time_segments;
  // The Fisher matrix contracts with the inverse CSD only, so its bins are those of the noise row.
  const int num_freqs_noise = stft->num_freqs_noise;
  const double df = stft->df;
  const double f_min = stft->f_min;

  // * The pixels read the settings from shared memory, as the tile does, to keep one pointer.
  if (THREAD_START_X == 0) *shared_settings = inputs.settings;

  for (int bin_i = BLOCK_START_X; bin_i < num_bin; bin_i += GRID_INCR_X) {
    const int noise_index = noise_index_all[bin_i];
    // The window start belongs to the invC row this source is contracted against;
    // a full-grid noise row starts at bin 0.
    const int start_j = (start_freq_inds == nullptr || stft->noise_full_grid)
                            ? 0 : start_freq_inds[noise_index];
    CUDA_SYNC_THREADS;
    for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
      params[index] = params_all[(size_t)bin_i * nparams + index];
    CUDA_SYNC_THREADS;

    // * This thread's share of every entry, upper triangle only.
    double fisher_sums[STFT_FISHER_NDERIV_MAX][STFT_FISHER_NDERIV_MAX];
    for (int row_derivative = 0; row_derivative < num_derivs; row_derivative += 1)
      for (int column_derivative = 0; column_derivative < num_derivs; column_derivative += 1)
        fisher_sums[row_derivative][column_derivative] = 0.0;

    for (int row_base = 0; row_base < num_times; row_base += Rows) {
      const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
      dffr_information_build<SymmetricWindow, SourceT, Rows>(states, amplitudes, anchors, inputs,
                                                             layout, wave_variants, params,
                                                             nparams, row_base, rows_here);

      // * A row's band is the union of its derivatives' common supports, each spanned by the
      // * carriers of the derivative's variants.
      Map map(band_context, rows_here);
      for (int row = map.first_row(); row < rows_here; row += map.row_stride()) {
        int band_lo = 0, band_hi = -1;
        bool any_active = false;
        for (int derivative = 0; derivative < num_derivs; derivative += 1) {
          if (!(layout.step[derivative] > 0.0)) continue;
          int lowest_carrier = 0, highest_carrier = 0;
          for (int point = 0; point < layout.num_stencil; point += 1) {
            const int variant = layout.first_variant[derivative] + point;
            const int carrier =
                states[layout.variant_states[variant]].start_freq_ind[row] + settings.num_side_bins;
            if (point == 0 || carrier < lowest_carrier) lowest_carrier = carrier;
            if (point == 0 || carrier > highest_carrier) highest_carrier = carrier;
          }
          carrier_lo[derivative * Rows + row] = lowest_carrier;
          carrier_hi[derivative * Rows + row] = highest_carrier;
          const int lo = lowest_carrier - settings.num_side_bins;
          const int hi = highest_carrier + settings.num_side_bins;
          if (!any_active || lo < band_lo) band_lo = lo;
          if (!any_active || hi > band_hi) band_hi = hi;
          any_active = true;
        }
        map.set_band(row, band_lo, band_hi);
      }
      map.finish_bands();

      for (int pixel = map.first_pixel(); pixel < map.end_pixel(); pixel += map.pixel_stride()) {
        int row, freq_j_here;
        if (!map.locate(pixel, &row, &freq_j_here)) continue;
        const int time_i = row_base + row;
        const int freq_j_local = freq_j_here - start_j;
        if ((freq_j_local < 0) || (freq_j_local > num_freqs_noise - 1)) continue;
        const double freq_here = f_min + freq_j_here * df;

        cmplx dh[STFT_FISHER_NDERIV_MAX][DFFR_NUM_CHANNELS];  // derivative templates, per channel
        dffr_information_derivatives<SymmetricWindow, Rows>(states, anchors, amplitudes,
                                                            carrier_lo, carrier_hi, settings,
                                                            layout, row, freq_j_here, freq_here,
                                                            dh);

        // * The contraction of stft_eval_block_information on the cross-channel inverse CSD.
        cmplx invc[DFFR_NUM_CHANNELS][DFFR_NUM_CHANNELS];  // inverse CSD of the pixel
        for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
          for (int other_channel = 0; other_channel < DFFR_NUM_CHANNELS; other_channel += 1)
            invc[channel][other_channel] = stft->get_invC_cross_value(
                time_i, freq_j_local, channel, other_channel, noise_index);
        cmplx invc_dh[STFT_FISHER_NDERIV_MAX][DFFR_NUM_CHANNELS];  // invC dh, per channel
        for (int derivative = 0; derivative < num_derivs; derivative += 1) {
          if (!(layout.step[derivative] > 0.0)) continue;
          for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
            invc_dh[derivative][channel] = invc[channel][0] * dh[derivative][0] +
                                           invc[channel][1] * dh[derivative][1] +
                                           invc[channel][2] * dh[derivative][2];
        }
        // Re(conj(x) y) = x.re y.re + x.im y.im, accumulated on the upper triangle only.
        for (int row_derivative = 0; row_derivative < num_derivs; row_derivative += 1) {
          if (!(layout.step[row_derivative] > 0.0)) continue;
          for (int column_derivative = row_derivative; column_derivative < num_derivs;
               column_derivative += 1) {
            if (!(layout.step[column_derivative] > 0.0)) continue;
            double sum = 0.0;
            for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
              sum += dh[row_derivative][channel].real() *
                         invc_dh[column_derivative][channel].real() +
                     dh[row_derivative][channel].imag() *
                         invc_dh[column_derivative][channel].imag();
            fisher_sums[row_derivative][column_derivative] += sum;
          }
        }
      }
      map.finish_pass();
    }
    CUDA_SYNC_THREADS;

    const double scale = 4.0 * stft->diff_comp;
    double *info_source_out = &info_out[(size_t)bin_i * num_derivs * num_derivs];
#ifdef __CUDACC__
    double *reduction_staging =
        reinterpret_cast<double *>(arena + dffr_information_states_offset());
#endif
    for (int row_derivative = 0; row_derivative < num_derivs; row_derivative += 1) {
      const int width = num_derivs - row_derivative;
#ifdef __CUDACC__
      // * One row of the upper triangle at a time through the shared staging array.
      for (int offset = 0; offset < width; offset += 1)
        reduction_staging[thread_index * width + offset] =
            fisher_sums[row_derivative][row_derivative + offset];
      stft_block_reduce_vec(reduction_staging, width);
      if (thread_index == 0) {
        for (int offset = 0; offset < width; offset += 1) {
          const double value = scale * reduction_staging[offset];
          info_source_out[row_derivative * num_derivs + row_derivative + offset] = value;
          info_source_out[(row_derivative + offset) * num_derivs + row_derivative] = value;
        }
      }
      CUDA_SYNC_THREADS;
#else
      for (int offset = 0; offset < width; offset += 1) {
        const double value = scale * fisher_sums[row_derivative][row_derivative + offset];
        info_source_out[row_derivative * num_derivs + row_derivative + offset] = value;
        info_source_out[(row_derivative + offset) * num_derivs + row_derivative] = value;
      }
#endif
    }
  }
}

// Host launcher. On the GPU, inds and param_eps are device arrays, read back for the layout.
// ! Raises std::invalid_argument for inds outside [0, nparams), and std::runtime_error when the
// ! device cannot hold the launch.
template <class SourceT, int Rows>
inline void dffr_information_matrix(double *info_out, const DFFRTileInputs<SourceT> &inputs,
                                    STFTDomain *stft_launch, const double *params_all,
                                    const int *noise_index_all, const int *inds,
                                    const double *param_eps, int num_bin, int nparams,
                                    int num_derivs, bool easy_central_difference,
                                    const int *start_freq_inds) {
#ifdef __CUDACC__
  // ? Checked before the copies, which take their lengths from these counts.
  if (num_derivs < 1 || num_derivs > STFT_FISHER_NDERIV_MAX || nparams < 1 ||
      nparams > N_PARAMS_MAX)
    throw std::invalid_argument("dffr_information_matrix: num_derivs " +
                                std::to_string(num_derivs) + " or nparams " +
                                std::to_string(nparams) + " out of range.");
  std::vector<int> inds_host(num_derivs);
  std::vector<double> eps_host(nparams);
  gpuErrchk(cudaMemcpy(inds_host.data(), inds, num_derivs * sizeof(int), cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(eps_host.data(), param_eps, nparams * sizeof(double),
                       cudaMemcpyDeviceToHost));
  const DFFRFisherLayout layout = dffr_information_layout<SourceT>(
      inds_host.data(), eps_host.data(), nparams, num_derivs, easy_central_difference);
#else
  const DFFRFisherLayout layout =
      dffr_information_layout<SourceT>(inds, param_eps, nparams, num_derivs,
                                       easy_central_difference);
#endif
  if (num_bin < 1) return;
  const size_t shared_bytes = dffr_information_bytes<SourceT, Rows>(layout);
#ifdef __CUDACC__
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      stft_prepare_dynamic_shared(dffr_information_matrix_kernel<SourceT, Rows, symmetric_window>,
                                  shared_bytes);
      dffr_information_matrix_kernel<SourceT, Rows, symmetric_window>
          <<<num_bin, NUM_THREADS_HERE, shared_bytes>>>(info_out, inputs, stft_launch, params_all,
                                                        noise_index_all, layout, num_bin, nparams,
                                                        start_freq_inds, nullptr));
  gpuErrchk(cudaGetLastError());
#else
  std::vector<unsigned char> host_arena(shared_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      dffr_information_matrix_kernel<SourceT, Rows, symmetric_window>(
          info_out, inputs, stft_launch, params_all, noise_index_all, layout, num_bin, nparams,
          start_freq_inds, host_arena.data()));
#endif
}

// ===========================================================================
// The F-statistic of a galactic binary from two templates
// ===========================================================================
// F is the log-likelihood maximised over the four extrinsic amplitudes: 2F = N^T M^-1 N, with
// N_i = Re(d|A_i) and M_ij = Re(A_i|A_j) for the four filters A_i of stft_get_fstat_ll_kernel, the
// template at A = 2, iota = pi/2 and (psi, phi0) = (0, 0), (pi/4, pi), (0, 3 pi/2), (pi/4, pi/2).
// d is the data row of the source's cell and (x|y) = 4 df sum conj(x) C^-1 y the consumers' inner
// product over pixels and channels. Since phi0 enters a template only as exp(-i phi0), the filters
// are T+, -Tx, i T+ and -i Tx, with T+ and Tx the templates at phi0 = 0 and psi = 0 or pi/4. From
// D+ = (d|T+), Dx = (d|Tx), P+ = (T+|T+), Px = (Tx|Tx) and Q = (T+|Tx):
//   N  = (Re D+, -Re Dx, -Im D+, Im Dx),
//   M  = (Re P+, -Re Q, 0, Im Q, Re Px, -Im Q, 0, Re P+, -Re Q, Re Px), the upper triangle row by
//        row; M13 and M24 are zero because P+ and Px are real,
//   2F = (Px |D+|^2 + P+ |Dx|^2 - 2 Re(Q D+ conj(Dx))) / (P+ Px - |Q|^2).
// * psi changes no reception state, so Tx is a variant of the Fisher matrix's build that reads the
// * states of T+, and a pixel evaluates its windowed sums once for both templates.
// ! The GB parameter slots and the filter values are fixed, as in stft_get_fstat_ll_kernel.
// ! A row whose two templates are parallel on the support gets a non-finite 2F.

constexpr int DFFR_FSTAT_NUM_PARAMS = 9;
// Parameter slots of a galactic binary (amp, f0, fdot, fddot, phi0, iota, psi, lam, beta).
constexpr int DFFR_FSTAT_SLOT_AMPLITUDE = 0;
constexpr int DFFR_FSTAT_SLOT_PHASE = 4;
constexpr int DFFR_FSTAT_SLOT_INCLINATION = 5;
constexpr int DFFR_FSTAT_SLOT_POLARIZATION = 6;
// Entries of the projections N and of the overlap upper triangle M, per row.
constexpr int DFFR_FSTAT_NUM_PROJECTIONS = 4;
constexpr int DFFR_FSTAT_NUM_OVERLAPS = 10;

// The variant table of the Fisher matrix's build for T+ (variant 0, which writes the reception
// states) and Tx (variant 1, psi shifted by pi/4, which reads them). Host and device alike.
CUDA_CALLABLE_MEMBER inline DFFRFisherLayout dffr_fstat_layout() {
  DFFRFisherLayout layout = {};
  layout.num_variants = 2;
  layout.num_states = 1;
  layout.shared_states = 0;
  for (int variant = 0; variant < 2; variant += 1) {
    layout.variant_param[variant] = DFFR_FSTAT_SLOT_POLARIZATION;
    layout.variant_states[variant] = 0;
    layout.variant_writes_states[variant] = (variant == 0);
  }
  layout.variant_shift[0] = 0.0;
  layout.variant_shift[1] = M_PI / 4.0;
  return layout;
}

// The five products of the F-statistic of a row, in this order: (d|T+), (d|Tx), (T+|T+), (Tx|Tx) and (T+|Tx).
constexpr int DFFR_FSTAT_NUM_PRODUCTS = 5;

// The windowed sums of one reception state added to the channels of T+ and Tx at one pixel: each template's
// reference phasor and weights, in the order of dffr_evaluate_pixel.
template <int Rows>
CUDA_DEVICE inline void dffr_fstat_add_state(const DFFRFisherAmplitude<Rows> *amplitudes,
                                             const cmplx &origin_phasor, int row, int spacecraft_index,
                                             const cmplx &total, const cmplx &total_moment,
                                             cmplx *plus_values, cmplx *cross_values) {
  const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
  const DFFRFisherAmplitude<Rows> &plus = amplitudes[0];
  const DFFRFisherAmplitude<Rows> &cross = amplitudes[1];
  const cmplx plus_overall = dffr_mul(plus.reference_phasor[slot], origin_phasor);
  dffr_add_reception_state(plus.tdi_weights + row * DFFR_TDI_WEIGHTS, spacecraft_index,
                           dffr_mul(plus_overall, total), dffr_mul(plus_overall, total_moment), plus_values);
  const cmplx cross_overall = dffr_mul(cross.reference_phasor[slot], origin_phasor);
  dffr_add_reception_state(cross.tdi_weights + row * DFFR_TDI_WEIGHTS, spacecraft_index,
                           dffr_mul(cross_overall, total), dffr_mul(cross_overall, total_moment), cross_values);
}

// The three channels of T+ and Tx at one pixel: the windowed sums of each reception state once, for both templates.
template <bool SymmetricWindow, int Rows>
CUDA_DEVICE inline void dffr_fstat_pixel_values(const DFFRFisherReception<Rows> &states,
                                                const DFFRFisherAnchors<Rows> &anchors,
                                                const DFFRFisherAmplitude<Rows> *amplitudes,
                                                const DFFRSettings &settings, int row,
                                                int freq_j_here, double frequency,
                                                cmplx *plus_values, cmplx *cross_values) {
  const DFFRBandBinPhasors band_bin_phasors = dffr_make_band_bin_phasors<SymmetricWindow>(
      settings, freq_j_here - states.start_freq_ind[row]);
  const double bin_sign = (freq_j_here & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) {
    plus_values[channel] = cmplx(0.0, 0.0);
    cross_values[channel] = cmplx(0.0, 0.0);
  }

  // ! Not unrolled, as in dffr_evaluate_pixel: each iteration inlines a reception state.
  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
    cmplx total, total_moment;
    dffr_reception_sums<SymmetricWindow>(states, anchors, settings, row * DFFR_NUM_SPACECRAFT + spacecraft_index,
                                         frequency, band_bin_phasors, &total, &total_moment);
    dffr_fstat_add_state<Rows>(amplitudes, origin_phasor, row, spacecraft_index, total, total_moment, plus_values,
                               cross_values);
  }
}

// The five products of one pixel into `products`: the terms of add_ip_swap_contrib in its order, each inverse-CSD
// entry and data value read once.
CUDA_DEVICE inline void dffr_fstat_pixel_products(STFTDomain *stft, int time_i, int freq_j_here, int freq_j_local,
                                                  int data_index, int noise_index, const cmplx *plus_values,
                                                  const cmplx *cross_values, cmplx *products) {
  const int noise_bin = stft->noise_bin(freq_j_here, freq_j_local);
  cmplx data_values[DFFR_NUM_CHANNELS];
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
    data_values[channel] = stft->get_data_value(time_i, freq_j_local, channel, data_index);
  cmplx d_plus_value(0.0, 0.0);
  cmplx d_cross_value(0.0, 0.0);
  cmplx plus_plus_value(0.0, 0.0);
  cmplx cross_cross_value(0.0, 0.0);
  cmplx plus_cross_value(0.0, 0.0);
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) {
    for (int other_channel = 0; other_channel < DFFR_NUM_CHANNELS; other_channel += 1) {
      const cmplx inverse_csd = stft->get_invC_cross_value(time_i, noise_bin, channel, other_channel, noise_index);
      const cmplx weighted_plus = inverse_csd * plus_values[other_channel];
      d_plus_value += gcmplx::conj(data_values[channel]) * weighted_plus;
      plus_plus_value += gcmplx::conj(plus_values[channel]) * weighted_plus;
      const cmplx weighted_cross = inverse_csd * cross_values[other_channel];
      d_cross_value += gcmplx::conj(data_values[channel]) * weighted_cross;
      cross_cross_value += gcmplx::conj(cross_values[channel]) * weighted_cross;
      plus_cross_value += gcmplx::conj(plus_values[channel]) * weighted_cross;
    }
  }
  products[0] = d_plus_value;
  products[1] = d_cross_value;
  products[2] = plus_plus_value;
  products[3] = cross_cross_value;
  products[4] = plus_cross_value;
}

// N, the upper triangle of M and 2F of one row from its five products.
CUDA_DEVICE inline void dffr_fstat_store(const cmplx *products, double *projections, double *overlaps,
                                         double *two_f) {
  const cmplx d_plus = products[0];
  const cmplx d_cross = products[1];
  const cmplx plus_plus = products[2];
  const cmplx cross_cross = products[3];
  const cmplx plus_cross = products[4];
  projections[0] = d_plus.real();
  projections[1] = -d_cross.real();
  projections[2] = -d_plus.imag();
  projections[3] = d_cross.imag();
  overlaps[0] = plus_plus.real();
  overlaps[1] = -plus_cross.real();
  overlaps[2] = 0.0;
  overlaps[3] = plus_cross.imag();
  overlaps[4] = cross_cross.real();
  overlaps[5] = -plus_cross.imag();
  overlaps[6] = 0.0;
  overlaps[7] = plus_plus.real();
  overlaps[8] = -plus_cross.real();
  overlaps[9] = cross_cross.real();

  const double plus_norm = plus_plus.real();
  const double cross_norm = cross_cross.real();
  const double d_plus_squared = d_plus.real() * d_plus.real() + d_plus.imag() * d_plus.imag();
  const double d_cross_squared = d_cross.real() * d_cross.real() + d_cross.imag() * d_cross.imag();
  const double plus_cross_squared = plus_cross.real() * plus_cross.real() + plus_cross.imag() * plus_cross.imag();
  const double mixed = dffr_mul(dffr_mul(plus_cross, d_plus), gcmplx::conj(d_cross)).real();
  *two_f = (cross_norm * d_plus_squared + plus_norm * d_cross_squared - 2.0 * mixed) /
           (plus_norm * cross_norm - plus_cross_squared);
}

// Where the F-statistic takes its pixels from. A pixel source names the pixel map of a pass (Map) and whether a
// thread keeps its running products in registers (register_sums) or in its slots of the block's sums, and has
// start_row, start_pass and values. This one evaluates every pixel directly; DFFRTimeNodeFstatPixels of
// lat_dffr_chebyshev_nodes.hh takes the windowed sums from time nodes.
template <int Rows, bool SymmetricWindow>
struct DFFRFstatDirectPixels {
  using Map = StftBandBinMap<Rows>;
  static constexpr bool register_sums = false;

  CUDA_DEVICE void start_row(int) {}
  CUDA_DEVICE void start_pass(typename Map::Shared &, int, int) {}
  CUDA_DEVICE void values(const DFFRFisherReception<Rows> &states, const DFFRFisherAnchors<Rows> &anchors,
                          const DFFRFisherAmplitude<Rows> *amplitudes, const DFFRSettings &settings, int row,
                          int freq_j_here, double freq_here, cmplx *plus_values, cmplx *cross_values) const {
    dffr_fstat_pixel_values<SymmetricWindow, Rows>(states, anchors, amplitudes, settings, row, freq_j_here,
                                                   freq_here, plus_values, cross_values);
  }
};

// The F-statistic of the rows of a chunk, one block per row: N, the upper triangle of M and 2F into
// projections_out[row * 4 + i], overlaps_out[row * 10 + k] and two_f_out[row]. Pixels, window and reduction as in
// stft_eval_block_swap; the tile's doubling and the consumer's halving cancel exactly, so both are left out.
// `arena` holds the tables of the two variants; `params`, `bands` and `sums` (DFFR_FSTAT_NUM_PRODUCTS values per
// thread) are shared by the block; `pixels` is the pixel source. Every thread of the block must enter.
template <class SourceT, int Rows, bool SymmetricWindow, class PixelsT>
CUDA_DEVICE inline void dffr_fstat_blocks(double *projections_out, double *overlaps_out, double *two_f_out,
                                          const DFFRTileInputs<SourceT> &inputs, STFTDomain *stft,
                                          const double *params_all, const int *data_index_all,
                                          const int *noise_index_all, const DFFRFisherLayout &layout, int num_bin,
                                          int nparams, const int *start_freq_inds, unsigned char *arena,
                                          double *params, typename PixelsT::Map::Shared &bands, cmplx *sums,
                                          PixelsT &pixels) {
  static_assert(SourceT::num_params == DFFR_FSTAT_NUM_PARAMS,
                "the F-statistic kernel takes the nine parameters of a galactic binary");
  static_assert(((SourceT::reception_invariant_params >> DFFR_FSTAT_SLOT_POLARIZATION) & 1u) != 0u,
                "T+ and Tx share their reception states only if psi changes none of them");
  using Map = typename PixelsT::Map;
#ifdef __CUDACC__
  const int thread_index = threadIdx.x;
#else
  const int thread_index = 0;
#endif

  DFFRSettings *shared_settings = reinterpret_cast<DFFRSettings *>(arena);
  DFFRFisherReception<Rows> *states =
      reinterpret_cast<DFFRFisherReception<Rows> *>(arena + dffr_information_states_offset());
  DFFRFisherAmplitude<Rows> *amplitudes = reinterpret_cast<DFFRFisherAmplitude<Rows> *>(
      arena + dffr_information_amplitudes_offset<Rows>(layout));
  DFFRFisherAnchors<Rows> *anchors = reinterpret_cast<DFFRFisherAnchors<Rows> *>(
      arena + dffr_information_anchors_offset<Rows>(layout));
  const DFFRSettings &settings = *shared_settings;
  const DFFRMapBands<Map> band_context{&bands};
  const int wave_variants = dffr_information_wave_variants<SourceT, Rows>(layout);

  const int num_times = inputs.settings.num_time_segments;
  const int num_freqs = stft->num_freqs;
  const double df = stft->df;
  const double f_min = stft->f_min;

  // * The pixels read the settings from shared memory, as the tile does, to keep one pointer.
  if (THREAD_START_X == 0) *shared_settings = inputs.settings;

  for (int bin_i = BLOCK_START_X; bin_i < num_bin; bin_i += GRID_INCR_X) {
    const int data_index = data_index_all[bin_i];
    const int noise_index = noise_index_all[bin_i];
    // * Window start of the cell this row is evaluated against; 0 is the full grid.
    const int start_j = (start_freq_inds == nullptr) ? 0 : start_freq_inds[data_index];
    CUDA_SYNC_THREADS;
    for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
      params[index] = params_all[(size_t)bin_i * nparams + index];
    CUDA_SYNC_THREADS;
    // T+; the layout shifts psi by pi/4 for Tx.
    if (THREAD_START_X == 0) {
      params[DFFR_FSTAT_SLOT_AMPLITUDE] = 2.0;
      params[DFFR_FSTAT_SLOT_PHASE] = 0.0;
      params[DFFR_FSTAT_SLOT_INCLINATION] = M_PI / 2.0;
      params[DFFR_FSTAT_SLOT_POLARIZATION] = 0.0;
    }
    // * The running products of this thread: in registers, or in its slots of the block's sums.
    cmplx thread_sums[DFFR_FSTAT_NUM_PRODUCTS];
    for (int product = 0; product < DFFR_FSTAT_NUM_PRODUCTS; product += 1) {
      thread_sums[product] = cmplx(0.0, 0.0);
      if constexpr (!PixelsT::register_sums) sums[product * NUM_THREADS_HERE + thread_index] = cmplx(0.0, 0.0);
    }
    pixels.start_row(bin_i);
    CUDA_SYNC_THREADS;

    for (int row_base = 0; row_base < num_times; row_base += Rows) {
      const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
      pixels.start_pass(bands, row_base, rows_here);
      dffr_information_build<SymmetricWindow, SourceT, Rows>(states, amplitudes, anchors, inputs,
                                                             layout, wave_variants, params,
                                                             nparams, row_base, rows_here);

      // * Both templates have the carrier of T+, so a row's band is that of T+.
      Map map(band_context, rows_here);
      for (int row = map.first_row(); row < rows_here; row += map.row_stride()) {
        const int band_start = states[0].start_freq_ind[row];
        map.set_band(row, band_start, band_start + 2 * settings.num_side_bins);
      }
      map.finish_bands();

      for (int pixel = map.first_pixel(); pixel < map.end_pixel(); pixel += map.pixel_stride()) {
        int row, freq_j_here;
        if (!map.locate(pixel, &row, &freq_j_here)) continue;
        const int time_i = row_base + row;
        const int freq_j_local = freq_j_here - start_j;
        if ((freq_j_local < 0) || (freq_j_local > num_freqs - 1)) continue;
        const double freq_here = f_min + freq_j_here * df;

        cmplx plus_values[DFFR_NUM_CHANNELS];
        cmplx cross_values[DFFR_NUM_CHANNELS];
        pixels.values(states[0], anchors[0], amplitudes, settings, row, freq_j_here, freq_here, plus_values,
                      cross_values);
        cmplx pixel_products[DFFR_FSTAT_NUM_PRODUCTS];
        dffr_fstat_pixel_products(stft, time_i, freq_j_here, freq_j_local, data_index, noise_index, plus_values,
                                  cross_values, pixel_products);
        for (int product = 0; product < DFFR_FSTAT_NUM_PRODUCTS; product += 1) {
          if constexpr (PixelsT::register_sums)
            thread_sums[product] += pixel_products[product];
          else
            sums[product * NUM_THREADS_HERE + thread_index] += pixel_products[product];
        }
      }
      map.finish_pass();
    }
    CUDA_SYNC_THREADS;

    cmplx products[DFFR_FSTAT_NUM_PRODUCTS];
    for (int product = 0; product < DFFR_FSTAT_NUM_PRODUCTS; product += 1) {
      cmplx *product_sums = sums + product * NUM_THREADS_HERE;
      if constexpr (PixelsT::register_sums) product_sums[thread_index] = thread_sums[product];
#ifdef __CUDACC__
      products[product] = 4.0 * stft->diff_comp * stft_block_reduce_cmplx(product_sums);
      CUDA_SYNC_THREADS;
#else
      products[product] = 4.0 * stft->diff_comp * product_sums[0];
#endif
    }
    if (thread_index == 0)
      dffr_fstat_store(products, projections_out + (size_t)bin_i * DFFR_FSTAT_NUM_PROJECTIONS,
                       overlaps_out + (size_t)bin_i * DFFR_FSTAT_NUM_OVERLAPS, two_f_out + bin_i);
    CUDA_SYNC_THREADS;
  }
}

// One block per row, every pixel evaluated directly (DFFRFstatDirectPixels).
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_KERNEL void dffr_get_fstat_kernel(double *projections_out, double *overlaps_out,
                                       double *two_f_out, DFFRTileInputs<SourceT> inputs,
                                       STFTDomain *stft, const double *params_all,
                                       const int *data_index_all, const int *noise_index_all,
                                       DFFRFisherLayout layout, int num_bin, int nparams,
                                       const int *start_freq_inds, unsigned char *host_arena) {
  using Pixels = DFFRFstatDirectPixels<Rows, SymmetricWindow>;
  CUDA_SHARED cmplx sums[DFFR_FSTAT_NUM_PRODUCTS * NUM_THREADS_HERE];
  CUDA_SHARED double params[N_PARAMS_MAX];
  CUDA_SHARED typename Pixels::Map::Shared bands;
  Pixels pixels;
  dffr_fstat_blocks<SourceT, Rows, SymmetricWindow>(projections_out, overlaps_out, two_f_out, inputs, stft,
                                                    params_all, data_index_all, noise_index_all, layout, num_bin,
                                                    nparams, start_freq_inds, stft_tile_arena(host_arena), params,
                                                    bands, sums, pixels);
}

// Host launcher of the F-statistic kernel.
// ! Raises std::runtime_error when the device cannot hold the launch.
template <class SourceT, int Rows>
inline void dffr_get_fstat(double *projections_out, double *overlaps_out, double *two_f_out,
                           const DFFRTileInputs<SourceT> &inputs, STFTDomain *stft_launch,
                           const double *params_all, const int *data_index_all,
                           const int *noise_index_all, int num_bin, int nparams,
                           const int *start_freq_inds) {
  if (num_bin < 1) return;
  const DFFRFisherLayout layout = dffr_fstat_layout();
  const size_t shared_bytes = dffr_information_bytes<SourceT, Rows>(layout);
#ifdef __CUDACC__
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      stft_prepare_dynamic_shared(dffr_get_fstat_kernel<SourceT, Rows, symmetric_window>,
                                  shared_bytes);
      dffr_get_fstat_kernel<SourceT, Rows, symmetric_window>
          <<<num_bin, NUM_THREADS_HERE, shared_bytes>>>(
              projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all,
              data_index_all, noise_index_all, layout, num_bin, nparams, start_freq_inds,
              nullptr));
  gpuErrchk(cudaGetLastError());
#else
  std::vector<unsigned char> host_arena(shared_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      dffr_get_fstat_kernel<SourceT, Rows, symmetric_window>(
          projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all,
          data_index_all, noise_index_all, layout, num_bin, nparams, start_freq_inds,
          host_arena.data()));
#endif
}

// ===========================================================================
// Diagnostics: the compact template and the segment table of a batch of sources
// ===========================================================================

// Per source and segment, everything the segment table build computes, for the stage checks.
struct DFFRSegmentTableOutput {
  double *effective_frequency;  // [source][segment][3]
  double *chirp_rate;           // [source][segment][3]
  cmplx *reference_phasor;      // [source][segment][3]
  cmplx *link_amplitude;        // [source][segment][6]
  cmplx *envelope_slope;        // [source][segment][6]
  cmplx *emission_phasor;       // [source][segment][6]
  double *emission_frequency;   // [source][segment][6]
  cmplx *tdi_weights;           // [source][segment][18]
  int *start_freq_ind;          // [source][segment]
};

// * The constants of one source, from its parameters; the table build that follows starts with a
// * barrier. Every thread of the block calls it.
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_DEVICE inline void dffr_load_source(
    typename DFFRTile<SourceT, Rows, SymmetricWindow>::Arena *arena,
    const DFFRTileInputs<SourceT> &inputs, double *params, const double *params_all, int bin_i,
    int nparams) {
  CUDA_SYNC_THREADS;
  for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
    params[index] = params_all[(size_t)bin_i * nparams + index];
  CUDA_SYNC_THREADS;
  if (THREAD_START_X == 0) SourceT::load(&arena->source, inputs.model, params);
}

// The compact template of every source: per segment the band of 2 n_side_bins + 1 bins from the
// segment's band start, template_out[((source * 3 + channel) * NT + segment) * band + band_bin],
// and the band starts, start_out[source * NT + segment]. Bins outside the grid hold zero. These
// are DFFR's pixel values, the amounts fill_global adds with a factor of one.
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_KERNEL void dffr_fill_template_kernel(cmplx *template_out, int *start_out,
                                           DFFRTileInputs<SourceT> inputs, const double *params_all,
                                           int num_bin, int nparams, unsigned char *host_arena) {
  using Arena = typename DFFRTile<SourceT, Rows, SymmetricWindow>::Arena;
  CUDA_SHARED double params[N_PARAMS_MAX];
  Arena *arena = reinterpret_cast<Arena *>(stft_tile_arena(host_arena));
  const DFFRSettings &settings = inputs.settings;
  const int num_times = settings.num_time_segments;
  const int band_width = 2 * settings.num_side_bins + 1;

  for (int bin_i = BLOCK_START_X; bin_i < num_bin; bin_i += GRID_INCR_X) {
    dffr_load_source<SourceT, Rows, SymmetricWindow>(arena, inputs, params, params_all, bin_i,
                                                     nparams);
    for (int row_base = 0; row_base < num_times; row_base += Rows) {
      const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
      CUDA_SYNC_THREADS;
      dffr_build_segment_table<SymmetricWindow, SourceT, Rows>(
          arena->table, settings, inputs.kinematics, arena->source, row_base, rows_here);
      CUDA_SYNC_THREADS;

      for (int pixel = THREAD_START_X; pixel < rows_here * band_width; pixel += BLOCK_INCR_X) {
        const int band_bin = pixel / rows_here;
        const int row = pixel - band_bin * rows_here;
        const int segment_index = row_base + row;
        const int start_freq_ind = arena->table.start_freq_ind[row];
        const int bin_index = start_freq_ind + band_bin;
        if (band_bin == 0) start_out[(size_t)bin_i * num_times + segment_index] = start_freq_ind;

        cmplx channels[DFFR_NUM_CHANNELS] = {cmplx(0.0, 0.0), cmplx(0.0, 0.0), cmplx(0.0, 0.0)};
        if (bin_index >= 0 && bin_index < settings.num_bins) {
          const double frequency = settings.f_min + ((double)bin_index) * settings.df;
          dffr_evaluate_pixel<SymmetricWindow>(arena->table, settings, row, band_bin, bin_index,
                                               frequency, channels);
        }
        const size_t stride = (size_t)num_times * band_width;
        const size_t base = (size_t)bin_i * DFFR_NUM_CHANNELS * stride;
        const size_t offset = (size_t)segment_index * band_width + band_bin;
        for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
          template_out[base + (size_t)channel * stride + offset] = channels[channel];
      }
    }
  }
}

// Copies of every bin-independent quantity of the segment table, for the stage checks.
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_KERNEL void dffr_segment_table_kernel(DFFRSegmentTableOutput output,
                                           DFFRTileInputs<SourceT> inputs, const double *params_all,
                                           int num_bin, int nparams, unsigned char *host_arena) {
  using Arena = typename DFFRTile<SourceT, Rows, SymmetricWindow>::Arena;
  CUDA_SHARED double params[N_PARAMS_MAX];
  Arena *arena = reinterpret_cast<Arena *>(stft_tile_arena(host_arena));
  const int num_times = inputs.settings.num_time_segments;

  for (int bin_i = BLOCK_START_X; bin_i < num_bin; bin_i += GRID_INCR_X) {
    dffr_load_source<SourceT, Rows, SymmetricWindow>(arena, inputs, params, params_all, bin_i,
                                                     nparams);
    for (int row_base = 0; row_base < num_times; row_base += Rows) {
      const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
      CUDA_SYNC_THREADS;
      dffr_build_segment_table<SymmetricWindow, SourceT, Rows>(
          arena->table, inputs.settings, inputs.kinematics, arena->source, row_base, rows_here);
      CUDA_SYNC_THREADS;

      const DFFRSegmentTable<Rows> &table = arena->table;
      for (int row = THREAD_START_X; row < rows_here; row += BLOCK_INCR_X) {
        const size_t segment = (size_t)bin_i * num_times + row_base + row;
        for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT;
             spacecraft_index += 1) {
          const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
          const size_t out = segment * DFFR_NUM_SPACECRAFT + spacecraft_index;
          output.effective_frequency[out] = table.effective_frequency[slot];
          output.chirp_rate[out] = table.chirp_rate[slot];
          output.reference_phasor[out] = table.reference_phasor[slot];
        }
        for (int link_index = 0; link_index < DFFR_NUM_LINKS; link_index += 1) {
          const int slot = row * DFFR_NUM_LINKS + link_index;
          const size_t out = segment * DFFR_NUM_LINKS + link_index;
          output.link_amplitude[out] = table.link_amplitude[slot];
          output.envelope_slope[out] = table.envelope_slope[slot];
          output.emission_phasor[out] = table.emission_phasor[slot];
          output.emission_frequency[out] = table.emission_frequency[slot];
        }
        for (int entry = 0; entry < DFFR_TDI_WEIGHTS; entry += 1)
          output.tdi_weights[segment * DFFR_TDI_WEIGHTS + entry] =
              table.tdi_weights[row * DFFR_TDI_WEIGHTS + entry];
        output.start_freq_ind[segment] = table.start_freq_ind[row];
      }
    }
  }
}

// Host launchers of the two diagnostics; they synchronise. Both windows' tiles hold the same arena.
template <class SourceT, int Rows>
inline void dffr_fill_template(cmplx *template_out, int *start_out,
                               const DFFRTileInputs<SourceT> &inputs, const double *params_all,
                               int num_bin, int nparams) {
  if (num_bin < 1) return;
  const size_t shared_bytes = DFFRTile<SourceT, Rows, false>::table_bytes();
#ifdef __CUDACC__
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      stft_prepare_dynamic_shared(dffr_fill_template_kernel<SourceT, Rows, symmetric_window>,
                                  shared_bytes);
      dffr_fill_template_kernel<SourceT, Rows, symmetric_window>
          <<<num_bin, NUM_THREADS_HERE, shared_bytes>>>(template_out, start_out, inputs,
                                                        params_all, num_bin, nparams, nullptr));
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaDeviceSynchronize());
#else
  std::vector<unsigned char> host_arena(shared_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      dffr_fill_template_kernel<SourceT, Rows, symmetric_window>(
          template_out, start_out, inputs, params_all, num_bin, nparams, host_arena.data()));
#endif
}

template <class SourceT, int Rows>
inline void dffr_segment_table(const DFFRSegmentTableOutput &output,
                               const DFFRTileInputs<SourceT> &inputs, const double *params_all,
                               int num_bin, int nparams) {
  if (num_bin < 1) return;
  const size_t shared_bytes = DFFRTile<SourceT, Rows, false>::table_bytes();
#ifdef __CUDACC__
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      stft_prepare_dynamic_shared(dffr_segment_table_kernel<SourceT, Rows, symmetric_window>,
                                  shared_bytes);
      dffr_segment_table_kernel<SourceT, Rows, symmetric_window>
          <<<num_bin, NUM_THREADS_HERE, shared_bytes>>>(output, inputs, params_all, num_bin,
                                                        nparams, nullptr));
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaDeviceSynchronize());
#else
  std::vector<unsigned char> host_arena(shared_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      dffr_segment_table_kernel<SourceT, Rows, symmetric_window>(output, inputs, params_all,
                                                                 num_bin, nparams,
                                                                 host_arena.data()));
#endif
}

#endif  // __LAT_DFFR_KERNELS_HH__
