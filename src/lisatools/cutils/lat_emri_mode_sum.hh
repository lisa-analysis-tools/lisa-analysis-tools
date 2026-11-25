#ifndef __LAT_EMRI_MODE_SUM_HH__
#define __LAT_EMRI_MODE_SUM_HH__

// lat_emri_mode_sum.{hh,cu}: the polarizations of ONE EMRI template at arbitrary sample times,
// summed over its harmonics (the exact-fill path of the sparse EMRI waveform,
// lisatools.sources.emri.sparse_tracks.polarizations_from_item, whose Python reference
// polarizations_from_item_reference evaluates the same formulas).
//
// The template is the item of TDDenseTDIWaveform (lat_spline_tdi_waveform.hh): knots t_k, the
// DOPR853 dense-output coefficients of the three fundamental phases (Phi_phi, Phi_theta, Phi_r)
// on each knot interval, and per harmonic s its indices (m, k, n) and the monomial cubic of its
// complex amplitude c_s in t - t_k[g]. Per sample t, independently (one GPU thread each):
//     Z(t) = sum_s c_s(t) exp(-i (m Phi_phi + k Phi_theta + n Phi_r)),
//     h_plus = Re(A_p Z),  h_cross = Re(A_c Z),
// zero for t < t_k[0] or t > t_stop. g is the interval with t_k[g] <= t < t_k[g + 1]; a sample
// at or past the last knot, up to t_stop, uses the last interval.
// * exp(-i q Phi) comes from a per-sample binary ladder: one complex exponential exp(-i Phi) per
// * fundamental phase, its powers 2, 4, ..., 2^(EMRI_MODE_SUM_LADDER_BITS - 1) by repeated
// * squaring (up to the largest |index| in use), then per harmonic and phase the product of the
// * rungs of the set bits of |q|, conjugated for q < 0, kept for the next harmonic while |q|
// * repeats. Thread-local arrays: the ladders, 2 x 3 x EMRI_MODE_SUM_LADDER_BITS doubles =
// * 384 bytes, and the kept factors, 3 ints + 6 doubles = 60 bytes. Never one sin / cos per
// * harmonic: the argument m Phi_phi + n Phi_r would round at eps |phase| (about 1e-9 rad).
// * The phases are evaluated with every product rounded on its own, never fused into a
// * multiply-add, as the reference's array arithmetic: they then equal the reference's to the bit
// * (one ulp of a 1e6 rad phase is 1e-10 rad, 1e-8 of a harmonic with |q| = 100).
// ! Every |m|, |k|, |n| must be <= EMRI_MODE_SUM_MAX_INDEX; otherwise the whole output is NaN.
// ! The outputs are overwritten, not accumulated.

#include "gbt_global.h"

#define EMRI_MODE_SUM_LADDER_BITS 8                                       // rungs 2^0 .. 2^7
#define EMRI_MODE_SUM_MAX_INDEX ((1 << EMRI_MODE_SUM_LADDER_BITS) - 1)     // 255

struct EMRIModeSumArgs {
  double *h_plus;              // (num_samples,) written
  double *h_cross;             // (num_samples,) written
  const double *t;             // (num_samples,) sample times [s], any order
  int num_samples;
  double t_stop;               // last time with signal [s]
  int num_knots;               // K; fewer than 2: no signal
  const double *t_knots;       // (K,) increasing [s]
  const double *phase_coeffs;  // (K - 1, 3, 8) DOPR853 coefficients of Phi_phi, Phi_theta, Phi_r
  int num_harmonics;           // S
  const int *mkn;              // (S, 3) harmonic indices (m, k, n)
  const double *amp_re;        // (S, K - 1, 4) a_0 .. a_3 of Re c_s, in t - t_k[g]
  const double *amp_im;        // (S, K - 1, 4) the same for Im c_s
  double a_plus_re;            // A_p
  double a_plus_im;
  double a_cross_re;           // A_c
  double a_cross_im;
};

void emri_mode_sum_wrap(EMRIModeSumArgs args);

#endif  // __LAT_EMRI_MODE_SUM_HH__
