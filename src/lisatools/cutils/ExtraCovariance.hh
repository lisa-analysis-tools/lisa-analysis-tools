#ifndef __EXTRA_COVARIANCE_HH__
#define __EXTRA_COVARIANCE_HH__

// Additive per-PSD covariance for the fused basis likelihood (psd_likelihood_basis_kernel).
//
// Used for components that are neither instrument bases nor the separable galaxy, e.g. the
// window-convolved isotropic SGWB with the full finite-arm response (lisatools.sgwb_convolution).
// Layout, per PSD p and time segment t, 9 real rows of n_extra frequencies:
//   extra[p * psd_stride + t * t_stride + c * n_extra + f],
//   c = 0..8 -> 00, 11, 22, Re 01, Im 01, Re 02, Im 02, Re 12, Im 12.
// t_stride = 0 broadcasts one block over all times; bins f >= n_extra get nothing.

#include "gbt_global.h"  // cmplx + CUDA_DEVICE, as PSD.hpp

// e points at the (p, t, c = 0, f) element.
CUDA_DEVICE inline void add_extra_covariance(
    const double *e, int n_extra,
    double &c00, double &c11, double &c22, cmplx &c01, cmplx &c02, cmplx &c12)
{
  c00 += e[0];
  c11 += e[n_extra];
  c22 += e[2 * n_extra];
  c01 += cmplx(e[3 * n_extra], e[4 * n_extra]);
  c02 += cmplx(e[5 * n_extra], e[6 * n_extra]);
  c12 += cmplx(e[7 * n_extra], e[8 * n_extra]);
}

#endif // __EXTRA_COVARIANCE_HH__
