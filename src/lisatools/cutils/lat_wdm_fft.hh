#ifndef LAT_WDM_FFT_HH
#define LAT_WDM_FFT_HH

// ============================================================================
// Cooperative block FFT machinery for WDM-domain kernels.
//
// Holds `wdm_spline_radix2_fft`, the in-place radix-2 FFT (any power of
// two) of every block-cooperative WDM transform. Self-contained: it uses
// only `cmplx` + the CUDA thread-stride macros.
//
// **Status (Phase 3L.7a slice 2a, 2026-06-04):** carved out of
// lisa-on-gpu's `WDMSplineHelpers.hh` so the chunked-heterodyne kernel
// family (currently in lisa-on-gpu's `TDIonTheFly.cu`, slated for LAT
// at slices 2b/3) can consume the FFT helpers from LAT without
// pulling in the spline-path-specific Bluestein/synthesis/extract
// machinery (which stays in `WDMSplineHelpers.hh` -- it's only needed
// by the deprecated `FDSplineTDIWaveform` path).
//
// **Inlining.** All bodies are `inline` (ODR-exempt) so this header
// can be included in multiple TUs without violating ODR. The previous
// `WDM_SPLINE_HELPERS_IMPLEMENTATION` macro-guard pattern that gated
// the bodies in `WDMSplineHelpers.hh` is dropped here as vestigial.
//
// **Dependencies.** Pulls in `cmplx` + the `CUDA_DEVICE` / `CUDA_SHARED`
// / `CUDA_SYNC_THREADS` / `THREAD_START_X` / `BLOCK_INCR_X` macros via
// `gbt_global.h` (transitive through `global.hpp`).
// ============================================================================

#include "global.hpp"  // -> gbt_global.h -> cmplx + CUDA macros


// ---------------------------------------------------------------------------
// Device: in-place radix-2 FFT (forward or inverse). Block-cooperative
// via the `THREAD_START_X` / `BLOCK_INCR_X` stride macros (collapses to
// a single thread on CPU).
// ---------------------------------------------------------------------------
CUDA_DEVICE
inline void wdm_spline_radix2_fft(cmplx *a, int N, int log2N, bool inverse)
{
    // bit-reversal permutation
    for (int n = THREAD_START_X; n < N; n += BLOCK_INCR_X) {
        int r = 0, x = n;
        for (int i = 0; i < log2N; ++i) { r = (r << 1) | (x & 1); x >>= 1; }
        if (r > n) { cmplx t = a[n]; a[n] = a[r]; a[r] = t; }
    }
    CUDA_SYNC_THREADS;
    double sign = inverse ? +1.0 : -1.0;
    for (int s = 1; s <= log2N; ++s) {
        int m  = 1 << s;
        int mh = m >> 1;
        double base = sign * 2.0 * M_PI / (double) m;
        for (int k = THREAD_START_X; k < (N >> 1); k += BLOCK_INCR_X) {
            int g  = k / mh;
            int j  = k - g * mh;
            int i0 = g * m + j;
            int i1 = i0 + mh;
            double th = base * (double) j;
            cmplx w(cos(th), sin(th));
            cmplx u = a[i0];
            cmplx v = w * a[i1];
            a[i0] = u + v;
            a[i1] = u - v;
        }
        CUDA_SYNC_THREADS;
    }
    if (inverse) {
        double inv_N = 1.0 / (double) N;
        for (int n = THREAD_START_X; n < N; n += BLOCK_INCR_X) {
            cmplx v = a[n];
            a[n] = cmplx(v.real() * inv_N, v.imag() * inv_N);
        }
        CUDA_SYNC_THREADS;
    }
}


#endif  // LAT_WDM_FFT_HH
