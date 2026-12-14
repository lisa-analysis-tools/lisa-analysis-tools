#pragma once

#include <cstddef>
#include <cstdint>

// C-contiguous complex128 arrays are passed as interleaved pairs of doubles.
// The binding validates extents, device and non-overlap with output before launch.
struct MBHHermiteProjection {
    double *output;
    const double *a, *b, *d0, *z0;
    const std::int32_t *cell;
    const double *u, *phasor;
    std::size_t nch, ncell, n;
};

void mbh_hermite_project_wrap(MBHHermiteProjection args, std::uintptr_t stream);

struct MBHHermiteFit {
    const double *knots;
    const double *poly;             // (4, 2*nch+1, nk): real/imag envelope, then carrier
    const std::int64_t *interval;   // one-sided interval for both ends of each cell
    std::size_t nk;
};

struct MBHHermiteCells {
    MBHHermiteFit reference, proposal;
    const double *left, *right;
    double *coefficients;           // complex128 (4, nch, cells): a, b, d0, z0
    double *bound;                  // maximum relative phase advance in each cell
    std::size_t nch, cells;
};

void mbh_hermite_cells_wrap(MBHHermiteCells args, std::uintptr_t stream);

struct MBHHermiteSignal {
    double *output;                 // (nch, n)
    const double *knots, *poly;     // (nk,), (4, 2*nch+1, nk) for a single mode
    const double *times;            // detector times on this source's sampled support
    const std::int64_t *local;      // n indices into times and optional cached carrier
    const double *carrier;          // interleaved complex128 (nt,), null to evaluate phase
    std::size_t nch, n, nk, nt;
};

void mbh_hermite_signal_wrap(MBHHermiteSignal args, std::uintptr_t stream);
