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
