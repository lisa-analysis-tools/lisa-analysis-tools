#pragma once

#include <cstdint>
#include "Detector.hpp"
#include "LISAResponse.hh"

// One descriptor for a group of already-fitted, equal-length response rows.
// Pack only pointer/shape metadata into kernel arguments. The spline and query
// buffers stay in place, even when a neighbouring group's lengths differ.
struct RaggedTDIGroup {
    double *out;     // (R,7,Q): three amplitudes, three residuals, reference phase
    cmplx *work;     // (R,5,Q): three raw channels and aligned extraction scratch
    const double *time, *sky, *x; // (R,Q), (R,4), (R,K)
    const double *amp[4], *phase[4]; // each (R,K), y,c1,c2,c3 of a genuine fit
    int rows, q, k, spacing;
};

void ragged_tdi_wrap(Orbits*, TDIConfig*, const RaggedTDIGroup*, std::size_t groups,
                     std::uintptr_t stream);
