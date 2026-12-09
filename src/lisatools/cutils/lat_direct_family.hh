#pragma once

#include <cstddef>
#include <cstdint>

namespace lisatools_direct {
struct FamilyTile {
    double* sums;             // (planes, queries, channels), incoming ordered carry
    const double* knots;      // (components, nodes), one grid per component
    const double* envelope;   // (components, channels, nodes, 4), interleaved complex128
    const double* phase;      // (components, nodes, 4)
    const std::int64_t* members;  // (families, width), -1 for padding
    const bool* conjugate;
    const std::int64_t* family;
    const double* times;
    const double* het;        // optional angle per query
    std::size_t planes, queries, channels, components, nodes, families, width, start, stop;
};

void accumulate(FamilyTile tile, std::uintptr_t stream);
}  // namespace lisatools_direct
