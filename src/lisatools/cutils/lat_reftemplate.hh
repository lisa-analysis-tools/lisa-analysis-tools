#pragma once

#include <cstddef>
#include <cstdint>

// All arrays are C contiguous. Complex numbers are interleaved real/imaginary pairs.
// The binding validates ranks, extents, dtype, device and output disjointness.
template <class T> struct SegmentCorrection {
    double *out;                 // R,H,NT,F (complex)
    const double *dz;            // R,C,H,K (complex)
    const T *tables;             // S,C,Ht,3,W (complex)
    const std::int64_t *segment; // NT -> table row, -1 for exact or zero
    const std::int64_t *nodes;   // S,3
    const std::int64_t *band;    // S,C relative to the output's first bin
    std::size_t rows, channels, nt, nf, components, knots, count, table_channels, width;
};

template <class T> struct DenseCorrection {
    T *out;                         // R,H,M
    const T *coeff, *factor;        // R,4,L and C,H,M (complex)
    const std::int64_t *begin;      // C*H + 1, interval range for each term
    const std::int64_t *spline_id;  // C,H
    const std::int64_t *interval;   // S,M, local interval index on the term's grid
    const T *offset;                // S,M, physical offset from left endpoint
    std::size_t rows, channels, samples, components, intervals, grids;
};

template <class T> void segment_tables_wrap(SegmentCorrection<T>, std::uintptr_t stream);
template <class T> void dense_reconstruct_wrap(DenseCorrection<T>, std::uintptr_t stream);


struct EMRINodes {
    double *out;                   // S,(2*H+1),M: signed amp, residual and exact carrier
    const double *time, *x;        // M, (S,N), time in seconds on the absolute detector clock
    const double *amp[4], *res[4]; // each (S,H,N), physical-offset cubic coefficients
    const std::int64_t *owner, *begin; // S -> template, trajectory knot offsets (T+1)
    const double *knots, *phases, *mkn; // L, (L-T,3,8), (S,3)
    std::size_t harmonics, channels, samples, response_knots, templates, trajectory_knots;
};

void emri_nodes_wrap(EMRINodes, std::uintptr_t stream);
