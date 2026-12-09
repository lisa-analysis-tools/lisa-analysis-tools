#include "lat_direct_family.hh"

#include <cmath>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <stdexcept>
#define FAMILY_INLINE __device__ __forceinline__
#else
#define FAMILY_INLINE inline
#endif

namespace lisatools_direct {
namespace {
// Array Horner and projection round their multiplications before adding.
FAMILY_INLINE double product(double a, double b) {
#ifdef __CUDACC__
    return __dmul_rn(a, b);
#else
    volatile double rounded = a * b;
    return rounded;
#endif
}

template <int stride>
FAMILY_INLINE double horner(const double* c, double dx) {
    return c[0] + product(dx, c[stride] +
        product(dx, c[2 * stride] + product(dx, c[3 * stride])));
}

// Right search on this component. The final knot uses the preceding interval,
// and the first active interval may follow a run of equal leading knots.
FAMILY_INLINE size_t interval(const double* knots, size_t n, double t) {
    size_t lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        if (knots[mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

FAMILY_INLINE void invalid_query(const FamilyTile& a, size_t q) {
    for (size_t p = 0; p < a.planes; ++p)
        for (size_t h = 0; h < a.channels; ++h)
            a.sums[(p * a.queries + q) * a.channels + h] = NAN;
}

FAMILY_INLINE void sample(const FamilyTile& a, size_t q) {
    const auto family = a.family[q];
    if (family < 0 || static_cast<size_t>(family) >= a.families) {
        invalid_query(a, q);
        return;
    }
    const double t = a.times[q];
    double* real = a.sums + q * a.channels;
    for (size_t j = a.start; j < a.stop; ++j) {
        const auto member = a.members[static_cast<size_t>(family) * a.width + j];
        if (member == -1) continue;
        if (member < 0 || static_cast<size_t>(member) >= a.components) {
            invalid_query(a, q);
            return;
        }
        const size_t k = static_cast<size_t>(member);
        const double* knots = a.knots + k * a.nodes;
        const double first = knots[0], last = knots[a.nodes - 1];
        const bool inside = t >= first && t <= last;
        const double clipped = t < first ? first : t > last ? last : t;
        const size_t i = interval(knots, a.nodes, clipped);
        const double dx = clipped - knots[i];
        const bool conj = a.conjugate[k];
        double phi = horner<1>(a.phase + (k * a.nodes + i) * 4, dx);
        if (a.het) phi = conj ? phi - a.het[q] : phi + a.het[q];
        const double angle = conj ? phi : -phi;
        double cosine, sine;
#ifdef __CUDACC__
        sincos(angle, &sine, &cosine);
#else
        sine = std::sin(angle);
        cosine = std::cos(angle);
#endif
        for (size_t h = 0; h < a.channels; ++h) {
            const double* c = a.envelope + ((k * a.channels + h) * a.nodes + i) * 8;
            const double re = inside ? horner<2>(c, dx) : 0.;
            const double imag = inside ? horner<2>(c + 1, dx) : 0.;
            const double im = conj ? -imag : imag;
            real[h] += product(re, cosine) - product(im, sine);
            if (a.planes == 2)
                real[a.queries * a.channels + h] += product(re, sine) + product(im, cosine);
        }
    }
}

#ifdef __CUDACC__
__global__ void family_kernel(FamilyTile tile) {
    for (size_t q = blockIdx.x * blockDim.x + threadIdx.x; q < tile.queries;
         q += static_cast<size_t>(gridDim.x) * blockDim.x)
        sample(tile, q);
}
#endif
}  // namespace

void accumulate(FamilyTile tile, std::uintptr_t stream) {
    if (!tile.queries || !tile.channels || tile.start == tile.stop) return;
#ifdef __CUDACC__
    constexpr size_t threads = 128;
    const size_t blocks = 1 + (tile.queries - 1) / threads;
    family_kernel<<<blocks < 65535 ? blocks : 65535, threads, 0,
                    reinterpret_cast<cudaStream_t>(stream)>>>(tile);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
#else
    (void)stream;
    for (size_t q = 0; q < tile.queries; ++q) sample(tile, q);
#endif
}
}  // namespace lisatools_direct
