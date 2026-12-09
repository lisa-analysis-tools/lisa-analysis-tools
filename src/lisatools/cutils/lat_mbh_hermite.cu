#include "lat_mbh_hermite.hh"

#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>
#define MBH_DEVICE __device__
#else
#define MBH_DEVICE
#endif

static MBH_DEVICE void project_point(const MBHHermiteProjection &p, std::size_t index) {
    const std::size_t i = index % p.n;
    const std::int32_t cell = p.cell[i];
    if (cell < 0 || static_cast<std::size_t>(cell) >= p.ncell) {
        p.output[index] = NAN;
        return;
    }
    const std::size_t k = 2 * ((index / p.n) * p.ncell + cell);
    const double u = p.u[i];
    const double re = ((p.a[k] * u + p.b[k]) * u + p.d0[k]) * u + p.z0[k];
    const double im = ((p.a[k + 1] * u + p.b[k + 1]) * u + p.d0[k + 1]) * u + p.z0[k + 1];
    p.output[index] = re * p.phasor[2 * i] - im * p.phasor[2 * i + 1];
}

#ifdef __CUDACC__
static __global__ void project_kernel(MBHHermiteProjection p) {
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < p.nch * p.n; index += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        project_point(p, index);
}
#endif

void mbh_hermite_project_wrap(MBHHermiteProjection p, std::uintptr_t stream) {
    const std::size_t size = p.nch * p.n;
    if (!size) return;
#ifdef __CUDACC__
    constexpr unsigned threads = 256;
    const std::size_t blocks = 1 + (size - 1) / threads;
    const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
    project_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
    (void) stream;
    for (std::size_t i = 0; i < size; ++i) project_point(p, i);
#endif
}
