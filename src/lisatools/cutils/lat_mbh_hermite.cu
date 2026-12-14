#include "lat_mbh_hermite.hh"

#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>
#define MBH_DEVICE __device__
#else
#define MBH_DEVICE
#endif

namespace {
struct ValueRate { double value, rate; };

// NumPy rounds each product before the next addition. A fused multiply-add
// can move a phase bound across the strict 0.6-radian routing threshold.
static MBH_DEVICE double rounded_product(double a, double b) {
#ifdef __CUDACC__
    return __dmul_rn(a, b);
#else
    const volatile double product = a * b;
    return product;
#endif
}

// Keep the addition and power order of the fitted GPUBackendTools splines.
static MBH_DEVICE ValueRate cubic(const MBHHermiteFit &fit, std::size_t fields,
                                   std::size_t field, std::size_t i, double t) {
    const double *y = fit.poly + field * fit.nk + i;
    const std::size_t stride = fields * fit.nk;
    const double a = y[stride], b = y[2 * stride], c = y[3 * stride];
    const double x = t - fit.knots[i], xx = x*x;
    return {y[0] + a*x + b*xx + c*(xx*x),
            a + rounded_product(2*b, x) + rounded_product(3*c, xx)};
}

struct Endpoint { double re, im, dre, dim, rate; };

static MBH_DEVICE Endpoint residual(const MBHHermiteCells &p, std::size_t ir, std::size_t ip,
                                     std::size_t ch, double t) {
    const std::size_t fields = 2*p.nch + 1;
    auto rc = cubic(p.reference, fields, 2*p.nch, ir, t);
    auto pc = cubic(p.proposal, fields, 2*p.nch, ip, t);
    const double angle = rc.value - pc.value, rate = pc.rate - rc.rate;
    const double cs = cos(angle), sn = sin(angle);
    auto rr = cubic(p.reference, fields, ch, ir, t);
    auto ri = cubic(p.reference, fields, ch + p.nch, ir, t);
    auto pr = cubic(p.proposal, fields, ch, ip, t);
    auto pi = cubic(p.proposal, fields, ch + p.nch, ip, t);
    // d[c exp(-i delta)]/dt = (c' - i delta' c) exp(-i delta).
    const double dr = pr.rate + rate*pi.value, di = pi.rate - rate*pr.value;
    return {pr.value*cs - pi.value*sn - rr.value,
            pr.value*sn + pi.value*cs - ri.value,
            dr*cs - di*sn - rr.rate, dr*sn + di*cs - ri.rate, rate};
}

static MBH_DEVICE void coefficients(double *out, std::size_t stride, double start,
                                     double end, double d0, double d1) {
    const double change = end - start;
    out[0] = d0 + d1 - 2*change;
    out[stride] = 3*change - 2*d0 - d1;
    out[2*stride] = d0;
    out[3*stride] = start;
}

static MBH_DEVICE void prepare_cell(const MBHHermiteCells &p, std::size_t j) {
    const std::size_t k = j % p.cells, ch = j / p.cells;
    const auto ir = p.reference.interval[k], ip = p.proposal.interval[k];
    const double left = p.left[k], right = p.right[k], width = right - left;
    const std::size_t stride = 2*p.nch*p.cells;
    if (ir < 0 || ip < 0 || std::size_t(ir) >= p.reference.nk-1 ||
        std::size_t(ip) >= p.proposal.nk-1 || !(width > 0)) {
        for (std::size_t v=0; v<4; ++v) {
            p.coefficients[2*j + v*stride] = NAN;
            p.coefficients[2*j + 1 + v*stride] = NAN;
        }
        if (ch == 0) p.bound[k] = NAN;
        return;
    }
    auto l = residual(p, ir, ip, ch, left);
    auto r = residual(p, ir, ip, ch, right);
    coefficients(p.coefficients + 2*j, stride, l.re, r.re, width*l.dre, width*r.dre);
    coefficients(p.coefficients + 2*j+1, stride, l.im, r.im, width*l.dim, width*r.dim);
    if (ch == 0) {
        const std::size_t cubic_phase = 3*(2*p.nch+1) + 2*p.nch;
        const double diff = p.proposal.poly[cubic_phase*p.proposal.nk + ip] -
                            p.reference.poly[cubic_phase*p.reference.nk + ir];
        const double middle = (l.rate + r.rate - rounded_product(3*diff, width*width))/2;
        p.bound[k] = width*fmax(fmax(fabs(l.rate), fabs(r.rate)), fabs(middle));
    }
}

// The array oracle evaluates each power and product before adding the next term.
// In particular an extra rounding in the absolute carrier can move every channel.
static MBH_DEVICE double sample_cubic(const double *y, std::size_t stride,
                                      double dx, double xx, double xxx) {
    return y[0] + rounded_product(y[stride], dx) + rounded_product(y[2*stride], xx)
                + rounded_product(y[3*stride], xxx);
}

static MBH_DEVICE void sample_signal(const MBHHermiteSignal &p, std::size_t sample) {
    const auto local = p.local[sample];
    if (local < 0 || static_cast<std::size_t>(local) >= p.nt) {
        for (std::size_t ch = 0; ch < p.nch; ++ch) p.output[ch*p.n + sample] = NAN;
        return;
    }
    const double t = p.times[local];
    // searchsorted(right) - 1, clipped to [0, nk-2], including the last anchor.
    std::size_t lo = 0, hi = p.nk-1;
    while (hi-lo > 1) {
        const auto mid = lo + (hi-lo)/2;
        if (p.knots[mid] <= t) lo = mid;
        else hi = mid;
    }
    const double dx = t - p.knots[lo], xx = dx*dx, xxx = dx*xx;
    const auto stride = (2*p.nch+1)*p.nk;
    const double *base = p.poly + lo;
    double re, im;
    if (p.carrier) {
        re = p.carrier[2*local];
        im = p.carrier[2*local+1];
    } else {
        const double phi = sample_cubic(base + 2*p.nch*p.nk, stride, dx, xx, xxx);
        re = cos(phi);
        im = -sin(phi);
    }
    for (std::size_t ch = 0; ch < p.nch; ++ch) {
        const double er = sample_cubic(base + ch*p.nk, stride, dx, xx, xxx);
        const double ei = sample_cubic(base + (ch+p.nch)*p.nk, stride, dx, xx, xxx);
        p.output[ch*p.n + sample] = rounded_product(er, re) - rounded_product(ei, im);
    }
}
} // namespace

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
static __global__ void signal_kernel(MBHHermiteSignal p) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < p.n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        sample_signal(p, i);
}
static __global__ void cells_kernel(MBHHermiteCells p) {
    for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < p.cells * p.nch; j += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        prepare_cell(p, j);
}
static __global__ void project_kernel(MBHHermiteProjection p) {
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < p.nch * p.n; index += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        project_point(p, index);
}
#endif

void mbh_hermite_signal_wrap(MBHHermiteSignal p, std::uintptr_t stream) {
    if (!p.n) return;
#ifdef __CUDACC__
    constexpr unsigned threads = 128;
    const auto blocks = 1 + (p.n - 1) / threads;
    signal_kernel<<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), threads, 0,
                    reinterpret_cast<cudaStream_t>(stream)>>>(p);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
    (void)stream;
    for (std::size_t i = 0; i < p.n; ++i) sample_signal(p, i);
#endif
}

void mbh_hermite_cells_wrap(MBHHermiteCells p, std::uintptr_t stream) {
    const std::size_t size = p.cells * p.nch;
    if (!size) return;
#ifdef __CUDACC__
    constexpr unsigned threads = 128;
    const std::size_t blocks = 1 + (size - 1) / threads;
    cells_kernel<<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), threads, 0,
                   reinterpret_cast<cudaStream_t>(stream)>>>(p);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
    (void)stream;
    for (std::size_t i=0; i<size; ++i) prepare_cell(p, i);
#endif
}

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
