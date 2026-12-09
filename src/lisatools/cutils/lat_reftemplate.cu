#include "lat_reftemplate.hh"
#include <cmath>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>
#define RT_DEVICE __device__
#else
#define RT_DEVICE
#endif

namespace {
using std::size_t;

template <class T> struct Pair { T re, im; };

template <class T>
RT_DEVICE Pair<T> multiply(Pair<T> q, const T *m) {
    return {q.re*m[0] - q.im*m[1], q.re*m[1] + q.im*m[0]};
}

// One block owns a row/channel/segment. A lane owns the same residue of bins
// throughout the component loop, even when overlapping bands have different starts.
template <class T>
RT_DEVICE void segment_tile(const SegmentCorrection<T>& p, size_t tile, size_t lane, size_t lanes) {
    const size_t t = tile % p.nt, h = tile / p.nt % p.channels, r = tile / p.nt / p.channels;
    const auto s = p.segment[t];
    bool valid = s == -1 || (s >= 0 && static_cast<size_t>(s) < p.count);
    if (valid && s >= 0) {
        for (size_t j = 0; j < 3; ++j) {
            const auto k = p.nodes[3*static_cast<size_t>(s)+j];
            valid &= k >= 0 && static_cast<size_t>(k) < p.knots;
        }
    }
    double *out = p.out + 2*tile*p.nf;
    for (size_t f = lane; f < p.nf; f += lanes)
        out[2*f] = out[2*f+1] = valid ? 0.0 : NAN;
    if (!valid || s == -1) return;

    const size_t table = static_cast<size_t>(s);
    for (size_t c = 0; c < p.components; ++c) {
        const auto lo = p.band[table*p.components+c];
        if (lo <= -static_cast<std::int64_t>(p.width) || lo >= static_cast<std::int64_t>(p.nf))
            continue;
        const size_t start = lo > 0 ? static_cast<size_t>(lo) : 0;
        const size_t skip = lo < 0 ? static_cast<size_t>(-lo) : 0;
        const size_t width = p.width-skip < p.nf-start ? p.width-skip : p.nf-start;
        const size_t first = (lane + lanes - start % lanes) % lanes;
        if (first >= width) continue;
        const double *dz = p.dz + 2*((r*p.components+c)*p.channels+h)*p.knots;
        const auto *node = p.nodes + 3*table;
        Pair<T> q[3];
        const double *left = dz + 2*node[0], *mid = dz + 2*node[1], *right = dz + 2*node[2];
        q[0] = {T(0.5*mid[0]), T(0.5*mid[1])};
        q[1] = {T(0.25*(right[0]-left[0])), T(0.25*(right[1]-left[1]))};
        q[2] = {T(0.25*(right[0]+left[0]-2*mid[0])), T(0.25*(right[1]+left[1]-2*mid[1]))};
        const size_t htab = p.table_channels == 1 ? 0 : h;
        const T *m = p.tables + 2*((table*p.components+c)*p.table_channels+htab)*3*p.width;
        for (size_t j = first; j < width; j += lanes) {
            const T *col = m + 2*(skip+j);
            const auto v0 = multiply(q[0], col);
            const auto v1 = multiply(q[1], col + 2*p.width);
            const auto v2 = multiply(q[2], col + 4*p.width);
            out[2*(start+j)] += (v0.re + v1.re) + v2.re;
            out[2*(start+j)+1] += (v0.im + v1.im) + v2.im;
        }
    }
}

// One writer per sample/channel; component order matches the array oracle.
template <class T>
RT_DEVICE void dense_point(const DenseCorrection<T>& p, size_t i) {
    const size_t m = i % p.samples, h = i / p.samples % p.channels, r = i / p.samples / p.channels;
    T sum = 0;
    for (size_t c = 0; c < p.components; ++c) {
        const size_t term = c*p.channels+h;
        const auto s = p.spline_id[term], lo = p.begin[term], hi = p.begin[term+1];
        if (s < 0 || static_cast<size_t>(s) >= p.grids || lo < 0 || hi <= lo ||
            static_cast<size_t>(hi) > p.intervals) { sum = NAN; break; }
        const size_t index = static_cast<size_t>(s)*p.samples+m;
        const auto k = p.interval[index];
        if (k < 0 || k >= hi-lo) { sum = NAN; break; }
        const T u = p.offset[index];
        const T *v = p.coeff + 2*(4*r*p.intervals + static_cast<size_t>(lo+k));
        T re = v[0], im = v[1];
        for (int j = 1; j < 4; ++j) {
            v += 2*p.intervals;
            re = re*u + v[0];
            im = im*u + v[1];
        }
        const T *f = p.factor + 2*(term*p.samples+m);
        sum += re*f[0] - im*f[1];
    }
    p.out[i] = sum;
}

#ifdef __CUDACC__
template <class T> __global__ void segment_kernel(SegmentCorrection<T> p, size_t n) {
    for (size_t tile = blockIdx.x; tile < n; tile += gridDim.x)
        segment_tile(p, tile, threadIdx.x, blockDim.x);
}

template <class T> __global__ void dense_kernel(DenseCorrection<T> p, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x)
        dense_point(p, i);
}

unsigned blocks(size_t n) { return static_cast<unsigned>(n > 65535 ? 65535 : n); }
void check_launch() {
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
#endif
} // namespace

template <class T> void segment_tables_wrap(SegmentCorrection<T> p, std::uintptr_t stream) {
    if (!p.rows || !p.channels || !p.nt || !p.nf) return;
    const size_t n = p.rows*p.channels*p.nt;
#ifdef __CUDACC__
    segment_kernel<<<blocks(n), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p, n);
    check_launch();
#else
    (void)stream;
    for (size_t i = 0; i < n; ++i) segment_tile(p, i, 0, 1);
#endif
}

template <class T> void dense_reconstruct_wrap(DenseCorrection<T> p, std::uintptr_t stream) {
    if (!p.rows || !p.channels || !p.samples) return;
    const size_t n = p.rows*p.channels*p.samples;
#ifdef __CUDACC__
    dense_kernel<<<blocks(1+(n-1)/256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p, n);
    check_launch();
#else
    (void)stream;
    for (size_t i = 0; i < n; ++i) dense_point(p, i);
#endif
}

template void segment_tables_wrap(SegmentCorrection<float>, std::uintptr_t);
template void segment_tables_wrap(SegmentCorrection<double>, std::uintptr_t);
template void dense_reconstruct_wrap(DenseCorrection<float>, std::uintptr_t);
template void dense_reconstruct_wrap(DenseCorrection<double>, std::uintptr_t);


namespace {
// Right-open intervals with the final knot evaluated in the last interval.
RT_DEVICE size_t interval_at(const double *x, size_t n, double t) {
    size_t lo = 0, hi = n-1;
    while (hi-lo > 1) {
        const size_t mid = lo + (hi-lo)/2;
        if (x[mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

RT_DEVICE double clip_time(double t, const double *x, size_t n) {
    return t < x[0] ? x[0] : (t > x[n-1] ? x[n-1] : t);
}

RT_DEVICE void emri_node(const EMRINodes &p, size_t i) {
    const size_t s = i/p.samples, j = i%p.samples, n = p.response_knots;
    const auto owner = p.owner[s];
    const size_t fields = 2*p.channels+1;
    double *out = p.out + s*fields*p.samples+j;
    bool valid = owner >= 0 && static_cast<size_t>(owner) < p.templates;
    size_t first = 0, count = 0;
    if (valid) {
        const auto lo = p.begin[owner], hi = p.begin[owner+1];
        // At least two knots per template. The first coefficient of this
        // trajectory is at lo-owner (one fewer interval per preceding row).
        valid = lo >= owner && hi >= lo && hi-lo >= 2 &&
                static_cast<size_t>(hi) <= p.trajectory_knots &&
                static_cast<size_t>(hi-owner-1) <= p.trajectory_knots-p.templates;
        if (valid) { first = size_t(lo); count = size_t(hi-lo); }
    }
    if (!valid) {
        for (size_t k = 0; k < fields; ++k) out[k*p.samples] = NAN;
        return;
    }
    const double *x = p.x + s*n;
    const double t = clip_time(p.time[j], x, n);
    const size_t cell = interval_at(x, n, t);
    const double dx = t-x[cell], dx2 = dx*dx, dx3 = dx2*dx;
    for (size_t h = 0; h < p.channels; ++h) {
        const size_t k = (s*p.channels+h)*n+cell;
        out[h*p.samples] = p.amp[0][k]+p.amp[1][k]*dx+p.amp[2][k]*dx2+p.amp[3][k]*dx3;
        out[(p.channels+h)*p.samples] = p.res[0][k]+p.res[1][k]*dx+p.res[2][k]*dx2+p.res[3][k]*dx3;
    }
    const double *tk = p.knots + first;
    const double tc = clip_time(t, tk, count);
    const size_t k = interval_at(tk, count, tc);
    const double u = (tc-tk[k])/(tk[k+1]-tk[k]), v = 1-u;
    const double *c = p.phases + (first-size_t(owner)+k)*24;
    double phase = 0;
    for (size_t a = 0; a < 3; ++a, c += 8) {
        double value = c[7];
        for (int l = 6; l >= 0; --l) value = c[l] + (l % 2 == 0 ? u : v)*value;
        phase += p.mkn[3*s+a]*value;
    }
    out[2*p.channels*p.samples] = phase;
}

#ifdef __CUDACC__
__global__ void emri_nodes_kernel(EMRINodes p, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<n; i+=size_t(gridDim.x)*blockDim.x)
        emri_node(p,i);
}
#endif
} // namespace

void emri_nodes_wrap(EMRINodes p, std::uintptr_t stream) {
    const size_t n = p.harmonics*p.samples;
    if (!n) return;
#ifdef __CUDACC__
    emri_nodes_kernel<<<blocks(1+(n-1)/256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p,n);
    check_launch();
#else
    (void)stream;
    for (size_t i = 0; i<n; ++i) emri_node(p,i);
#endif
}
