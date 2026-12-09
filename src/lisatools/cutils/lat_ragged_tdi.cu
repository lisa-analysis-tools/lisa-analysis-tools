#include "lat_ragged_tdi.hh"
#include "lat_tdi_on_the_fly.hh"
#include "Interpolate.hh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace {
// Keep the launch arguments below the 4 KiB CUDA parameter limit on older devices.
constexpr int packet_size = 8;
struct Packet {
    RaggedTDIGroup group[packet_size];
    int count;
};
static_assert(sizeof(Packet)+sizeof(Orbits)+sizeof(TDIConfig) < 4000);
static_assert(sizeof(cmplx) == 2*sizeof(double));

class RowWave : public LISATDIonTheFly {
public:
    CUDA_DEVICE RowWave(Orbits *o, TDIConfig *cfg, const RaggedTDIGroup &g, int row)
        : LISATDIonTheFly(o,cfg,0,1,2,3), g(g), base(std::size_t(row)*g.k) {}

    CUDA_DEVICE double get_amp(double t, double*, int) override { return eval(t, g.amp); }
    CUDA_DEVICE double get_phase(double t, double*, int) override { return eval(t, g.phase); }

private:
    const RaggedTDIGroup &g;
    std::size_t base;

    CUDA_DEVICE double eval(double t, const double *const *coeff) {
        const double *x = g.x+base;
        int cell = 0;
        if (g.spacing == CUBIC_SPLINE_GENERAL_SPACING) {
            if (!(t >= x[0] && t <= x[g.k-1])) return NAN;
            // Each binary searches its real fitted grid, including its final knot.
            int hi = g.k;
            while (hi-cell > 1) {
                const int mid = cell+(hi-cell)/2;
                if (x[mid] <= t) cell = mid;
                else hi = mid;
            }
        } else {
            const double index = g.spacing == CUBIC_SPLINE_LINEAR_SPACING
                ? (t-x[0])/(x[1]-x[0])
                : (log10(t)-log10(x[0]))/(log10(x[1])-log10(x[0]));
            if (!(index > -1 && index < g.k)) return NAN;
            cell = static_cast<int>(index);
        }
        const std::size_t i = base+cell;
        CubicSplineSegment segment(x[cell], coeff[0][i], coeff[1][i], coeff[2][i], coeff[3][i],
                                   g.spacing);
        return segment.eval(t);
    }
};

CUDA_DEVICE void run_row(Orbits *o, TDIConfig *cfg, const RaggedTDIGroup &g, int row) {
    RowWave wave(o,cfg,g,row);
    const int n = g.q;
    const auto offset = std::size_t(row)*n;
    double *out = g.out + 7*offset;
    cmplx *raw = g.work + 5*offset;
    void *scratch = raw + 3*std::size_t(n);
    wave.N_store = n;
    // The production response reads the query clock and sky without modifying them.
    wave.get_tdi(scratch, 21*n, raw, out, out+3*n, out+6*n,
                 const_cast<double*>(g.sky+4*std::size_t(row)),
                 const_cast<double*>(g.time+offset), n, 0, 3);
}

#ifdef __CUDACC__
__global__ void ragged_kernel(Orbits orbits, TDIConfig config, Packet packet) {
    std::size_t row = blockIdx.x;
    for (int g=0; g<packet.count; ++g) {
        if (row < static_cast<std::size_t>(packet.group[g].rows)) {
            run_row(&orbits, &config, packet.group[g], static_cast<int>(row));
            return;
        }
        row -= packet.group[g].rows;
    }
}
#endif
} // namespace

void ragged_tdi_wrap(Orbits *orbits, TDIConfig *config, const RaggedTDIGroup *groups,
                     std::size_t count, std::uintptr_t stream) {
    if (config->num_channels != 3) throw std::invalid_argument("ragged TDI requires three channels");
#ifdef __CUDACC__
    while (count) {
        Packet packet{};
        packet.count = static_cast<int>(std::min(count,std::size_t(packet_size)));
        std::size_t rows = 0;
        for (int i=0; i<packet.count; ++i) {
            packet.group[i] = groups[i];
            rows += groups[i].rows;
        }
        if (rows > 2147483647u) throw std::overflow_error("too many ragged TDI rows");
        if (rows) {
            ragged_kernel<<<static_cast<unsigned>(rows),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(
                *orbits,*config,packet);
            const auto e = cudaGetLastError();
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        count -= packet.count;
        groups += packet.count;
    }
#else
    (void)stream;
    for (std::size_t i=0; i<count; ++i)
        for (int r=0; r<groups[i].rows; ++r) run_row(orbits,config,groups[i],r);
#endif
}
