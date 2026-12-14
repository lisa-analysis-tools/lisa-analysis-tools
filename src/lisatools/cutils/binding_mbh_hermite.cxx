#include <complex>
#include <limits>
#include <stdexcept>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include "lat_mbh_hermite.hh"
#include "binding_native_arrays.hpp"

namespace nb = nanobind;

namespace {
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
using Device = nb::device::cuda;
#else
using Device = nb::device::cpu;
#endif

template <typename T, size_t Rank>
using Array = nb::ndarray<T, Device, nb::ndim<Rank>, nb::c_contig>;
using Output = Array<double, 2>;
using Coeff = Array<const std::complex<double>, 2>;
using Cells = Array<const std::int32_t, 1>;
using Samples = Array<const double, 1>;
using Phasor = Array<const std::complex<double>, 1>;

struct Range {
    std::uintptr_t start;
    std::size_t bytes;
};

// Validate the full byte extent before multiplying any strides or computing ranges.
template <typename A>
Range checked_range(const A &array) {
    std::size_t bytes = sizeof(typename A::Scalar);
    constexpr auto max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
    for (size_t i = 0; i < array.ndim(); ++i) {
        const size_t extent = array.shape(i);
        if (extent && bytes > static_cast<size_t>(max_bytes) / extent)
            throw std::overflow_error("mbh_hermite_project: array byte size overflows");
        bytes *= extent;
    }
    const auto start = reinterpret_cast<std::uintptr_t>(array.data());
    if (bytes && (!start || start % alignof(typename A::Scalar)))
        throw std::invalid_argument("mbh_hermite_project: expected aligned array data");
    if (bytes && bytes - 1 > std::numeric_limits<std::uintptr_t>::max() - start)
        throw std::overflow_error("mbh_hermite_project: array address range overflows");
    return {start, bytes};
}

void project(Output output, Coeff a, Coeff b, Coeff d0, Coeff z0, Cells cell,
             Samples u, Phasor phasor, std::uintptr_t stream) {
    const auto nch = a.shape(0), ncell = a.shape(1), n = cell.shape(0);
    if (ncell && ncell - 1 > static_cast<size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::overflow_error("mbh_hermite_project: cell count exceeds the int32 index range");
    for (const Coeff *coeff : {&b, &d0, &z0})
        if (coeff->shape(0) != nch || coeff->shape(1) != ncell)
            throw std::invalid_argument("mbh_hermite_project: coefficient shapes differ");
    if (output.shape(0) != nch || output.shape(1) != n || u.shape(0) != n || phasor.shape(0) != n)
        throw std::invalid_argument("mbh_hermite_project: inconsistent output or sample shapes");

    const Range dst = checked_range(output);
    for (Range src : {checked_range(a), checked_range(b), checked_range(d0), checked_range(z0),
                      checked_range(cell), checked_range(u), checked_range(phasor)}) {
        if (src.bytes && dst.bytes &&
            (dst.start >= src.start ? dst.start - src.start < src.bytes
                                    : src.start - dst.start < dst.bytes))
            throw std::invalid_argument("mbh_hermite_project: output overlaps an input");
    }
    nb::gil_scoped_release release;
    mbh_hermite_project_wrap({output.data(), reinterpret_cast<const double *>(a.data()),
                              reinterpret_cast<const double *>(b.data()),
                              reinterpret_cast<const double *>(d0.data()),
                              reinterpret_cast<const double *>(z0.data()), cell.data(), u.data(),
                              reinterpret_cast<const double *>(phasor.data()), nch, ncell, n},
                             stream);
}

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
// Request DLPack views on the consumer's stream. Implicit ndarray conversion
// would request DLPack's default stream before the kernel's stream is known.
template <typename A>
A on_stream(nb::handle value, nb::handle array_type, int device, std::uintptr_t stream) {
    if (!nb::isinstance(value, array_type))
        throw nb::type_error("mbh_hermite_project: expected CuPy arrays");
    if (nb::cast<int>(value.attr("device").attr("id")) != device)
        throw nb::value_error("mbh_hermite_project: expected all arrays on the current CUDA device");
    nb::object capsule = value.attr("__dlpack__")(nb::arg("stream") = stream);
    A result;
    if (!nb::try_cast(capsule, result, false))
        throw nb::type_error("mbh_hermite_project: incorrect dtype, rank or C-contiguity");
    return result;
}

void binding(nb::handle output, nb::handle a, nb::handle b, nb::handle d0, nb::handle z0,
             nb::handle cell, nb::handle u, nb::handle phasor) {
    nb::module_ cupy = nb::module_::import_("cupy");
    nb::object cuda = cupy.attr("cuda"), array_type = cupy.attr("ndarray");
    const int device = nb::cast<int>(cuda.attr("runtime").attr("getDevice")());
    const auto ptr = nb::cast<std::uintptr_t>(cuda.attr("get_current_stream")().attr("ptr"));
    // DLPack uses 1 for the legacy null stream and 2 for the per-thread default.
    const std::uintptr_t stream = ptr ? ptr : 1;
    project(on_stream<Output>(output, array_type, device, stream),
            on_stream<Coeff>(a, array_type, device, stream),
            on_stream<Coeff>(b, array_type, device, stream),
            on_stream<Coeff>(d0, array_type, device, stream),
            on_stream<Coeff>(z0, array_type, device, stream),
            on_stream<Cells>(cell, array_type, device, stream),
            on_stream<Samples>(u, array_type, device, stream),
            on_stream<Phasor>(phasor, array_type, device, stream), stream);
}
#else
void binding(Output out, Coeff a, Coeff b, Coeff d0, Coeff z0, Cells cell, Samples u, Phasor phasor) {
    project(out, a, b, d0, z0, cell, u, phasor, 0);
}
#endif
void prepare(nb::handle coefficients, nb::handle bounds, nb::handle ref_x, nb::handle ref_poly,
             nb::handle ref_i, nb::handle prop_x, nb::handle prop_poly, nb::handle prop_i,
             nb::handle t_left, nb::handle t_right) {
    lisatools_native::Arguments args;
    auto out = args.view<std::complex<double>,3>(coefficients);
    auto bound = args.view<double,1>(bounds);
    auto left = args.view<const double,1>(t_left);
    auto right = args.view<const double,1>(t_right);
    const auto nch = out.shape(1), ncell = left.shape(0);
    if (!nch || !lisatools_native::shape(out,{4,nch,ncell}) ||
        bound.shape(0) != ncell || right.shape(0) != ncell)
        throw nb::value_error("inconsistent Hermite cell output or time shapes");
    auto fit = [&](nb::handle x, nb::handle poly, nb::handle index) {
        auto knots = args.view<const double,1>(x);
        auto cubics = args.view<const double,3>(poly);
        auto ids = args.view<const std::int64_t,1>(index);
        const auto nk = knots.shape(0);
        if (nk < 2 || !lisatools_native::shape(cubics,{4,2*nch+1,nk}) || ids.shape(0) != ncell)
            throw nb::value_error("inconsistent Hermite cubic or interval shapes");
        return MBHHermiteFit{knots.data(),cubics.data(),ids.data(),nk};
    };
    auto ref = fit(ref_x, ref_poly, ref_i);
    auto prop = fit(prop_x, prop_poly, prop_i);
    nb::gil_scoped_release release;
    mbh_hermite_cells_wrap({ref, prop, left.data(), right.data(),
                            reinterpret_cast<double *>(out.data()), bound.data(), nch, ncell},
                           args.stream);
}

void evaluate_signal(nb::handle output, nb::handle knots, nb::handle coefficients,
            nb::handle clock, nb::handle local, nb::handle carrier) {
    lisatools_native::Arguments args;
    auto out = args.view<double, 2>(output);
    auto x = args.view<const double, 1>(knots);
    auto poly = args.view<const double, 3>(coefficients);
    auto times = args.view<const double, 1>(clock);
    auto indices = args.view<const std::int64_t, 1>(local);
    const auto nch = out.shape(0), n = indices.shape(0), nk = x.shape(0), nt = times.shape(0);
    if (!nch || nk < 2 || out.shape(1) != n ||
        !lisatools_native::shape(poly, {4, 2*nch+1, nk}))
        throw nb::value_error("inconsistent Hermite signal output, cubic or sample shapes");
    const double *cached = nullptr;
    if (!carrier.is_none()) {
        auto phase = args.view<const std::complex<double>, 1>(carrier);
        if (phase.shape(0) != nt)
            throw nb::value_error("Hermite signal carrier must match the sample clock");
        cached = reinterpret_cast<const double *>(phase.data());
    }
    nb::gil_scoped_release release;
    mbh_hermite_signal_wrap({out.data(), x.data(), poly.data(), times.data(), indices.data(),
                             cached, nch, n, nk, nt}, args.stream);
}
} // namespace

void mbh_hermite_part(nb::module_ &m) {
    m.def("mbh_hermite_signal", &evaluate_signal, nb::arg("output"), nb::arg("knots"),
          nb::arg("coefficients"), nb::arg("times"), nb::arg("local"), nb::arg("carrier").none(),
          "Sample one mode on its detector clock. Use a cached carrier or pass None. "
          "Out-of-range local indices write NaN. CUDA uses the current CuPy stream.");
    m.def("mbh_hermite_cells", &prepare,
          "Build normalized complex Hermite coefficients and phase bounds on occupied "
          "shared cells, using the supplied one-sided native intervals. "
          "CUDA enqueues on the current CuPy stream.");
    m.def("mbh_hermite_project", &binding,
          nb::arg("output").noconvert(), nb::arg("a").noconvert(), nb::arg("b").noconvert(),
          nb::arg("d0").noconvert(), nb::arg("z0").noconvert(), nb::arg("cell").noconvert(),
          nb::arg("u").noconvert(), nb::arg("phasor").noconvert(),
          "Overwrite output[ch,i] with Re[(((a*u+b)*u+d0)*u+z0)*phasor] at cell[i]. "
          "C-contiguous complex128 coefficients (nch,ncell), int32 cell IDs, float64 u and "
          "complex128 unit phasors (n,), disjoint writable float64 output (nch,n). "
          "An out-of-range cell writes NaN to every channel of that sample. CUDA enqueues on "
          "the current CuPy stream. Keep buffers alive and order other streams until completion.");
}
