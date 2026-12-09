#include "lat_reftemplate.hh"

#include <algorithm>
#include <complex>
#include <nanobind/stl/string.h>
#include <limits>
#include <stdexcept>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

namespace {
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
using Device = nb::device::cuda;
#else
using Device = nb::device::cpu;
#endif

template <class T, size_t N>
using Array = nb::ndarray<T, Device, nb::ndim<N>, nb::c_contig>;

struct Range {
    std::uintptr_t start = 0;
    size_t bytes = 0;
};

class Arguments {
public:
    Arguments() {
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
        auto cp = nb::module_::import_("cupy");
        auto cuda = cp.attr("cuda");
        array_type = cp.attr("ndarray");
        device = nb::cast<int>(cuda.attr("runtime").attr("getDevice")());
        stream = nb::cast<std::uintptr_t>(cuda.attr("get_current_stream")().attr("ptr"));
        if (!stream) stream = 1; // DLPack legacy default stream
#endif
    }

    template <class T, size_t N> Array<T,N> view(nb::handle value) {
        Array<T,N> a;
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
        if (!nb::isinstance(value, array_type) ||
            nb::cast<int>(value.attr("device").attr("id")) != device)
            throw nb::type_error("expected a CuPy array on the current device");
        auto capsule = value.attr("__dlpack__")(nb::arg("stream") = stream);
        value = capsule;
#endif
        if (!nb::try_cast(value, a, false))
            throw nb::type_error("incorrect array dtype, rank, device, writability or C-contiguity");
        size_t bytes = sizeof(T);
        constexpr size_t limit = std::numeric_limits<std::ptrdiff_t>::max();
        for (size_t i = 0; i < N; ++i) {
            const size_t n = a.shape(i);
            if (n > limit || (n && bytes > limit / n))
                throw std::overflow_error("reference correction array exceeds pointer range");
            bytes *= n;
        }
        const auto start = reinterpret_cast<std::uintptr_t>(a.data());
        if (bytes && (!start || start % alignof(T)))
            throw nb::value_error("expected aligned array storage");
        if (bytes && bytes-1 > std::numeric_limits<std::uintptr_t>::max()-start)
            throw std::overflow_error("reference correction array address range overflows");
        if constexpr (!std::is_const_v<T>) {
            output = {start, bytes};
        } else if (bytes && output.bytes &&
                   (start >= output.start ? start-output.start < output.bytes
                                          : output.start-start < bytes)) {
            throw nb::value_error("output overlaps an input array");
        }
        return a;
    }

    std::uintptr_t stream = 0;
private:
    Range output;
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::object array_type;
    int device;
#endif
};

template <class A>
bool shape(const A &a, std::initializer_list<size_t> expected) {
    return std::equal(expected.begin(), expected.end(), a.shape_ptr());
}

template <class T>
void segment(nb::handle output, nb::handle dz, nb::handle tables, nb::handle table_of_segment,
             nb::handle node_index, nb::handle band_start) {
    Arguments args;
    auto out = args.view<std::complex<double>,4>(output);
    auto z = args.view<const std::complex<double>,4>(dz);
    auto tab = args.view<const std::complex<T>,5>(tables);
    auto map = args.view<const std::int64_t,1>(table_of_segment);
    auto node = args.view<const std::int64_t,2>(node_index);
    auto band = args.view<const std::int64_t,2>(band_start);
    const auto r = out.shape(0), h = out.shape(1), nt = out.shape(2), nf = out.shape(3);
    const auto c = z.shape(1), k = z.shape(3), s = tab.shape(0), ht = tab.shape(2);
    if (!shape(z,{r,c,h,k}) || tab.shape(1) != c || (ht != 1 && ht != h) || tab.shape(3) != 3 ||
        !shape(map,{nt}) || !shape(node,{s,3}) || !shape(band,{s,c}))
        throw nb::value_error("inconsistent segment table shapes");
    nb::gil_scoped_release release;
    segment_tables_wrap<T>({reinterpret_cast<double*>(out.data()),
        reinterpret_cast<const double*>(z.data()), reinterpret_cast<const T*>(tab.data()),
        map.data(), node.data(), band.data(), r,h,nt,nf,c,k,s,ht,tab.shape(4)}, args.stream);
}

template <class T>
void dense(nb::handle output, nb::handle coeff, nb::handle factor, nb::handle begin,
           nb::handle spline_id, nb::handle interval, nb::handle offset) {
    Arguments args;
    auto out = args.view<T,3>(output);
    auto a = args.view<const std::complex<T>,3>(coeff);
    auto f = args.view<const std::complex<T>,3>(factor);
    auto b = args.view<const std::int64_t,1>(begin);
    auto id = args.view<const std::int64_t,2>(spline_id);
    auto cell = args.view<const std::int64_t,2>(interval);
    auto u = args.view<const T,2>(offset);
    const auto r = out.shape(0), h = out.shape(1), m = out.shape(2);
    const auto c = id.shape(0), l = a.shape(2), s = cell.shape(0);
    // The full nonempty (C,H) int64 storage has already passed the byte-range check.
    if (!shape(id,{c,h}) || !shape(a,{r,4,l}) || !shape(f,{c,h,m}) || !shape(b,{c*h+1}) ||
        !shape(cell,{s,m}) || !shape(u,{s,m}))
        throw nb::value_error("inconsistent dense reconstruction shapes");
    nb::gil_scoped_release release;
    dense_reconstruct_wrap<T>({out.data(), reinterpret_cast<const T*>(a.data()),
        reinterpret_cast<const T*>(f.data()), b.data(), id.data(), cell.data(), u.data(),
        r,h,m,c,l,s}, args.stream);
}

void emri_nodes(nb::handle output, nb::handle times, nb::handle grid,
                nb::tuple amp, nb::tuple res, nb::handle owner, nb::handle begin,
                nb::handle knots, nb::handle phases, nb::handle mkn) {
    Arguments args;
    auto out = args.view<double,3>(output);
    auto t = args.view<const double,1>(times);
    auto x = args.view<const double,2>(grid);
    auto id = args.view<const std::int64_t,1>(owner);
    auto b = args.view<const std::int64_t,1>(begin);
    auto tk = args.view<const double,1>(knots);
    auto phase = args.view<const double,3>(phases);
    auto mode = args.view<const double,2>(mkn);
    const auto s = out.shape(0), fields = out.shape(1), m = out.shape(2);
    const auto h = fields/2, n = x.shape(1), length = tk.shape(0);
    if (fields % 2 != 1 || n < 2 || !b.shape(0) || b.shape(0)-1 > length ||
        !shape(t,{m}) || !shape(x,{s,n}) || !shape(id,{s}) || !shape(mode,{s,3}) ||
        !shape(phase,{length-(b.shape(0)-1),3,8}) || amp.size() != 4 || res.size() != 4)
        throw nb::value_error("inconsistent EMRI node shapes");
    Array<const double,3> a[4], r[4];
    EMRINodes p = {out.data(), t.data(), x.data(), {}, {}, id.data(), b.data(),
                   tk.data(), phase.data(), mode.data(), s,h,m,n,b.shape(0)-1,length};
    for (size_t j=0; j<4; ++j) {
        a[j] = args.view<const double,3>(amp[j]);
        r[j] = args.view<const double,3>(res[j]);
        if (!shape(a[j],{s,h,n}) || !shape(r[j],{s,h,n}))
            throw nb::value_error("inconsistent EMRI response spline shapes");
        p.amp[j] = a[j].data();
        p.res[j] = r[j].data();
    }
    nb::gil_scoped_release release;
    emri_nodes_wrap(p, args.stream);
}

bool has_dtype(nb::handle value, const char* name) {
    if (!nb::hasattr(value,"dtype")) throw nb::type_error("expected an array");
    return nb::cast<std::string>(value.attr("dtype").attr("name")) == name;
}
} // namespace

void reftemplate_part(nb::module_ &m) {
    m.def("reftemplate_emri_nodes", &emri_nodes, nb::arg("output"), nb::arg("times"),
          nb::arg("grid"), nb::arg("amp"), nb::arg("residual"), nb::arg("owner"),
          nb::arg("begin"), nb::arg("knots"), nb::arg("phases"), nb::arg("mkn"));
    m.def("reftemplate_segment_tables", [](nb::handle out, nb::handle dz, nb::handle tables,
        nb::handle table_of_segment, nb::handle node_index, nb::handle band_start) {
        auto call = has_dtype(tables, "complex64") ? segment<float> : segment<double>;
        call(out,dz,tables,table_of_segment,node_index,band_start);
    }, nb::arg("output"), nb::arg("dz"), nb::arg("tables"), nb::arg("table_of_segment"),
       nb::arg("node_index"), nb::arg("band_start"));
    m.def("reftemplate_dense_reconstruct", [](nb::handle out, nb::handle coeff, nb::handle factor,
        nb::handle begin, nb::handle spline_id, nb::handle interval, nb::handle offset) {
        auto call = has_dtype(out, "float32") ? dense<float> : dense<double>;
        call(out,coeff,factor,begin,spline_id,interval,offset);
    }, nb::arg("output"), nb::arg("coeff"), nb::arg("factor"), nb::arg("begin"),
       nb::arg("spline_id"), nb::arg("interval"), nb::arg("offset"));
}
