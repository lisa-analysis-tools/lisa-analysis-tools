#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace lisatools_native {
namespace nb = nanobind;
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
        const Range range{start, bytes};
        for (const auto &out : outputs) reject_overlap(range, out);
        if constexpr (!std::is_const_v<T>) {
            for (const auto &in : inputs) reject_overlap(range, in);
            outputs.push_back(range);
        } else {
            inputs.push_back(range);
        }
        owners.emplace_back(a);
        return a;
    }

    std::uintptr_t stream = 0;
private:
    static void reject_overlap(Range a, Range b) {
        if (a.bytes && b.bytes && (a.start >= b.start ? a.start-b.start < b.bytes
                                                      : b.start-a.start < a.bytes))
            throw nb::value_error("output overlaps another buffer");
    }
    std::vector<Range> inputs, outputs;
    std::vector<nb::ndarray<nb::ro>> owners;
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::object array_type;
    int device;
#endif
};

template <class A>
bool shape(const A &a, std::initializer_list<size_t> expected) {
    return std::equal(expected.begin(), expected.end(), a.shape_ptr());
}
} // namespace lisatools_native
