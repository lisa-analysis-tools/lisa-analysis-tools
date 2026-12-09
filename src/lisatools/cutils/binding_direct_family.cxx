#include "binding_native_arrays.hpp"
#include "lat_direct_family.hh"

#include <complex>

namespace nb = nanobind;

namespace {
void family_track(nb::handle sums, nb::handle knots, nb::handle envelope, nb::handle phase,
                  nb::handle members, nb::handle conjugate, nb::handle family, nb::handle times,
                  nb::handle het, size_t start, size_t stop) {
    using namespace lisatools_native;
    Arguments args;
    auto out = args.view<double, 3>(sums);
    auto x = args.view<const double, 2>(knots);
    auto c = args.view<const std::complex<double>, 4>(envelope);
    auto phi = args.view<const double, 3>(phase);
    auto m = args.view<const std::int64_t, 2>(members);
    auto conj = args.view<const bool, 1>(conjugate);
    auto f = args.view<const std::int64_t, 1>(family);
    auto t = args.view<const double, 1>(times);
    const auto p = out.shape(0), q = out.shape(1), h = out.shape(2);
    const auto k = x.shape(0), n = x.shape(1), width = m.shape(1);
    if ((p != 1 && p != 2) || n < 2 || !shape(c, {k,h,n,4}) ||
        !shape(phi, {k,n,4}) || !shape(conj, {k}) || !shape(f, {q}) || !shape(t, {q}))
        throw nb::value_error("inconsistent direct family track shapes");
    if (start > stop || stop > width)
        throw nb::value_error("member slot range exceeds the family width");
    const double* angle = nullptr;
    if (!het.is_none()) {
        auto a = args.view<const double, 1>(het);
        if (!shape(a, {q})) throw nb::value_error("expected one heterodyne angle per query");
        angle = a.data();
    }
    nb::gil_scoped_release release;
    lisatools_direct::accumulate({out.data(), x.data(), reinterpret_cast<const double*>(c.data()),
        phi.data(), m.data(), conj.data(), f.data(), t.data(), angle, p, q, h, k, n,
        m.shape(0), width, start, stop}, args.stream);
}
}  // namespace

void direct_family_part(nb::module_& m) {
    m.def("mbh_direct_family_track", &family_track, nb::arg("sums"), nb::arg("knots"),
          nb::arg("envelope"), nb::arg("phase"), nb::arg("members"), nb::arg("conjugate"),
          nb::arg("family"), nb::arg("times"), nb::arg("het").none(), nb::arg("start"),
          nb::arg("stop"),
          "Add ordered member slots [start, stop) to the supplied family sample carry. "
          "Invalid family or component IDs produce NaN in the affected query.");
}
