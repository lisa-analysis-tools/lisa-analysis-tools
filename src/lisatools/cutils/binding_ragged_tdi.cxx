#include "binding_flr.hpp"
#include "binding_native_arrays.hpp"
#include "lat_ragged_tdi.hh"

namespace {
using namespace lisatools_native;

void run(OrbitsWrap &orbits, TDIConfigWrap &config, nb::tuple groups) {
    // All producer arrays remain strongly owned by the input tuple through enqueue.
    // The CUDA caller must keep or order their storage until completion.
    Arguments args;
    std::vector<RaggedTDIGroup> plan;
    plan.reserve(groups.size());
    for (nb::handle item : groups) {
        auto tup = nb::cast<nb::tuple>(item);
        if (tup.size() != 8) throw nb::value_error("invalid ragged TDI group");
        auto out = args.view<double,3>(tup[0]);
        auto work = args.view<std::complex<double>,3>(tup[1]);
        auto time = args.view<const double,2>(tup[2]);
        auto sky = args.view<const double,2>(tup[3]);
        auto x = args.view<const double,2>(tup[4]);
        auto amp = nb::cast<nb::tuple>(tup[5]), phase = nb::cast<nb::tuple>(tup[6]);
        const int spacing = nb::cast<int>(tup[7]);
        const auto rows = x.shape(0), knots = x.shape(1), n = time.shape(1);
        constexpr auto max_int = std::numeric_limits<int>::max();
        if (rows > max_int || knots > max_int || n > max_int/21)
            throw std::overflow_error("ragged TDI dimensions exceed the response index range");
        if (knots < 2 || n < 2 || amp.size() != 4 || phase.size() != 4 ||
            !shape(time,{rows,n}) || !shape(sky,{rows,4}) ||
            !shape(out,{rows,7,n}) || !shape(work,{rows,5,n}) ||
            (spacing != CUBIC_SPLINE_GENERAL_SPACING && spacing != CUBIC_SPLINE_LINEAR_SPACING
             && spacing != CUBIC_SPLINE_LOG10_SPACING))
            throw nb::value_error("inconsistent ragged TDI shapes or spacing");
        RaggedTDIGroup group{out.data(), reinterpret_cast<cmplx*>(work.data()),
            time.data(), sky.data(), x.data(), {}, {}, int(rows), int(n), int(knots), spacing};
        for (size_t j=0; j<4; ++j) {
            auto a = args.view<const double,2>(amp[j]);
            auto p = args.view<const double,2>(phase[j]);
            if (!shape(a,{rows,knots}) || !shape(p,{rows,knots}))
                throw nb::value_error("inconsistent ragged TDI coefficient shapes");
            group.amp[j] = a.data();
            group.phase[j] = p.data();
        }
        plan.push_back(group);
    }
    nb::gil_scoped_release release;
    ragged_tdi_wrap(orbits.orbits, config.tdi_config, plan.data(), plan.size(), args.stream);
}
} // namespace

void ragged_tdi_part(nb::module_ &m) {
    m.def("mbh_ragged_tdi", &run, nb::arg("orbits"), nb::arg("config"), nb::arg("groups"),
          "Run three-channel delayed TDI from grouped, already-fitted cubic splines. "
          "Each group uses its own true input and query lengths. CUDA enqueues on "
          "the current CuPy stream. Order the producer and retain input/output storage "
          "and the orbit/configuration owners until the response completes.");
}
