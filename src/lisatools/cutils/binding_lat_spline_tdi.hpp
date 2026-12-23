#ifndef __BINDING_LAT_SPLINE_TDI_HPP__
#define __BINDING_LAT_SPLINE_TDI_HPP__

// pybind11 wrappers for the LAT-owned LISATDIonTheFly subclasses:
//   LISATDIonTheFlyWrap     -- base holder for OrbitsWrap + TDIConfigWrap
//                              (used as a common base for all source-class
//                              TDIonTheFly wrappers)
//   TDSplineTDIWaveformWrap -- pybind11 holder for TDSplineTDIWaveform
//   FDSplineTDIWaveformWrap -- pybind11 holder for FDSplineTDIWaveform
//
// Phase 3L.6 (2026-06-03): moved from
//   lisa-on-gpu/src/fastlisaresponse/cutils/binding_tof.hpp:45-105
// to LISAanalysistools. The pybind11 registrations live in LAT's
// binding_flr.cxx (response_part(m)) so the single-registrant rule
// owns these classes.
//
// GBTDIonTheFlyWrap and SOBBHTDIonTheFlyWrap (still in lisa-on-gpu)
// inherit from LISATDIonTheFlyWrap via the LAT include; that's the
// same pattern the underlying GBTDIonTheFly / SOBBHTDIonTheFly use to
// inherit from the LAT-owned LISATDIonTheFly base.

#include "binding_flr.hpp"     // ReturnPointerBase, TDIConfigWrap,
                               // CubicSplineWrap
#include "binding_detector.hpp"         // OrbitsWrap, array_type<T>
#include "lat_spline_tdi_waveform.hh"
#include <vector>
#include <climits>

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
#define LISATDIonTheFlyWrap     LISATDIonTheFlyWrapGPU
#define TDSplineTDIWaveformWrap TDSplineTDIWaveformWrapGPU
#define FDSplineTDIWaveformWrap FDSplineTDIWaveformWrapGPU
#else
#define LISATDIonTheFlyWrap     LISATDIonTheFlyWrapCPU
#define TDSplineTDIWaveformWrap TDSplineTDIWaveformWrapCPU
#define FDSplineTDIWaveformWrap FDSplineTDIWaveformWrapCPU
#endif

// Common base for all LISATDIonTheFly Wrap subclasses. Pure data holder
// for the OrbitsWrap + TDIConfigWrap pair.
class LISATDIonTheFlyWrap : public ReturnPointerBase {
  public:
    OrbitsWrap *orbits;
    TDIConfigWrap *tdi_config;
    LISATDIonTheFlyWrap(OrbitsWrap *orbits_, TDIConfigWrap *tdi_config_){
        orbits = orbits_;
        tdi_config = tdi_config_;
    };
};

class FDSplineTDIWaveformWrap : public LISATDIonTheFlyWrap {
  public:
    CubicSplineWrap *amp_spline;
    CubicSplineWrap *freq_spline;
    FDSplineTDIWaveform *waveform;
    FDSplineTDIWaveformWrap(OrbitsWrap *orbits_, TDIConfigWrap *tdi_config_, CubicSplineWrap *amp_spline_, CubicSplineWrap *freq_spline_): LISATDIonTheFlyWrap(orbits_, tdi_config_)
    {
        amp_spline = amp_spline_;
        freq_spline = freq_spline_;
        waveform = new FDSplineTDIWaveform(orbits_->orbits, tdi_config_->tdi_config, amp_spline_->spline, freq_spline_->spline);
    };
    ~FDSplineTDIWaveformWrap(){
        delete waveform;
    };

    inline void run_wave_tdi_wrap(
        array_type<std::complex<double>> tdi_channels_arr,
        array_type<double> tdi_amp, array_type<double> tdi_phase, array_type<double> phi_ref,
        array_type<double> params, array_type<double> t_arr, int N, int num_bin, int n_params, int nchannels)
    {
        fd_spline_run_wave_tdi_wrap(
            waveform,
            (cmplx*)return_pointer_and_check_length(tdi_channels_arr, "tdi_channels_arr", N, num_bin * nchannels),
            return_pointer_and_check_length(tdi_amp, "tdi_amp", N, num_bin * nchannels),
            return_pointer_and_check_length(tdi_phase, "tdi_phase", N, num_bin * nchannels),
            return_pointer_and_check_length(phi_ref, "phi_ref", N, num_bin),
            return_pointer_and_check_length(params, "params", n_params, num_bin),
            return_pointer_and_check_length(t_arr, "t_arr", N, num_bin),
            N, num_bin, n_params, nchannels
        );
    }

    inline int get_buffer_size(int N){return waveform->get_fd_spline_buffer_size(N);}
};


class TDSplineTDIWaveformWrap : public LISATDIonTheFlyWrap {
  public:
    CubicSplineWrap *amp_spline;
    CubicSplineWrap *phase_spline;
    TDSplineTDIWaveform *waveform;
    TDSplineTDIWaveformWrap(OrbitsWrap *orbits_, TDIConfigWrap *tdi_config_, CubicSplineWrap *amp_spline_, CubicSplineWrap *phase_spline_): LISATDIonTheFlyWrap(orbits_, tdi_config_)
    {
        amp_spline = amp_spline_;
        phase_spline = phase_spline_;
        waveform = new TDSplineTDIWaveform(orbits_->orbits, tdi_config_->tdi_config, amp_spline_->spline, phase_spline_->spline);
    };
    ~TDSplineTDIWaveformWrap(){
        delete waveform;
    };

    inline void run_wave_tdi_wrap(
        array_type<std::complex<double>> tdi_channels_arr,
        array_type<double> tdi_amp, array_type<double> tdi_phase, array_type<double> phi_ref,
        array_type<double> params, array_type<double> t_arr, int N, int num_bin, int n_params, int nchannels)
    {
        td_spline_run_wave_tdi_wrap(
            waveform,
            (cmplx*)return_pointer_and_check_length(tdi_channels_arr, "tdi_channels_arr", N, num_bin * nchannels),
            return_pointer_and_check_length(tdi_amp, "tdi_amp", N, num_bin * nchannels),
            return_pointer_and_check_length(tdi_phase, "tdi_phase", N, num_bin * nchannels),
            return_pointer_and_check_length(phi_ref, "phi_ref", N, num_bin),
            return_pointer_and_check_length(params, "params", n_params, num_bin),
            return_pointer_and_check_length(t_arr, "t_arr", N, num_bin),
            N, num_bin, n_params, nchannels
        );
    }

    static void run_batch(nb::list rows, uintptr_t stream)
    {
        if (nb::len(rows) > 65535) throw std::invalid_argument("Too many TDI rows");
        std::vector<TDSplineJob> jobs;
        jobs.reserve(nb::len(rows));
        for (auto item : rows) {
            auto row = nb::cast<nb::tuple>(item);
            if (nb::len(row) != 7) throw std::invalid_argument("Expected a wave and six arrays");
            auto *holder = nb::cast<TDSplineTDIWaveformWrap *>(row[0]);
            if (!holder) throw std::invalid_argument("Missing TDI waveform");
            auto *w = holder->waveform;
            auto xyz = nb::cast<array_type<std::complex<double>>>(row[1], false);
            auto checked = [&](int i, size_t length) {
                auto a = nb::cast<array_type<double>>(row[i], false);
                if (a.ndim() != 1 || a.stride(0) != 1 || a.size() != length ||
                    a.device_id() != xyz.device_id())
                    throw std::invalid_argument("Invalid TDI batch buffer");
                return a.data();
            };
            const int modes = w->amp_spline->ninterps, channels = w->tdi_config->num_channels;
            if (modes < 1 || w->phase_spline->ninterps != modes || channels < 1 || channels > 3 ||
                xyz.ndim() != 1 || xyz.stride(0) != 1 || xyz.size() > INT_MAX)
                throw std::invalid_argument("Invalid TDI batch dimensions");
            const size_t size = xyz.size();
            const int n = size / modes / channels;
            if (n < 2 || n > INT_MAX / 21 || (size_t)n * modes * channels != size)
                throw std::invalid_argument("Invalid TDI batch grid");
            jobs.push_back({*w->orbits, *w->tdi_config, *w->amp_spline, *w->phase_spline,
                reinterpret_cast<cmplx *>(xyz.data()), checked(2, size), checked(3, size),
                checked(4, n * modes), checked(5, 4 * (size_t)modes), checked(6, n * modes),
                n, modes, 4, channels, w->get_td_spline_buffer_size(n)});
        }
        td_spline_run_batch(jobs.data(), (int)jobs.size(), stream);
    }

    // Arrays are flattened in mode, quadrature/channel, knot order.
    static void sum_modes(array_type<double> out, array_type<double> times,
        array_type<double> nodes, array_type<double> phase, array_type<double> p1,
        array_type<double> p2, array_type<double> p3, array_type<double> env,
        array_type<double> e1, array_type<double> e2, array_type<double> e3,
        uintptr_t stream)
    {
        const size_t n = nodes.size(), count = times.size();
        if (n < 2 || phase.ndim() != 2 || phase.shape(1) != n || !phase.shape(0)
            || out.ndim() != 2 || out.shape(1) != count || !out.shape(0) || out.shape(0) > 3)
            throw std::invalid_argument("Invalid dense TDI grid or channel shape");
        const size_t modes = phase.shape(0), channels = out.shape(0);
        auto checked = [&](array_type<double> a, size_t length) {
            if (a.size() != length || a.device_id() != out.device_id())
                throw std::invalid_argument("Incompatible dense TDI array");
            size_t stride = 1;
            for (size_t i = a.ndim(); i-- > 0;) {
                if (a.size() && a.shape(i) > 1 && a.stride(i) != (int64_t)stride)
                    throw std::invalid_argument("Dense TDI expects contiguous arrays");
                stride *= a.shape(i);
            }
            return a.data();
        };
        const size_t np = phase.size(), ne = np * 2 * channels;
        sum_td_modes(checked(out, count * channels), checked(times, count), checked(nodes, n),
            {checked(phase, np), checked(p1, np), checked(p2, np), checked(p3, np)},
            {checked(env, ne), checked(e1, ne), checked(e2, ne), checked(e3, ne)},
            count, n, modes, channels, stream);
    }

    inline int get_buffer_size(int N){return waveform->get_td_spline_buffer_size(N);}
};

#endif // __BINDING_LAT_SPLINE_TDI_HPP__
