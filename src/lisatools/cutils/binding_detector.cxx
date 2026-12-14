// binding_detector.cxx -- nanobind registrations for the pycppdetector module
// (renamed from binding.cxx at the 2026-06 stft_tof merge to match the
// binding_flr / binding_wdm_* naming convention).
//
// Contents: OrbitsWrap + Orbits, GalacticGridSetup + GalacticGridWrap,
// XYZSensitivityMatrixWrap + XYZSensitivityMatrix, legacy Sangria PSD/GMM
// functions, and the NB_MODULE(pycppdetector) entry point.

#include "Detector.hpp"
#include "PSD.hpp"
#include "galactic_response.hpp"
#include "domains.hpp"               // domain classes + TDI_XYZ / TDI_AET / TDI_AE macros
#include <string>
#include <cstring>
#include <climits>
#include <iostream>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include "binding_detector.hpp"
#include "binding_domains.hpp"       // STFTDomainWrap, FDDomainForStftWrap, STFTFresnelWrap
#include "stft_cross_terms.hpp"      // stft_cross_terms_wrap (for tempering)
#include "lat_stft_track_sum.hh"    // stft_track_sum_wrap (multi-component track templates)
#include "lat_emri_mode_sum.hh"     // emri_mode_sum_wrap (EMRI polarizations, exact fill)

// Phase 3J: this binding TU is the SOLE registration site for the shared
// wrapper classes (OrbitsWrap, LISAResponseWrap, TDIConfigWrap, ...).
// (CubicSplineWrap is GBT-owned as of 2026-06-10 and registered in
// GBT's `interp` module, not here.) Setting the toggle to 1 BEFORE
// including lisatools_header_abi.hpp marks this file as the owner; every
// downstream TU (lisa-on-gpu/binding_tof.cxx, future GBGPU/BBHx bindings)
// must leave the toggle at its default 0 and adds a static_assert(!toggle, ...)
// that fires at compile time if they ever try to claim ownership.
#define LISATOOLS_IS_WRAPPER_OWNER 1
#include "lisatools_header_abi.hpp"

// Phase 3J.B: ensure OrbitsView's POD layout stays byte-equal to class Orbits.
// OrbitsView is the cross-wheel POD interface downstream packages consume in
// place of the typed Orbits* pointer (see plan section "POD-view side-channel").
// Asserting layout equivalence at every LAT build means a future change to
// either struct that introduces drift fails at compile time, instead of
// producing silently-wrong cross-wheel field reads at runtime.
#include "orbits_view.hpp"
#include <cstddef>
static_assert(sizeof(Orbits) == sizeof(OrbitsView),
    "OrbitsView size drift vs class Orbits -- bump LISATOOLS_HEADER_ABI_VERSION");
static_assert(offsetof(Orbits, sc_t0)       == offsetof(OrbitsView, sc_t0),       "OrbitsView.sc_t0 layout drift");
static_assert(offsetof(Orbits, sc_dt)       == offsetof(OrbitsView, sc_dt),       "OrbitsView.sc_dt layout drift");
static_assert(offsetof(Orbits, sc_N)        == offsetof(OrbitsView, sc_N),        "OrbitsView.sc_N layout drift");
static_assert(offsetof(Orbits, ltt_t0)      == offsetof(OrbitsView, ltt_t0),      "OrbitsView.ltt_t0 layout drift");
static_assert(offsetof(Orbits, ltt_dt)      == offsetof(OrbitsView, ltt_dt),      "OrbitsView.ltt_dt layout drift");
static_assert(offsetof(Orbits, ltt_N)       == offsetof(OrbitsView, ltt_N),       "OrbitsView.ltt_N layout drift");
static_assert(offsetof(Orbits, n_arr)       == offsetof(OrbitsView, n_arr),       "OrbitsView.n_arr layout drift");
static_assert(offsetof(Orbits, ltt_arr)     == offsetof(OrbitsView, ltt_arr),     "OrbitsView.ltt_arr layout drift");
static_assert(offsetof(Orbits, x_arr)       == offsetof(OrbitsView, x_arr),       "OrbitsView.x_arr layout drift");
static_assert(offsetof(Orbits, nlinks)      == offsetof(OrbitsView, nlinks),      "OrbitsView.nlinks layout drift");
static_assert(offsetof(Orbits, nspacecraft) == offsetof(OrbitsView, nspacecraft), "OrbitsView.nspacecraft layout drift");
static_assert(offsetof(Orbits, armlength)   == offsetof(OrbitsView, armlength),   "OrbitsView.armlength layout drift");
static_assert(offsetof(Orbits, links)       == offsetof(OrbitsView, links),       "OrbitsView.links layout drift");
static_assert(offsetof(Orbits, sc_r)        == offsetof(OrbitsView, sc_r),        "OrbitsView.sc_r layout drift");
static_assert(offsetof(Orbits, sc_e)        == offsetof(OrbitsView, sc_e),        "OrbitsView.sc_e layout drift");

namespace nb = nanobind;

// Phase 3E (2026-06-02): LISAResponse-related bindings absorbed
// from lisa-on-gpu. The actual class definitions and `response_part(nb::module&)`
// implementation live in binding_flr.cxx, which is compiled into the
// pycppdetector nanobind module alongside this file.
void response_part(nb::module_ &m);
void mbh_hermite_part(nb::module_ &m);
void reftemplate_part(nb::module_ &m);
void ragged_tdi_part(nb::module_ &m);
void direct_family_part(nb::module_ &m);

// ============================================================================
// OrbitsWrap method implementations
// ============================================================================

void OrbitsWrap::get_light_travel_time_wrap(array_type<double> ltt, array_type<double> t, array_type<int> link, int num)
{
    orbits->get_light_travel_time_arr(
        return_pointer_and_check_length(ltt, "ltt", num, 1),
        return_pointer_and_check_length(t, "t", num, 1),
        return_pointer_and_check_length(link, "link", num, 1),
        num
    );
}


void OrbitsWrap::get_pos_wrap(array_type<double> pos_x, array_type<double> pos_y, array_type<double> pos_z, array_type<double> t, array_type<int> sc, int num)
{
    orbits->get_pos_arr(
        return_pointer_and_check_length(pos_x, "pos_x", num, 1),
        return_pointer_and_check_length(pos_y, "pos_y", num, 1),
        return_pointer_and_check_length(pos_z, "pos_z", num, 1),
        return_pointer_and_check_length(t, "t", num, 1),
        return_pointer_and_check_length(sc, "sc", num, 1),
        num
    );
}


void OrbitsWrap::get_normal_unit_vec_wrap(array_type<double>normal_unit_vec_x, array_type<double>normal_unit_vec_y, array_type<double>normal_unit_vec_z, array_type<double>t, array_type<int>link, int num)
{

// #ifdef __CUDACC__
    orbits->get_normal_unit_vec_arr(
        return_pointer_and_check_length(normal_unit_vec_x, "n_arr_x", num, 1),
        return_pointer_and_check_length(normal_unit_vec_y, "n_arr_y", num, 1),
        return_pointer_and_check_length(normal_unit_vec_z, "n_arr_z", num, 1),
        return_pointer_and_check_length(t, "t", num, 1),
        return_pointer_and_check_length(link, "link", num, 1),
        num
    );
}


void check_12()
{
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    printf("CHECK 12 GOOD\n");
#else
    printf("CHECK 12 BAD\n");
#endif
}

void check_orbits(Orbits *orbits)
{
    printf("%e\n", orbits->x_arr[0]);
}

// ============================================================================
// XYZSensitivityMatrixWrap method implementations
//
// Reactivated at the 2026-06 stft_tof merge (the "symbol issues on Linux"
// were the missing CPU/GPU class-name aliases, now present in PSD.hpp /
// binding_detector.hpp). Bodies carry the stft_tof-side evolution: the
// sl* -> f_* spectral-parameter renames, the run_async flag, and the FD
// time-averaged transfer-function attachment.
// ============================================================================

void XYZSensitivityMatrixWrap::get_noise_tfs_wrap(
    array_type<double> freqs,
    array_type<double> oms_xx, array_type<std::complex<double>> oms_xy, array_type<std::complex<double>> oms_xz,
    array_type<double> oms_yy, array_type<std::complex<double>> oms_yz, array_type<double> oms_zz,
    array_type<double> tm_xx,  array_type<std::complex<double>> tm_xy,  array_type<std::complex<double>> tm_xz,
    array_type<double> tm_yy,  array_type<std::complex<double>> tm_yz,  array_type<double> tm_zz,
    int num_freqs, int num_times,
    array_type<int> time_indices)
{
    sensitivity_matrix->get_noise_tfs_arr(
        return_pointer_and_check_length(freqs, "freqs", num_freqs, 1),
        return_pointer_and_check_length(oms_xx, "oms_xx", num_freqs * num_times, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_xy, "oms_xy", num_freqs * num_times, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_xz, "oms_xz", num_freqs * num_times, 1)),
        return_pointer_and_check_length(oms_yy, "oms_yy", num_freqs * num_times, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_yz, "oms_yz", num_freqs * num_times, 1)),
        return_pointer_and_check_length(oms_zz, "oms_zz", num_freqs * num_times, 1),
        return_pointer_and_check_length(tm_xx, "tm_xx", num_freqs * num_times, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_xy, "tm_xy", num_freqs * num_times, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_xz, "tm_xz", num_freqs * num_times, 1)),
        return_pointer_and_check_length(tm_yy, "tm_yy", num_freqs * num_times, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_yz, "tm_yz", num_freqs * num_times, 1)),
        return_pointer_and_check_length(tm_zz, "tm_zz", num_freqs * num_times, 1),
        num_freqs,
        num_times,
        return_pointer_and_check_length(time_indices, "time_indices", num_times, 1)
    );
}

void XYZSensitivityMatrixWrap::psd_likelihood_wrap(
    array_type<double> like_contrib_final, array_type<double> f_arr,
    array_type<std::complex<double>> data,
    array_type<int> data_index_all, array_type<int> time_index_all,
    array_type<double> Soms_d_in_all, array_type<double> Sa_a_in_all,
    array_type<double> Amp_all, array_type<double> alpha_all,
    array_type<double> f_1_all, array_type<double> f_knee_all, array_type<double> f_2_all,
    array_type<double> spline_in_isi_oms_all, array_type<double> spline_in_testmass_all,
    double differential_component, int num_freqs, int num_times,
    array_type<bool> dips_mask, int num_psds,
    array_type<double> c00_all, array_type<double> c11_all, array_type<double> c22_all,
    array_type<std::complex<double>> c01_all, array_type<std::complex<double>> c02_all,
    array_type<std::complex<double>> c12_all,
    bool use_external_matrix, bool run_async)
{
    int total_tf_pairs = num_times * num_freqs;

    // External covariance entries, layout [psd_i * total_tf_pairs + t_idx * num_freqs + f_idx].
    // Only read by the kernel when use_external_matrix; otherwise callers may pass empty arrays.
    // Conversely, the spline weights are only read on the in-kernel path, so with an
    // external matrix they may be empty.
    double *_c00 = nullptr, *_c11 = nullptr, *_c22 = nullptr;
    gcmplx::complex<double> *_c01 = nullptr, *_c02 = nullptr, *_c12 = nullptr;
    double *_spline_in_isi_oms = nullptr, *_spline_in_testmass = nullptr;
    if (!use_external_matrix)
    {
        _spline_in_isi_oms  = return_pointer_and_check_length(spline_in_isi_oms_all,  "spline_in_isi_oms_all",  num_freqs, num_psds);
        _spline_in_testmass = return_pointer_and_check_length(spline_in_testmass_all, "spline_in_testmass_all", num_freqs, num_psds);
    }
    else
    {
        // (N, multiplier) split: the product is formed as size_t (num_psds * total_tf_pairs
        // overflows int at 2 yr)
        _c00 = return_pointer_and_check_length(c00_all, "c00_all", total_tf_pairs, num_psds);
        _c11 = return_pointer_and_check_length(c11_all, "c11_all", total_tf_pairs, num_psds);
        _c22 = return_pointer_and_check_length(c22_all, "c22_all", total_tf_pairs, num_psds);
        _c01 = reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c01_all, "c01_all", total_tf_pairs, num_psds));
        _c02 = reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c02_all, "c02_all", total_tf_pairs, num_psds));
        _c12 = reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c12_all, "c12_all", total_tf_pairs, num_psds));
    }

    sensitivity_matrix->psd_likelihood_wrap(
        return_pointer_and_check_length(like_contrib_final, "like_contrib_final", num_psds,                  1),
        return_pointer_and_check_length(f_arr,              "f_arr",              num_freqs,                 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(data, "data", total_tf_pairs, num_psds * 3)),
        return_pointer_and_check_length(data_index_all,     "data_index_all",     num_psds,                  1),
        return_pointer_and_check_length(time_index_all,     "time_index_all",     num_times,                 1),
        return_pointer_and_check_length(Soms_d_in_all,      "Soms_d_in_all",      num_psds * sensitivity_matrix->n_noise_par, 1),
        return_pointer_and_check_length(Sa_a_in_all,        "Sa_a_in_all",        num_psds * sensitivity_matrix->n_noise_par, 1),
        return_pointer_and_check_length(Amp_all,            "Amp_all",            num_psds,                  1),
        return_pointer_and_check_length(alpha_all,          "alpha_all",          num_psds,                  1),
        return_pointer_and_check_length(f_1_all,            "f_1_all",            num_psds,                  1),
        return_pointer_and_check_length(f_knee_all,         "f_knee_all",         num_psds,                  1),
        return_pointer_and_check_length(f_2_all,            "f_2_all",            num_psds,                  1),
        _spline_in_isi_oms,
        _spline_in_testmass,
        differential_component,
        num_freqs,
        num_times,
        return_pointer_and_check_length(dips_mask, "dips_mask", num_times * num_freqs, 1),
        num_psds,
        _c00, _c11, _c22, _c01, _c02, _c12,
        use_external_matrix,
        run_async
    );
}

void XYZSensitivityMatrixWrap::psd_likelihood_basis_wrap(
    array_type<double> like_contrib_final, array_type<std::complex<double>> data,
    array_type<int> data_index_all, array_type<double> coeffs,
    array_type<double> B00, array_type<double> B11, array_type<double> B22,
    array_type<std::complex<double>> B01, array_type<std::complex<double>> B02,
    array_type<std::complex<double>> B12,
    bool use_galaxy, array_type<double> gal_conv, array_type<double> gal_ratios,
    int n_gal, long long gal_psd_stride, long long gal_t_stride,
    bool use_spline_weights, array_type<double> spline_weights,
    long long spl_psd_stride, long long spl_noise_stride, long long spl_f_stride,
    array_type<bool> dips_mask, double differential_component,
    int num_freqs, int num_times, int num_psds, int num_data, int n_basis,
    bool run_async)
{
    int total_tf_pairs = num_times * num_freqs;  // one block of bins; products below are size_t

    // Optional inputs are only read when their flag is set; otherwise they may be empty.
    // gal_conv is addressed through the explicit element strides (gal_t_stride = 0
    // broadcasts one row over time), so its buffer length is not checked here.
    double *_gal_conv = nullptr, *_gal_ratios = nullptr, *_spl = nullptr;
    if (use_galaxy && n_gal > 0)
    {
        if (n_gal > num_freqs)
            throw std::invalid_argument("psd_likelihood_basis_wrap: n_gal > num_freqs");
        _gal_conv = return_pointer_no_check(gal_conv);
        _gal_ratios = return_pointer_and_check_length(gal_ratios, "gal_ratios", num_times, 6);
    }
    if (use_spline_weights)
        _spl = return_pointer_and_check_length(spline_weights, "spline_weights", num_freqs, 2 * num_psds);

    typedef gcmplx::complex<double> gc;
    sensitivity_matrix->psd_likelihood_basis_wrap(
        return_pointer_and_check_length(like_contrib_final, "like_contrib_final", num_psds, 1),
        reinterpret_cast<gc*>(return_pointer_and_check_length(data, "data", total_tf_pairs, 3 * num_data)),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_psds, 1),
        return_pointer_and_check_length(coeffs, "coeffs", num_psds, n_basis),
        n_basis,
        return_pointer_and_check_length(B00, "B00", total_tf_pairs, n_basis),
        return_pointer_and_check_length(B11, "B11", total_tf_pairs, n_basis),
        return_pointer_and_check_length(B22, "B22", total_tf_pairs, n_basis),
        reinterpret_cast<gc*>(return_pointer_and_check_length(B01, "B01", total_tf_pairs, n_basis)),
        reinterpret_cast<gc*>(return_pointer_and_check_length(B02, "B02", total_tf_pairs, n_basis)),
        reinterpret_cast<gc*>(return_pointer_and_check_length(B12, "B12", total_tf_pairs, n_basis)),
        _gal_conv, (_gal_conv == nullptr) ? 0 : n_gal, gal_psd_stride, gal_t_stride, _gal_ratios,
        _spl, spl_psd_stride, spl_noise_stride, spl_f_stride,
        return_pointer_and_check_length(dips_mask, "dips_mask", total_tf_pairs, 1),
        differential_component, num_freqs, num_times, num_psds, run_async);
}

void XYZSensitivityMatrixWrap::get_galactic_row_wrap(
    array_type<double> out, array_type<double> freqs,
    array_type<double> Amp_all, array_type<double> alpha_all,
    array_type<double> f_1_all, array_type<double> f_knee_all, array_type<double> f_2_all,
    int num_freqs, int num_psds, int time_index, bool run_async)
{
    sensitivity_matrix->get_galactic_row_arr(
        return_pointer_and_check_length(out,        "out",        num_freqs, num_psds),
        return_pointer_and_check_length(freqs,      "freqs",      num_freqs, 1),
        return_pointer_and_check_length(Amp_all,    "Amp_all",    num_psds, 1),
        return_pointer_and_check_length(alpha_all,  "alpha_all",  num_psds, 1),
        return_pointer_and_check_length(f_1_all,    "f_1_all",    num_psds, 1),
        return_pointer_and_check_length(f_knee_all, "f_knee_all", num_psds, 1),
        return_pointer_and_check_length(f_2_all,    "f_2_all",    num_psds, 1),
        num_freqs, num_psds, time_index, run_async);
}

void XYZSensitivityMatrixWrap::get_noise_covariance_wrap(
    array_type<double> freqs, array_type<int> time_indices,
    array_type<double> Soms_d_in_all, array_type<double> Sa_a_in_all,
    array_type<double> Amp_all, array_type<double> alpha_all,
    array_type<double> f_1_all, array_type<double> f_knee_all, array_type<double> f_2_all,
    array_type<double> spline_in_isi_oms_all, array_type<double> spline_in_testmass_all,
    array_type<double> c00_arr, array_type<std::complex<double>> c01_arr, array_type<std::complex<double>> c02_arr,
    array_type<double> c11_arr, array_type<std::complex<double>> c12_arr, array_type<double> c22_arr,
    int num_freqs, int num_times, int num_psds, bool run_async)
{
    // (N, multiplier) split: num_psds * num_freqs * num_times exceeds INT_MAX at 2 yr,
    // the helper forms the product as size_t
    int total_tf_pairs = num_freqs * num_times;
    sensitivity_matrix->get_noise_covariance_arr(
        return_pointer_and_check_length(freqs,        "freqs",        num_freqs, 1),
        return_pointer_and_check_length(time_indices, "time_indices", num_times, 1),
        return_pointer_and_check_length(Soms_d_in_all, "Soms_d_in_all", num_psds * sensitivity_matrix->n_noise_par, 1),
        return_pointer_and_check_length(Sa_a_in_all,   "Sa_a_in_all",   num_psds * sensitivity_matrix->n_noise_par, 1),
        return_pointer_and_check_length(Amp_all,       "Amp_all",       num_psds, 1),
        return_pointer_and_check_length(alpha_all,     "alpha_all",     num_psds, 1),
        return_pointer_and_check_length(f_1_all,       "f_1_all",       num_psds, 1),
        return_pointer_and_check_length(f_knee_all,    "f_knee_all",    num_psds, 1),
        return_pointer_and_check_length(f_2_all,       "f_2_all",       num_psds, 1),
        return_pointer_and_check_length(spline_in_isi_oms_all,  "spline_in_isi_oms_all",  num_freqs, num_psds),
        return_pointer_and_check_length(spline_in_testmass_all, "spline_in_testmass_all", num_freqs, num_psds),
        return_pointer_and_check_length(c00_arr, "c00_arr", total_tf_pairs, num_psds),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c01_arr, "c01_arr", total_tf_pairs, num_psds)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c02_arr, "c02_arr", total_tf_pairs, num_psds)),
        return_pointer_and_check_length(c11_arr, "c11_arr", total_tf_pairs, num_psds),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c12_arr, "c12_arr", total_tf_pairs, num_psds)),
        return_pointer_and_check_length(c22_arr, "c22_arr", total_tf_pairs, num_psds),
        num_freqs, num_times, num_psds, run_async
    );
}

void XYZSensitivityMatrixWrap::set_averaged_tfs_wrap(
    array_type<double> oms_xx, array_type<std::complex<double>> oms_xy, array_type<std::complex<double>> oms_xz,
    array_type<double> oms_yy, array_type<std::complex<double>> oms_yz, array_type<double> oms_zz,
    array_type<double> tm_xx,  array_type<std::complex<double>> tm_xy,  array_type<std::complex<double>> tm_xz,
    array_type<double> tm_yy,  array_type<std::complex<double>> tm_yz,  array_type<double> tm_zz, int nf)
{
    sensitivity_matrix->set_averaged_tfs(
        return_pointer_and_check_length(oms_xx, "oms_xx_avg", nf, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_xy, "oms_xy_avg", nf, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_xz, "oms_xz_avg", nf, 1)),
        return_pointer_and_check_length(oms_yy, "oms_yy_avg", nf, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(oms_yz, "oms_yz_avg", nf, 1)),
        return_pointer_and_check_length(oms_zz, "oms_zz_avg", nf, 1),
        return_pointer_and_check_length(tm_xx, "tm_xx_avg", nf, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_xy, "tm_xy_avg", nf, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_xz, "tm_xz_avg", nf, 1)),
        return_pointer_and_check_length(tm_yy, "tm_yy_avg", nf, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(tm_yz, "tm_yz_avg", nf, 1)),
        return_pointer_and_check_length(tm_zz, "tm_zz_avg", nf, 1),
        nf);
}

void XYZSensitivityMatrixWrap::disable_averaged_tfs_wrap() { sensitivity_matrix->disable_averaged_tfs(); }

void XYZSensitivityMatrixWrap::get_noise_tfs_mosa_wrap(
    array_type<double> freqs, array_type<double> mosa_auto,
    array_type<std::complex<double>> mosa_cross,
    int num_freqs, int num_times, array_type<int> time_indices)
{
    sensitivity_matrix->get_noise_tfs_mosa_arr(
        return_pointer_and_check_length(freqs, "freqs", num_freqs, 1),
        return_pointer_and_check_length(mosa_auto, "mosa_auto", num_freqs * num_times, 24),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(mosa_cross, "mosa_cross", num_freqs * num_times, 12)),
        num_freqs, num_times,
        return_pointer_and_check_length(time_indices, "time_indices", num_times, 1));
}

void XYZSensitivityMatrixWrap::set_averaged_mosa_tfs_wrap(
    array_type<double> mosa_auto, array_type<std::complex<double>> mosa_cross, int nf)
{
    sensitivity_matrix->set_averaged_mosa_tfs(
        return_pointer_and_check_length(mosa_auto, "mosa_auto_avg", 24 * nf, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(mosa_cross, "mosa_cross_avg", 12 * nf, 1)),
        nf);
}

void XYZSensitivityMatrixWrap::set_aliasing_wrap(array_type<double> alias_freqs, int n_alias, int n_grid)
{
    sensitivity_matrix->set_aliasing(
        return_pointer_and_check_length(alias_freqs, "alias_freqs", n_alias * n_grid, 1),
        n_alias, n_grid);
}

void XYZSensitivityMatrixWrap::get_inverse_det_wrap(
    array_type<double> c00_arr, array_type<std::complex<double>> c01_arr, array_type<std::complex<double>> c02_arr,
    array_type<double> c11_arr, array_type<std::complex<double>> c12_arr, array_type<double> c22_arr,
    array_type<double> i00_arr, array_type<std::complex<double>> i01_arr, array_type<std::complex<double>> i02_arr,
    array_type<double> i11_arr, array_type<std::complex<double>> i12_arr, array_type<double> i22_arr,
    array_type<double> det_arr,
    int num)
{
    sensitivity_matrix->get_inverse_det_arr(
        return_pointer_and_check_length(c00_arr, "c00_arr", num, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c01_arr, "c01_arr", num, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c02_arr, "c02_arr", num, 1)),
        return_pointer_and_check_length(c11_arr, "c11_arr", num, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(c12_arr, "c12_arr", num, 1)),
        return_pointer_and_check_length(c22_arr, "c22_arr", num, 1),
        return_pointer_and_check_length(i00_arr, "i00_arr", num, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(i01_arr, "i01_arr", num, 1)),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(i02_arr, "i02_arr", num, 1)),
        return_pointer_and_check_length(i11_arr, "i11_arr", num, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_pointer_and_check_length(i12_arr, "i12_arr", num, 1)),
        return_pointer_and_check_length(i22_arr, "i22_arr", num, 1),
        return_pointer_and_check_length(det_arr, "det_arr", num, 1),
        num
    );
}


std::string get_module_path() {
    // Acquire the GIL if it's not already held (safe to call multiple times)
    nb::gil_scoped_acquire acquire;

    // Import the module by its name
    // Note: The module name here ("pycppdetector") must match the name used in NB_MODULE
    nb::object module = nb::module_::import_("pycppdetector");

    // Access the __file__ attribute and cast it to a C++ string
    try {
        std::string path = nb::cast<std::string>(module.attr("__file__"));
        return path;
    } catch (const nb::python_error& e) {
        // Handle the error if __file__ attribute is missing (e.g., if module is a namespace package)
        std::cerr << "Error getting __file__ attribute: " << e.what() << std::endl;
        return "";
    }
}


template<typename T>
T* return_ptr(array_type<T> input1, std::string name, int N, int multiplier)
{
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
        T *ptr1 = input1.data();

#else
        if (input1.size() != static_cast<size_t>(N) * static_cast<size_t>(multiplier))
        {
            std::string err_out = name + ": input arrays have the incorrect length. Should be " + std::to_string(static_cast<size_t>(N) * static_cast<size_t>(multiplier)) + ". It's length is " + std::to_string(input1.size()) + ".";
            throw std::invalid_argument(err_out);
        }
        T* ptr1 = input1.data();
#endif
        return ptr1;
};

// ============================================================================
// Legacy Sangria-era functions (reactivated at the 2026-06 stft_tof merge
// with the sl* -> f_* parameter renames).
// ============================================================================

void psd_likelihood_legacy_wrap(array_type<double> like_contrib_final, array_type<double> f_arr, array_type<std::complex<double>> data,
                         array_type<int> data_index_all, array_type<double> Soms_d_in_all, array_type<double> Sa_a_in_all, array_type<double> E_Soms_d_in_all, array_type<double> E_Sa_a_in_all,
                         array_type<double> Amp_all, array_type<double> alpha_all, array_type<double> f_1_all, array_type<double> kn_all, array_type<double> f_2_all, double df, int data_length, int num_data, int num_psds)
{
    psd_likelihood_wrap(
        return_ptr(like_contrib_final, "like_contrib_final", num_psds, 1),
        return_ptr(f_arr,              "f_arr",              data_length, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_ptr(data, "data", data_length * num_data, 1)),
        return_ptr(data_index_all,  "data_index_all",  num_psds, 1),
        return_ptr(Soms_d_in_all,   "Soms_d_in_all",   num_psds, 1),
        return_ptr(Sa_a_in_all,     "Sa_a_in_all",     num_psds, 1),
        return_ptr(E_Soms_d_in_all, "E_Soms_d_in_all", num_psds, 1),
        return_ptr(E_Sa_a_in_all,   "E_Sa_a_in_all",   num_psds, 1),
        return_ptr(Amp_all,         "Amp_all",          num_psds, 1),
        return_ptr(alpha_all,       "alpha_all",        num_psds, 1),
        return_ptr(f_1_all,         "f_1_all",          num_psds, 1),
        return_ptr(kn_all,          "kn_all",           num_psds, 1),
        return_ptr(f_2_all,         "f_2_all",          num_psds, 1),
        df, data_length, num_data, num_psds
    );
}

void get_psd_val_legacy_wrap(array_type<double> Sn_A_out, array_type<double> Sn_E_out, array_type<double> f_arr, double A_Soms_d_in, double A_Sa_a_in, double E_Soms_d_in, double E_Sa_a_in,
                               double Amp, double alpha, double f_1, double kn, double f_2, int num_f)
{
    get_psd_val_wrap(
        return_ptr(Sn_A_out, "Sn_A_out", num_f, 1),
        return_ptr(Sn_E_out, "Sn_E_out", num_f, 1),
        return_ptr(f_arr,    "f_arr",    num_f, 1),
        A_Soms_d_in, A_Sa_a_in, E_Soms_d_in, E_Sa_a_in,
        Amp, alpha, f_1, kn, f_2, num_f
    );
}

void psd_likelihood_binding(array_type<double> like_contrib_final, array_type<double> f_arr, array_type<std::complex<double>> data,
                         array_type<int> data_index_all, array_type<double> Soms_d_in_all, array_type<double> Sa_a_in_all, array_type<double> E_Soms_d_in_all, array_type<double> E_Sa_a_in_all,
                         array_type<double> Amp_all, array_type<double> alpha_all, array_type<double> f_1_all, array_type<double> kn_all, array_type<double> f_2_all, double df, int data_length, int num_data, int num_psds)
{
    psd_likelihood_wrap(
        return_ptr(like_contrib_final, "like_contrib_final", num_psds, 1),
        return_ptr(f_arr,              "f_arr",              data_length, 1),
        reinterpret_cast<gcmplx::complex<double>*>(return_ptr(data, "data", data_length * num_data, 1)),
        return_ptr(data_index_all,  "data_index_all",  num_psds, 1),
        return_ptr(Soms_d_in_all,   "Soms_d_in_all",   num_psds, 1),
        return_ptr(Sa_a_in_all,     "Sa_a_in_all",     num_psds, 1),
        return_ptr(E_Soms_d_in_all, "E_Soms_d_in_all", num_psds, 1),
        return_ptr(E_Sa_a_in_all,   "E_Sa_a_in_all",   num_psds, 1),
        return_ptr(Amp_all,         "Amp_all",          num_psds, 1),
        return_ptr(alpha_all,       "alpha_all",        num_psds, 1),
        return_ptr(f_1_all,         "f_1_all",          num_psds, 1),
        return_ptr(kn_all,          "kn_all",           num_psds, 1),
        return_ptr(f_2_all,         "f_2_all",          num_psds, 1),
        df, data_length, num_data, num_psds
    );
}

void compute_logpdf_binding(array_type<double> logpdf_out, array_type<int> component_index, array_type<double> points,
                    array_type<double> weights, array_type<double> mins, array_type<double> maxs,
                    array_type<double> means, array_type<double> invcovs, array_type<double> dets, array_type<double> log_Js,
                    int num_points, array_type<int> start_index, int num_components, int ndim)
{
    // component_index is the flattened per-point candidate-component pair
    // list (variable length = start_index[num_points]); start_index has one
    // start offset per point plus the terminator. The old declared lengths
    // (num_points / num_components + 1) matched neither and made every CPU
    // call throw -- the CUDA build compiles the checks out, which is why the
    // GPU path never saw it.
    compute_logpdf_wrap(
        return_ptr(logpdf_out,        "logpdf_out",   num_points,                  1),
        return_ptr(component_index,   "component_index", (int)component_index.size(), 1),
        return_ptr(points,            "points",       num_points * ndim,           1),
        return_ptr(weights,           "weights",      num_components,              1),
        return_ptr(mins,              "mins",         num_components * ndim,       1),
        return_ptr(maxs,              "maxs",         num_components * ndim,       1),
        return_ptr(means,             "means",        num_components * ndim,       1),
        return_ptr(invcovs,           "invcovs",      num_components * ndim * ndim, 1),
        return_ptr(dets,              "dets",         num_components,              1),
        return_ptr(log_Js,            "log_Js",       num_components,              1),
        num_points,
        return_ptr(start_index, "start_index", num_points + 1, 1),
        num_components, ndim
    );
}

// Copy a host std::vector<double> into a NumPy-owned array (nanobind port of
// the pybind11 py::array_t copy-return used by the GalacticGridSetup props).
static nb::ndarray<nb::numpy, double> vec_to_numpy(const std::vector<double> &v)
{
    double *out = new double[v.size()];
    std::memcpy(out, v.data(), v.size() * sizeof(double));
    nb::capsule owner(out, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    return nb::ndarray<nb::numpy, double>(out, {v.size()}, owner);
}

void detector_part(nb::module_ &m) {

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<OrbitsWrap>(m, "OrbitsWrapGPU")
#else
    nb::class_<OrbitsWrap>(m, "OrbitsWrapCPU")
#endif

    // Bind the constructor
    .def(nb::init<double, double, int, double, double, int, array_type<double>, array_type<double>, array_type<double>, array_type<int>, array_type<int>, array_type<int>, double>(),
         nb::arg("sc_t0"), nb::arg("sc_dt"), nb::arg("sc_N"), nb::arg("ltt_t0"), nb::arg("ltt_dt"), nb::arg("ltt_N"), nb::arg("n_arr"), nb::arg("ltt_arr"), nb::arg("x_arr"), nb::arg("links"), nb::arg("sc_r"), nb::arg("sc_e"), nb::arg("armlength"))
    // Bind member functions
    .def("get_light_travel_time_wrap", &OrbitsWrap::get_light_travel_time_wrap, "Get the light travel time.")
    .def("get_pos_wrap", &OrbitsWrap::get_pos_wrap, "Get spacecraft position.")
    .def("get_normal_unit_vec_wrap", &OrbitsWrap::get_normal_unit_vec_wrap, "Get link normal vector.")
    // You can also expose public data members directly using def_rw
    .def_rw("orbits", &OrbitsWrap::orbits)
    // .def("get_link_ind", &OrbitsWrap::get_link_ind, "Get link index.")
    .def("__copy__",  [](const OrbitsWrap &self) {
        return OrbitsWrap(self);
    })
    .def("__deepcopy__", [](const OrbitsWrap &self, nb::dict) {
        return OrbitsWrap(self);
    });


#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<Orbits>(m, "OrbitsGPU")
#else
    nb::class_<Orbits>(m, "OrbitsCPU")
#endif

    // Bind the constructor
    .def(nb::init<double, double, int, double, double, int, double *, double *, double *, int *, int *, int *, double>(),
         nb::arg("sc_t0"), nb::arg("sc_dt"), nb::arg("sc_N"), nb::arg("ltt_t0"), nb::arg("ltt_dt"), nb::arg("ltt_N"), nb::arg("n_arr"), nb::arg("ltt_arr"), nb::arg("x_arr"), nb::arg("links"), nb::arg("sc_r"), nb::arg("sc_e"), nb::arg("armlength"))

    ;

    // ---- KinematicsTableWrap ----
    // ! noconvert: the wrap keeps raw pointers, so a converted temporary would leave them dangling.
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<KinematicsTableWrap>(m, "KinematicsTableWrapGPU")
#else
    nb::class_<KinematicsTableWrap>(m, "KinematicsTableWrapCPU")
#endif
    .def(nb::init<double, double, int,
                  kinematics_array_type, kinematics_array_type, kinematics_array_type,
                  kinematics_array_type, kinematics_array_type, kinematics_array_type,
                  kinematics_array_type, kinematics_array_type, kinematics_array_type,
                  kinematics_array_type, kinematics_array_type>(),
         nb::arg("first_segment_midpoint"), nb::arg("segment_time"), nb::arg("num_time_segments"),
         nb::arg("position_receiver").noconvert(), nb::arg("velocity_receiver").noconvert(),
         nb::arg("acceleration_receiver").noconvert(), nb::arg("position_sender").noconvert(),
         nb::arg("velocity_sender").noconvert(), nb::arg("acceleration_sender").noconvert(),
         nb::arg("light_travel_time").noconvert(), nb::arg("light_travel_time_rate").noconvert(),
         nb::arg("light_travel_time_acceleration").noconvert(),
         nb::arg("unit_direction").noconvert(), nb::arg("unit_direction_rate").noconvert())
    .def("build", &KinematicsTableWrap::build, nb::arg("orbits"),
         nb::call_guard<nb::gil_scoped_release>(),
         "Fill the table at the segment midpoints from an OrbitsWrap on the same device.")
    .def_prop_ro("first_segment_midpoint",
                 [](const KinematicsTableWrap &self) { return self.table.first_segment_midpoint; })
    .def_prop_ro("segment_time",
                 [](const KinematicsTableWrap &self) { return self.table.segment_time; })
    .def_prop_ro("num_time_segments",
                 [](const KinematicsTableWrap &self) { return self.table.num_time_segments; });

    // ---- GalacticGridSetup (host-side quadrature/sky-grid builder) ----
    // The C++ type is per-backend aliased (GalacticGridSetupGPU/CPU) so the
    // CPU and GPU plugin .so's register distinct typeids; the Python-facing
    // name stays unsuffixed in each module (it is a host-only helper).
    nb::class_<GalacticGridSetup>(m, "GalacticGridSetup")
    .def(nb::init<>())
    .def("compute", &GalacticGridSetup::compute,
         nb::arg("N_lambda") = 90, nb::arg("N_beta") = 60,
         nb::arg("los_center_half_width") = 0.0, nb::arg("los_center_sub") = 1,
         "Build the sky grid and line-of-sight quadrature. With los_center_half_width > 0\n"
         "the line of sight is split around R_sun (finer sampling, needed for the bulge).")
    .def("print_summary", &GalacticGridSetup::print_summary)
    .def_ro("N_lambda", &GalacticGridSetup::N_lambda)
    .def_ro("N_beta",   &GalacticGridSetup::N_beta)
    .def_ro("N_sky",    &GalacticGridSetup::N_sky)
    .def_ro("N_quad",   &GalacticGridSetup::N_quad)
    .def_prop_ro("lam_ecl", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.lam_ecl);
    }, nb::rv_policy::automatic)
    .def_prop_ro("beta_ecl", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.beta_ecl);
    }, nb::rv_policy::automatic)
    .def_prop_ro("cos_beta_ecl", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.cos_beta_ecl);
    }, nb::rv_policy::automatic)
    .def_prop_ro("quad_weights", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.quad_weights);
    }, nb::rv_policy::automatic)
    .def_prop_ro("R_vals_quad", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.R_vals_quad);
    }, nb::rv_policy::automatic)
    .def_prop_ro("z_vals_quad", [](GalacticGridSetup &s) {
        return vec_to_numpy(s.z_vals_quad);
    }, nb::rv_policy::automatic);

    // ---- GalacticGridWrap ----
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<GalacticGridWrap>(m, "GalacticGridWrapGPU")
#else
    nb::class_<GalacticGridWrap>(m, "GalacticGridWrapCPU")
#endif
    .def(nb::init<
             array_type<double>, array_type<double>,  // R_vals_quad, z_vals_quad
             array_type<double>, array_type<double>,  // quad_weights, cos_beta_ecl
             array_type<double>, array_type<double>,  // lam_ecl, beta_ecl
             int, int,                                // N_quad, N_sky
             double, double, double,                  // alpha0, beta0, t0
             int, int>(),                             // N_times, N_freqs
         nb::arg("R_vals_quad"), nb::arg("z_vals_quad"),
         nb::arg("quad_weights"), nb::arg("cos_beta_ecl"),
         nb::arg("lam_ecl"), nb::arg("beta_ecl"),
         nb::arg("N_quad"), nb::arg("N_sky"),
         nb::arg("alpha0"), nb::arg("beta0"), nb::arg("t0"),
         nb::arg("N_times"), nb::arg("N_freqs"),
         "Construct and allocate galactic grid on device.\n"
         "Call initialize_wrap() once before inference starts.")
    .def("initialize_wrap", &GalacticGridWrap::initialize_wrap,
         nb::arg("times"), nb::arg("R_d"), nb::arg("z_d"), nb::arg("N_times"),
         nb::arg("f_b") = 0.0, nb::arg("r_b") = 0.5,
         "Compute fixed sky weights and R_avg from disk (+ bulge) parameters and orbit times.\n"
         "Must be called once before passing this object to set_galactic_grid().")
    .def("set_detector_arms_wrap", &GalacticGridWrap::set_detector_arms_wrap,
         nb::arg("arms"), nb::arg("N_times"),
         "Use the detector-tensor response from the orbit arms (N_times, 3, 3: u12, u13, u23,\n"
         "ecliptic) instead of the analytic formulas. Call before initialize_wrap().")
    .def("compute_gal_covariance_wrap", &GalacticGridWrap::compute_gal_covariance_wrap,
         nb::arg("freqs"),
         nb::arg("Amp"), nb::arg("alpha"),
         nb::arg("f_1"), nb::arg("f_knee"), nb::arg("f_2"),
         nb::arg("avg_d"), nb::arg("N_freqs"), nb::arg("N_times"),
         "Diagnostic: compute R_gal_arr = R_avg * S_gal(f) for a single parameter set.\n"
         "Not used on the inference hot path.");

    // ---- XYZSensitivityMatrixWrap ----
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<XYZSensitivityMatrixWrap>(m, "XYZSensitivityMatrixWrapGPU")
#else
    nb::class_<XYZSensitivityMatrixWrap>(m, "XYZSensitivityMatrixWrapCPU")
#endif
    .def(nb::init<array_type<double>, array_type<double>, int, double, int, bool, array_type<double>>(),
         nb::arg("averaged_ltts_arr"), nb::arg("delta_ltts_arr"),
         nb::arg("n_times"), nb::arg("armlength"), nb::arg("generation"), nb::arg("spline_noise"), nb::arg("noise_normalization"))
    .def("set_galactic_grid", &XYZSensitivityMatrixWrap::set_galactic_grid,
         nb::arg("gal_wrap").none(),
         "Attach a GalacticGridWrap (already initialized) to include the galactic\n"
         "foreground in the likelihood.  Pass None to disable.")
    .def("disable_galactic_grid", &XYZSensitivityMatrixWrap::disable_galactic_grid,
         "Detach galactic grid (equivalent to set_galactic_grid(None)).")
    .def("get_noise_tfs_wrap",        &XYZSensitivityMatrixWrap::get_noise_tfs_wrap,
         nb::call_guard<nb::gil_scoped_release>(), "Get noise transfer functions.")
    .def("psd_likelihood_wrap", &XYZSensitivityMatrixWrap::psd_likelihood_wrap,
         nb::arg("like_contrib_final"), nb::arg("f_arr"), nb::arg("data"),
         nb::arg("data_index_all"), nb::arg("time_index_all"),
         nb::arg("Soms_d_in_all"), nb::arg("Sa_a_in_all"),
         nb::arg("Amp_all"), nb::arg("alpha_all"), nb::arg("f_1_all"), nb::arg("f_knee_all"), nb::arg("f_2_all"),
         nb::arg("spline_in_isi_oms_all"), nb::arg("spline_in_testmass_all"),
         nb::arg("differential_component"), nb::arg("num_freqs"), nb::arg("num_times"),
         nb::arg("dips_mask"), nb::arg("num_psds"),
         nb::arg("c00_all"), nb::arg("c11_all"), nb::arg("c22_all"),
         nb::arg("c01_all"), nb::arg("c02_all"), nb::arg("c12_all"),
         nb::arg("use_external_matrix") = false,
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Compute PSD likelihood. With use_external_matrix, the covariance entries are read from "
         "c*_all (num_psds * num_times * num_freqs each) instead of being computed in-kernel, and "
         "the spline weights may be empty; otherwise c*_all may be empty.")
    .def("psd_likelihood_basis_wrap", &XYZSensitivityMatrixWrap::psd_likelihood_basis_wrap,
         nb::arg("like_contrib_final"), nb::arg("data"), nb::arg("data_index_all"), nb::arg("coeffs"),
         nb::arg("B00"), nb::arg("B11"), nb::arg("B22"), nb::arg("B01"), nb::arg("B02"), nb::arg("B12"),
         nb::arg("use_galaxy"), nb::arg("gal_conv"), nb::arg("gal_ratios"),
         nb::arg("n_gal"), nb::arg("gal_psd_stride"), nb::arg("gal_t_stride"),
         nb::arg("use_spline_weights"), nb::arg("spline_weights"),
         nb::arg("spl_psd_stride"), nb::arg("spl_noise_stride"), nb::arg("spl_f_stride"),
         nb::arg("dips_mask"), nb::arg("differential_component"),
         nb::arg("num_freqs"), nb::arg("num_times"), nb::arg("num_psds"), nb::arg("num_data"),
         nb::arg("n_basis"),
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Log-likelihood per PSD with the covariance assembled from precomputed bases:\n"
         "c_k = sum_b coeffs[p, b] w_b(p, f) B_k[b, t * nf + f] + gal_ratios[t, k'] gal_conv[p, t, f]\n"
         "(f < n_gal), then the psd_likelihood_wrap algebra. B* (n_basis, num_times * num_freqs)\n"
         "contiguous, coeffs (num_psds, n_basis), data (num_data, 3, num_times * num_freqs).\n"
         "gal_conv: element strides (psd, time; 0 = same row for all times), unit stride in f;\n"
         "gal_ratios (num_times, 6) in the gal_R_avg order [00, 01, 02, 11, 12, 22].\n"
         "spline_weights: (num_psds, 2, num_freqs) multiplicative weights (row b / n_noise_par)\n"
         "addressed through the given element strides. Unused optional arrays may be empty.")
    .def("get_galactic_row_wrap", &XYZSensitivityMatrixWrap::get_galactic_row_wrap,
         nb::arg("out"), nb::arg("freqs"),
         nb::arg("Amp_all"), nb::arg("alpha_all"), nb::arg("f_1_all"), nb::arg("f_knee_all"), nb::arg("f_2_all"),
         nb::arg("num_freqs"), nb::arg("num_psds"), nb::arg("time_index"),
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "XX galactic entry rows out (num_psds, num_freqs): gal_R_avg[time_index * 6] * S_gal *\n"
         "common_tdi * noise_normalization + the alias copies, bitwise the XX entry of a\n"
         "galaxy-only get_noise_covariance_wrap call. freqs must be a prefix of the active grid.\n"
         "time_index < 0: unit R00 (galactic shape only). f = 0 gives NaN.")
    .def("get_noise_covariance_wrap", &XYZSensitivityMatrixWrap::get_noise_covariance_wrap,
         nb::arg("freqs"), nb::arg("time_indices"),
         nb::arg("Soms_d_in_all"), nb::arg("Sa_a_in_all"),
         nb::arg("Amp_all"), nb::arg("alpha_all"), nb::arg("f_1_all"), nb::arg("f_knee_all"), nb::arg("f_2_all"),
         nb::arg("spline_in_isi_oms_all"), nb::arg("spline_in_testmass_all"),
         nb::arg("c00_arr"), nb::arg("c01_arr"), nb::arg("c02_arr"),
         nb::arg("c11_arr"), nb::arg("c12_arr"), nb::arg("c22_arr"),
         nb::arg("num_freqs"), nb::arg("num_times"), nb::arg("num_psds"),
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Compute noise covariance matrices for num_psds noise-parameter sets.")
    .def("set_averaged_tfs_wrap",     &XYZSensitivityMatrixWrap::set_averaged_tfs_wrap, "Attach FD time-averaged transfer functions.")
    .def("disable_averaged_tfs_wrap", &XYZSensitivityMatrixWrap::disable_averaged_tfs_wrap, "Detach FD time-averaged transfer functions.")
    .def("set_noise_symmetry_wrap", &XYZSensitivityMatrixWrap::set_noise_symmetry_wrap, nb::arg("asymmetric"),
         "False: one OMS and one TM amplitude for all MOSAs. True: one amplitude per MOSA\n"
         "(links 12, 23, 31, 13, 32, 21); noise-amplitude arrays become (num_psds, 6).")
    .def_prop_ro("n_noise_par", &XYZSensitivityMatrixWrap::get_n_noise_par)
    .def("get_noise_tfs_mosa_wrap", &XYZSensitivityMatrixWrap::get_noise_tfs_mosa_wrap,
         nb::arg("freqs"), nb::arg("mosa_auto"), nb::arg("mosa_cross"),
         nb::arg("num_freqs"), nb::arg("num_times"), nb::arg("time_indices"),
         nb::call_guard<nb::gil_scoped_release>(),
         "Per-MOSA basis TFs: mosa_auto (num_times, 24, num_freqs), mosa_cross (num_times, 12, num_freqs).")
    .def("set_averaged_mosa_tfs_wrap", &XYZSensitivityMatrixWrap::set_averaged_mosa_tfs_wrap,
         nb::arg("mosa_auto"), nb::arg("mosa_cross"), nb::arg("nf"),
         "Attach FD time-averaged per-MOSA TFs, layouts (24, nf) and (12, nf).")
    .def("set_aliasing_wrap", &XYZSensitivityMatrixWrap::set_aliasing_wrap,
         nb::arg("alias_freqs"), nb::arg("n_alias"), nb::arg("n_grid"),
         "Add the downsampling alias terms to the covariance. alias_freqs (n_alias, n_grid) are\n"
         "signed (negative: folded from a negative frequency, cross terms conjugated);\n"
         "noise_normalization and averaged TFs must cover the extended (1 + n_alias) * n_grid grid.")
    .def("disable_aliasing_wrap", &XYZSensitivityMatrixWrap::disable_aliasing_wrap, "Drop the alias terms.")
    .def_prop_ro("n_alias", &XYZSensitivityMatrixWrap::get_n_alias)
    .def("get_inverse_det_wrap",      &XYZSensitivityMatrixWrap::get_inverse_det_wrap,
         nb::call_guard<nb::gil_scoped_release>(), "Batch invert 3x3 Hermitian matrices and compute determinants.")
    .def_rw("sensitivity_matrix", &XYZSensitivityMatrixWrap::sensitivity_matrix)
    .def("__copy__",  [](const XYZSensitivityMatrixWrap &self) {
        return XYZSensitivityMatrixWrap(self);
    })
    .def("__deepcopy__", [](const XYZSensitivityMatrixWrap &self, nb::dict) {
        return XYZSensitivityMatrixWrap(self);
    });

    // ---- XYZSensitivityMatrix (raw) ----
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<XYZSensitivityMatrix>(m, "XYZSensitivityMatrixGPU")
#else
    nb::class_<XYZSensitivityMatrix>(m, "XYZSensitivityMatrixCPU")
#endif
    .def(nb::init<double *, double *, int, double, int, bool, double *>(),
            nb::arg("averaged_ltts_arr"), nb::arg("delta_ltts_arr"), nb::arg("n_times"), nb::arg("armlength"), nb::arg("generation"), nb::arg("spline_noise"), nb::arg("noise_normalization"))
    ;

    m.def("psd_likelihood_legacy_wrap", &psd_likelihood_legacy_wrap,
          nb::call_guard<nb::gil_scoped_release>(), "Legacy PSD likelihood wrapping");
    m.def("get_psd_val_legacy_wrap", &get_psd_val_legacy_wrap,
          nb::call_guard<nb::gil_scoped_release>(), "Legacy PSD val wrapping");
    m.def("psd_likelihood", &psd_likelihood_binding,
          nb::call_guard<nb::gil_scoped_release>(), "PSD likelihood computation");
    m.def("compute_logpdf", &compute_logpdf_binding,
          nb::call_guard<nb::gil_scoped_release>(), "Compute log PDF from GMM");
}


// ============================================================================
// STFT / FD domain wrap registrations (2026-06 domains consolidation).
//
// Nanobind port of the incoming stft_tof branch's pybind11 domains_part()
// (pre-merge binding.cxx:388-444). The wrap classes live in
// binding_domains.hpp; the underlying domain classes in domains.{hpp,cu}.
// The incoming FDDomainWrap is registered as FDDomainForStftWrap{CPU,GPU}
// because the Phase-3L.1 chunked-het FDDomainWrap (binding_flr.cxx) owns
// the FDDomainWrap py-name. The TDI_XYZ/TDI_AET/TDI_AE module attrs the
// original set here are already exported in NB_MODULE below (canonical
// 1/2/3 values).
// ============================================================================

// The lengths are checked in both builds: they are host metadata, and a short array would be read
// past its end on the device.
template <typename T>
static T* cross_terms_pointer(array_type<T> input, const char* name, size_t expected) {
    if (input.size() != expected)
        throw std::invalid_argument(
            std::string("compute_cross_terms: ") + name + " has length " +
            std::to_string(input.size()) + ", expected " + std::to_string(expected) + ".");
    return input.data();
}

// STFTDomainWrap.compute_cross_terms. A function here rather than a member of the wrap class,
// because downstream packages compile binding_domains.hpp without stft_cross_terms.cu.
static void stft_domain_compute_cross_terms(
    STFTDomainWrap& self, array_type<double> cross_out, array_type<double> template_out,
    array_type<double> residual_out, array_type<std::complex<double>> template_vals,
    int num_freqs_template, array_type<int> residual_index, array_type<int> noise_index,
    array_type<int> residual_start, array_type<int> template_index,
    array_type<int> template_start, array_type<int> window_lo, array_type<int> window_hi,
    int num_tables, int num_residuals, int num_templates, int max_window_width,
    bool run_async)
{
    if ((num_tables < 0) || (num_residuals <= 0) || (num_templates <= 0) ||
        (num_freqs_template <= 0))
        throw std::invalid_argument(
            "compute_cross_terms: needs num_tables >= 0 and at least one residual, one template "
            "and one template bin.");
    size_t tables = static_cast<size_t>(num_tables);
    size_t residual_entries = tables * num_residuals;
    size_t template_entries = tables * num_templates;
    size_t template_row = static_cast<size_t>(self.domain->num_channels) *
                          self.domain->num_times * num_freqs_template;
    if (template_vals.size() % template_row != 0)
        throw std::invalid_argument(
            "compute_cross_terms: template_vals is not a whole number of template rows.");
    int num_template_rows = static_cast<int>(template_vals.size() / template_row);

    double* cross_ptr = cross_terms_pointer(cross_out, "cross_out", residual_entries * num_templates);
    double* template_ptr =
        cross_terms_pointer(template_out, "template_out", residual_entries * num_templates);
    double* residual_ptr = cross_terms_pointer(residual_out, "residual_out", residual_entries);
    int* residual_index_ptr = cross_terms_pointer(residual_index, "residual_index", residual_entries);
    int* noise_index_ptr = cross_terms_pointer(noise_index, "noise_index", residual_entries);
    int* residual_start_ptr = cross_terms_pointer(residual_start, "residual_start", residual_entries);
    int* template_index_ptr = cross_terms_pointer(template_index, "template_index", template_entries);
    int* template_start_ptr = cross_terms_pointer(template_start, "template_start", template_entries);
    int* window_lo_ptr = cross_terms_pointer(window_lo, "window_lo", tables);
    int* window_hi_ptr = cross_terms_pointer(window_hi, "window_hi", tables);

    stft_cross_terms_wrap(
        *self.domain, cross_ptr, template_ptr, residual_ptr,
        reinterpret_cast<cmplx*>(template_vals.data()), num_template_rows, num_freqs_template,
        residual_index_ptr, noise_index_ptr, residual_start_ptr, template_index_ptr,
        template_start_ptr, window_lo_ptr, window_hi_ptr, num_tables, num_residuals,
        num_templates, max_window_width, run_async);
}

// STFTFresnelWrap.sum_tracks (lat_stft_track_sum.hh). A function here rather than a member of the
// wrap class, because downstream packages compile binding_domains.hpp without
// lat_stft_track_sum.cu.
template<typename T>
static T* track_sum_pointer(array_type<T> input, const char* name, size_t expected) {
#if !(defined(__CUDA_COMPILATION__) || defined(__CUDACC__))
    if (input.size() != expected)
        throw std::invalid_argument(
            std::string("sum_tracks: ") + name + " has length " + std::to_string(input.size()) +
            ", expected " + std::to_string(expected) + ".");
#else
    (void)name; (void)expected;
#endif
    return input.data();
}

static void stft_fresnel_sum_tracks(
    STFTFresnelWrap& self, array_type<std::complex<double>> out, int num_rows, int num_channels,
    int num_segments, int num_freqs, double f_min, double scale, int num_components,
    array_type<int> component_row, array_type<int> half_width, array_type<double> amp,
    array_type<double> phase, array_type<double> f, array_type<double> fdot,
    array_type<double> slope, bool absolute_derivative)
{
    if ((num_rows <= 0) || (num_channels <= 0) || (num_segments <= 0) || (num_freqs <= 0) ||
        (num_components < 0))
        throw std::invalid_argument("sum_tracks: inconsistent sizes.");
    if (!(self.fresnel->dt > 0.0) || !(self.fresnel->df > 0.0))
        throw std::invalid_argument("sum_tracks: the STFTFresnel needs dt > 0 and df > 0.");
    size_t components = static_cast<size_t>(num_components);
    size_t tracks = components * num_channels * num_segments;
    STFTTrackSumArgs args;
    args.out = reinterpret_cast<cmplx*>(track_sum_pointer(
        out, "out", static_cast<size_t>(num_rows) * num_channels * num_segments * num_freqs));
    args.num_rows = num_rows;
    args.num_channels = num_channels;
    args.num_segments = num_segments;
    args.num_freqs = num_freqs;
    args.f_min = f_min;
    args.scale = scale;
    args.num_components = num_components;
    args.component_row = track_sum_pointer(component_row, "component_row", components);
    args.half_width = track_sum_pointer(half_width, "half_width", components * num_segments);
    args.amp = track_sum_pointer(amp, "amp", tracks);
    args.phase = track_sum_pointer(phase, "phase", tracks);
    args.f = track_sum_pointer(f, "f", tracks);
    args.fdot = track_sum_pointer(fdot, "fdot", tracks);
    args.slope = (slope.size() == 0) ? nullptr : track_sum_pointer(slope, "slope", tracks);
    args.absolute_derivative = absolute_derivative;
#if !(defined(__CUDA_COMPILATION__) || defined(__CUDACC__))
    for (size_t i = 0; i < components; i += 1)
        if ((args.component_row[i] < 0) || (args.component_row[i] >= num_rows))
            throw std::invalid_argument("sum_tracks: component_row outside [0, num_rows).");
#endif
    stft_track_sum_wrap(*self.fresnel, args);
}

// emri_mode_sum (lat_emri_mode_sum.hh): a module function, one name in every backend module
// (LISAToolsBackend.emri_mode_sum). The sizes come from t, t_knots and mkn; the other arrays are
// checked against them. Every array is C-contiguous: an input that is not (or has another dtype)
// is converted for the call; the outputs are noconvert at the def, since a converted temporary
// would receive the values and be dropped.
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
template<typename T>
using mode_sum_array = nb::ndarray<T, nb::device::cuda, nb::c_contig>;
#else
template<typename T>
using mode_sum_array = nb::ndarray<T, nb::device::cpu, nb::c_contig>;
#endif

template<typename T>
static T* mode_sum_pointer(mode_sum_array<T> input, const char* name, size_t expected) {
    if (input.size() != expected)
        throw std::invalid_argument(
            std::string("emri_mode_sum: ") + name + " has length " + std::to_string(input.size()) +
            ", expected " + std::to_string(expected) + ".");
    return input.data();
}

static void emri_mode_sum_binding(
    mode_sum_array<double> h_plus, mode_sum_array<double> h_cross, mode_sum_array<const double> t,
    double t_stop, mode_sum_array<const double> t_knots, mode_sum_array<const double> phase_coeffs,
    mode_sum_array<const int> mkn, mode_sum_array<const double> amp_re,
    mode_sum_array<const double> amp_im, double a_plus_re, double a_plus_im, double a_cross_re,
    double a_cross_im)
{
    size_t samples = t.size();
    size_t knots = t_knots.size();
    size_t harmonics = mkn.size() / 3;
    if ((knots < 1) || (mkn.size() != 3 * harmonics) || (samples > INT_MAX) || (knots > INT_MAX) ||
        (harmonics > INT_MAX))
        throw std::invalid_argument("emri_mode_sum: inconsistent sizes (no knot, or mkn not (S, 3)).");
    size_t intervals = knots - 1;
    EMRIModeSumArgs args;
    args.h_plus = mode_sum_pointer(h_plus, "h_plus", samples);
    args.h_cross = mode_sum_pointer(h_cross, "h_cross", samples);
    args.t = t.data();
    args.num_samples = static_cast<int>(samples);
    args.t_stop = t_stop;
    args.num_knots = static_cast<int>(knots);
    args.t_knots = t_knots.data();
    args.phase_coeffs = mode_sum_pointer(phase_coeffs, "phase_coeffs", intervals * 3 * 8);
    args.num_harmonics = static_cast<int>(harmonics);
    args.mkn = mkn.data();
    args.amp_re = mode_sum_pointer(amp_re, "amp_re", harmonics * intervals * 4);
    args.amp_im = mode_sum_pointer(amp_im, "amp_im", harmonics * intervals * 4);
    args.a_plus_re = a_plus_re;
    args.a_plus_im = a_plus_im;
    args.a_cross_re = a_cross_re;
    args.a_cross_im = a_cross_im;
    emri_mode_sum_wrap(args);
}

void domains_part(nb::module_ &m) {

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<STFTDomainWrap>(m, "STFTDomainWrapGPU")
#else
    nb::class_<STFTDomainWrap>(m, "STFTDomainWrapCPU")
#endif
    .def(nb::init<int, int, int, double, double, double, double, double,
                  array_type<std::complex<double>>, array_type<std::complex<double>>,
                  int, int, int, int, bool>(),
         nb::arg("num_times"), nb::arg("num_freqs"), nb::arg("num_channels"),
         nb::arg("t0"), nb::arg("f_min"), nb::arg("f_max"),
         nb::arg("dt"), nb::arg("df"),
         nb::arg("data"), nb::arg("invC"),
         nb::arg("num_data"), nb::arg("num_noise"), nb::arg("tdi_type"),
         nb::arg("num_freqs_noise") = -1, nb::arg("noise_full_grid") = false)
    .def("compute_likelihood_terms", &STFTDomainWrap::compute_likelihood_terms,
         nb::arg("d_h_out"), nb::arg("h_h_out"), nb::arg("template_vals"),
         nb::arg("start_times"), nb::arg("start_freqs"), nb::arg("num_binaries"),
         nb::arg("data_index"), nb::arg("noise_index"),
         nb::arg("n_t_template"), nb::arg("n_f_template"),
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Compute (d|h) and (h|h) likelihood terms for a batch of binaries.")
    .def("compute_cross_terms", &stft_domain_compute_cross_terms,
         nb::arg("cross_out"), nb::arg("template_out"), nb::arg("residual_out"),
         nb::arg("template_vals"), nb::arg("num_freqs_template"),
         nb::arg("residual_index"), nb::arg("noise_index"), nb::arg("residual_start"),
         nb::arg("template_index"), nb::arg("template_start"),
         nb::arg("window_lo"), nb::arg("window_hi"),
         nb::arg("num_tables"), nb::arg("num_residuals"), nb::arg("num_templates"),
         nb::arg("max_window_width"), nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Cross terms per table: (r_i|t_j), (t_j|t_j) and (r_i|r_i), each under the noise row\n"
         "of residual i, summed over the table's bin window (see stft_cross_terms.hpp).");

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<FDDomainForStftWrap>(m, "FDDomainForStftWrapGPU")
#else
    nb::class_<FDDomainForStftWrap>(m, "FDDomainForStftWrapCPU")
#endif
    .def(nb::init<int, int, double, double, double,
                  array_type<std::complex<double>>, array_type<std::complex<double>>,
                  int, int, int>(),
         nb::arg("num_freqs"), nb::arg("num_channels"),
         nb::arg("f_min"), nb::arg("f_max"), nb::arg("df"),
         nb::arg("data"), nb::arg("invC"),
         nb::arg("num_data"), nb::arg("num_noise"), nb::arg("tdi_type"))
    .def("compute_likelihood_terms", &FDDomainForStftWrap::compute_likelihood_terms,
         nb::arg("d_h_out"), nb::arg("h_h_out"), nb::arg("template_vals"),
         nb::arg("start_freqs"), nb::arg("num_binaries"),
         nb::arg("data_index"), nb::arg("noise_index"),
         nb::arg("n_f_template"),
         nb::arg("run_async") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Compute (d|h) and (h|h) likelihood terms for a batch of binaries (FD).");

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<STFTFresnelWrap>(m, "STFTFresnelWrapGPU")
#else
    nb::class_<STFTFresnelWrap>(m, "STFTFresnelWrapCPU")
#endif
    .def(nb::init<int, int, int, double, double, double, double, double, double, bool, bool, int,
                  double>(),
         nb::arg("num_times"), nb::arg("num_freqs"), nb::arg("num_channels"),
         nb::arg("t0"), nb::arg("f_min"), nb::arg("f_max"),
         nb::arg("dt"), nb::arg("df"), nb::arg("window_alpha") = 0.0,
         nb::arg("use_midpoint") = false, nb::arg("linear_envelope") = false,
         nb::arg("window_samples") = 0, nb::arg("sample_cadence") = 0.0)
    .def("compute_phase_kernel_moments", &STFTFresnelWrap::compute_phase_kernel_moments,
         nb::arg("kernel_out"), nb::arg("moment_out"), nb::arg("f_effs"),
         nb::arg("t_refs"), nb::arg("f0s"), nb::arg("fdot0s"),
         nb::arg("t_starts"), nb::arg("t_ends"), nb::arg("t_origins"), nb::arg("num"),
         nb::call_guard<nb::gil_scoped_release>(),
         "Diagnostic: the single-interval phase-kernel product and its first moment about t_ref.\n\n"
         "With psi(tau) = pi fdot0 tau^2 + 2 pi (f0 - f_eff) tau and tau measured from t_ref,\n"
         "  kernel = e^{-2 pi i f_eff (t_ref - t_origin)} sqrt(2 |fdot0|) int e^{i psi} dtau,\n"
         "  moment = the same integral with an extra tau in the integrand.\n"
         "Both are the quantities the windowed evaluator sums over its seven Tukey terms, so they\n"
         "can be compared directly with the integrals rather than with another implementation.")
    .def("compute_fresnel_functions", &STFTFresnelWrap::compute_fresnel_functions,
         nb::arg("cosine_out"), nb::arg("sine_out"), nb::arg("aux_f_out"),
         nb::arg("aux_g_out"), nb::arg("slope_f_out"), nb::arg("slope_g_out"),
         nb::arg("arguments"), nb::arg("num"),
         nb::call_guard<nb::gil_scoped_release>(),
         "Diagnostic: the shared Fresnel functions of lat_fresnel.hh at each argument x.\n\n"
         "cosine_out and sine_out receive C(x) and S(x); aux_f_out and aux_g_out the auxiliary\n"
         "functions f and g at |x|, and slope_f_out and slope_g_out their derivatives in |x|.\n"
         "f, g and their derivatives come from the auxiliary branch and hold for |x| > 1.6.")
    .def("sum_tracks", &stft_fresnel_sum_tracks,
         nb::arg("out"), nb::arg("num_rows"), nb::arg("num_channels"), nb::arg("num_segments"),
         nb::arg("num_freqs"), nb::arg("f_min"), nb::arg("scale"), nb::arg("num_components"),
         nb::arg("component_row"), nb::arg("half_width"), nb::arg("amp"), nb::arg("phase"),
         nb::arg("f"), nb::arg("fdot"), nb::arg("slope"), nb::arg("absolute_derivative") = false,
         nb::call_guard<nb::gil_scoped_release>(),
         "Add the windowed transforms of chirping tracks into dense STFT templates\n"
         "(see lat_stft_track_sum.hh). slope may be an empty array (constant envelope).")
    .def("compute_fourier_values", &STFTFresnelWrap::compute_fourier_values,
         nb::arg("output"), nb::arg("amps"), nb::arg("phase0s"),
         nb::arg("f0s"), nb::arg("fdot0s"), nb::arg("t0s"),
         nb::arg("freqs"), nb::arg("window_factor"),
         nb::arg("num_binaries"), nb::arg("num_freqs"),
         nb::call_guard<nb::gil_scoped_release>(),
         "Compute Fresnel-based Fourier values for a batch of binaries.\n\n"
         "linear_envelope has NO effect here (by design): this API receives\n"
         "no response stencil, hence no per-segment amplitude slope; the\n"
         "envelope correction acts only on the likelihood/fill paths where\n"
         "FresnelColumn::setup derives the slope from the +-D TDI samples.");
}


NB_MODULE(pycppdetector, m) {
    m.doc() = "Orbits/Detector/Response C++ plug-in"; // Optional module docstring

    // Phase 3L.7k (2026-06-04): TDI_XYZ / TDI_AET / TDI_AE module-level
    // attrs migrated from the (now-retiring) fastlisaresponse_backend_*.
    // tdionthefly module so LISAToolsBackendMethods.TDITypeDict can be
    // populated from lisatools_backend_*.pycppdetector directly.
    m.attr("TDI_XYZ") = TDI_XYZ;
    m.attr("TDI_AET") = TDI_AET;
    m.attr("TDI_AE")  = TDI_AE;

    // Call initialization functions from other files
    detector_part(m);
    // Phase 3E: LISA-response wrappers (LISAResponseWrap, TDIConfigWrap).
    // Defined in binding_flr.cxx, absorbed from lisa-on-gpu.
    // (The legacy OrbitsWrap_responselisa was deleted at Phase 3L.7p
    // 2026-06-04 in favor of the canonical OrbitsWrap; CubicSplineWrap
    // moved to GBT's `interp` module 2026-06-10.)
    response_part(m);
    mbh_hermite_part(m);
    reftemplate_part(m);
    ragged_tdi_part(m);
    direct_family_part(m);
    // 2026-06 domains consolidation: STFT/FD domain wraps (STFTDomainWrap,
    // FDDomainForStftWrap, STFTFresnelWrap) from binding_domains.hpp.
    domains_part(m);
    // EMRI mode sum of the exact-fill path (lat_emri_mode_sum.hh); its index limit is defined
    // there only, and read by the Python side from this attribute.
    m.attr("EMRI_MODE_SUM_MAX_INDEX") = EMRI_MODE_SUM_MAX_INDEX;
    m.def("emri_mode_sum", &emri_mode_sum_binding,
          nb::arg("h_plus").noconvert(), nb::arg("h_cross").noconvert(), nb::arg("t"),
          nb::arg("t_stop"), nb::arg("t_knots"), nb::arg("phase_coeffs"), nb::arg("mkn"),
          nb::arg("amp_re"), nb::arg("amp_im"), nb::arg("a_plus_re"), nb::arg("a_plus_im"),
          nb::arg("a_cross_re"), nb::arg("a_cross_im"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Polarizations h_plus, h_cross (N,) of one EMRI template at the times t (N,), summed over\n"
          "its S harmonics (see lat_emri_mode_sum.hh): t_knots (K,), phase_coeffs (K-1, 3, 8),\n"
          "mkn (S, 3) int32, amp_re and amp_im (S, K-1, 4), flat. h_plus and h_cross must be\n"
          "C-contiguous float64 (written in place, never converted); the inputs are converted to\n"
          "C-contiguous float64 / int32 when needed. Zero outside [t_knots[0], t_stop]; NaN\n"
          "everywhere if an |index| exceeds EMRI_MODE_SUM_MAX_INDEX.");
    m.def("check_orbits", &check_orbits, "Make sure that we can insert orbits properly.");

    m.def("get_module_path_cpp", &get_module_path, "Returns the file path of the module");
    m.def("check_12", &check_12, "Check12");

    try {
        std::string path_at_init = nb::cast<std::string>(m.attr("__file__"));
        // std::cout << "Module loaded from: " << path_at_init << std::endl;
        m.attr("module_dir") = nb::cast(path_at_init.substr(0, path_at_init.find_last_of("/\\")));
    } catch (nb::python_error &e) {
         // Handle potential error here, e.g., by logging or setting a default value
        std::cerr << "Could not capture __file__ at init time." << std::endl;
        e.restore(); // Restore exception state for proper Python handling
        PyErr_Clear();
    }
}
