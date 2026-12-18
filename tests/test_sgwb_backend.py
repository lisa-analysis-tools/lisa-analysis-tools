"""Window-convolved isotropic SGWB in :class:`XYZSensitivityBackend` (:mod:`lisatools.sgwb_convolution`).

Reference: the legacy path, i.e. the exact unconvolved SGWB covariance (no low-rank step) added to the
unconvolved instrument + galaxy entries, convolved on the full circle (``_convolve_matrix_components``) and
fed to ``psd_likelihood_wrap`` as an external matrix. CPU, ESA orbits (breathing arms: rank > 1 in STFT),
synthetic filters and an alias grid at negative frequencies (conjugated cross terms).
"""

import unittest

import numpy as np

from lisatools import sgwb_convolution
from lisatools.detector import ESAOrbits
from lisatools.domains import FDSettings, STFTSettings
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.utils.utility import windowfun

DT, FMIN, FS = 10.0, 2e-3, 0.1


def _h2(x):
    return 1.0 / (1.0 + (np.abs(x) / 0.05) ** 8)


def _backend(settings, n_window, t0):
    f = np.asarray(settings.f_arr)
    fa = f - FS
    window, _ = windowfun("tukey", n_window, alpha=min(1.0, (1 / FMIN) / (n_window * DT)))
    return XYZSensitivityBackend(
        ESAOrbits(force_backend="cpu"), settings, tdi_generation=2, force_backend="cpu",
        window_values=np.asarray(window), convolve_window=True,
        filters_response=_h2(f), alias_frequencies=fa[None], alias_filters_response=_h2(fa)[None],
        galactic_grid_kwargs=dict(R_d=2.0, z_d=0.17, t0=t0, f_b=0.65, r_b=1.7, N_lambda=30, N_beta=20),
        sgwb_kwargs=dict(stochastic_fn="PowerLawSGWB", n_theta=8, n_phi=16),
    )


def _entries(c9):
    """(P, NT, 9, NF) rows -> the 6 entries (P, NT * NF) in the 00, 11, 22, 01, 02, 12 order."""
    P = c9.shape[0]
    e = [c9[:, :, 0], c9[:, :, 1], c9[:, :, 2], c9[:, :, 3] + 1j * c9[:, :, 4],
         c9[:, :, 5] + 1j * c9[:, :, 6], c9[:, :, 7] + 1j * c9[:, :, 8]]
    return [np.ascontiguousarray(x.reshape(P, -1)) for x in e]


class SGWBBackendTest(unittest.TestCase):
    def _check(self, B):
        P = 3
        rng = np.random.default_rng(0)
        Soms, Sa = 15e-12 * (1 + 0.02 * rng.standard_normal(P)), 3e-15 * (1 + 0.02 * rng.standard_normal(P))
        gal = [np.full(P, v) for v in (10**-43.7, 1.8, 2e-3, 3e-3, 8e-4)]
        sg = np.array([[-11.0, 0.0], [-10.5, 0.67], [-11.5, -0.5]])
        total = B.num_times * B.num_freqs

        # convolved SGWB covariance: new (low rank, short circle) vs legacy (exact, full circle)
        unconv = _entries(sgwb_convolution.sgwb_unconvolved_cov(B, sg))
        ref = B._convolve_matrix_components(*unconv, num_psds=P)
        new = _entries(sgwb_convolution.sgwb_extra_cov(B, sg))
        diag = np.maximum.reduce([np.abs(ref[k]) for k in range(3)])
        for k in range(6):
            self.assertLess(np.max(np.abs(new[k] - ref[k]) / diag), 1e-8)

        # likelihood: fused kernel with extra_cov vs legacy kernel on the externally convolved total
        inst = B._compute_matrix_elements(B.f_arr, Soms, Sa, *gal, None, None, run_async=False, convolve_window=False)
        tot = [np.ascontiguousarray(np.asarray(inst[k]).reshape(P, total) + unconv[k]) for k in range(6)]
        c = [np.ascontiguousarray(e).ravel() for e in B._convolve_matrix_components(*tot, num_psds=P)]
        sd = np.sqrt(np.abs(np.stack([c[k].reshape(P, total)[0] for k in range(3)])) / (4 * B.basis_settings.differential_component))
        data = np.stack([sd * (rng.standard_normal(sd.shape) + 1j * rng.standard_normal(sd.shape)) / np.sqrt(2)
                         for _ in range(P)]).ravel()
        idx = np.arange(P, dtype=np.int32)
        ll_ref = np.zeros(P)
        B.pycpp_sensitivity_matrix.psd_likelihood_wrap(
            ll_ref, B.f_arr, data, idx, np.asarray(B.time_indices), Soms, Sa, *gal, np.empty(0), np.empty(0),
            B.basis_settings.differential_component, B.num_freqs, B.num_times, B.dips_mask, P, *c, True, False)
        ll_new = B.compute_log_like(data, idx, Soms, Sa, *gal, sgwb_params_all=sg)
        ll_nosg = B.compute_log_like(data, idx, Soms, Sa, *gal)
        np.testing.assert_allclose(ll_new, ll_ref, rtol=1e-11, atol=0)
        self.assertTrue(np.all(ll_new != ll_nosg) and np.max(np.abs(ll_new - ll_nosg)) > 1.0)  # the SGWB is visible

        # psd_batch_size chunking: identical
        B.psd_batch_size = 2
        np.testing.assert_array_equal(B.compute_log_like(data, idx, Soms, Sa, *gal, sgwb_params_all=sg), ll_new)
        B.psd_batch_size = None

    def test_stft(self):
        orb = ESAOrbits(force_backend="cpu")
        t0 = float(np.asarray(orb.t_base).min() + 30 * 86400)
        big_dt = 7200.0
        times = t0 + np.arange(int(3 * big_dt / DT)) * DT
        st = STFTSettings.make_factory(big_dt=big_dt, min_freq=FMIN, max_freq=0.0499)(times=times, dt=DT, force_backend="cpu")
        B = _backend(st, st.get_nperseg(DT), t0)
        self.assertGreater(sgwb_convolution.get_sgwb_setup(B)["rank"], 1)
        self._check(B)

    def test_fd(self):
        orb = ESAOrbits(force_backend="cpu")
        t0 = float(np.asarray(orb.t_base).min() + 30 * 86400)
        Nt = int(round(0.5 * 86400 / DT))
        fd = FDSettings(N=Nt // 2 + 1, df=1.0 / (Nt * DT), min_freq=FMIN, max_freq=0.0499, force_backend="cpu")
        B = _backend(fd, Nt, t0)
        self.assertEqual(sgwb_convolution.get_sgwb_setup(B)["rank"], 1)
        self._check(B)

    def test_requires_fast_window_convolution(self):
        orb = ESAOrbits(force_backend="cpu")
        t0 = float(np.asarray(orb.t_base).min() + 30 * 86400)
        Nt = int(round(0.25 * 86400 / DT))
        fd = FDSettings(N=Nt // 2 + 1, df=1.0 / (Nt * DT), min_freq=FMIN, max_freq=0.0499, force_backend="cpu")
        B = _backend(fd, Nt, t0)
        B.window_convolution_mode = "legacy"
        data = np.zeros(3 * B.num_times * B.num_freqs, dtype=complex)
        with self.assertRaises(NotImplementedError):
            B.compute_log_like(data, np.zeros(1, np.int32), 15e-12, 3e-15, 0.0, 1.0, 1.0, 1.0, 1.0,
                               sgwb_params_all=np.array([[-11.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
