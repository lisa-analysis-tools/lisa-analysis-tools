"""R2, stellar-origin binaries: the lookup likelihood production uses, on fixed inputs.

The engine comes from the stock builder (``get_sobbh_lookup_comp``,
``SOBBH_LIKELIHOOD=lookup``) with the 9-month settings, on a 30-day grid with the
production layer (1 hour). The residual is noise drawn from the production noise model
plus one time-domain tone per source. The lookup table is built here, in a temporary
folder, with the narrow GB sweep range: these sources stay well inside it.

Pinned: ``<d|h>`` and ``<h|h>`` of the scorer, and the filled template.

Parity: the scorer against the chunked-heterodyne engine, and the template against the
exact on-the-fly generator transformed to the WDM grid. The last source is seen edge on,
with a zero in the Y response during the run.
"""

import functools
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from tests.reference.fixed_inputs import (
    DATA_T0,
    GALFOR_LEVELS,
    PSD_LEVELS,
    ReferenceTest,
    build_lookup_table,
    narrowband_mismatches,
    noise_backend,
    norms,
    orbits,
    production,
    residual,
    scaled,
    wdm_grid,
)

NF, DT, NT, EDGE = 180, 20.0, 720, 60
WALKERS = 2

#: The waveform basis: ``m1, m2, s1, s2, dist [Gpc], inc, f_low, ra, dec, psi, phi0``.
SOURCES = np.array([
    [60.0, 55.0, 0.1, 0.2, 0.010, 1.27, 6.0e-3, 3.1, 0.2, 0.7, 1.1],
    [35.0, 30.0, -0.3, 0.1, 0.005, 0.5, 1.21e-2, 1.0, -0.7, 2.0, 4.0],
    [85.0, 40.0, 0.6, -0.2, 0.012, 2.2, 1.85e-2, 5.2, 1.0, 1.3, 0.2],
    [50.0, 45.0, 0.0, 0.0, 0.004, np.pi / 2, 9.03e-3, 4.0, -0.6, 0.3, 2.4],
])


@functools.lru_cache(maxsize=1)
def setup():
    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.domains import TDSettings
    from lisatools.globalfit.moves import SOBBHChunkedLikeMove
    from lisatools.globalfit.stock.erebor import source_runtime

    wdm = wdm_grid(NF, NT, DT, EDGE)
    backend = noise_backend(wdm)
    tones = [(a, f, 0.0) for a, f in zip((4e-22, 8e-22, 5e-22, 8e-22), SOURCES[:, 6])]
    acs = []
    for w in range(WALKERS):
        noise = backend.matrix_from_params(
            f"walker_{w}", np.array(PSD_LEVELS) * (1 + 0.05 * w), galfor_params=GALFOR_LEVELS)
        acs.append(AnalysisContainer(residual(wdm, noise.sens_mat, tones, seed=300 + w), noise))

    general = SimpleNamespace(
        gpus=None, orbits=orbits(wdm.Tobs), gpu_orbits=None, domain_settings=wdm,
        force_backend="cpu", data_t0=DATA_T0, Tobs=wdm.Tobs, dt=DT,
        data_td_settings=TDSettings(wdm.N, DT, force_backend="cpu"))
    config = {f"sobbh_{k}": v for k, v in vars(production("sobbh")).items()}
    config.update(nchannels=3, tdi_gen_str="2nd generation", tdi_chan="XYZ",
                  sobbh_reference_time=DATA_T0, sobbh_use_tdionfly=True)
    with tempfile.TemporaryDirectory() as folder:
        config["sobbh_lookup_table_path"] = build_lookup_table(folder)
        lookup = source_runtime.get_sobbh_lookup_comp(general, config)
    # The recorded chunk (32 layers, 4 of overlap) is for strong chirps and is only good to
    # a mismatch of 3e-4 here; the longer chunk of the GB engine makes a sharper check.
    config.update(sobbh_nt_sub=256, sobbh_n_pad=32)
    return SimpleNamespace(
        wdm=wdm, acs=AnalysisContainerArray(acs), lookup=lookup,
        chunked=source_runtime.get_sobbh_chunked_comp(general, config),
        exact=source_runtime.get_sobbh_wave_wrap(general, config),
        rows=SOBBHChunkedLikeMove.to_chunked_basis(SOURCES), config=config,
        covariance=acs[0].sens_mat.sens_mat.real)


def score(engine):
    """``ll, d_h, h_h`` of every source against every walker."""
    s = setup()
    walker = np.repeat(np.arange(WALKERS), len(SOURCES)).astype(np.int32)
    ll = engine.get_ll_wdm(np.tile(s.rows, (WALKERS, 1)), s.acs, data_index=walker,
                           noise_index=walker,
                           m_band_half_width=int(s.config["sobbh_m_band_half_width"]))
    return tuple(np.array(a) for a in (ll, engine.d_h_out, engine.h_h_out))


def template(engine, source):
    s = setup()
    out = np.zeros((3,) + s.wdm.basis_shape_active)
    engine.fill_global_wdm(s.rows[source:source + 1], out,
                           m_band_half_width=int(s.config["sobbh_fill_m_band_half_width"]))
    return out


def compute():
    s = setup()
    ll, d_h, h_h = score(s.lookup)
    out = {"lookup/ll": scaled(ll, h_h), "lookup/d_h": scaled(d_h, h_h), "lookup/h_h": h_h}
    for i, f0 in enumerate(SOURCES[:, 6]):
        filled = template(s.lookup, i)
        m = int(f0 / s.wdm.layer_df) - s.wdm.ind_min_f
        near = filled[:, m - 1:m + 3]
        out[f"template_{i}/layer_norms"] = scaled(norms(near), norms(near).max())
        out[f"template_{i}/carrier_layer"] = scaled(near[:, 1, ::100], np.abs(near).max())
    return out


class SOBBHReferenceTest(ReferenceTest):
    def test_matches_the_record(self):
        self.assert_matches_record("sobbh", compute())

    def test_lookup_agrees_with_chunked(self):
        """The inner products, relative to ``<h|h>``. Seen: 3e-4 and 2e-5."""
        s = setup()
        (ll, d_h, h_h), (ll_c, d_h_c, h_h_c) = score(s.lookup), score(s.chunked)
        self.assertLess(np.abs(ll - ll_c).max() / h_h_c.min(), 1e-3)
        self.assertLess((np.abs(d_h - d_h_c) / h_h_c).max(), 1e-3)
        self.assertLess(np.abs(h_h / h_h_c - 1).max(), 1e-4)

    def test_template_agrees_with_the_exact_generator(self):
        """mm5 and mm2. Seen: 2e-10, 2e-9, 2e-7 (strong chirp), 7e-7 (the zero in Y)."""
        s = setup()
        for i, limit in enumerate((1e-9, 1e-8, 1e-6, 2e-6)):
            with self.subTest(source=i):
                exact, fast = np.asarray(s.exact(*SOURCES[i]).arr), template(s.lookup, i)
                for mismatch in narrowband_mismatches(
                        fast, exact, s.covariance, s.wdm, SOURCES[i, 6]):
                    self.assertLess(abs(mismatch), limit)
                self.assertLess(abs(norms(fast.ravel()) / norms(exact.ravel()) - 1), 3e-5)


if __name__ == "__main__":
    unittest.main()
