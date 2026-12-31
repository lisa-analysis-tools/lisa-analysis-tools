"""R2, galactic binaries: the lookup likelihood production uses, on fixed inputs.

The engine comes from the stock builder (``build_gb_wdm_comp``, ``GB_LIKELIHOOD=lookup``)
with the 9-month kernel sizes, on a 30-day grid with the production layer (1 hour). The
residual is noise drawn from the production noise model plus one time-domain tone per
source, so it does not depend on the templates under test. The sky frame is
that of ``ESAOrbits``; the lookup table is built here, in a temporary folder.

Pinned: ``<d|h>``, ``<h|h>`` and the phase quadrature of the lookup scorer, the lookup
template, and the two quantities that still come from the chunked-heterodyne engine in
production, the swap inner products and the F-statistic.

Parity: the lookup scorer against the chunked-heterodyne engine, and both templates
against the dense time-domain response transformed to the WDM grid. Two of the sources
are seen edge on, with a polarisation that takes the response of one channel through zero
during the run.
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

#: ``amp, f0, fdot, fddot, phi0, inc, psi, lam, beta``: the carrier at different offsets
#: inside its layer, up and down chirps, and two edge-on sources (rows 1 and 4) whose
#: response crosses zero, in Y and in Z.
SOURCES = np.array([
    [3.0e-22, 1.32e-3, 3.0e-18, 0.0, 0.3, 0.6, 0.4, 1.5, 0.3],
    [2.5e-22, 3.105e-3, 6.0e-17, 0.0, 1.2, np.pi / 2, 0.3, 4.0, -0.6],
    [6.0e-23, 6.03e-3, -8.0e-16, 0.0, 5.0, 2.3, 2.1, 0.2, 1.1],
    [3.0e-23, 1.1012e-2, 7.0e-15, 0.0, 2.2, 1.1, 0.1, 5.5, -1.2],
    [5.0e-23, 2.0061e-2, 5.0e-14, 0.0, 4.1, np.pi / 2, 1.08, 3.1, 0.05],
])


@functools.lru_cache(maxsize=1)
def setup():
    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp

    wdm = wdm_grid(NF, NT, DT, EDGE)
    backend = noise_backend(wdm)
    amp, f0, fdot = SOURCES[:, :3].T
    tones = np.column_stack([0.3 * amp * np.minimum(f0 / 3e-3, 2.0) ** 3, f0, fdot])
    acs = []
    for w in range(WALKERS):
        noise = backend.matrix_from_params(
            f"walker_{w}", np.array(PSD_LEVELS) * (1 + 0.05 * w), galfor_params=GALFOR_LEVELS)
        acs.append(AnalysisContainer(residual(wdm, noise.sens_mat, tones, seed=100 + w), noise))

    info = production("gb")
    info.t0 = DATA_T0
    general = SimpleNamespace(domain_settings=wdm, data_t0=DATA_T0, force_backend="cpu",
                              gpu_orbits=orbits(wdm.Tobs))
    with tempfile.TemporaryDirectory() as folder:
        info.lookup_table_path = build_lookup_table(folder)
        lookup = build_gb_wdm_comp(info, general, branch="gb")
    info.likelihood = "chunked"
    chunked = build_gb_wdm_comp(info, general, branch="gb")
    return SimpleNamespace(wdm=wdm, acs=AnalysisContainerArray(acs), lookup=lookup,
                           chunked=chunked, orbits=general.gpu_orbits,
                           covariance=acs[0].sens_mat.sens_mat.real)


def rows():
    """Each source against each walker: parameters and the walker index."""
    return np.tile(SOURCES, (WALKERS, 1)), np.repeat(np.arange(WALKERS), len(SOURCES)).astype(np.int32)


def score(engine):
    """``ll, d_h, h_h, d_h_im`` of every source against every walker."""
    params, walker = rows()
    ll = engine.get_ll_wdm(params, setup().acs, data_index=walker, noise_index=walker)
    return tuple(np.array(a) for a in (ll, engine.d_h_out, engine.h_h_out, engine.d_h_im_out))


def template(engine, source, **kwargs):
    s = setup()
    out = np.zeros((3,) + s.wdm.basis_shape_active)
    engine.fill_global_wdm(SOURCES[source], out, **kwargs)
    return out


def time_domain(source):
    """The TDI response of one source at 4096 times over the run (``GBTDIonTheFly``)."""
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.response.tdionfly import GBTDIonTheFly

    s = setup()
    generator = GBTDIonTheFly(
        DATA_T0 + np.linspace(0.0, (s.wdm.N - 1) * DT, 4096), s.wdm.Tobs, DATA_T0, 1.0 / DT, 1,
        tdi_config=TDIConfig("2nd generation", force_backend="cpu"), orbits=s.orbits,
        tdi_chan="XYZ", force_backend="cpu")
    return generator(*SOURCES[source][:, None], return_spline=True)


def dense_template(source):
    """The same source through the time domain: response, spline to 20 s, WDM transform."""
    from lisatools.domains import TDSettings, TDSignal

    s = setup()
    channels = time_domain(source).eval_tdi(DATA_T0 + np.arange(s.wdm.N) * DT)
    td = TDSettings(s.wdm.N, DT, force_backend="cpu")
    return TDSignal(np.asarray(channels).reshape(3, -1), td).wdmtransform(s.wdm).arr


def compute():
    s = setup()
    ll, d_h, h_h, d_h_im = score(s.lookup)
    out = {"lookup/ll": scaled(ll, h_h), "lookup/d_h": scaled(d_h, h_h), "lookup/h_h": h_h,
           "lookup/d_h_im": scaled(d_h_im, h_h)}

    for i, f0 in enumerate(SOURCES[:, 1]):
        filled = template(s.lookup, i)
        m = int(f0 / s.wdm.layer_df) - s.wdm.ind_min_f
        near = filled[:, max(m - 1, 0):m + 3]
        out[f"template_{i}/layer_norms"] = scaled(norms(near), norms(near).max())
        out[f"template_{i}/carrier_layer"] = scaled(near[:, 1, ::100], np.abs(near).max())

    add, remove = SOURCES[:-1].copy(), SOURCES[:-1].copy()
    add[:, 0] *= 1.1
    add[:, 1] += 2e-7
    add[:, 4] += 0.5
    walker = np.arange(len(add), dtype=np.int32) % WALKERS
    swap = s.chunked.get_swap_ll_wdm(add, remove, s.acs, data_index=walker, noise_index=walker)
    size = np.sqrt(np.asarray(swap[4]) * np.asarray(swap[5]))
    for name, values in zip(("d_h_add", "d_h_remove", "add_add", "remove_remove", "add_remove"),
                            swap[2:]):
        out[f"swap/{name}"] = scaled(values, size)

    N, M = s.chunked.get_fstat_ll_wdm(SOURCES, s.acs)
    M = np.asarray(M)
    size = np.sqrt(M[:, [0, 4, 7, 9]])
    i, j = np.triu_indices(4)
    out["fstat/N"] = scaled(N, size)
    out["fstat/M"] = scaled(M, size[:, i] * size[:, j])
    return out


class GBReferenceTest(ReferenceTest):
    def test_matches_the_record(self):
        self.assert_matches_record("gb", compute())

    def test_lookup_agrees_with_chunked(self):
        """The inner products, relative to ``<h|h>``. Seen: up to 1.5e-5."""
        s = setup()
        lookup, chunked = score(s.lookup), score(s.chunked)
        for name, a, b in zip(("ll", "d_h", "h_h", "d_h_im"), lookup, chunked):
            error = np.abs(a - b) / chunked[2]
            self.assertLess(error.max(), 5e-5, f"{name}: {error}")

    def test_templates_agree_with_the_time_domain(self):
        """mm5 and mm2 against the dense response. Seen: 2e-11 (lookup), 2e-9 (chunked)."""
        s = setup()
        for i, f0 in enumerate(SOURCES[:, 1]):
            dense = dense_template(i)
            for engine, limit, kwargs in ((s.lookup, 1e-10, {}),
                                          (s.chunked, 1e-8, {"m_band_half_width": 3})):
                with self.subTest(source=i, engine=type(engine).__name__):
                    fast = template(engine, i, **kwargs)
                    for mismatch in narrowband_mismatches(fast, dense, s.covariance, s.wdm, f0):
                        self.assertLess(abs(mismatch), limit)
                    # the overlap is normalised, so the amplitude is checked on its own
                    self.assertLess(abs(norms(fast.ravel()) / norms(dense.ravel()) - 1), 1e-5)

    def test_the_edge_on_sources_pass_through_zero(self):
        """Guards the choice of angles: without a null, rows 1 and 4 test nothing special."""
        for source, channel in ((1, 1), (4, 2)):
            envelope = np.abs(time_domain(source).tdi_amp[0, channel])
            self.assertLess(envelope.min() / envelope.max(), 0.005)


if __name__ == "__main__":
    unittest.main()
