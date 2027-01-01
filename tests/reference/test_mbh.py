"""R2, massive black holes: the batched windowed likelihood production uses, on fixed inputs.

The windowed generator comes from the stock builder (``get_mbh_windowed_gen``,
``MBH_LIKELIHOOD=batched``) with the 9-month settings (modes, tolerances, response order,
a window lattice of twice the data step), on a 15-day grid with the production layer
(1 hour). The data step is 5 s here and 2.5 s in production, so the window lattice is 10 s
here and 5 s there. To fit a laptop the window is 2 days before the merger and 1
after, instead of 90 and 10, with shorter margins. The residual is noise drawn from the production
noise model plus time-domain tones. The epoch of the merger times is off the data lattice,
so its snapping is included.

Pinned: ``<d|h>`` and ``<h|h>`` of the move's scorer, and the windowed templates.

The parity check, against the per-row generator, is ``test_mbh_per_row.py``: each of the
two paths takes JAX half a minute and 1.3 GB to compile, whatever the number of rows.

The waveforms come from phentax on JAX. Another version of either can change them: the
record names both.
"""

import functools
import unittest
from types import SimpleNamespace

import numpy as np

from tests.reference.fixed_inputs import (
    DATA_T0,
    GALFOR_LEVELS,
    PSD_LEVELS,
    ReferenceTest,
    noise_backend,
    norms,
    orbits,
    production,
    residual,
    scaled,
    wdm_grid,
)

NF, DT, NT, EDGE = 720, 5.0, 360, 60
WALKERS, DAY = 2, 86400.0
#: The epoch the merger times count from, off the data lattice.
WAVEFORM_T0 = DATA_T0 - 1003.7

#: The waveform basis: ``m1, m2, s1z, s2z, dist [Mpc], phi_ref, iota, psi, ra, dec,
#: t_plunge [s]``. One merger near day 8, with the scatter of a set of proposals.
ROWS = np.array([
    [1.2e6, 6.0e5, 0.30, 0.20, 2.0e4, 0.3, 0.9, 0.4, 1.0, 0.2, 8.00 * DAY],
    [1.3e6, 5.0e5, -0.20, 0.40, 2.4e4, 2.1, 1.5, 1.1, 4.1, -0.7, 8.01 * DAY],
    [9.0e5, 8.5e5, 0.70, 0.65, 3.0e4, 5.0, 2.4, 2.8, 2.5, 1.1, 7.99 * DAY],
])
#: The walker each row is scored against.
WALKER = np.array([0, 1, 0], dtype=np.int32)


@functools.lru_cache(maxsize=1)
def setup():
    from eryn.moves import StretchMove
    from eryn.prior import ProbDistContainer, uniform_dist

    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.domains import TDSettings
    from lisatools.globalfit.moves import MBHBatchedLikeMove
    from lisatools.globalfit.stock.erebor import source_runtime

    wdm = wdm_grid(NF, NT, DT, EDGE)
    general = SimpleNamespace(
        gpus=None, orbits=orbits(wdm.Tobs), gpu_orbits=None, domain_settings=wdm,
        force_backend="cpu", data_t0=DATA_T0, Tobs=wdm.Tobs, dt=DT,
        window_alpha=4 * wdm.layer_dt / wdm.Tobs,       # two layers at each end
        data_td_settings=TDSettings(wdm.N, DT, t0=DATA_T0, force_backend="cpu"))
    mbh = production("mbh")
    mbh.window_before_days, mbh.window_after_days = 2.0, 1.0
    mbh.window_pad_days, mbh.window_margin_days = 0.5, 0.25
    config = dict(
        source_runtime.resolve_mbh_batched_cfg(mbh, domain_settings=wdm),
        nchannels=3, tdi_gen_str="2nd generation", tdi_chan="XYZ", mbh_waveform_t0=WAVEFORM_T0)
    config["mbh_phenom_kwargs"] = dict(
        waveform_duration=config["mbh_waveform_duration"], higher_modes=mbh.higher_modes,
        phenom_tol=mbh.phenom_tol, start_freq=mbh.start_freq, response_order=mbh.response_order,
        buffer_time=mbh.buffer_time, min_freq=wdm.min_freq, max_freq=wdm.max_freq)

    backend = noise_backend(wdm)
    per_row = source_runtime.get_mbh_phenom_gen(general, config).get_signals_for_residuals
    acs = []
    for w in range(WALKERS):
        noise = backend.matrix_from_params(
            f"walker_{w}", np.array(PSD_LEVELS) * (1 + 0.05 * w), galfor_params=GALFOR_LEVELS)
        tones = [(2e-21, 1.1e-3, 0.0), (4e-21, 4.03e-3, 0.0)]
        container = AnalysisContainer(residual(wdm, noise.sens_mat, tones, seed=400 + w), noise)
        container.signal_gen = {"mbh": per_row}
        acs.append(container)
    acs = AnalysisContainerArray(acs)
    move = MBHBatchedLikeMove(
        "mbh", (1, WALKERS, 1, 11), per_row, {}, {}, acs, 1, None,
        {"mbh": ProbDistContainer({i: uniform_dist(-1e10, 1e10) for i in range(11)})},
        [(StretchMove(), 1.0)], betas_all=np.ones((1, 1)),
        batched_gen=source_runtime.get_mbh_windowed_gen(general, config),
        batch_max_size=config["mbh_batch_max_size"], window_before=config["mbh_window_before"],
        window_after=config["mbh_window_after"], window_pad=config["mbh_window_pad"],
        window_margin=config["mbh_window_margin"], name="mbh reference")
    move._current_leaf = 0
    move.setup_likelihood_here(ROWS)
    return SimpleNamespace(wdm=wdm, acs=acs, move=move, per_row=per_row,
                           covariance=acs[0].sens_mat.sens_mat.real)


def compute():
    s = setup()
    ll = s.move.compute_like(ROWS, WALKER)
    if s.move.n_batch_fallbacks or s.move.n_generate_failures:
        raise AssertionError(f"the batched path fell back: {s.move.last_batch_error}")
    d_h, h_h = s.move._last_d_h, s.move._last_h_h
    out = {"d_h": scaled(d_h, h_h), "h_h": h_h, "ll": ll}
    template = s.move._generate(s.move.batched_gen, ROWS)
    out["box"] = np.array(template.shape + (template.settings.ind_min_f, template.settings.ind_min_t))
    for i, h in enumerate(np.asarray(template.arr)):
        peak = norms(h).max()
        out[f"template_{i}/layer_norms"] = scaled(norms(h)[:, ::16], peak)
        out[f"template_{i}/time_norms"] = scaled(norms(h, axis=-2)[:, ::24], peak)
    return out


class MBHReferenceTest(ReferenceTest):
    def test_matches_the_record(self):
        self.assert_matches_record("mbh", compute())


if __name__ == "__main__":
    unittest.main()
