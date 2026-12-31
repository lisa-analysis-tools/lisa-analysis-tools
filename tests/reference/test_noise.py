"""R2, noise: the production noise model and its WDM likelihood on fixed inputs.

Unequal-arm XYZ instrument noise plus the galactic foreground with the packaged time
modulation, ``wdm_psd_method="layer_calibrated"``, on a 30-day grid with the production
layer (1 hour), band and edge crop. The link delays and the residuals are made here.

Pinned: the WDM transform of white noise, the covariance, and the log-likelihood of the
walker-batched route production uses. Parity: the per-walker route (``PSD_BATCH=0``).
"""

import functools
import unittest
from types import SimpleNamespace

import numpy as np

from tests.reference.fixed_inputs import (
    GALFOR_LEVELS,
    PSD_LEVELS,
    ReferenceTest,
    draw_noise,
    noise_backend,
    norms,
    wdm_grid,
)

NF, DT, NT, EDGE = 720, 5.0, 720, 60
WALKERS, TEMPS = 2, 2

#: ``[Soms_d, Sa_a]``, one row per proposal; the 9-month levels and nearby values.
PSD = np.array([PSD_LEVELS, [1.53e-11, 2.9e-15], [1.46e-11, 3.2e-15], PSD_LEVELS])
#: ``amp, fk, alpha, f_1, f_2`` (linear), around the 9-month injection.
GALFOR = np.array([
    GALFOR_LEVELS,
    [2.0e-44, 0.0025, 1.6, 0.0015, 0.0005],
    [4.5e-44, 0.0018, 1.0, 0.0011, 0.0003],
    [1.0e-46, 0.0021, 1.2, 0.0011, 0.0003]])


@functools.lru_cache(maxsize=1)
def setup():
    """The noise move production builds, on ``WALKERS`` synthetic residuals."""
    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.domains import WDMSignal
    from lisatools.globalfit.moves.psdmove import PSDMove
    from lisatools.globalfit.stock.erebor.noise import make_galfor_log_transform_container

    wdm = wdm_grid(NF, NT, DT, EDGE)
    backend = noise_backend(wdm)
    # Residuals drawn from the first proposal's covariance, so that the data term and the
    # determinant term of the likelihood are of the same size.
    cov = backend.covariance_from_params("data", PSD[0], galfor_params=GALFOR[0])
    acs = AnalysisContainerArray([
        AnalysisContainer(
            WDMSignal(draw_noise(cov, seed=20261229 + w), wdm),
            backend.matrix_from_params(f"walker_{w}", PSD[w], galfor_params=GALFOR[w]))
        for w in range(WALKERS)])
    move = PSDMove(acs, {}, sensitivity_backend=backend, name="noise reference",
                   galfor_transform_fn=make_galfor_log_transform_container())
    return SimpleNamespace(wdm=wdm, backend=backend, acs=acs, move=move)


def log_likelihoods(batched):
    """One value per proposal row, through the move's own scoring entry."""
    s = setup()
    rows = GALFOR.copy()
    rows[:, [0, 1, 3, 4]] = np.log10(rows[:, [0, 1, 3, 4]])      # the sampling basis
    s.move.psd_batch, s.move._batch_route_state = batched, None
    if s.move._batched_route_ready() is not batched:
        raise AssertionError(f"batched route off: {s.move._batch_route_reason}")
    return s.move._score_rows(np.tile(np.arange(WALKERS), TEMPS), PSD, rows, None)


def compute():
    from lisatools.domains import TDSettings, TDSignal

    s = setup()
    white = TDSignal(np.random.default_rng(1).standard_normal((1, s.wdm.N)),
                     TDSettings(s.wdm.N, DT, force_backend="cpu")).wdmtransform(s.wdm).arr[0]
    layers = np.r_[0:s.wdm.Nf_active:16, s.wdm.Nf_active - 1]
    columns = np.r_[0:s.wdm.Nt_active:50, s.wdm.Nt_active - 1]
    out = {
        "grid": np.array([s.wdm.ind_min_f, s.wdm.ind_max_f, s.wdm.ind_min_t, s.wdm.ind_max_t]),
        "transform/layer_norms": norms(white)[layers],
        "transform/column_norms": norms(white, axis=0)[columns],
        "transform/coefficients": white[np.ix_(layers[::3], columns[::3])],
        "log_likelihood": log_likelihoods(batched=True),
    }
    for name, psd, galfor in (("instrument", PSD[0], None), ("foreground", None, GALFOR[0]),
                              ("total", PSD[1], GALFOR[1])):
        cov = s.backend.covariance_from_params(name, psd, galfor_params=galfor)
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            out[f"covariance/{name}/{'XYZ'[i]}{'XYZ'[j]}/layer_norms"] = norms(cov[i, j])[layers]
        # the change along the run, at a layer near 1 mHz
        out[f"covariance/{name}/XY/time"] = np.real(cov[0, 1, 6, columns])
        out[f"covariance/{name}/ZZ/time"] = np.real(cov[2, 2, 6, columns])
    for w, ac in enumerate(s.acs.flatten()):
        out[f"walker_{w}/noise_term"] = ac.likelihood(noise_only=True)
        out[f"walker_{w}/source_term"] = ac.likelihood(source_only=True)
    return out


class NoiseReferenceTest(ReferenceTest):
    def test_matches_the_record(self):
        self.assert_matches_record("noise", compute())

    def test_batched_route_equals_the_per_walker_route(self):
        np.testing.assert_allclose(
            log_likelihoods(batched=True), log_likelihoods(batched=False), rtol=1e-12)

    def test_batched_covariance_equals_the_per_walker_covariance(self):
        """Needed beside the likelihood, which is flat near its maximum: a relative change
        of 1e-9 in the acceleration noise moves it by less than 1e-12."""
        s = setup()
        batch = s.move._batched_covariance(
            s.move._batch_device_runtime(None), PSD, GALFOR, None, np)
        for row in range(len(PSD)):
            one = s.backend.covariance_from_params("row", PSD[row], galfor_params=GALFOR[row])
            size = np.sqrt(np.einsum("ii...->i...", one).real)
            error = np.abs(batch[:, :, row] - one) / (size[:, None] * size[None])
            self.assertLess(error.max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
