"""The accept step of the add/remove move with a flow move on a mode-aware transform (likelihood stubbed).

A draw that left its mode comes back with a ``NaN`` factor and a walker in a cell without a mode with ``-inf``:
both must be rejected by the accept step as it is, and counted by the move's flow statistics.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from eryn.flows import MultimodalWhiteningTransform, OneHotLeafConditioning, ZukoFlow  # noqa: E402
from eryn.moves import ConditionalFlowMove, StretchMove  # noqa: E402
from eryn.moves.tempering import TemperatureControl  # noqa: E402
from eryn.prior import ProbDistContainer, uniform_dist  # noqa: E402

from lisatools.globalfit.moves.addremovemove import ResidualAddOneRemoveOneMove  # noqa: E402

TWO_PI = 2.0 * np.pi
NTEMPS, NWALKERS, NLEAVES, NDIM, LEAF = 3, 40, 2, 3, 1
BETAS = np.array([1.0, 0.25, 1.0 / 64.0])  # the hottest chain draws eight times wider: many void draws
PERIODIC = {2: (0.0, TWO_PI)}


def _rows(seed=0):
    """Two modes along column 0, and 40 rows above the left one: a cell with too few rows to be a mode."""
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((3040, NDIM))
    rows[:2100, 0] -= 7.0
    rows[2100:3000, 0] += 7.0
    rows[3000:, :2] = [-7.0, 12.0] + 0.3 * rows[3000:, :2]
    rows[:, 2] = (2.5 + 0.5 * rows[:, 2]) % TWO_PI
    return rows


@pytest.fixture(scope="module")
def flow_move():
    torch.manual_seed(0)
    flow = ZukoFlow(
        dims=NDIM,
        device="cpu",
        conditioning=OneHotLeafConditioning(nleaves_max=NLEAVES),
        data_transform=MultimodalWhiteningTransform(ndim=NDIM, periodic=PERIODIC, min_rows=100),
        seed=0,
        flow_class="NSF",
        transforms=2,
        hidden_features=(32, 32),
        bins=4,
    )
    flow.fit({LEAF: _rows()}, n_epochs=30, batch_size=1024, seed=0)
    assert flow.data_transform.n_modes(LEAF) == 2
    return ConditionalFlowMove(flow, branch_name="gb", executor=None, harvest_every=None)


def _run_step(flow_move, seed=0):
    prior = ProbDistContainer(
        {0: uniform_dist(-60.0, 60.0), 1: uniform_dist(-60.0, 60.0), 2: uniform_dist(0.0, TWO_PI)}
    )
    move = ResidualAddOneRemoveOneMove(
        branch_name="gb",
        coords_shape=(NTEMPS, NWALKERS, NLEAVES, NDIM),
        waveform_gen=lambda *args, **kwargs: None,
        waveform_gen_kwargs={},
        waveform_like_kwargs={},
        acs=None,
        num_repeats=1,
        transform_fn=SimpleNamespace(both_transforms=lambda points: points),
        priors={"gb": prior},
        inner_moves=[StretchMove()],
    )
    move.compute_like = lambda points, data_index: np.zeros(len(points))  # a flat likelihood

    rng = np.random.default_rng(seed)
    coords = np.zeros((NTEMPS, NWALKERS, NLEAVES, NDIM))
    coords[:, :, LEAF] = _rows(seed=1)[rng.choice(3000, (NTEMPS, NWALKERS), replace=False)]
    coords[:, 0, LEAF] = [-7.0, 12.0, 2.5]  # walker 0 of every temperature: in the cell without a mode
    start = coords.copy()
    state = SimpleNamespace(branches={"gb": SimpleNamespace(coords=coords)})
    control = TemperatureControl(NDIM, NWALKERS, betas=BETAS.copy(), adaptive=False)

    seen = []
    get_proposal = flow_move.get_proposal

    def recording(*args, **kwargs):
        q, factors = get_proposal(*args, **kwargs)
        seen.append(np.array(factors, copy=True))
        return q, factors

    flow_move.get_proposal = recording
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        prev_logl = np.zeros((NTEMPS, NWALKERS))
        prev_logp = prior.logpdf(coords[:, :, LEAF].reshape(-1, NDIM)).reshape(NTEMPS, NWALKERS)
        accepted = move._propose_step(
            flow_move, SimpleNamespace(random=np.random.RandomState(seed)), state, LEAF, prior, control,
            prev_logl, prev_logp, control.compute_log_posterior_tempered(prev_logl, prev_logp),
            np.repeat(np.arange(NTEMPS)[:, None], NWALKERS, axis=-1), np.tile(np.arange(NWALKERS), (NTEMPS, 1)),
            NTEMPS,
        )
    finally:
        del flow_move.get_proposal
    return move, start, coords, accepted, np.concatenate(seen, axis=1)


def test_void_draws_and_walkers_without_a_mode_are_rejected(flow_move):
    move, start, coords, accepted, factors = _run_step(flow_move)
    transform = flow_move.flow.data_transform
    moved = (coords[:, :, LEAF] != start[:, :, LEAF]).any(axis=-1)
    np.testing.assert_array_equal(moved, accepted)
    assert accepted[0].sum() > NWALKERS // 4  # the flow move works on the cold chain (25 to 31 over eight seeds)

    # the walker in the cell without a mode is never moved, at any temperature
    assert (transform.mode_of(start[:, 0, LEAF], LEAF) == -1).all()
    assert not accepted[:, 0].any()
    # nobody is moved to a point the flow cannot propose from, and no factor is +inf
    assert (transform.mode_of(coords[:, :, LEAF].reshape(-1, NDIM), LEAF)[moved.flatten()] >= 0).all()
    assert not np.isposinf(factors).any()
    # the hottest chain does draw voids, so the test is not empty (0.28 to 0.42 of 40 draws over eight seeds)
    assert np.isnan(factors[-1]).sum() >= 3
    assert np.isfinite(factors).sum() >= accepted.sum()


def test_the_step_fills_the_flow_statistics(flow_move):
    move, start, coords, accepted, factors = _run_step(flow_move, seed=1)
    summary = move._flow_stats.summary()
    assert list(summary["sources"]) == [LEAF]
    cold = summary["sources"][LEAF]
    assert cold["cold_proposed"] == NWALKERS
    assert cold["cold_accepted"] == accepted[0].sum()
    assert cold["cold_no_mode"] == np.isneginf(factors[0]).sum() <= 1
    np.testing.assert_allclose(np.sort(summary["void_share"]), np.sort(np.isnan(factors).mean(axis=1)))
    np.testing.assert_allclose(np.sort(summary["no_mode_share"]), np.sort(np.isneginf(factors).mean(axis=1)))
    assert summary["void_share"][-1] > summary["void_share"][0]

    lines = move._flow_stats.lines("gb")
    assert lines[0].startswith(f"gb flow move source {LEAF}: accepted {accepted[0].sum()}/")
    assert lines[1].startswith("gb flow move void draws per temperature: ")
    assert lines[2].startswith("gb flow move walkers without a mode per temperature: ")
