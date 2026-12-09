"""Small synthetic response fits for the validation runner. No waveform generator."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import mbh_knot_sweep as sweep

sys.path.pop(0)


def test_dispatch_counts_whole_native_only_once():
    from lisatools.reftemplate import NativeKnotGrid

    args = SimpleNamespace(strides=[1, 4, 1, 4], edge_seconds=[0, 3600], drop_every=[8], marching_a=[0.5])
    methods = {name: (cls, policy, meta) for name, cls, policy, meta in sweep.policies(args)}
    assert len(list(sweep.policies(args))) == len(methods) == 7
    assert methods["drop_1_in_8_edge_3600"][1] == NativeKnotGrid(8, 3600, keep=7)
    assert methods["hermite4_native"] == (sweep.Paired, None, {"stride": 1, "edge_seconds": 0})
    assert methods["sparse"][0] is sweep.Sparse
    assert methods["stride_4_edge_3600"][1] == NativeKnotGrid(4, 3600)
    assert methods["stride_4_edge_0"][1] == NativeKnotGrid(4, 0)
    assert methods["marching_a0.5"][1].a == 0.5


def coefficients(x, values):
    cubic = CubicSpline(x, values, axis=-1)
    return SimpleNamespace(
        degree=3,
        x=np.broadcast_to(x, values.shape),
        y=values,
        **{
            key: np.pad(np.moveaxis(v, 0, -1), [(0, 0)] * (v.ndim - 1) + [(0, 1)])
            for key, v in zip(("c1", "c2", "c3"), cubic.c[2::-1])
        },
    )


class TinyWave:
    node_grid = None

    def build_tdi_tracks(self, shift):
        x = np.arange(4, 61, dtype=float) + shift
        if self.node_grid is not None:
            x = self.node_grid(x, None, None)
        # Simulate the response only at the selected knots, then the native spline fits.
        env = np.sin(x / 4.7 + 0.3 * shift) * np.arange(1, 7)[:, None]
        phase = np.cos(x / 16) + x / 5
        anchored = np.r_[x[0] - 1, x, x[-1] + 1]
        env = np.pad(env[None], ((0, 0), (0, 0), (1, 1)))
        phase = np.pad(phase[None], ((0, 0), (1, 1)), mode="edge")
        out = SimpleNamespace(
            x=anchored[None],
            tdi_envelope_spl=coefficients(anchored, env),
            phase_ref_spl=coefficients(anchored, phase),
        )
        return SimpleNamespace(eval_times=x[None], output=out)


def tiny_native(wf, theta, grid):
    out = wf.build_tdi_tracks(*theta).output
    first, end = int(np.ceil(out.x.min())), int(np.floor(out.x.max()))
    return SimpleNamespace(output=out, first=first, times=np.arange(first, end + 1, dtype=float))


def test_paired_native_builds_and_nonzero_error(monkeypatch):
    from lisatools.reftemplate import NativeKnotGrid

    monkeypatch.setattr(sweep.H, "NativeRow", tiny_native)
    grid = SimpleNamespace(
        start=np.arange(0, 64, 16),
        nperseg=16,
        num_freqs=9,
        transform=lambda xyz: np.fft.rfft(np.hanning(16) * xyz, axis=-1),
    )
    wf = TinyWave()
    full = sweep.Paired(sweep.CountedWaveform(wf), grid, [0.0])
    thin = sweep.Paired(sweep.CountedWaveform(wf, NativeKnotGrid(4)), grid, [0.0])
    assert wf.node_grid is None
    assert full.meter.counts()["tdi_evals_per_mode"] == 57
    assert thin.meter.counts()["tdi_evals_per_mode"] == 17
    h0, _ = sweep.H.spectrum(grid, full.ref, None, full.cache, 1)
    for scale, theta in [(0, [0.0]), (1, [-0.75])]:
        native, _, _ = sweep.evaluate(full, theta, h0)
        approx, delta, stats = sweep.evaluate(thin, theta, h0)
        assert stats["tdi_evals_per_mode"] == 17
        # Independent dense evaluation of the model fits with SciPy on the original knots.
        obj = wf.build_tdi_tracks(*theta).output
        x = obj.x[0]
        t = np.arange(64)
        valid = (t >= x[0]) & (t <= x[-1])
        env = CubicSpline(x, obj.tdi_envelope_spl.y[0], axis=-1)(t[valid])
        phi = CubicSpline(x, obj.phase_ref_spl.y[0])(t[valid])
        dense = np.zeros((3, 64))
        dense[:, valid] = ((env[:3] + 1j * env[3:]) * np.exp(-1j * phi)).real
        truth = grid.transform(dense.reshape(3, 4, 16))
        row = sweep.comparison(
            approx, delta, stats, truth, native, h0, scale, lambda a, b: np.vdot(a, b).real
        )
        if not scale:
            assert row["zero_delta"] and row["equals_h0"] and row["err_vs_full"] < 1e-12
        else:
            assert row["err_vs_hermite4"] > 1e-3 and row["err_vs_full"] > 1e-3
            assert np.linalg.norm(native - truth) < 1e-7


def test_hidden_delta_fallback_and_invalid_metric():
    pixels = np.array([1e20])
    inner = lambda x, y: np.vdot(x, y).real
    row = sweep.comparison(
        pixels, np.array([1e-30]), {"status": "ungated"}, pixels, pixels, pixels, 0, inner
    )
    assert row["equals_h0"] and not row["zero_delta"]
    row = sweep.comparison(
        pixels, None, {"status": "fallback: drift"}, pixels, pixels, pixels, 1, inner
    )
    assert row["meets_0p1"] is None
    with pytest.raises(FloatingPointError):
        sweep.norm(inner, np.array([np.nan]))


def test_counts_include_sparse_attempt_and_fallback_without_anchors():
    class Wave:
        def build_tdi_tracks(self, *, evaluation_times=None):
            k = 17 if evaluation_times is None else len(evaluation_times)
            return SimpleNamespace(
                eval_times=np.empty((2, k)), output=SimpleNamespace(x=np.empty((2, k + 2)))
            )

    meter = sweep.CountedWaveform(Wave())
    meter.wf.build_tdi_tracks(evaluation_times=np.arange(4))
    meter.wf.build_tdi_tracks()
    stats = meter.counts()
    assert stats["tdi_evals_per_mode"] == 21
    assert [(c["grid"], c["knots_per_mode"]) for c in stats["tdi_calls"]] == [
        ("caller", 4),
        ("own", 17),
    ]
    assert meter.counts()["tdi_evals_per_mode"] == 0


def test_normalized_mismatch_resolves_tiny_errors_in_complex_weighted_metric():
    weight = np.array([[2, 0.25], [0.25, 1]])
    inner = lambda a, b: np.vdot(a, weight @ b).real
    full = np.array([1.0, 0j])
    for candidate, expected in [
        (full, 0),
        (3 * full, 0),
        (-full, 2),
        (1e-14 * full, 0),
        (full + [0, 1e-11j], 2.5e-23),
        (np.array([0, 1j]), 1),
        (np.array([0, 0j]), None),
    ]:
        row = sweep.comparison(candidate, None, {"status": "ungated"}, full, full, full, 1, inner)
        if expected is None:
            assert row["mismatch_vs_full"] is None
        else:
            assert row["mismatch_vs_full"] == pytest.approx(expected, rel=1e-13, abs=1e-45)
    zeros = np.zeros_like(full)
    row = sweep.comparison(full, None, {"status": "ungated"}, zeros, zeros, zeros, 1, inner)
    assert row["mismatch_vs_full"] is None
