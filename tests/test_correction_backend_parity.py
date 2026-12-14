"""Verify that the real-data parity report detects edges and bit-level changes."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import correction_backend_parity as parity

sys.path.pop(0)


def test_native_sample_counts_include_distinct_clocks():
    ref = SimpleNamespace(first=10, stop=14, times=np.arange(4.0))
    prop = SimpleNamespace(first=11, stop=16, times=np.array([1.0, 2.25, 3.0, 4.0, 5.0]))
    assert parity.support(ref, prop) == dict(
        reference_only=1, proposal_only=2, common_clock=2, unequal_clock=1
    )


def test_full_knots_only_change_grid_selection(monkeypatch):
    knots = lambda stride, keep: SimpleNamespace(stride=stride, keep=keep)
    monkeypatch.setitem(sys.modules, "lisatools.reftemplate", SimpleNamespace(NativeKnotGrid=knots))
    monkeypatch.setitem(
        sys.modules,
        "lisatools.sources.bbh.reftemplate",
        SimpleNamespace(mbh_heterodyned_template=lambda *a, **k: k),
    )
    theta = [1.0, 700_000.0]
    ms = SimpleNamespace(
        DAY=86400,
        catalogue=lambda *_: {18: {"t_merge": theta[-1]}},
        load_source=lambda *a, **k: SimpleNamespace(theta=theta),
    )
    monkeypatch.setattr(parity.mbh.H, "ms", ms)
    monkeypatch.setattr(parity.mbh.H, "archived_steps", lambda _: ("table", {}))
    monkeypatch.setattr(
        parity.mbh.H, "selected_trials", lambda *_: [("random 0", 1, [1.01, theta[-1] + 0.3])]
    )
    monkeypatch.setattr(parity.mbh, "prepare", lambda *_: (None, None, {}))
    args = SimpleNamespace(mojito=".", mbhb_grid="intermediate")
    intermediate = parity.mbhb_fixture(args, np)
    args.mbhb_grid = "full"
    full = parity.mbhb_fixture(args, np)
    assert full[0]()["response_grid"] is None
    assert intermediate[0]()["response_grid"] == knots(4, 3)
    assert full[2] == intermediate[2] == (theta, [1.01, theta[-1] + 30.3])
    assert full[4]["window_from_file_s"] == intermediate[4]["window_from_file_s"]


def test_missing_extension_leaves_failure_record(tmp_path, monkeypatch):
    log = tmp_path / "parity.jsonl"
    monkeypatch.setattr(parity, "find_spec", lambda _: None)
    monkeypatch.setattr(
        sys, "argv", ["parity", "--mojito", ".", "--source", "mbhb", "--out", str(log)]
    )
    with pytest.raises(RuntimeError, match="Missing native extension"):
        parity.main()
    failure = json.loads(log.read_text())
    assert failure["kind"] == "failure"
    assert "lisatools_backend_cpu.pycppdetector" in failure["error"]


def test_signed_zero_and_misplaced_labels():
    pixels = np.ones((1, 3, 1, 2), dtype=complex)
    pixels[0, 0, 0, 0] = 0.0
    signed = pixels.copy()
    signed[0, 0, 0, 0] = -0.0
    label = np.zeros(1)
    gold = pixels, label, label
    inner = lambda x, y: np.vdot(x, y).real
    row = parity.compare(inner, gold, (signed, label, label))
    assert row["equal_fields"] == [False, True, True]
    assert row["err"] == row["max_abs"] == 0
    with pytest.raises(ValueError, match="labels"):
        parity.compare(inner, gold, (pixels, label, label + 1))


@pytest.mark.parametrize("scale, weighted_ok, pixel_ok", [(1e5, True, False), (1e-5, False, True)])
def test_noise_and_pixel_limits_can_fail_independently(scale, weighted_ok, pixel_ok):
    oracle = np.zeros((3, 1, 2), dtype=complex)
    oracle[0, 0, 0] = 1
    result = oracle.copy()
    result[0, 0, 1] = parity.STEP_RTOL * np.sqrt(scale)
    h0 = np.zeros_like(oracle)
    inner = lambda x, y: np.vdot(x * np.array([scale, 1 / scale]), y).real
    diff = result - oracle
    residual = dict(err=parity.mbh.norm(inner, diff), max_abs=float(np.abs(diff).max()))
    check = parity.parity_check(inner, residual, result, oracle, h0, True, None)
    assert check["weighted_ok"] == weighted_ok
    assert check["pixel_ok"] == pixel_ok


@pytest.mark.parametrize("factor", [0.0, -1.0, 1.0 + 1e-7])
def test_real_driver_retains_failed_mixed_comparisons(monkeypatch, factor):
    grid = SimpleNamespace(bin_lo=1, duration=2.0, t0=100.0, start=[0, 2], num_freqs=1)
    h0 = np.ones((1, 3, 2, 1), dtype=complex)
    step = h0 * 1e-5j
    labels = np.array([0.5]), np.array([100.0])

    class Model:
        def __init__(self, correction_backend):
            self.factor = factor if correction_backend == "native" else 1.0
            self.correction = SimpleNamespace(grid=grid, segment_mode=np.array([1, 2]))
            self.tracks_of = SimpleNamespace(modes=[(2, 0, 0)])

        def set_reference(self, x):
            assert x == 0

        def __call__(self, x):
            self.last_reason = np.array(["heterodyned"])
            self.last_heterodyned = np.array([True])
            self.last_drift = [0.0]
            return (h0 + self.factor * x * step, *labels)

        def fallback(self, x):
            return (h0 + x * step, *labels)

    inner = lambda x, y: np.vdot(x, y).real
    monkeypatch.setattr(parity.mbh, "runtime", lambda _: (np, lambda *args: None, {}))
    monkeypatch.setattr(parity, "emri_fixture", lambda *_: (Model, inner, [[0], [1]], {}, {}))
    rows = []
    args = SimpleNamespace(source="emri", backend="cpu")
    if factor <= 0:
        with pytest.raises(ValueError, match="parity"):
            parity.run(args, rows.append)
    else:
        parity.run(args, rows.append)
    mixed = next(
        r for r in rows if r.get("implementation") == "native" and r.get("proposal") == "mixed"
    )
    assert mixed["fallback"]["err"] < 0.1
    assert mixed["step_direction_ok"] == (factor > 0)
    check = mixed["parity_check"]
    assert check["weighted_ok"] == check["pixel_ok"] == check["exact_pixel_ok"] == (factor > 0)
    assert len([r for r in rows if r["kind"] == "comparison"]) == 6
    assert rows[-1]["structural_parity"] == rows[-1]["numerical_parity"] == (factor > 0)
