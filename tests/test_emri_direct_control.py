"""Host-only checks of the dense/direct EMRI comparison. No waveform generator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
from emri_direct_control import direct_control
import emri_direct_sensitivity as sensitivity

sys.path.pop(0)


def inner(a, b):
    # Non-diagonal positive Hermitian channel weights and distinct segment/bin weights.
    w = np.array([[2, 0.5j, 0], [-0.5j, 1, 0.2], [0, 0.2, 3]])
    scale = np.arange(1, a.shape[1] * a.shape[2] + 1).reshape(a.shape[1:])
    return float(2 * np.einsum("ctk,cd,dtk,tk->", a.conj(), w, b, scale).real)


def test_weighted_scores_and_json():
    rng = np.random.default_rng(42)
    dense, direct = rng.normal(size=(2, 3, 2, 4)) + 1j * rng.normal(size=(2, 3, 2, 4))
    result = direct_control(inner, direct, dense)
    dn, rn = np.sqrt(inner(dense, dense)), np.sqrt(inner(direct, direct))
    assert result == pytest.approx(
        dict(
            err=np.sqrt(inner(direct - dense, direct - dense)),
            mismatch=1 - inner(direct, dense) / (dn * rn),
            dense_norm=dn,
            direct_norm=rn,
        )
    )
    json.dumps(result, allow_nan=False)


def test_collinear_quadrature_tiny_angle_and_zero_power():
    dense = np.zeros((3, 1, 1), dtype=complex)
    dense[0] = 1
    for factor, expected in [(1, 0.0), (2, 0.0), (-1, 2.0), (1j, 1.0), (0, None)]:
        result = direct_control(inner, factor * dense, dense)
        assert result["mismatch"] == expected
    tiny = dense.copy()
    tiny[2] = 1e-10
    assert direct_control(inner, tiny, dense)["mismatch"] == pytest.approx(
        0.75e-20, rel=1e-13, abs=0
    )
    assert direct_control(inner, dense, dense * 0)["mismatch"] is None
    assert direct_control(inner, dense * 0, dense * 0) == dict(
        err=0.0, mismatch=None, dense_norm=0.0, direct_norm=0.0
    )


def test_invalid_fields_cannot_broadcast_or_produce_nan_records():
    a = np.ones((3, 2, 2))
    for b in (a[:, :1], a[None], a[:2], a[..., :0]):
        with pytest.raises(ValueError, match="matching nonempty"):
            direct_control(inner, a, b)
    with pytest.raises(FloatingPointError):
        direct_control(inner, a * np.nan, a)


def test_sensitivity_ranks_only_catalogue_references(tmp_path):
    for i, err in enumerate([0.261, 0.1, 0.5, 0.2, 0.4, 0.3, 0.01, 0.02]):
        base = dict(
            kind="baseline", direct_n_side=30, direct_cubic_tol=0.03, direct_vs_dense={"err": err}
        )
        rows = [
            dict(kind="setup", stft_preset="run2", index=i),
            dict(base, direction="reference", scale=0),
            dict(base, direction="random 0", scale=1, direct_vs_dense={"err": 50 - i}),
            dict(kind="complete"),
        ]
        (tmp_path / f"compare{i}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert sensitivity.ranked_references(tmp_path)[:2] == [(2, 0.5), (4, 0.4)]


@pytest.mark.parametrize("device_mode", [False, True])
def test_sensitivity_changes_one_setting_and_partitions_weighted_error(device_mode):
    from types import SimpleNamespace

    dense = np.ones((3, 2, 1), dtype=complex)
    weights = np.eye(3)[:, :, None, None] * np.array([1.0, 4.0])[None, None, :, None]
    wf = SimpleNamespace(n_side=77, cubic_tol=0.77)

    class DeviceMode:
        def __init__(self, value):
            self.value = value

        def __array__(self, *args, **kwargs):
            raise TypeError("CuPy requires an explicit transfer to the host")

        def get(self):
            return self.value

    def evaluate(wf, theta, grid, sync, **kw):
        track = wf.cubic_tol >= 0
        modes = np.array([[1 if track else 2] * 2], dtype=np.int8)
        wf.last_segment_mode = DeviceMode(modes) if device_mode else modes
        delta = np.ones_like(dense) * (1j * wf.cubic_tol / wf.n_side if track else 0)
        return ((dense + delta)[None], np.array([0.5]), np.array([42.0])), 0.01

    rows = list(
        sensitivity.measurements(
            wf, (), SimpleNamespace(start=[0, 1]), None, {}, weights, dense, evaluate
        )
    )
    assert [(r["n_side"], r["cubic_tol"]) for r in rows] == [
        (30, 0.03),
        (120, 0.03),
        (30, 0.003),
        (30, -1.0),
    ]
    for r in rows:
        assert np.hypot(*r["segment_err"]) == pytest.approx(r["err"])
    assert rows[-1]["counts"] == [0, 0, 2] and rows[-1]["err"] == 0.0
    assert (wf.n_side, wf.cubic_tol) == (77, 0.77)
