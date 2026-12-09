"""Host-only checks of the dense/direct EMRI comparison. No waveform generator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
from emri_direct_control import direct_control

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
