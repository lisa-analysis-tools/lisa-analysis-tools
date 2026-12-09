"""Verify that the real-data parity report detects edges and bit-level changes."""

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
