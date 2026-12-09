"""Planner regressions on the single segment containing the shifted smooth onset."""

import numpy as np
import pytest

from lisatools.direct_stft import dense_stft, direct_stft
from tests.test_direct_stft_core import (
    DAY,
    GRIDS,
    _fit,
    _logistic_onset,
    _shifted,
    _sub_grid,
    merger_tracks,
    segment_errors,
)


@pytest.mark.parametrize("shift,tol", [(11232, 1e-5), (12096, 1e-4)])
@pytest.mark.parametrize("offset", [-216, 0, 216])
def test_failed_ramp_at_hann_quarter_hop(shift, tol, offset):
    tracks = _shifted(
        _fit(_logistic_onset(merger_tracks(pad_fraction=0.5), 0.04 * DAY, 1e-9)), shift + offset
    )
    grid = _sub_grid(GRIDS["hann_hop4"], [0])
    ref = dense_stft(tracks, grid)
    assert np.linalg.norm(ref) > 0
    for depth in (0, 1, "full"):
        got = direct_stft(tracks, grid, tol, max_depth=depth)
        assert segment_errors(got, ref).max() <= tol
