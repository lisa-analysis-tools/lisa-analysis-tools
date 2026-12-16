"""STFT templates built directly from sparse tracks: heterodyne, decimate, short FFTs.

Source-agnostic. A source hands its tracks over as piecewise cubics (:class:`CubicTracks`), and the
template is built on an STFT grid (:class:`lisatools.reftemplate.SegmentGrid`) to a tolerance
against the dense construction (every sample, every segment). NumPy or CuPy, taken from the arrays.
"""

from .plan import CellTable, plan_cells
from .stft import dense_stft, direct_stft, transform_cells
from .tracks import (
    CubicTracks,
    KnotSummary,
    cubic_tracks,
    evaluate,
    knot_summary,
    range_max,
    range_min,
)

__all__ = [
    "CellTable",
    "CubicTracks",
    "KnotSummary",
    "cubic_tracks",
    "dense_stft",
    "direct_stft",
    "evaluate",
    "knot_summary",
    "plan_cells",
    "range_max",
    "range_min",
    "transform_cells",
]
