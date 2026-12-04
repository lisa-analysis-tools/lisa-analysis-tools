"""STFT templates built directly from sparse tracks: heterodyne, decimate, short FFTs.

Source-agnostic. A source hands its tracks over as piecewise cubics (:class:`CubicTracks`), and the
template is built on an STFT grid (:class:`lisatools.reftemplate.SegmentGrid`) to a tolerance
against the dense construction (every sample, every segment). NumPy or CuPy, taken from the arrays.
"""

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
    "CubicTracks",
    "KnotSummary",
    "cubic_tracks",
    "evaluate",
    "knot_summary",
    "range_max",
    "range_min",
]
