"""Templates heterodyned with a reference: ``h = h0 + dh``, with the waveform as fallback.

Source-agnostic core. A source takes part through a thin adapter that provides its carrier
tracks (:class:`CarrierTracks`) and wraps its waveform as the fallback; a correction backend
(a :class:`Correction`) turns a proposal's tracks into ``dh`` on the STFT grid
(:func:`segment_grid`), and :class:`HeterodynedTemplate` is what callers use.
"""

from .core import Correction, HeterodynedTemplate, NodeValues
from .grid import SegmentGrid, segment_grid
from .tracks import CarrierTracks, NodeTracks

__all__ = [
    "CarrierTracks",
    "NodeTracks",
    "SegmentGrid",
    "segment_grid",
    "NodeValues",
    "Correction",
    "HeterodynedTemplate",
]
