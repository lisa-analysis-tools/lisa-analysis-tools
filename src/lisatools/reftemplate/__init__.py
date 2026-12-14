"""Templates heterodyned with a reference: ``h = h0 + dh``, with the waveform as fallback.

Source-agnostic core. A source takes part through a thin adapter that provides its carrier
tracks (:class:`CarrierTracks`) and wraps its waveform as the fallback; a correction backend
(a :class:`Correction`) turns a proposal's tracks into ``dh`` on the STFT grid
(:func:`segment_grid`), and :class:`HeterodynedTemplate` is what callers use. Backends:
:class:`SegmentTables` (time-frequency tables, EMRIs) and :class:`DenseTracks` (dense reference
tracks, MBHBs); :func:`marching_grid` / :func:`marching_node_grid` build node grids.
"""

from .core import Correction, HeterodynedTemplate, NodeValues
from .dense_tracks import DenseTracks
from .grid import SegmentGrid, segment_grid
from .marching import NativeKnotGrid, marching_grid, marching_node_grid
from .segment_tables import SegmentTables
from .tracks import CarrierTracks, NodeTracks

__all__ = [
    "CarrierTracks",
    "NodeTracks",
    "SegmentGrid",
    "segment_grid",
    "NodeValues",
    "Correction",
    "HeterodynedTemplate",
    "SegmentTables",
    "DenseTracks",
    "NativeKnotGrid",
    "marching_grid",
    "marching_node_grid",
]
