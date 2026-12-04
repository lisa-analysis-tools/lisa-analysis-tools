"""Carrier tracks: what a source provides to be heterodyned with a reference.

Convention, fixed by each source's adapter so that the core never sees a sign rule: channel ``X``
of component ``c`` of row ``r`` is ``Re[E_rcX(t) exp(i Psi_rcX(t))]``, with the carrier ``Psi``
increasing in time and holding everything fast and smooth, and the envelope ``E`` complex and
slow. Shapes: ``R`` rows (templates), ``C`` components per row, ``nch`` channels, ``M`` times.
"""

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable

import numpy as np

from ..utils.utility import asnumpy

__all__ = ["CarrierTracks", "NodeTracks"]


@runtime_checkable
class CarrierTracks(Protocol):
    """Envelopes and carriers of ``R`` templates, on the array module of the correction.

    Optional members, used by some backends: ``exact_channels(row, t)``, the exact ``(nch, M)``
    float64 series of one row (for segments kept exact; a signal that stops inside ``t`` is
    tapered to zero by the source), and ``native_nodes``, ``(N,)`` host times at which the source
    is known without interpolation.
    """

    #: Number of rows ``R``.
    num_rows: int
    #: Number of components ``C`` of every row.
    num_components: int
    #: ``(R,)`` host bool: the row has its ``C`` components.
    ok: np.ndarray

    def envelope(self, t):
        """``(R, C, nch, M)`` complex128 at the times ``t`` ``(M,)``.

        A reference's values outside :meth:`span` are ignored. A proposal is asked at the
        reference's nodes, also those outside its own span, and must return its signal there:
        a zero envelope (and a finite carrier) where it has none.
        """
        ...

    def carrier(self, t):
        """``(R, C, nch or 1, M)`` float64 [rad] at the times ``t``, increasing in ``t``."""
        ...

    def span(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(t_lo, t_hi)``, each ``(R,)`` host float64: where the tracks are defined."""
        ...

    def signal_span(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(t_lo, t_hi)``, each ``(R,)`` host float64: outside it the row's signal is zero."""
        ...


class NodeTracks:
    """Tracks known only at fixed nodes: what a proposal provides when it is evaluated at the
    reference's nodes and nowhere else.

    Args:
        nodes: ``(K,)`` times of the stored values.
        envelope: ``(R, C, nch, K)`` complex.
        carrier: ``(R, C, nch or 1, K)`` float64 [rad].
        span, signal_span: ``(t_lo, t_hi)``, each a scalar or ``(R,)``.
        ok: ``(R,)`` bool (default: every row).
        exact_channels: Optional ``exact_channels(row, t)`` of the source.
    """

    def __init__(self, nodes, envelope, carrier, span, signal_span, ok=None, exact_channels=None):
        self.nodes = nodes
        self._envelope = envelope
        self._carrier = carrier
        self.num_rows, self.num_components = envelope.shape[:2]
        self._span = _host_rows(span, self.num_rows)
        self._signal_span = _host_rows(signal_span, self.num_rows)
        self.ok = np.ones(self.num_rows, bool) if ok is None else np.asarray(ok, dtype=bool)
        if exact_channels is not None:
            self.exact_channels = exact_channels

    def envelope(self, t):
        """The stored envelope; ``t`` must be the nodes."""
        self._check(t)
        return self._envelope

    def carrier(self, t):
        """The stored carrier; ``t`` must be the nodes."""
        self._check(t)
        return self._carrier

    def span(self):
        return self._span

    def signal_span(self):
        return self._signal_span

    def _check(self, t):
        # shapes only: comparing the values would wait for a device
        if np.shape(t) != np.shape(self.nodes):
            raise ValueError(
                f"NodeTracks answer at their {np.shape(self.nodes)} nodes only, "
                f"asked at times of shape {np.shape(t)}."
            )


def _host_rows(interval, num_rows: int):
    """``(t_lo, t_hi)`` as two ``(num_rows,)`` host float64 arrays (device values are copied)."""
    return tuple(
        np.broadcast_to(asnumpy(v).astype(np.float64, copy=False), (num_rows,)) for v in interval
    )
