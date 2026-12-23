"""Counts of a flow move over one sampler iteration, per source, and the lines that report them.

The add/remove move proposes source by source and accepts on ``factors + logP - prev_logP > log(u)``. For a flow
proposal the factor is ``log q(old) - log q(new)``, which tells two things besides the acceptance:

* ``-inf``: the current point has zero proposal density (with a mode-aware whitening, a walker in a cell
  without a mode), so the flow cannot move it;
* ``NaN``: the draw is void (it left the mode it was drawn for) and is rejected.
"""
from __future__ import annotations

import numpy as np


class FlowStats:
    """Flow-move counts of one sampler iteration.

    Per source, on the cold chain (row 0): the proposals, those whose walker has no mode, and the accepted ones.
    Per temperature, over all sources: the share of void draws, and the share of walkers without a mode (hot
    walkers roam, so more of them sit where the flow has no mode and cannot move them).

    A walker without a mode whose draw is also void gives a ``NaN`` factor and is counted as a void draw, so the
    count of walkers without a mode is a lower bound.

    Args:
        ntemps: Number of temperatures of the factors handed to :meth:`add`.
    """

    def __init__(self, ntemps: int):
        self.ntemps = int(ntemps)
        self.reset()

    def reset(self) -> None:
        """Forget every count."""
        self._sources: dict[int, dict[str, int]] = {}
        self._void = np.zeros(self.ntemps, dtype=int)
        self._no_mode = np.zeros(self.ntemps, dtype=int)
        self._draws = np.zeros(self.ntemps, dtype=int)

    def add(self, leaf: int, factors: np.ndarray, keep: np.ndarray) -> None:
        """Add one proposal step of a source.

        Args:
            leaf: Index of the source.
            factors: ``(ntemps, n)`` log proposal factors of the step.
            keep: ``(ntemps, n)`` whether each proposal was accepted.
        """
        factors, keep = np.asarray(factors), np.asarray(keep, dtype=bool)
        counts = self._sources.setdefault(int(leaf), {"cold_proposed": 0, "cold_no_mode": 0, "cold_accepted": 0})
        counts["cold_proposed"] += factors.shape[1]
        counts["cold_no_mode"] += int(np.isneginf(factors[0]).sum())
        counts["cold_accepted"] += int(keep[0].sum())
        self._void += np.isnan(factors).sum(axis=1)
        self._no_mode += np.isneginf(factors).sum(axis=1)
        self._draws += factors.shape[1]

    def summary(self) -> dict:
        """``{"sources": {leaf: counts}, "void_share": (ntemps,), "no_mode_share": (ntemps,)}``.

        Sources come in increasing order.
        """
        with np.errstate(invalid="ignore"):
            void_share, no_mode_share = self._void / self._draws, self._no_mode / self._draws
        return {
            "sources": {leaf: dict(self._sources[leaf]) for leaf in sorted(self._sources)},
            "void_share": void_share,
            "no_mode_share": no_mode_share,
        }

    def lines(self, branch: str) -> list[str]:
        """One line per source, then two lines per temperature; nothing if no flow step was added."""
        summary = self.summary()
        if not summary["sources"]:
            return []
        out = []
        for leaf, c in summary["sources"].items():
            with_mode = c["cold_proposed"] - c["cold_no_mode"]
            rate = c["cold_accepted"] / with_mode if with_mode else float("nan")
            out.append(
                f"{branch} flow move source {leaf}: accepted {c['cold_accepted']}/{with_mode} with a mode"
                f" ({rate:.4f}), without a mode {c['cold_no_mode']}/{c['cold_proposed']}"
            )
        for what, key in (("void draws", "void_share"), ("walkers without a mode", "no_mode_share")):
            out.append(f"{branch} flow move {what} per temperature: " + " ".join(f"{v:.3f}" for v in summary[key]))
        return out


def fit_summary_lines(branch: str, version: int, summary: dict) -> list[str]:
    """One line per source of a data transform's ``fit_summary`` (see ``eryn.flows.modes.ModeTable.summary``).

    A source where no cell holds enough rows for a mode is whitened with one map on all its rows; its line says
    so, with the cuts the gap rule found (none: one clump, or too few distinct rows; some: cells still too small).
    """
    lines = []
    for source, s in sorted(summary.items()):
        line = (
            f"{branch} flow fit v{version} source {source}: modes {s['modes']} far {s['far']}"
            f" no mode {s['no_mode']} cuts {s['cuts']}"
        )
        if s.get("fallback"):
            found = f"; cuts found {s['cuts_found']}" if "cuts_found" in s else ""
            line += f" (no cell is a mode yet: one map{found})"
        lines.append(line)
    return lines
