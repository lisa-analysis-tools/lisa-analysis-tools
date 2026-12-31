"""One proposal over several processes: the commands, the session of a rank, the merging.
"""

from __future__ import annotations

import os
import time
import logging
import numpy as np
from ....utils.device import pin_main_device
from ....utils.utility import asnumpy
from ...communication.fanout import residual_hash
from ...state import GFState
from dataclasses import dataclass
from .bands import BandSorter

from ..common import _gb_host, _to_numpy
from .common import (
    GB_OPS,
    GB_PARA_SEARCH_OP,
    GB_RANK_LIVE_ATTRS,
    _FSTAT_GRID_REGISTRY,
    _FSTAT_OP_REQUIRES,
)
from .timing import _ProposeTimer, _prop_timer_sync_fn

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def replica_band_ranges(num_bands, n_replicas, weights=None):
    """Static contiguous band ranges, one per replica, covering ``[0, num_bands)``.

    By count (``np.array_split`` sizes) unless ``weights`` (per band, >= 0) is
    given, in which case the cut points balance the cumulative weight
    (VGB: catalogue sources per band). Ranges are half-open; a tail range may
    be empty when there are more replicas than bands.

    Degenerate weights (all zero, or a non-finite total -- e.g. a VGB branch
    whose catalogue is empty this propose) carry no information, and balancing
    against them would put every cut at 0 and hand the whole grid to the last
    replica. They fall back to the plain count split.

    Used by the head orchestrator in replica mode only (``GF_GPU_ROUTING=1``,
    opt-in: the launchers leave it unset by default; their documented replica
    line is ``NGPUS=8 GF_GPU_ROUTING=1``).

    Args:
        num_bands (int): Number of bands on the grid.
        n_replicas (int): Number of replicas (taken as at least 1).
        weights (array-like, optional): ``(num_bands,)`` non-negative per-band
            weights. Default ``None`` = split by count.

    Returns:
        list[tuple[int, int]]: ``n_replicas`` half-open ``(start, stop)`` ranges.

    Raises:
        ValueError: When ``weights`` does not have ``num_bands`` entries.
    """
    num_bands = int(num_bands)
    n_replicas = max(1, int(n_replicas))
    if weights is not None:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.shape[0] != num_bands:
            raise ValueError(f"weights has {w.shape[0]} entries for {num_bands} bands")
        _total = float(w.sum())
        if not np.isfinite(_total) or _total <= 0.0:
            weights = None
    if weights is None:
        sizes = [len(c) for c in np.array_split(np.arange(num_bands), n_replicas)]
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    else:
        cum = np.concatenate([[0.0], np.cumsum(w)])
        targets = cum[-1] * np.arange(1, n_replicas) / n_replicas
        cuts = np.searchsorted(cum, targets, side="left")
        bounds = np.concatenate([[0], np.clip(cuts, 0, num_bands), [num_bands]]).astype(int)
        bounds = np.maximum.accumulate(bounds)
    return [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_replicas)]


def gb_rank_live_attrs(move) -> dict:
    """``{name: value}`` of :data:`GB_RANK_LIVE_ATTRS` the move carries (host scalars).

    Built by the head for every ``gb_run_proposal`` command. Values that are
    not plain Python scalars are converted with their ``item`` method when they have one.

    Args:
        move (GBSpecialBase): The head's move.

    Returns:
        dict: Attribute name -> value, for the attributes the move has.
    """
    out = {}
    for k in GB_RANK_LIVE_ATTRS:
        if hasattr(move, k):
            v = getattr(move, k)
            out[k] = v if isinstance(v, (bool, int, float, str)) or v is None else (
                v.item() if hasattr(v, "item") else v)
    return out


def merge_owned_sources(work_coords, work_inds, replies, ranks, band_ranges,
                        f0_col, d_h=None, h_h=None,
                        preserve_leaf_identity=False, source_uid=None):
    """Replica-mode finish merge: each rank contributes the sources IT owns.

    ONE walker, several replicas of it, each owning a static band range. Every
    rank's ``gb_finish`` reply carries its WHOLE branch, but only the sources
    in ITS bands are new -- the others are the head's pre-propose copies.

    THE MERGE KEY IS THE SOURCE, NOT THE SLOT (fix round 1, Critical). GB's
    ``_write_back_state`` renumbers leaves densely per (rung, walker) in
    frequency order over the whole alive set, so a birth or death in a low band
    on one rank shifts every higher leaf index in ITS copy of the other ranks'
    sources -- a slot-keyed merge would collide or overwrite on any ordinary RJ
    propose. Band ownership is the one key stable across replicas:

    * select, per rung, each rank's alive slots whose ``block_band_inds`` falls
      in that rank's ``(b0, b1)`` range (the bands are disjoint by
      construction, so the union is conflict-free -- no mask, no assert);
    * concatenate those rows over the ranks, sort by ``coords[:, f0_col]``
      (``_write_back_state``'s own key) and lay them down densely at leaves
      ``0..n-1`` with ``inds`` rebuilt from scratch. Dead-slot coords are left
      exactly as the head had them.

    ``d_h`` / ``h_h`` (optional, ``(nwalkers, nleaves_max)`` cold-only) follow
    their sources through the same sort for rung 0; the freed slots go NaN,
    the sub-state's own "nothing recorded" sentinel.

    ``source_uid`` (optional, the head's ``(ntemps, nw, nleaves_max)``
    GB_CHOL_CACHE ID column) follows its sources the same way on EVERY rung,
    from each reply's ``block_source_uid`` (absent = no IDs); freed slots
    go ``-1``.

    ``preserve_leaf_identity`` (VGB and any fixed-dimensional branch, where
    leaf *i* IS a specific physical source and per-leaf transform fills are
    attached to it): the dense re-sort would scramble those fills, and slots
    there ARE stable across ranks because ``_write_back_state`` puts every
    source back at its original leaf. So each rank's owned slots are written
    back AT THEIR OWN INDICES instead, and ``inds`` is the union of the owned
    alive slots.

    A NEUTRAL block ships ``block_band_inds=None`` and contributes nothing.

    Replica mode only (``GF_GPU_ROUTING=1``, opt-in; the launchers leave it unset
    by default). Called by the head's replica finish merge.

    Args:
        work_coords (np.ndarray): The head's ``(ntemps, nw, nleaves_max, ndim)``
            branch coords (``nw`` = the block width), written in place.
        work_inds (np.ndarray): ``(ntemps, nw, nleaves_max)`` bool, written in place.
        replies (dict): ``{rank: gb_finish reply}``; each carries ``block_coords``,
            ``block_inds``, ``block_band_inds`` and optionally ``d_h`` / ``h_h`` /
            ``block_source_uid``.
        ranks (list[int]): The compute ranks to merge, in order.
        band_ranges (dict): ``{rank: (b0, b1)}`` half-open owned band range.
        f0_col (int): The sampling-basis frequency column to sort on.
        d_h (np.ndarray, optional): ``(nwalkers, nleaves_max)`` cold ``<d|h>``,
            written in place.
        h_h (np.ndarray, optional): ``(nwalkers, nleaves_max)`` cold ``<h|h>``,
            written in place.
        preserve_leaf_identity (bool): Write owned sources back at their own
            slots (fixed-dimension branches such as VGB). Default False.
        source_uid (np.ndarray, optional): ``(ntemps, nw, nleaves_max)`` int64
            ``GB_CHOL_CACHE`` source-ID column, written in place.

    Raises:
        RuntimeError: On a shape mismatch in a reply, an alive source labelled
            outside the band grid, or more owned sources than leaves.
    """
    # ``nw`` IS THE BLOCK WIDTH (2026-09-23), not the literal 1. Under
    # ``n_compute = n_blocks x R`` a replicated block can hold several
    # walkers, so every ``[t, 0]`` below became ``[t, w]`` over the block.
    # At a one-walker block the loop runs once and the behaviour is the
    # pre-existing one exactly.
    ntemps, nw, nleaves_max, _ = np.shape(work_coords)
    contributors = []
    for r in ranks:
        rep = replies[r]
        bands = rep.get("block_band_inds") if hasattr(rep, "get") else rep["block_band_inds"]
        if bands is None:
            continue  # neutral block: nothing ran, nothing to contribute
        bands = np.asarray(bands)
        coords = np.asarray(rep["block_coords"])
        inds = np.asarray(rep["block_inds"], dtype=bool)
        if (coords.shape[:3] != (ntemps, nw, nleaves_max)
                or inds.shape != (ntemps, nw, nleaves_max)
                or bands.shape != (ntemps, nw, nleaves_max)):
            raise RuntimeError(
                f"GB replica merge: rank {r} shipped block_coords "
                f"{coords.shape}, block_inds {inds.shape}, block_band_inds "
                f"{bands.shape}; every one must be "
                f"{(ntemps, nw, nleaves_max)} (+ ndim on the coords) -- the "
                "head's own branch shape for this walker block"
            )
        b0, b1 = (int(v) for v in band_ranges[r])
        contributors.append((r, coords, inds, bands, b0, b1))

    if not contributors:
        return

    def _uid_of(r):
        """Rank ``r``'s shipped ID column, or all ``-1``."""
        u = replies[r].get("block_source_uid") if hasattr(replies[r], "get") else None
        return (np.full((ntemps, nw, nleaves_max), -1, dtype=np.int64)
                if u is None else np.asarray(u, dtype=np.int64))

    uid_r = ({r: _uid_of(r) for r, *_rest in contributors}
             if source_uid is not None else None)
    # The ranges partition the whole band grid, so an ALIVE source whose
    # frozen band label falls outside their union belongs to no rank and
    # would be dropped silently by the per-range selection below (``-1`` is
    # the sentinel a rank ships for a slot it could not label). That is a
    # ledger/labelling bug, not a merge outcome -- fail loudly.
    grid_lo = min(int(band_ranges[r][0]) for r in ranks)
    grid_hi = max(int(band_ranges[r][1]) for r in ranks)
    for t in range(ntemps):
        for w in range(nw):
            for r, _c, _inds, _bands, _b0, _b1 in contributors:
                _oob = _inds[t, w] & (
                    (_bands[t, w] < grid_lo) | (_bands[t, w] >= grid_hi))
                _k = int(_oob.sum())
                if _k:
                    raise RuntimeError(
                        f"GB replica merge: rank {r} holds {_k} alive "
                        f"source(s) with a band label outside "
                        f"[{grid_lo}, {grid_hi}) at rung {t}, walker {w}"
                    )
    # ONE loop over (rung, walker) rather than a nested pair, so the body
    # below keeps its original indentation and the diff stays reviewable.
    for t, w in ((_t, _w) for _t in range(ntemps) for _w in range(nw)):
        # one selection per contributor, EMPTY ONES KEPT so the two lists stay
        # index-aligned with ``contributors``
        picks = [
            np.nonzero(inds[t, w] & (bands[t, w] >= b0) & (bands[t, w] < b1))[0]
            for _r, _coords, inds, bands, b0, b1 in contributors
        ]
        n = int(sum(int(sel.size) for sel in picks))
        if n > nleaves_max:
            raise RuntimeError(
                f"GB replica merge: rung {t}, walker {w} holds {n} owned "
                f"sources but the branch has {nleaves_max} leaves. Each rank "
                "births only into its OWN dead-slot partition (leaf % R == r, "
                "``_owned_rows_mask``), so the owned sets are disjoint in "
                "slots as well as in bands and must fit together -- the slot "
                "partition was violated."
            )
        cold = t == 0 and d_h is not None
        work_inds[t, w, :] = False
        if cold:
            d_h[w][:] = np.nan
            h_h[w][:] = np.nan
        if uid_r is not None:
            source_uid[t, w, :] = -1
        if preserve_leaf_identity:
            # fixed-dimensional branch: leaves never move, so write each owned
            # source back AT ITS OWN SLOT and union the alive masks
            for (r, coords, _i, _b, _b0, _b1), sel in zip(contributors, picks):
                if sel.size == 0:
                    continue
                work_coords[t, w][sel] = coords[t, w][sel]
                work_inds[t, w][sel] = True
                if uid_r is not None:
                    source_uid[t, w][sel] = uid_r[r][t, w][sel]
                if cold:
                    d_h[w][sel] = np.asarray(replies[r]["d_h"])[w][sel]
                    h_h[w][sel] = np.asarray(replies[r]["h_h"])[w][sel]
            continue
        if n == 0:
            continue
        merged = np.concatenate(
            [coords[t, w][sel]
             for (_r, coords, _i, _b, _b0, _b1), sel in zip(contributors, picks)
             if sel.size],
            axis=0,
        )
        # the SAME key ``_write_back_state`` ranks live sources by
        order = np.argsort(merged[:, int(f0_col)], kind="stable")
        work_coords[t, w, :n] = merged[order]
        work_inds[t, w, :n] = True
        if uid_r is not None:
            source_uid[t, w, :n] = np.concatenate(
                [uid_r[r][t, w][sel]
                 for (r, *_rest), sel in zip(contributors, picks) if sel.size],
                axis=0,
            )[order]
        if cold:
            d_h[w][:n] = np.concatenate(
                [np.asarray(replies[r]["d_h"])[w][sel]
                 for (r, *_rest), sel in zip(contributors, picks) if sel.size],
                axis=0,
            )[order]
            h_h[w][:n] = np.concatenate(
                [np.asarray(replies[r]["h_h"])[w][sel]
                 for (r, *_rest), sel in zip(contributors, picks) if sel.size],
                axis=0,
            )[order]


@dataclass
class GBRankSession:
    """One compute rank's state for ONE GB propose, across the three commands.

    The design spec's deliberate departure from "stateless commands": the
    head runs ``gb_run_proposal`` / ``gb_run_tempering`` / ``gb_finish``
    strictly sequentially with nothing in between that touches a rank's
    residual, so the rank can keep its ``BandSorter`` (whose ``orig_*``
    snapshots ``_write_back_state`` needs), the non-GB residual snapshot and
    the per-propose caches alive across them. That removes the frozen-label
    sorter override and the ``d_h``/``h_h`` capture round trip statelessness
    would otherwise force.

    A session from a PREVIOUS propose scoring against the wrong residual is
    invisible, so every command after the opening one is checked against
    :attr:`token` -- the ``(clock["seq"], clock["call_index"])`` pair of the
    command that opened the session (``seq`` alone does not advance in single
    mode, so the pair is what actually identifies a propose).

    ``band_sorter is None`` marks a NEUTRAL block (see :attr:`neutral`): the
    head decided this block runs nothing this propose.
    """

    #: ``(clock["seq"], clock["call_index"])`` of the opening ``gb_run_proposal``
    token: tuple
    #: the propose's RJ ``BandSorter`` (``None`` on a neutral block)
    band_sorter: object
    keep_all_inds: bool
    #: ``|log_like[0] - acs.likelihood()|`` at propose start; the drift checks
    #: after ``run_proposal`` and after ``run_tempering`` both subtract it
    start_diffs: object
    #: the value of ``self.reset_non_gb_linear_data_arr`` for this propose
    snapshot: object
    #: the rank's slice ``GFState`` and the working copy the commands mutate
    part: object
    new_part: object
    ntemps: int
    nwalkers: int
    #: the per-rank :class:`_ProposeTimer`, shared by all three commands
    timer: object
    engine_ntemps: int
    #: the move attributes ``_enter_rank_block`` saved on the OPENING command.
    #: Informational: each command restores in its own ``finally``.
    saved: dict = None

    @property
    def neutral(self) -> bool:
        """The head marked this block as having nothing to do."""
        return self.band_sorter is None


class RanksMixin:
    """What a move does when several processes share its walkers."""

    # ---- one-walker replica mode: per-unit residual reconciliation ----------
    def _ledger_coords_in(self, band_sorter, sel):
        """Physical coords for just the selected rows.

        The ``coords_in`` property (gbbands.py ``BandSorter.coords_in``)
        transforms the WHOLE sorter (``self.transform_fn.both_transforms(
        self.coords, xp=self.xp, leaf_inds=self.leaf_inds)``) and only then
        gets indexed by the caller -- doing that once per unit for a handful
        of selected rows is a full-sorter ``both_transforms`` call wasted.
        Call the same transform directly on ``band_sorter.coords[sel]`` (and
        the matching ``leaf_inds`` slice, since the property forwards
        ``leaf_inds=self.leaf_inds`` for per-leaf-fill containers) instead.
        Falls back to the full ``coords_in`` property (then indexed) for a
        sorter stand-in that doesn't expose ``coords``/``transform_fn``/
        ``leaf_inds`` (e.g. the unit-test stub sorter). The guard is an
        explicit ``hasattr`` rather than a bare ``except AttributeError``,
        which would also swallow a genuine AttributeError raised INSIDE
        ``both_transforms`` and silently take the slow path forever.

        ``sel`` must already be on the sorter's device (see
        ``_ledger_snapshot``): every gather here is into a device array.
        Replica mode only (``GF_GPU_ROUTING=1``), like the rest of the
        ``_ledger_*`` family.

        Args:
            band_sorter (BandSorter): The sorter.
            sel (xp.ndarray): Row indices on the sorter's device.

        Returns:
            xp.ndarray: ``(n_sel, ndim_phys)`` physical coords.
        """
        if not hasattr(band_sorter, "transform_fn"):
            return band_sorter.coords_in[sel]
        return band_sorter.transform_fn.both_transforms(
            band_sorter.coords[sel], xp=band_sorter.xp,
            leaf_inds=band_sorter.leaf_inds[sel],
        )

    def _ledger_snapshot(self, band_sorter, sel):
        """Host copy of the selected sorter rows (physical coords, alive flag, N).

        The PAYLOAD is host numpy (it crosses the allgather), but every gather
        into the sorter goes through ``band_sorter.xp.asarray(sel)``: on a real
        run those arrays live on the GPU, and cupy raises on a host numpy
        index. A raise on one rank between here and the allgather would
        deadlock every other rank. Taken at unit open in replica mode.

        Args:
            band_sorter (BandSorter): The sorter.
            sel (array-like of int): Row indices (host or device).

        Returns:
            dict: Host arrays ``rows``, ``coords_in``, ``alive``, ``N``, ``walker``.
        """
        sel = np.asarray(asnumpy(sel)).reshape(-1).astype(int)
        if sel.size == 0:
            # nothing selected: no transform call, no gather
            return {
                "rows": sel,
                "coords_in": np.zeros((0, 0), dtype=np.float64),
                "alive": np.zeros(0, dtype=bool),
                "N": np.zeros(0, dtype=int),
                "walker": np.zeros(0, dtype=int),
            }
        sel_dev = getattr(band_sorter, "xp", np).asarray(sel)
        return {
            "rows": sel,
            "coords_in": np.asarray(
                asnumpy(self._ledger_coords_in(band_sorter, sel_dev)), dtype=np.float64
            ),
            "alive": np.asarray(asnumpy(band_sorter.inds[sel_dev]), dtype=bool),
            "N": np.asarray(asnumpy(band_sorter.N_vals[sel_dev])).astype(int),
            # THE WALKER COLUMN (2026-09-23). ``band_sorter.walker_inds`` is
            # BLOCK-LOCAL (0..B-1) and ``fill_template``'s ``walkers``
            # argument indexes ACA ROWS, which are also block-local -- so
            # they correspond directly with no translation. Before this the
            # apply hard-coded zeros, which was right only because a block
            # was one walker wide; at any wider block it would have folded
            # every remote delta into walker 0.
            "walker": np.asarray(
                asnumpy(band_sorter.walker_inds[sel_dev])).astype(int),
        }

    def _ledger_delta(self, before, band_sorter):
        """Rows of ``before`` whose alive flag or physical coords changed since the snapshot.

        Taken at unit close in replica mode.

        Args:
            before (dict): A :meth:`_ledger_snapshot` result.
            band_sorter (BandSorter): The same sorter, after the unit.

        Returns:
            dict: Host arrays ``rows``, ``old_coords_in``, ``old_alive``,
            ``new_coords_in``, ``new_alive``, ``N``, ``walker`` for the changed rows.
        """
        rows = before["rows"]
        if rows.size == 0:
            # empty snapshot: every field is already the empty answer
            return {
                "rows": rows,
                "old_coords_in": before["coords_in"],
                "old_alive": before["alive"],
                "new_coords_in": before["coords_in"],
                "new_alive": before["alive"],
                "N": before["N"],
                "walker": before.get("walker", np.zeros(0, dtype=int)),
            }
        rows_dev = getattr(band_sorter, "xp", np).asarray(rows)
        now_c = np.asarray(
            asnumpy(self._ledger_coords_in(band_sorter, rows_dev)), dtype=np.float64
        )
        now_a = np.asarray(asnumpy(band_sorter.inds[rows_dev]), dtype=bool)
        changed = (now_a != before["alive"]) | (
            (now_a | before["alive"]) & np.any(now_c != before["coords_in"], axis=1)
        )
        _walker = before.get("walker")
        return {
            "rows": rows[changed],
            "old_coords_in": before["coords_in"][changed],
            "old_alive": before["alive"][changed],
            "new_coords_in": now_c[changed],
            "new_alive": now_a[changed],
            "N": before["N"][changed],
            # The sorter's walker labels are frozen for the propose along
            # with its band labels, so the snapshot's column is still valid
            # at close -- it is carried through ``changed``, never re-read.
            "walker": (np.zeros(int(np.count_nonzero(changed)), dtype=int)
                       if _walker is None else np.asarray(_walker)[changed]),
        }

    def _ledger_exchange(self, delta):
        """Allgather this rank's delta on its GROUP comm; return the others' deltas.

        THE GROUP COMM, NOT THE FAN-OUT COMM (2026-09-23). Only the replicas
        of one walker block share a residual, so only they have anything to
        reconcile. Running this on the fan-out comm would be O(n_compute)
        instead of O(R) *and* would force every block into the same unit at
        the same moment -- lockstep between blocks that are working on
        different walkers entirely.

        At ``R == 1`` there is no one to exchange with, so it returns an
        empty list without touching a communicator at all; that is the
        walker-block layout's behaviour and it must stay free.

        Args:
            delta (dict): This rank's :meth:`_ledger_delta`.

        Returns:
            list[dict]: The other group members' deltas (empty for a group of one).
        """
        fanout = self.fanout
        # The GROUP comm when the run built one, else the fan-out comm --
        # which is what a single-block run's group would BE, so the fallback
        # is the same communicator rather than a different policy.
        comm = getattr(fanout, "group_comm", None)
        if comm is None:
            comm = fanout.comm
        if comm is None or int(comm.Get_size()) <= 1:
            # A group of one has nobody to reconcile with. Derived from the
            # comm rather than the layout so it holds for any caller.
            return []
        parts = comm.allgather(delta)
        me = int(comm.Get_rank())
        return [p for i, p in enumerate(parts) if i != me]

    def _ledger_apply(self, model, deltas):
        """Apply remote deltas to this replica's residual.

        Adds back the old alive templates (factor +1) and subtracts the new
        alive ones (factor -1), in place on ``model.analysis_container_arr``.

        Args:
            model (eryn.model.Model): Carries ``analysis_container_arr``.
            deltas (list[dict]): From :meth:`_ledger_exchange`.

        Raises:
            ValueError: When a delta's walker column does not match its rows.
        """
        acs = model.analysis_container_arr
        xp = getattr(acs, "xp", np)
        for d in deltas:
            if int(np.shape(d["rows"])[0]) == 0:
                continue
            # Block-local walker per row. Absent only for a payload built
            # before the column existed, where a one-walker block makes
            # zeros the correct answer.
            w_col = d.get("walker")
            if w_col is None:
                w_col = np.zeros(int(np.shape(d["rows"])[0]), dtype=int)
            w_col = np.asarray(w_col, dtype=int)
            if w_col.shape[0] != int(np.shape(d["rows"])[0]):
                # ``getattr``, not ``self.name``: this guard must survive a
                # skeleton move (the unit tests build one via ``__new__``),
                # and a message that itself raises hides the real error.
                raise ValueError(
                    f"{getattr(self, 'name', type(self).__name__)}: ledger "
                    f"delta has {w_col.shape[0]} walker labels for "
                    f"{int(np.shape(d['rows'])[0])} rows"
                )
            for factor, key, alive_key in ((+1, "old_coords_in", "old_alive"), (-1, "new_coords_in", "new_alive")):
                alive = np.asarray(d[alive_key], dtype=bool)
                if not alive.any():
                    continue
                params = xp.asarray(np.asarray(d[key])[alive])
                N = xp.asarray(np.asarray(d["N"])[alive])
                # Was ``xp.zeros(...)``: correct only at a one-walker block.
                walkers = xp.asarray(w_col[alive].astype(np.int32))
                self._likelihood_engine.fill_template(
                    acs, params, walkers, N, factor=factor,
                    waveform_kwargs=self.waveform_kwargs,
                )

    #: one-walker replica mode: this rank's static band range (global band
    #: indices, half-open) and its replica identity; None/0/1 otherwise
    _owned_band_range = None
    _replica_index = 0

    def _replica_active(self) -> bool:
        """Whether this move's walker fan-out runs in one-walker replica mode.

        True only with a multi-rank fan-out whose layout has
        ``replica_mode`` (more than one rank per walker block, the opt-in
        ``NGPUS=8 GF_GPU_ROUTING=1`` launcher line). At the launcher defaults
        (``NGPUS=4``, ``GF_GPU_ROUTING`` unset) every walker block has one
        rank, so it is False there. Read by ``_sched_block`` of the
        orchestrated propose (band split per replica) and by
        ``GBParaSearchRJMove.install_walker_fanout``.

        Returns:
            bool: True in replica mode.
        """
        fanout = getattr(self, "fanout", None)
        return (
            fanout is not None
            and not fanout.single
            and bool(getattr(fanout.layout, "replica_mode", False))
        )

    def _apply_replica_payload(self, payload):
        """Install (or clear) the replica identity a command payload carries.

        Called by :meth:`_enter_rank_block` on every rank command. Outside
        replica mode both keys are ``None`` (or absent), so the move is reset
        to no owned band range and replica ``(0, 1)``.

        Args:
            payload (dict): Rank command payload; reads ``band_range``
                (``(lo, hi)`` global band indices, half-open, or ``None``)
                and ``replica`` (``(index, count)`` or ``None``).
        """
        rng = payload.get("band_range")
        self._owned_band_range = None if rng is None else (int(rng[0]), int(rng[1]))
        rep = payload.get("replica")
        if rep is None:
            self._replica_index, self._n_replicas = 0, 1
        else:
            self._replica_index, self._n_replicas = int(rep[0]), max(1, int(rep[1]))

    def _replica_band_weights(self, work):
        """Per-band weight = count of alive cold-row sources in that band.

        The band grid is uniform in frequency but the GALAXY IS NOT -- the
        bulk of the detectable population sits below ~5 mHz -- so the plain
        by-band-count split (``replica_band_ranges``'s ``weights=None``
        branch) hands the low-frequency replica most of the proposal load.
        Weighting by live source count equalizes it; on a skewed grid that
        is the difference between ~50 % and ~100 % dispersal efficiency.

        Degenerate weights (no alive source anywhere) are all-zero and
        ``replica_band_ranges`` falls back to the count split, which is the
        right answer when there is no load to balance.

        Shared with VGB, which supplies its own
        :meth:`_cold_source_freqs_hz` because its f0 is a per-leaf fill.

        Used by the orchestrated propose's replica band split only in
        replica mode with GPU routing (``GF_GPU_ROUTING=1``, opt-in; the
        launchers leave it unset by default).

        Args:
            work (eryn.state.Branch): The work branch of the block's state
                (:meth:`_work_branch`).

        Returns:
            np.ndarray: Shape ``(num_bands,)``, float source counts per band
            (each f0 filed in the band whose lower edge is the last edge at
            or below it, clipped into range).
        """
        f0 = self._cold_source_freqs_hz(work)
        b = np.searchsorted(np.asarray(self.band_edges), f0, side="right") - 1
        b = np.clip(b, 0, self.num_bands - 1).astype(int)
        return np.bincount(b, minlength=self.num_bands).astype(float)

    def _owned_rows_mask(self, band_sorter):
        """Rows this replica may propose on: alive rows of its owned bands plus
        dead rows of its owned bands in its slot partition (``leaf % R == r``),
        so two replicas never birth into the same dead slot. ``None`` = no
        restriction (not in replica mode).

        Called once per :meth:`run_proposal`; ``None`` outside replica mode
        (no owned band range is installed), i.e. at the launcher defaults.

        Args:
            band_sorter (BandSorter): The propose's sorter.

        Returns:
            xp.ndarray or None: Bool mask over sorter rows, or ``None``.
        """
        rng = self._owned_band_range
        if rng is None:
            return None
        xp = band_sorter.xp
        b = band_sorter.band_inds
        owned = (b >= rng[0]) & (b < rng[1])
        if self._n_replicas > 1:
            mine = (band_sorter.leaf_inds % self._n_replicas) == self._replica_index
            owned = owned & (band_sorter.inds | mine)
        return xp.asarray(owned)

    def _owned_band_row_mask(self, band_index_arr):
        """Mask of the entries whose band lies in this replica's owned range.

        Used by :meth:`run_tempering` and :meth:`_tempering_open_close_mask`.

        Args:
            band_index_arr (xp.ndarray): Global band index per row.

        Returns:
            xp.ndarray or None: Bool mask, same shape; ``None`` outside replica
            mode (no restriction).
        """
        rng = self._owned_band_range
        if rng is None:
            return None
        b = band_index_arr
        return (b >= rng[0]) & (b < rng[1])
    #: the live :class:`GBRankSession`; ``None`` outside a fanned-out propose
    _gb_session = None

    @property
    def fanout_active(self) -> bool:
        """Is this propose shared by several compute ranks?

        True when a fan-out is bound (:meth:`install_walker_fanout`) and it
        has more than one compute rank, as on the multi-rank 9mo / 12mo
        launches; it routes :meth:`propose` to
        :meth:`_propose_orchestrated`.
        """
        return self.fanout is not None and not self.fanout.single

    def install_walker_fanout(self, curr):
        """Bind the run's fan-out (``curr.fanout``) and apply the multi-rank rules.

        Same SHAPE as ``moves.walkerfanout.WalkerFanoutMixin``, but GB is
        deliberately NOT a subclass of it: that mixin owns ``propose`` and
        serves ONE whole-propose command, which is the wrong shape for GB's
        three-command session.

        It also does not freeze any ``TemperatureControl``. GB's ladder is
        the per-band ``band_temps`` array and its adaptation is
        ``_adapt_band_temps``, which the rank path disables explicitly by
        passing ``adapt_band_temps=False`` to ``run_tempering`` -- the
        control's ``adaptive`` flag does not cover it.

        NOTE on ``eigen_store_path``: a GB move does NOT have one and writes
        no eigen sidecar -- that attribute is set only on the single-source
        PE moves (``recipe.SingleSourcePEBuilder``). The ``hasattr`` guard
        below is kept anyway, harmless and one line, so a subclass that ever
        grows the attribute inherits the single-writer rule for free.

        VGB UNDER ``VGB_INMODEL_PROPOSAL=stretch``: the red-blue split takes
        its complement from the RANK's walker block, so that block must be
        even and at least 2. Today the ``assert`` guarding it lives inside
        the proposal and fires at the first propose, after the whole build;
        refuse here instead, where the launch can still be fixed.

        Called by ``recipe.build_gb_moves`` / ``build_vgb_moves`` on every GB
        and VGB move they build (overridden by
        :meth:`GBParaSearchRJMove.install_walker_fanout`).

        Args:
            curr: The built global-fit setup; its ``fanout`` and ``rank``
                attributes are read (missing = single-process).

        Raises:
            ValueError: When VGB stretch needs an even walker block and this
                rank's block is odd or narrower than 2.
        """
        self.fanout = getattr(curr, "fanout", None)
        self.gf_rank = getattr(curr, "rank", None)
        if not self.fanout_active:
            return
        if self._needs_even_walker_block():
            layout = self.fanout.layout
            w0, w1 = layout.block_of(self.gf_rank)
            width = int(w1 - w0)
            if width < 2 or width % 2:
                raise ValueError(
                    f"{self.name}: VGB_INMODEL_PROPOSAL=stretch draws its "
                    f"red-blue complement from this rank's walker block, "
                    f"which is [{w0}, {w1}) = {width} walker(s). It must be "
                    f"EVEN and >= 2: NWALKERS ({layout.nwalkers}) has to be "
                    f"an even multiple of the compute-rank count "
                    f"({layout.n_compute}). Raise NWALKERS, lower the rank "
                    "count, or pin VGB_INMODEL_PROPOSAL=observable|eigen."
                )
        if not self.fanout.is_head and hasattr(self, "eigen_store_path"):
            self.eigen_store_path = None  # single-writer sidecar (head only)

    # ---- session bookkeeping ------------------------------------------
    @staticmethod
    def _gb_session_token(clock):
        """The token identifying ONE propose's three commands.

        ``(clock["seq"], clock["call_index"])``: ``seq`` does not advance in
        single mode (``WalkerFanout.run``), so the pair is what actually
        separates one propose from the next.

        Args:
            clock (dict or None): The fan-out clock of the command.

        Returns:
            tuple: ``(seq, call_index)`` (entries None when absent).
        """
        clock = clock or {}
        return (clock.get("seq"), clock.get("call_index"))

    def _rank_tag(self) -> str:
        """``"[rN] "`` on a fanned-out rank, ``""`` single-process."""
        return "" if self.gf_rank is None else f"[r{self.gf_rank}] "

    def _gb_require_session(self, payload, op):
        """The open session for ``payload["session"]``, or raise.

        Used by the second and third commands of a propose
        (``gb_run_tempering``, ``gb_finish``), which must carry the token
        ``gb_run_proposal`` opened.

        Args:
            payload (dict or None): The command payload.
            op (str): The command name, for the message.

        Returns:
            GBRankSession: The open session.

        Raises:
            RuntimeError: When no session is open or its token differs.
        """
        sess = getattr(self, "_gb_session", None)
        token = (payload or {}).get("session")
        if sess is None or sess.token != token:
            have = None if sess is None else sess.token
            raise RuntimeError(
                f"stale GB rank session on {op!r} (move {self.name!r}, rank "
                f"{self.gf_rank}): payload token {token!r} != open session "
                f"token {have!r}. gb_run_proposal opens the session for a "
                "propose; gb_run_tempering / gb_finish must carry ITS token."
            )
        return sess

    def _rank_block_width(self, payload) -> int:
        """This command's walker-block width ``B``.

        Taken from ``payload["nwalkers"]``, else from the shipped state
        slice, else from the open session.

        Args:
            payload (dict or None): The command payload.

        Returns:
            int: The block width.

        Raises:
            ValueError: When none of the three sources is available.
        """
        if payload is not None and payload.get("nwalkers") is not None:
            return int(payload["nwalkers"])
        part = (payload or {}).get("state")
        if part is not None:
            return int(self._work_branch(part).coords.shape[1])
        sess = getattr(self, "_gb_session", None)
        if sess is not None:
            return int(sess.nwalkers)
        raise ValueError(
            f"{self.name}: the rank payload carries neither 'nwalkers' nor a "
            "state slice and no session is open -- cannot size the walker block."
        )

    def _bind_rank_acs(self, model):
        """Pin this rank's device and bind the ACA that arrived with the model.

        Run-time source of truth is the ACA that arrives with the model (one
        B-row ACA per rank): refresh the domain quantities and re-bind the
        parent engine if this ACA differs from the bound one. Shared by the
        per-propose session commands (:meth:`_enter_rank_block`) and the
        F-stat epoch-fit commands, which carry no session and so cannot go
        through the block prologue.

        Args:
            model: The rank's engine model (``analysis_container_arr`` is
                read).

        Returns:
            AnalysisContainerArray: The bound analysis container array
            (``model.analysis_container_arr``).
        """
        acs = model.analysis_container_arr
        pin_main_device(self.xp, acs.gpus)
        self._configure_domain(acs)
        self._bind_parent_acs(acs)
        return acs

    def _enter_rank_block(self, payload, clock, model):
        """Bind this rank's ACA and clock for one command; return the saved state.

        Mirrors ``propose``'s prologue for a walker BLOCK: the same three
        device-binding calls (:meth:`_bind_rank_acs`), then
        ``self.nwalkers = B`` / ``self.ntemps``
        (which ``propose`` sets from ``work_in.coords.shape``) and the
        head-shipped clock values, read-only cap/shut-off tables and rank
        RNG seed. ``self._temper_rng`` is dropped -- so the vertical-swap
        Generator is re-created SEEDED from ``_rank_rng_seed`` -- only when
        the SEED CHANGES, so one propose's three commands share one stream
        instead of replaying an identical one three times.

        At ONE compute rank the head ships ``rank_seed=None``, so
        ``_rank_rng_seed`` is stamped ``None`` here and
        :meth:`_make_temper_rng` falls through to the SAME
        ``gf_temper_seed_base`` derivation ``_propose_legacy`` takes (fix
        round 5). ``None`` also never differs from the ``None`` a fresh move
        holds, so the Generator is not dropped between the three commands.

        ``clock_vals`` defaults, for a head that ships a partial dict:
        ``reseed_firing`` reads as ``False`` (NOT "keep the current value"),
        a missing ``branch_propose_count`` leaves the class census alone,
        and ``time`` / ``num_proposals`` / ``temper_vertical`` keep what the
        move already held.

        The returned dict goes straight back to :meth:`_exit_rank_block` in
        a ``finally``; on the head that restores N, and on a pure compute
        rank the restore is harmless (nothing runs between commands).

        Also applied here: the head's ``gf_iteration`` stamp (the F-stat
        refit clock's tick source on ranks), the head's live per-propose
        knobs (:meth:`_install_rank_live_attrs`), the shape checks of the
        shipped tables (:meth:`_check_rank_cap_table`,
        :meth:`_check_rank_stage_table`) and the replica payload
        (:meth:`_apply_replica_payload`).

        Args:
            payload (dict): The command payload (``ntemps``, ``nwalkers``,
                ``clock_vals``, ``tables``, ``rank_seed``, ...).
            clock (dict): The fan-out clock (not read here).
            model: The rank's engine model.

        Returns:
            dict: The overwritten attribute values (keys of
            :data:`_RANK_BLOCK_SAVED` plus the propose-count census and the
            replaced live attributes).
        """
        self._bind_rank_acs(model)

        branch = self.branch_name
        saved = {
            "nwalkers": getattr(self, "nwalkers", None),
            "ntemps": getattr(self, "ntemps", None),
            "time": getattr(self, "time", 0),
            "num_proposals": getattr(self, "num_proposals", 0),
            "_reseed_firing": getattr(self, "_reseed_firing", False),
            "temper_vertical": getattr(self, "temper_vertical", False),
            "_cap_leaf_cap": getattr(self, "_cap_leaf_cap", None),
            "_band_leaf_cap": getattr(self, "_band_leaf_cap", None),
            "_rj_band_shutoff": getattr(self, "_rj_band_shutoff", None),
            "_snr_lim_table": getattr(self, "_snr_lim_table", None),
            "_stage_table": getattr(self, "_stage_table", None),
            "_rj_band_shutoff_w": getattr(
                self, "_rj_band_shutoff_w", None),
            "_rank_rng_seed": getattr(self, "_rank_rng_seed", None),
            "_owned_band_range": getattr(self, "_owned_band_range", None),
            "_replica_index": getattr(self, "_replica_index", 0),
            "_n_replicas": getattr(self, "_n_replicas", 1),
            # the shared tempering-cadence census is a CLASS dict, not an
            # attribute: saved here too so a rank command can never leave
            # the head's census shifted (on the head the shipped value IS
            # the head's own, so this is a no-op there).
            "_branch_propose_count": type(self)._branch_propose_counts.get(branch),
        }

        self.nwalkers = self._rank_block_width(payload)
        self.ntemps = int(payload["ntemps"])
        cv = (payload or {}).get("clock_vals") or {}
        self.time = int(cv.get("time", saved["time"] or 0))
        self.num_proposals = int(cv.get("num_proposals", saved["num_proposals"] or 0))
        self._reseed_firing = bool(cv.get("reseed_firing", False))
        self.temper_vertical = bool(cv.get("temper_vertical", saved["temper_vertical"]))
        if cv.get("branch_propose_count") is not None:
            # read by _temper_cadence_fire; the head ticks it ONCE per
            # propose and ships the value
            type(self)._branch_propose_counts[branch] = int(cv["branch_propose_count"])
        if cv.get("gf_iteration") is not None:
            # the F-stat refit clock's tick source (see _fstat_clock). Ranks
            # are never stamped by a combine, so without this their clock
            # would stand still and they would disagree with the head about
            # which epoch is current.
            self.gf_iteration = int(cv["gf_iteration"])
        # The head's stage-profile / PE-declaration knobs (GB_RANK_LIVE_ATTRS):
        # installed for this command's body, put back by _exit_rank_block, so
        # a rank proposes under the head's live values instead of its own
        # construction-time ones (jobs 675-695: one walker in four did).
        saved["_live_attrs"] = self._install_rank_live_attrs(cv.get("live_attrs"))

        tables = (payload or {}).get("tables") or {}
        # READ-ONLY on a rank: the head arms, advances and persists them.
        self._cap_leaf_cap = tables.get("cap_leaf_cap")
        # ...and, when the caps carry a walker axis, this rank's table must
        # be ITS block's rows. Checked here rather than trusted: a wrong
        # slice keeps every index in range and would gate block-local
        # walker 0 against global walker 0.
        self._check_rank_cap_table(self._cap_leaf_cap, self.nwalkers)
        self._band_leaf_cap = tables.get("band_leaf_cap")
        self._rj_band_shutoff = tables.get("rj_band_shutoff")
        # The per-(walker, band) tables arrive already sliced to this
        # block (``_common`` below), for the same reason the cap does:
        # a rank runs with ``self.nwalkers = B`` and every lookup
        # indexes with a BLOCK-LOCAL walker, so an unsliced table
        # would score block-local walker 0 against global walker 0.
        self._snr_lim_table = tables.get("snr_lim_table")
        self._stage_table = tables.get("stage_table")
        self._rj_band_shutoff_w = tables.get("rj_band_shutoff_w")
        for _nm, _tb in (("snr_lim_table", self._snr_lim_table),
                         ("stage_table", self._stage_table),
                         ("rj_band_shutoff_w", self._rj_band_shutoff_w)):
            self._check_rank_stage_table(_nm, _tb, self.nwalkers)
        self._apply_replica_payload(payload or {})
        new_seed = (payload or {}).get("rank_seed")
        # The seeded vertical-swap Generator must SURVIVE the three commands
        # of one propose: nulling it on every command restarted an identical
        # stream three times over (the head ships ONE rank_seed per propose,
        # and it already carries a per-propose term). The comparison is
        # against ``_temper_rng_seed`` -- the seed the LIVE Generator was
        # built from -- and NOT ``_rank_rng_seed``, which is in
        # :data:`_RANK_BLOCK_SAVED` and so is restored the moment a command
        # exits. Like ``_temper_rng`` itself it is deliberately not restored.
        if new_seed != getattr(self, "_temper_rng_seed", None):
            self._temper_rng = None  # a fresh SEEDED generator on first use
        self._temper_rng_seed = new_seed
        self._rank_rng_seed = new_seed
        return saved

    def _exit_rank_block(self, saved):
        """Put every attribute :meth:`_enter_rank_block` overwrote back.

        Restores :data:`_RANK_BLOCK_SAVED`, the class-level propose-count
        census entry and the head's live attributes
        (:meth:`_restore_rank_live_attrs`).

        Args:
            saved (dict or None): What :meth:`_enter_rank_block` returned; a
                falsy value is a no-op.
        """
        if not saved:
            return
        for name in self._RANK_BLOCK_SAVED:
            setattr(self, name, saved[name])
        count = saved.get("_branch_propose_count")
        if count is None:
            type(self)._branch_propose_counts.pop(self.branch_name, None)
        else:
            type(self)._branch_propose_counts[self.branch_name] = count
        self._restore_rank_live_attrs(saved.get("_live_attrs"))

    def _install_rank_live_attrs(self, live) -> dict:
        """Install the head's per-propose knobs; return what they replaced.

        Only names in :data:`GB_RANK_LIVE_ATTRS` that this move already
        carries are written (a stale or foreign key never invents an
        attribute). On the head the shipped values are its own, so this is
        a no-op there.

        Args:
            live (dict or None): The ``clock_vals["live_attrs"]`` the head
                shipped (built by ``gb_rank_live_attrs``).

        Returns:
            dict: The previous values of the attributes written.
        """
        saved = {}
        for k, v in dict(live or {}).items():
            if k in GB_RANK_LIVE_ATTRS and hasattr(self, k):
                saved[k] = getattr(self, k)
                setattr(self, k, v)
        return saved

    def _restore_rank_live_attrs(self, saved) -> None:
        """Put back what :meth:`_install_rank_live_attrs` replaced.

        Args:
            saved (dict or None): Its return value.
        """
        for k, v in dict(saved or {}).items():
            setattr(self, k, v)

    def _check_block_aca_width(self, acs):
        """Refuse an ``AnalysisContainerArray`` that is not this rank's block.

        Under the fan-out every flat ``(temp, walker, band)`` index in the
        orchestrated propose is computed against the BLOCK width while the
        fills run against the ACA's rows, so an ensemble-width ACA on a rank
        silently scores the wrong walkers (spec, ACA-width rule). An ACA with
        no ``acs_total_entries`` (test stubs) is not checked. Called by
        :meth:`_propose_orchestrated` on the head.

        Args:
            acs: The head's analysis container array.

        Raises:
            RuntimeError: When its walker rows differ from the head's block
                width.
        """
        entries = getattr(acs, "acs_total_entries", None)
        if entries is None:
            return
        w0, w1 = self.fanout.layout.block_of(self.fanout.rank)
        if int(entries) != w1 - w0:
            raise RuntimeError(
                f"{self.name}: the head's AnalysisContainerArray carries "
                f"{int(entries)} walker rows but its block is "
                f"[{w0}, {w1}) ({w1 - w0} walkers). The per-rank ACA "
                "must be built at the block width, not the ensemble width."
            )

    def _setup_from_directive(self, directive):
        """The rank-side stand-in for ``setup()``: install epoch tables only.

        ``setup()`` on an F-stat grid move can RUN THE FIT -- an expensive
        residual-dependent sweep against the GLOBAL reference walker picked
        over every compute rank's block (``_fstat_global_reference``, one
        ``gather_likelihood``
        collective; it was a head-LOCAL argmax before the walker-block port,
        which under a fan-out would have named a row the head does not even
        own), which then writes ``fstat_grid_peaks_stacked.npz`` and
        ``DONE.json``. That is head-only work: the head runs ``setup()``
        first, so by the time a rank serves ``gb_run_proposal`` the epoch
        directory is complete and this is a pure in-memory load
        (``_install`` reads the epoch npz; ``_install_ctr_table(model=None)``
        takes the cheap ``build_fstat_center_table(None, ...)`` branch).
        The process-global registries make repeats free.

        ``sync_shutoff=False``: ``_install``'s ``_band_shutoff_epoch_sync``
        would rewrite ``_rj_band_shutoff`` to all-False on a new epoch,
        silently reviving bands the head has shut off (``run_tempering``
        reads the valve to drop grid rows). The head owns the valve and
        ships it.

        COMPLETENESS IS CHECKED, NOT ASSUMED (whole-plan review C1). The head
        writes the epoch artifacts to a SHARED filesystem and the very next
        MPI message has every rank open them, so a rank can race an
        incomplete directory (NFS metadata lag, a partially-written npz).
        Neither loader fails on that: ``_install`` falls back to the PRIOR
        for births (``container is None``) and ``_install_ctr_table`` to the
        per-unit hoist, and BOTH results are memoised per epoch
        (``_FSTAT_GRID_REGISTRY`` / ``_FSTAT_CTR_TABLE_REGISTRY``) -- so that
        rank would propose from a different distribution for the whole epoch,
        silently. Raise instead; the head's ``_flush_epoch_artifacts`` is the
        other half of the contract.

        The test is :meth:`_epoch_missing_for_ranks`, NOT ``_epoch_complete``:
        the latter is an OR (npz or manifest) and the head writes the npz
        FIRST, so it accepts the exact "head still writing" state this check
        exists to reject.

        No-op on the base class (only ``GBSpecialRJFStatGridMove`` has an
        ``_install``) and no-op when the head ships no epoch. Called by
        :meth:`_gb_serve_run_proposal` on every compute rank with the
        payload's ``directive`` entry.

        Args:
            directive (dict or None): ``{"epoch": k, "ctr_table": bool}``
                from the head, or None.

        Raises:
            RuntimeError: When the epoch directory (or the requested centre
                table) is not complete on this rank's filesystem view.
        """
        if not directive or not hasattr(self, "_install"):
            return
        k = directive.get("epoch")
        if k is None:
            return
        k = int(k)
        epoch_dir = self._epoch_dir(k)
        missing = self._epoch_missing_for_ranks(epoch_dir)
        if missing is not None:
            raise RuntimeError(
                f"rank {self.gf_rank}: F-stat epoch {k} incomplete at "
                f"{epoch_dir} ({missing} missing) -- the head's setup() must "
                "finish and flush before the ranks install it"
            )
        if directive.get("ctr_table"):
            from lisatools.sampling.fstat_gridfit import CENTER_TABLE_BASENAME

            ctr_path = os.path.join(epoch_dir, CENTER_TABLE_BASENAME)
            if not os.path.exists(ctr_path):
                raise RuntimeError(
                    f"rank {self.gf_rank}: F-stat epoch {k} incomplete at "
                    f"{ctr_path} (the head asked for the center table but "
                    "the npz is absent) -- the head's setup() must finish "
                    "and flush before the ranks install it"
                )
        # Same process-global memo ``setup()`` consults: another GB move
        # sharing this fit dir may already hold the epoch on this rank.
        hit = _FSTAT_GRID_REGISTRY.get(epoch_dir)
        if hit is not None:
            container, epoch, n_peaks = hit
            logger.info(
                "%s%s: rank reusing the F-stat birth grid already installed "
                "in this process (epoch %d, %s peaks).",
                self._rank_tag(), self.name, epoch, n_peaks,
            )
            # the registry stores None for "no distribution"; the head's own
            # rule decides what that means for this move (2026-10-10)
            self._adopt_epoch_container(container, epoch, n_peaks)
            self._fstat_epoch = epoch
            self._fstat_last_fit_hit = self._epoch_fit_clock(epoch)
        else:
            self._install(k, sync_shutoff=False)
        if directive.get("ctr_table"):
            # model=None -> npz-only branch, never an F-stat sweep
            self._install_ctr_table(k, model=None)

    def _flush_epoch_artifacts(self, k):
        """HEAD: fsync epoch ``k``'s artifacts before any rank reads them.

        The other half of :meth:`_setup_from_directive`'s completeness check.
        ``setup()`` writes ``fstat_grid_peaks_stacked.npz`` /
        ``fstat_centers.npz`` / ``DONE.json`` through buffered Python file
        objects; the next MPI message has every OTHER process open the same
        paths over a shared filesystem. ``os.sync()`` is not portable and
        would flush the whole machine, so this re-opens each artifact that
        exists and ``fsync``s its descriptor -- the narrow, portable "these
        bytes are on the server" barrier.

        ONCE PER EPOCH. The caller sits in the head's propose, which runs
        every iteration, while an epoch's bytes only change when ``setup()``
        writes a new one -- so the last flushed ``(epoch, dir)`` is
        remembered and a repeat returns immediately. Without that the head
        re-``fsync``s three already-synced files on a shared filesystem and
        emits an ``[FSTAT_EPOCH]`` line on every iteration. The memo is
        recorded once the epoch reads as COMPLETE by the same rule a rank
        applies to it (:meth:`_epoch_missing_for_ranks`, which already
        carves out the legitimate zero-peak epoch where no stage-B npz is
        ever written) plus the centre table when this head actually has one
        -- so a pass that raced the ``setup()`` still writing them retries
        on the next propose instead of suppressing them for good.

        No-op off the F-stat grid moves (no ``_epoch_dir``) and when the head
        installed no epoch. Never fatal on its own: a missing artifact is the
        RANK's loud failure, and an unreadable one is reported as a warning
        here rather than taking down a run whose ``setup()`` succeeded.

        Args:
            k (int or None): The epoch the head installed.
        """
        if k is None or not hasattr(self, "_epoch_dir"):
            return
        from lisatools.sampling.fstat_gridfit import (
            CENTER_TABLE_BASENAME,
            GRID_BASENAME,
        )

        d = self._epoch_dir(int(k))
        if getattr(self, "_epoch_flushed", None) == (int(k), d):
            return
        names = (
            self._EPOCH_MANIFEST,
            GRID_BASENAME.replace(".npz", "_peaks_stacked.npz"),
            CENTER_TABLE_BASENAME,
        )
        # The centre table counts only when this head actually has one, the
        # same head-side answer the rank directive's ``ctr_table`` flag
        # carries.
        _ctr = getattr(self, "_fstat_ctr_table_active", None)
        flushed = []
        for name in names:
            path = os.path.join(d, name)
            if not os.path.exists(path):
                continue
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                flushed.append(name)
            except OSError as exc:
                logger.warning(
                    "%s: could not fsync the F-stat epoch %d artifact %s "
                    "(%r); the ranks' completeness check is the backstop",
                    self.name, int(k), path, exc,
                )
        # COMPLETE for the memo: judged with the same rule a rank applies to
        # this epoch dir, via the CLASS method (never a per-instance stub) so
        # it reflects the real files on disk -- ``_epoch_missing_for_ranks``
        # already accepts a zero-peak ``DONE.json`` with no stage-B npz.
        # Hard-requiring the stacked npz here (fix round 5) made that
        # legitimate epoch never memoisable and re-fsynced/re-logged it every
        # propose (review N-1).
        complete = type(self)._epoch_missing_for_ranks(d) is None
        if callable(_ctr) and _ctr() is not None:
            complete = complete and CENTER_TABLE_BASENAME in flushed
        if complete:
            # memo AFTER the pass, and only when the epoch reads COMPLETE.
            # Recording it up front -- or on a PARTIAL pass (fix round 5) --
            # would let a flush racing ahead of the ``setup()`` that writes
            # the epoch permanently suppress the real flush of the artifacts
            # that were still being written, on this move, for the whole
            # epoch. An incomplete pass leaves the memo unset so the next
            # propose retries.
            self._epoch_flushed = (int(k), d)
        logger.info(
            "[FSTAT_EPOCH %s] head flushed epoch %d for the ranks: %s in %s",
            self.name, int(k), (", ".join(flushed) or "no artifacts"), d,
        )

    def _make_slice_state(self, payload, key="state"):
        """This rank's walker-block ``GFState`` (built by the head).

        ``slice_state(state, w0, w1, sub_states=[branch])`` already produced
        a self-contained ``GFState`` over ``B`` walkers: the sub-state's
        tempered ensemble, ``d_h``/``h_h`` and the main-state ``log_like``
        columns -- everything the bodies touch. ``run_proposal`` and
        ``run_tempering`` never dereference ``state`` at all; only
        ``_write_back_state`` / ``_scatter_leaf_products`` / ``_sync_cold_row``
        and the cap statistics do, and all of those go through
        ``_work_branch`` and ``sub.d_h``/``h_h``.

        The slice carries NO ``band_info`` (``GBState.slice_walkers`` leaves
        it unset) -- correct, because nothing on the rank path reads it.

        ``key`` names the payload entry holding the slice: ``"state"`` for the
        opening command, ``"merged_state"`` for ``gb_sync`` (the head's MERGED
        one-walker branch). Same object shape, same validation.

        Args:
            payload (dict or None): The command payload.
            key (str, optional): Payload entry holding the slice. Default
                ``"state"``.

        Returns:
            GFState: The shipped walker-block state.

        Raises:
            ValueError: When the slice is missing or has no tempered
                sub-state for this branch.
        """
        part = (payload or {}).get(key)
        if part is None:
            raise ValueError(
                f"{self.name}: the rank payload carries no {key} slice."
            )
        sub = (getattr(part, "sub_states", None) or {}).get(self.branch_name)
        if sub is None or not getattr(sub, "tempered_initialized", False):
            raise ValueError(
                f"{self.name}: the shipped slice has no tempered "
                f"{self.branch_name!r} sub-state; slice_state must be called "
                f"with sub_states=[{self.branch_name!r}]."
            )
        return part

    # ---- the three commands -------------------------------------------
    def gf_serve(self, op, payload, clock, model):
        """Serve one GB fan-out command on a compute rank (see :data:`GB_OPS`).

        The dispatcher the run's walker fan-out calls on every compute rank
        (the head included, for its own block). One propose is three
        session commands: ``gb_run_proposal`` (:meth:`_gb_serve_run_proposal`,
        opens the session), ``gb_run_tempering``
        (:meth:`_gb_serve_run_tempering`) and ``gb_finish``
        (:meth:`_gb_serve_finish`, closes it), plus ``gb_sync``
        (:meth:`_gb_serve_sync`) in replica mode only. The F-stat epoch fit
        adds ``gb_fstat_ref_row``, ``gb_fstat_comb`` and
        ``gb_fstat_stage_b`` (refused by :meth:`_require_fstat_grid_move` on a
        move that cannot run them, and run under a detached timer) and
        ``gb_fstat_release``. :data:`GB_PARA_SEARCH_OP` is served only by
        :class:`GBParaSearchRJMove` (not built in the 9mo / 12mo runs).

        Args:
            op (str): The command name.
            payload (dict): The head's per-rank payload.
            clock (dict): The fan-out clock.
            model: This rank's engine model.

        Returns:
            dict: The command's reply (host data for the head to merge).

        Raises:
            ValueError: For an unknown op, or the para-search op on a move
                that cannot serve it.
        """
        if op == "gb_run_proposal":
            return self._gb_serve_run_proposal(payload, clock, model)
        if op == "gb_run_tempering":
            return self._gb_serve_run_tempering(payload, clock, model)
        if op == "gb_finish":
            return self._gb_serve_finish(payload, clock, model)
        if op == "gb_sync":
            return self._gb_serve_sync(payload, clock, model)
        if op == GB_PARA_SEARCH_OP:
            # the GB parallel residual search (rj_para_search_pe): symmetric
            # refusal on every rank of a move that cannot serve it, before any
            # body runs (the _require_fstat_grid_move rule)
            if not hasattr(self, "_gb_serve_para_search"):
                raise ValueError(
                    f"move {self.name!r} was sent 'gb_para_search', but only "
                    "the GB parallel search move (GBParaSearchRJMove) can "
                    "serve it.")
            return self._gb_serve_para_search(payload, clock, model)
        if op == "gb_fstat_release":
            # Deliberately NOT behind ``_FSTAT_OP_REQUIRES``, unlike the other
            # two F-stat ops: this body reads nothing that belongs to
            # ``GBSpecialRJFStatGridMove`` -- it clears the ``_fstat_ref_*``
            # attributes the BASE declares and frees the pool -- and a
            # release that REFUSED would
            # leave that rank holding the replicated row plus its ~GB sig-het
            # scorer with nothing left in the protocol to drop them. A release
            # must never be the thing that fails.
            return self._gb_serve_fstat_release(payload, clock, model)
        if op in _FSTAT_OP_REQUIRES:
            self._require_fstat_grid_move(op)
            # NO SESSION TIMER FOR A NON-SESSION OP. These bodies
            # deliberately skip ``_enter_rank_block`` (the epoch fit is not a
            # propose), and ``_exit_rank_block`` deliberately does not restore
            # ``_prop_timer`` -- so on a WORKER whatever the last GB session
            # left bound is still bound here, and a chunked-path
            # (``FSTAT_USE_SIGHET=0``) stage-B sweep would add its
            # ``fstat_nm_calls`` / ``fstat_nm_rows`` to a CLOSED session's
            # timer, which never emits a ``[GB_TIMING]`` line again. Detached
            # rather than rebound: there is no propose to attribute this to.
            # The head reaches these bodies only through ``_fanout_cmd`` for
            # its own share of a split sweep (stage A and the whole serial
            # path are timed directly by ``_run_fstat_fit``'s
            # ``fstat_grid_fit`` span, which is untouched).
            with self._fstat_detached_timer():
                if op == "gb_fstat_ref_row":
                    return self._gb_serve_fstat_ref_row(payload, clock, model)
                if op == "gb_fstat_comb":
                    return self._gb_serve_fstat_comb(payload, clock, model)
                return self._gb_serve_fstat_stage_b(payload, clock, model)
        raise ValueError(
            f"move {self.name!r} serves only {GB_OPS}, got {op!r}"
        )

    def _require_fstat_grid_move(self, op):
        """Refuse an F-stat op on a GB move that cannot run one.

        The F-stat commands are served on the base -- next to every other
        ``_gb_serve_*`` body ``gf_serve`` dispatches to -- but their bodies
        reach into :class:`GBSpecialRJFStatGridMove`'s half of the fit
        (``_gb_free_residual``, ``_fstat_call``). Only that class ever ISSUES
        them, so a miss means the head addressed the command to the wrong
        ``gf_move_name``; without this it surfaces as an ``AttributeError``
        from inside a served body, and for ``gb_fstat_ref_row`` it would do
        so on the owner AFTER the other ranks are already committed to the
        collective.

        Checked HERE rather than inside the bodies precisely because it is
        SYMMETRIC: every rank serves the same move class, so either all of
        them raise (before any collective) or none does.

        Args:
            op (str): One of the keys of ``_FSTAT_OP_REQUIRES``.

        Raises:
            ValueError: When the move lacks the attribute that op needs.
        """
        needed = _FSTAT_OP_REQUIRES[op]
        if getattr(self, needed, None) is None:
            raise ValueError(
                f"move {self.name!r} was sent {op!r}, but only the F-stat "
                f"grid move (GBSpecialRJFStatGridMove) can serve it: this "
                f"move has no {needed}."
            )

    def _gb_new_timer(self, model):
        """``propose``'s per-propose stage timer, per rank.

        On a CuPy backend the timer syncs the ACA's devices per span
        according to ``GB_PROP_TIMING_SYNC`` (default 0; unset in the 9mo /
        12mo launchers).

        Args:
            model: The rank's engine model.

        Returns:
            _ProposeTimer: A fresh timer.
        """
        _tm_sync = None
        if self.backend.uses_cupy:
            _tm_sync = _prop_timer_sync_fn(
                self.xp,
                getattr(model.analysis_container_arr, "gpus", None),
                os.environ.get("GB_PROP_TIMING_SYNC", "0"),
            )
        return _ProposeTimer(sync_fn=_tm_sync)

    def _gb_neutral_shapes(self, sess):
        """``(B, ntemps, num_bands)`` for a neutral block's zero replies.

        Args:
            sess (GBRankSession): The open session.

        Returns:
            tuple[int, int, int]: Block width, rung count, band count.
        """
        return int(sess.nwalkers), int(sess.ntemps), len(self.band_edges) - 1

    def _gb_serve_run_proposal(self, payload, clock, model):
        """Open the session and run this block's proposal passes.

        NEUTRAL BLOCKS. ``payload["neutral"]`` means the HEAD decided this
        block runs nothing this propose; the rank still answers all three
        commands (command-count symmetry) with zero-valued replies. Those
        zeros are NOT state: a neutral reply describes "nothing happened",
        so the head must SKIP the merge for a block it marked neutral --
        merging ``log_like_cold``/``log_like_final`` from a neutral reply
        would zero those walkers' likelihood.

        The first of the three session commands (see :meth:`gf_serve`). In
        order: enter the rank block (:meth:`_enter_rank_block`); install the
        head's epoch directive (:meth:`_setup_from_directive`) and re-apply
        the shipped per-band shut table after it; reset the per-propose
        stashes (timer, RJ split census, buffer cache unless
        ``GB_BUFFER_PERSIST`` is 1, its default); open the
        :class:`GBRankSession` on the shipped walker-block slice and
        allocate the block-local cold-lnL peak. A non-neutral block then
        applies the head's replace-pass source, warm-self directive
        (:meth:`_warm_self_apply`) and para-search directive (the
        para-search epoch hook, live only on :class:`GBParaSearchRJMove`),
        builds the :class:`BandSorter` (with the walker block's source
        uids), snapshots the non-GB residual, checks the start likelihood
        (re-injecting on a mismatch above 1e-4), runs :meth:`run_proposal`,
        followed by the in-model group passes when the group state exists
        or by the cold-reseed passes, and credits the cold-chain lnL
        change, rebuilding it from the residual when the drift is at least
        1e-4 (deferred to ``gb_sync`` in replica mode). The session stays
        open for ``gb_run_tempering`` / ``gb_finish``.

        Args:
            payload (dict): The head's per-rank payload: the
                :meth:`_enter_rank_block` keys plus ``neutral``,
                ``directive``, ``state`` (the walker-block slice),
                ``engine_ntemps``, ``keep_all_inds``, ``band_temps``,
                ``scan_schedule``, ``replace_pass_source``, ``warm_self``
                and ``para_search``.
            clock (dict): The fan-out clock (its token keys the session).
            model: This rank's engine model.

        Returns:
            dict: Host-side reply: ``log_like_cold`` (B,), walker-summed
            ``prop_counts`` / ``acc_counts`` ``(2, ntemps, num_bands)`` (row
            0 = RJ), ``cold_counts`` ``(2, 2, B, num_bands)``,
            ``alive_per_temp``, ``n_alive``, ``start_diffs``, ``drift``,
            ``rj_at_cap``, ``timing`` and the vertical-swap ladder census
            (the ``vert_ladder_*`` proposed / accepted pair). A neutral
            block answers a zero-valued subset (no vertical census).
        """
        saved = self._enter_rank_block(payload, clock, model)
        try:
            neutral = bool((payload or {}).get("neutral"))
            self._setup_from_directive((payload or {}).get("directive"))
            # The head owns the shut-off valve: re-apply the shipped table
            # AFTER any epoch install, whose _band_shutoff_epoch_sync would
            # otherwise have reset it (ordering hazard, spec risk 3).
            _shut = ((payload or {}).get("tables") or {}).get("rj_band_shutoff")
            if _shut is not None:
                self._rj_band_shutoff = _shut

            tm = self._gb_new_timer(model)
            self._prop_timer = tm
            self._ladder_dbg_fired = False
            self._rj_split = {} if self.is_rj_prop else None
            # the propose-end stashes ``gb_finish`` ships (the live dicts are
            # cleared by their own report sites before that command runs);
            # reset here so a previous propose's census can never ride back
            self._rj_split_last = None
            self._replace_split_last = None
            self._fstat_ctr_fallback_rows = 0
            if (os.environ.get("GB_BUFFER_PERSIST", "1") != "1"
                    or getattr(self, "_prop_buffer_cache", None) is None):
                self._prop_buffer_cache = {}
            self._prop_buffer_builds = 0

            # The slice is REQUIRED for EVERY block, neutral included: it is
            # what sizes a neutral reply's (B, nleaves) ``d_h``/``h_h`` and
            # its cap statistics. A missing one is a head bug, and a quiet
            # zero-width reply would corrupt the merge instead of failing.
            part = self._make_slice_state(payload)
            new_part = GFState(part, copy=True)
            assert new_part.log_like is not None

            engine_ntemps = int((payload or {}).get("engine_ntemps") or 0)
            if not engine_ntemps:
                engine_ntemps = int(part.log_like.shape[0])
            # The head ships ``keep_all_inds`` explicitly; this default is
            # the safety net and must be the LEGACY expression, not ``True``
            # -- an rj_replace / use_prior_removal move's sorter carries the
            # ALIVE sources only, and a wrong default silently changes what
            # the proposal is drawn over.
            _keep_all_default = not (self.use_prior_removal or self.rj_replace)
            sess = GBRankSession(
                token=self._gb_session_token(clock),
                band_sorter=None,
                keep_all_inds=bool(
                    (payload or {}).get("keep_all_inds", _keep_all_default)),
                start_diffs=None,
                snapshot=None,
                part=part,
                new_part=new_part,
                ntemps=int(self.ntemps),
                nwalkers=int(self.nwalkers),
                timer=tm,
                engine_ntemps=engine_ntemps,
                saved=dict(saved),
            )
            self._gb_session = sess
            # BLOCK-LOCAL cold-lnL peak, one per propose per rank. Sized
            # from the SLICE, so its walker axis is this block's and the
            # block-local ``w_i`` the in-model loop hands ``observe`` is a
            # valid index by construction. The head folds it back at w0.
            try:
                _B_pk = int(new_part.log_like.shape[1])
            except Exception:      # noqa: BLE001
                _B_pk = 0
            self._cold_lnl_block_peak = (
                np.full((_B_pk, int(self.num_bands)), -np.inf,
                        dtype=np.float64) if _B_pk > 0 else None)
            # the valve's data term is recomputed once in every propose
            # (``_band_data_term``) -- for this rank's block, under its noise
            self._valve_dd = None
            if neutral:
                B, ntemps, nb = self._gb_neutral_shapes(sess)
                return {
                    "log_like_cold": np.zeros(B),
                    "prop_counts": np.zeros((2, ntemps, nb), dtype=int),
                    "acc_counts": np.zeros((2, ntemps, nb), dtype=int),
                    "cold_counts": np.zeros((2, 2, B, nb), dtype=int),
                    "alive_per_temp": [0] * ntemps,
                    "n_alive": 0,
                    "start_diffs": np.zeros(B),
                    "drift": 0.0,
                    "rj_at_cap": None,
                    "timing": None,
                }

            work = self._work_branch(new_part)
            ntemps = int(self.ntemps)
            band_temps = self.xp.asarray((payload or {})["band_temps"])
            self._ladder_clock = (payload or {}).get("ladder_clock", 0)
            self.mempool.free_all_blocks()
            # WHICH PASS of a multi-pass replace this command is (see
            # _replace_passes). ⚠ It has to come over the WIRE: the pass loop
            # runs in the HEAD process and sets its own
            # ``_replace_pass_source``, but each compute rank holds its OWN
            # move instance, whose attribute would stay None -- so every rank
            # but the head would have drawn from the F-stat container on BOTH
            # passes. That is silent, and it makes the warm pass a no-op on
            # every walker block except the head's while the log says it ran.
            self._replace_pass_source = (payload or {}).get(
                "replace_pass_source", None)
            # Same rule for the warm-start self refit: the HEAD chose this
            # propose's container (and adopted any newer epoch); every rank
            # takes that choice and loads that epoch before the sorter is
            # built, so the births and every logpdf of the propose agree.
            self._warm_self_apply((payload or {}).get("warm_self"))
            # GB parallel residual search: the head's epoch (rj_para_search_pe)
            self._para_search_apply((payload or {}).get("para_search"))
            rj_prop = (
                None if not self.is_rj_prop
                else self.rj_proposal_distribution[self.branch_name]
            )
            rj_prop = self._replace_pass_container(rj_prop)
            # NOTE: the periodic wrap of the full branch is HEAD work (it has
            # no walker coupling but must happen once, before the slice).
            with tm.span("sorter_build"):
                self._sorter_dh = None
                self._sorter_hh = None
                band_sorter = BandSorter(
                    work,
                    self.band_edges,
                    self.band_N_vals,
                    force_backend=self.force_backend,
                    transform_fn=self.parameter_transforms,
                    max_data_store_size=self.max_data_store_size,
                    gb=self.gb,
                    gb_wdm_comp=self.gb_wdm_comp,
                    gb_fd_comp=self.gb_fd_comp,
                    wdm_band_slab_layers=self.wdm_band_slab_layers,
                    wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                    psd_shared_mirror=self.psd_shared_mirror,
                    psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                    psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                    waveform_kwargs=self.waveform_kwargs,
                    rj_prop=rj_prop,
                    keep_all_inds=sess.keep_all_inds,
                    opt_snr_rej_samp_limit=self._live_snr_lim(),
                    snr_rej_detected=self.snr_rej_detected,
                    source_uid=self._state_source_uid(new_part),
                )
                self._issue_missing_uids(band_sorter)
            sess.band_sorter = band_sorter
            self._infomat_wdm_logged = False
            self._tables_indexed = False

            # get non-gb contribution (session-resident: check_ll_inject in
            # the later commands restores exactly this snapshot)
            with tm.span("resid_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model, band_sorter, apply_inds=True)
                self.reset_non_gb_linear_data_arr = self._snapshot_linear_data_arr(
                    model.analysis_container_arr
                )
                self.add_cold_chain_sources_to_residual(
                    model, band_sorter, apply_inds=True)
            sess.snapshot = self.reset_non_gb_linear_data_arr
            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            start_diffs = np.abs(new_part.log_like[0] - ll_after)
            check = ll_after - new_part.log_like[0] - start_diffs
            logger.debug(f"Start check: {start_diffs=}, {check=}")
            if not np.abs(check).max() < 1e-4:
                new_part.log_like[0] = self.check_ll_inject(model, band_sorter)
                start_diffs = np.abs(new_part.log_like[0] - ll_after)
            else:
                self._warn_start_excess(start_diffs)
            sess.start_diffs = start_diffs

            num_active_leaves = work.inds[0].sum(axis=-1)  # cold chain only
            logger.info(
                f"{self._rank_tag()}Number of active leaves before proposal: "
                f"{num_active_leaves}")
            st_prop = time.perf_counter()
            self._replace_accept_forensics = []
            # Per-propose vertical-swap ladder census (see
            # _vertical_adapt_ladder).
            self._vertical_ladder_reset()
            _reseed_firing = getattr(self, "_reseed_firing", False)
            _passes = self._cold_reseed_replace_passes() if _reseed_firing else 1
            _saved_temper_vertical = getattr(self, "temper_vertical", False)
            if _reseed_firing:
                self.temper_vertical = True
            # IN-MODEL GROUP CONVERGENCE ON THE FAN-OUT PATH. ⚠ This body is
            # why GB_INMODEL_GROUP appeared to do nothing in production:
            # ``_group_state_or_none`` had exactly ONE caller, in
            # ``_propose_legacy``, and a 4-rank run takes
            # ``_propose_orchestrated`` instead. Every knob resolved, the
            # preflight passed, the script printed "[V9-IMGROUP] group=1",
            # every docstring said it was on -- and the code that consumes
            # it never executed. Diagnosed from job 620: ZERO [GB_IMGROUP]
            # lines in 63 minutes with in_model having run for 97 s.
            #
            # IT BELONGS ON THE RANK, not on the head. The rule shuts off
            # (walker, band) pairs, each walker lives entirely inside one
            # block, so the decision is rank-LOCAL and needs no aggregation
            # and no protocol change -- the loop just makes this one command
            # take longer. (The head never sees ``ll_change_log`` at all,
            # which is what makes the head-side alternative expensive.)
            #
            # The shape is the legacy block's, verbatim: the group loop
            # REPLACES the reseed multi-pass loop, each pass banks its cold
            # delta before the next, and the final pass's is banked by the
            # update below. ``_group_shutoff_wb`` is cleared in the finally
            # -- it is the next pass's eligibility filter and must never
            # survive into another propose.
            _grp_state = self._group_state_or_none()
            try:
                with tm.span("run_proposal"):
                    ll_change_log, prop_counts, acc_counts = self.run_proposal(
                        model, new_part, band_sorter, band_temps,
                        scan_schedule=(payload or {}).get("scan_schedule"),
                    )
                    if _grp_state is not None:
                        ll_change_log, prop_counts, acc_counts = (
                            self._run_group_passes(
                                _grp_state, model, new_part, band_sorter,
                                band_temps, ll_change_log, prop_counts,
                                acc_counts,
                                scan_schedule=(
                                    payload or {}).get("scan_schedule"),
                            )
                        )
                    else:
                        for _p in range(1, _passes):
                            new_part.log_like[0] += _to_numpy(
                                ll_change_log.sum(axis=-1)[0])
                            ll_change_log, prop_counts, acc_counts = self.run_proposal(
                                model, new_part, band_sorter, band_temps,
                                scan_schedule=(payload or {}).get("scan_schedule"),
                            )
            finally:
                self.temper_vertical = _saved_temper_vertical
                self._group_shutoff_wb = None
            et_prop = time.perf_counter()
            _alive_per_temp_post_prop = [
                int(band_sorter.inds[band_sorter.temp_inds == _t].sum())
                for _t in range(ntemps)
            ]
            logger.info(
                f"{self._rank_tag()}Alive sources per temp after run_proposal: "
                f"{_alive_per_temp_post_prop}")
            logger.info(
                f"{self._rank_tag()}Runtime of {self.name} proposal is "
                f"{round(et_prop - st_prop, 3)} seconds.")

            ll_change_sum = ll_change_log.sum(axis=-1)
            new_part.log_like[0] += _to_numpy(ll_change_sum[0])

            self._debug_sync_all_devices(model)
            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            check = ll_after - new_part.log_like[0] - start_diffs
            logger.debug(f"After proposal check: {start_diffs=}, {check=}")
            drift = float(np.abs(check).max())
            if drift >= 1e-4:
                # SIGNED, not just the magnitude. check = ll_after -
                # credited, so a NEGATIVE value means the ledger claimed
                # MORE gain than the residual actually shows -- an
                # over-credit -- and a positive one means it under-
                # claimed. On 6mo v9 job 662 this was negative in 99 of
                # 100 sampled lines, which is the single most
                # discriminating fact about the defect and was invisible
                # behind the abs(). Report the extreme in each direction.
                _sv = _to_numpy(check)
                logger.warning(
                    f"{self._rank_tag()}{self.name}: incremental ll drift "
                    f"{drift:.3e} after proposal "
                    f"(signed min {float(_sv.min()):+.3e} "
                    f"max {float(_sv.max()):+.3e}; negative = the ledger "
                    f"OVER-credited); rebuilding log_like from the "
                    "residual.")
                try:
                    _chk = _to_numpy(check)
                    _off = np.argsort(np.abs(_chk))[::-1][:5]
                    logger.warning(
                        f"{self._rank_tag()}{self.name}: drift by walker "
                        "(top5, LOCAL walker ids): "
                        + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                    for i in _off))
                    _raf = getattr(self, "_replace_accept_forensics", None)
                    if _raf:
                        _t = np.concatenate([x[0] for x in _raf])
                        _w = np.concatenate([x[1] for x in _raf])
                        _b = np.concatenate([x[2] for x in _raf])
                        _d = np.concatenate([x[3] for x in _raf])
                        _c = _t == 0
                        for i in _off[:3]:
                            m = _c & (_w == int(i))
                            logger.warning(
                                f"{self._rank_tag()}{self.name}: drift "
                                f"forensics w{int(i)}: {int(m.sum())} cold "
                                "replace accepts this propose (bands "
                                f"{sorted(set(_b[m].tolist()))[:8]}), "
                                f"sum accepted dll {float(_d[m].sum()):+.1f} "
                                f"vs walker drift {float(_chk[int(i)]):+.3e}")
                except Exception:
                    pass
                # the SAME predicate ``_gb_serve_finish`` uses: the identity
                # the command PAYLOAD installed, not the fan-out layout
                if self._owned_band_range is not None:
                    # ONE-WALKER REPLICA MODE: this rank's ``band_sorter``
                    # is authoritative only for its OWN owned bands -- the
                    # other ranks' bands were never touched by this rank's
                    # proposals/RJ this propose, so their rows in THIS
                    # rank's sorter are whatever they were when the session
                    # was built (stale relative to the reconciled residual).
                    # ``check_ll_inject`` rebuilds/verifies against the
                    # WHOLE sorter, so calling it here would subtract stale
                    # foreign-band sources back out of the shared residual.
                    # The residual itself is authoritative (every unit's
                    # ledger reconciliation keeps every replica's copy in
                    # sync); the only fix is to trust it and defer the real
                    # cross-rank rebuild to the head's ``gb_sync`` at propose
                    # end (Task 4).
                    new_part.log_like[0] = asnumpy(
                        model.analysis_container_arr.likelihood()
                    )
                    logger.info(
                        f"{self._rank_tag()}{self.name}: [GB_REPLICA] "
                        f"residual authoritative; rebuild deferred to "
                        f"gb_sync (drift {drift:.3e}).")
                else:
                    with tm.span("ll_inject_drift"):
                        new_part.log_like[0] = self.check_ll_inject(model, band_sorter)

            _pc, _ac = _to_numpy(prop_counts), _to_numpy(acc_counts)
            _at_cap = getattr(self, "_rj_at_cap_mask", None)
            return {
                "log_like_cold": _gb_host(new_part.log_like[0]),
                # walker-summed, exactly what accumulate_proposals wants
                # after a .T: (2, ntemps, num_bands), row 0 = RJ
                "prop_counts": _pc.sum(axis=2),
                "acc_counts": _ac.sum(axis=2),
                # the COLD rows kept per walker for the [GB_ACCEPT] per-walker
                # decomposition: (2, 2, B, num_bands) = [prop, acc][:, 0]
                "cold_counts": np.stack([_pc[:, 0], _ac[:, 0]]),
                "alive_per_temp": [int(x) for x in _alive_per_temp_post_prop],
                "n_alive": int(sum(_alive_per_temp_post_prop)),
                "start_diffs": _gb_host(start_diffs),
                "drift": drift,
                "rj_at_cap": None if _at_cap is None else int(_to_numpy(_at_cap).sum()),
                "timing": tm.snapshot(),
                # VERTICAL-SWAP LADDER CENSUS, (num_bands, ntemps - 1).
                # This block banked it per repeat in _vertical_ladder_bank;
                # it has to travel because the HEAD owns the ladder. A rank
                # must never adapt its own: the band ladder has no walker
                # axis, so four ranks adapting from one walker each would
                # diverge silently -- the same rule the permuted path
                # already states at its _adapt_band_temps call.
                # None when the vertical sweep did not run (temper_vertical
                # off, or nothing proposed); the head treats that as zeros.
                "vert_ladder_prop": _gb_host(
                    getattr(self, "_vert_ladder_prop", None)),
                "vert_ladder_acc": _gb_host(
                    getattr(self, "_vert_ladder_acc", None)),
                "vert_ladder_wanted": _gb_host(
                    getattr(self, "_vert_ladder_wanted", None)),
            }
        finally:
            self._exit_rank_block(saved)

    def _gb_serve_run_tempering(self, payload, clock, model):
        """Run this block's band-temperature swaps on the session sorter.

        The second session command. Calls :meth:`run_tempering` with
        ``adapt_band_temps=False`` (the band ladder has no walker axis and
        the head owns it), credits the cold-chain lnL change and rebuilds it
        from the residual when the drift is at least 1e-4 (deferred to
        ``gb_sync`` in replica mode). The head issues this command only when
        its tempering gate fires (``run_swaps`` and the cadence, or a reseed
        round); under the 9mo / 12mo launchers ``GB_RUN_FANCY_TEMPERING=0``
        turns ``run_swaps`` off on the GB moves, so only ``vgb_pe`` reaches
        it there.

        Args:
            payload (dict): The head's payload (``session``, ``band_temps``,
                ``tmp_start`` and the :meth:`_enter_rank_block` keys).
            clock (dict): The fan-out clock.
            model: This rank's engine model.

        Returns:
            dict: Host-side reply: ``log_like_cold``, ``band_swaps_accepted``
            / ``band_swaps_proposed`` ``(num_bands, ntemps - 1)``,
            ``ll_change_sum_temp_cold``, ``drift``, ``census`` (currently
            always None) and ``timing``; zeros for a neutral block.

        Raises:
            RuntimeError: When the payload's session token is not the open
                session's.
        """
        sess = self._gb_require_session(payload, "gb_run_tempering")
        saved = self._enter_rank_block(payload, clock, model)
        try:
            tm = sess.timer
            self._prop_timer = tm
            # ``check_ll_inject`` restores THIS propose's non-GB residual
            # snapshot from ``self.reset_non_gb_linear_data_arr``; rebind it
            # from the session so a stale attribute (anything that reset it
            # between two commands) can never be the one that is restored.
            if sess.snapshot is not None:
                self.reset_non_gb_linear_data_arr = sess.snapshot
            B, ntemps, nb = self._gb_neutral_shapes(sess)
            if sess.neutral:
                return {
                    "log_like_cold": np.zeros(B),
                    "band_swaps_accepted": np.zeros((nb, ntemps - 1), dtype=int),
                    "band_swaps_proposed": np.zeros((nb, ntemps - 1), dtype=int),
                    "ll_change_sum_temp_cold": np.zeros(B),
                    "drift": 0.0,
                    "census": None,
                    "timing": None,
                }
            new_part = sess.new_part
            band_sorter = sess.band_sorter
            start_diffs = sess.start_diffs
            band_temps = self.xp.asarray((payload or {})["band_temps"])

            # eryn's scalar ladder counters (unused by GB's band ladder --
            # pure hygiene, as in propose)
            self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
            self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)
            band_swaps_accepted = self.xp.zeros((nb, ntemps - 1), dtype=int)
            band_swaps_proposed = self.xp.zeros((nb, ntemps - 1), dtype=int)

            st_temp = time.perf_counter()
            with tm.span("ll_checks"):
                model.analysis_container_arr.likelihood()
            with tm.span("run_tempering"):
                (
                    ll_change_sum_temp,
                    band_swaps_accepted,
                    band_swaps_proposed,
                ) = self.run_tempering(
                    model, new_part, band_sorter, band_temps,
                    tmp_start=(payload or {}).get("tmp_start"),
                    # the band ladder has NO walker axis and is head-owned:
                    # a rank that adapted it from its own block's swap counts
                    # would diverge silently
                    adapt_band_temps=False,
                )
            new_part.log_like[0] += _to_numpy(ll_change_sum_temp[0])

            self._debug_sync_all_devices(model)
            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            check = ll_after - new_part.log_like[0] - start_diffs
            logger.debug(f"After tempering check: {start_diffs=}, {check=}")
            drift = float(np.abs(check).max())
            if drift >= 1e-4:
                logger.warning(
                    f"{self._rank_tag()}{self.name}: incremental ll drift "
                    f"{drift:.3e} after tempering; rebuilding log_like from "
                    "the residual.")
                try:
                    _chk = _to_numpy(check)
                    _off = np.argsort(np.abs(_chk))[::-1][:5]
                    logger.warning(
                        f"{self._rank_tag()}{self.name}: tempering drift by "
                        "walker (top5, LOCAL walker ids): "
                        + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                    for i in _off))
                except Exception:
                    pass
                if self._owned_band_range is not None:
                    # Same reasoning (and the same payload-derived predicate)
                    # as the twin branch in
                    # ``_gb_serve_run_proposal``: this rank's ``band_sorter``
                    # is stale for every band it doesn't own, so
                    # ``check_ll_inject`` must not run here in replica mode
                    # -- trust the (ledger-reconciled) residual and defer
                    # the authoritative cross-rank rebuild to ``gb_sync``.
                    new_part.log_like[0] = asnumpy(
                        model.analysis_container_arr.likelihood()
                    )
                    logger.info(
                        f"{self._rank_tag()}{self.name}: [GB_REPLICA] "
                        f"residual authoritative; rebuild deferred to "
                        f"gb_sync (drift {drift:.3e}).")
                else:
                    with tm.span("ll_inject_drift"):
                        new_part.log_like[0] = self.check_ll_inject(model, band_sorter)

            with tm.span("mempool_free"):
                self.mempool.free_all_blocks()
            et_temp = time.perf_counter()
            logger.info(
                f"{self._rank_tag()}Runtime of {self.name} tempering is "
                f"{round(et_temp - st_temp, 3)} seconds.")
            return {
                "log_like_cold": _gb_host(new_part.log_like[0]),
                "band_swaps_accepted": _gb_host(band_swaps_accepted),
                "band_swaps_proposed": _gb_host(band_swaps_proposed),
                "ll_change_sum_temp_cold": _gb_host(ll_change_sum_temp[0]),
                "drift": drift,
                # ``run_tempering``'s GB_TEMPER_SKIP_EMPTY census is a LOCAL
                # inside that method and is not published on the move today,
                # so this is None until it is.
                "census": _gb_host(getattr(self, "_temper_skip_census", None)),
                "timing": tm.snapshot(),
            }
        finally:
            self._exit_rank_block(saved)

    def _gb_serve_finish(self, payload, clock, model):
        """Write back, rebuild the residual, export the block and close the session.

        The third session command. Writes the sorter back into the block's
        branch (:meth:`_write_back_state`), copies the WHOLE block branch
        (coords and inds, dead-slot fill included), ``d_h`` / ``h_h`` and the
        source uids, rebuilds a fresh :class:`BandSorter` for the band counts
        and the final residual likelihood (:meth:`check_ll_inject`; skipped
        in replica mode, where ``gb_sync`` does it over the merged branch),
        computes :meth:`_cap_stats_local` when the head asked for it
        (``want_cap_stats``) and ships the block's cold-lnL peak. The session
        is torn down (buffer cache, F-stat NM lanes) whatever happens.

        Args:
            payload (dict): The head's payload (``session``,
                ``want_cap_stats`` and the :meth:`_enter_rank_block` keys).
            clock (dict): The fan-out clock.
            model: This rank's engine model.

        Returns:
            dict: Host-side reply: ``block_coords`` / ``block_inds``
            ``(ntemps, B, nleaves_max[, ndim])``, ``block_band_inds`` (replica
            mode, else None), ``block_source_uid``, ``d_h``, ``h_h``,
            ``band_counts``, ``log_like_final``, ``cap_stats``,
            ``fstat_ctr_fallback_rows``, ``band_dof``, ``cold_lnl_peak``,
            ``rj_split``, ``replace_census`` and ``timing``. A neutral block
            answers through :meth:`_gb_neutral_finish_reply`.

        Raises:
            RuntimeError: When the payload's session token is not the open
                session's.
        """
        sess = self._gb_require_session(payload, "gb_finish")
        saved = self._enter_rank_block(payload, clock, model)
        new_band_sorter = None
        try:
            tm = sess.timer
            self._prop_timer = tm
            # same reason as in gb_run_tempering: check_ll_inject below
            # restores exactly this propose's non-GB residual snapshot
            if sess.snapshot is not None:
                self.reset_non_gb_linear_data_arr = sess.snapshot
            B, ntemps, nb = self._gb_neutral_shapes(sess)
            new_part = sess.new_part
            want_cap_stats = bool((payload or {}).get("want_cap_stats"))
            if sess.neutral:
                # A NEUTRAL block still owns its B rows of the N-walker cap
                # statistic. With no sources those rows ARE the residual-
                # window values -- exactly what the legacy computes for an
                # empty walker -- so the head's walker-axis concatenation is
                # never short and the caps never freeze for want of a block.
                cap_stats = (self._cap_stats_local(model, new_part)
                             if want_cap_stats else None)
                return self._gb_neutral_finish_reply(
                    sess, B, ntemps, nb, cap_stats=cap_stats)

            band_sorter = sess.band_sorter
            with tm.span("write_back"):
                _wb_inds_new, _wb_alive = self._write_back_state(
                    new_part, band_sorter)

            work = self._work_branch(new_part)
            # THE WHOLE BLOCK'S BRANCH, not just its alive leaves (fix round
            # 4, 2026-09-16). A ``keep_all_inds`` sorter takes
            # ``xp.asarray(gb_branch.coords.reshape(-1, ndim))`` as its
            # coords, which on a CPU-resolved run is a VIEW of the branch
            # array: its rejected-birth fill of the dead slots is written
            # straight into ``work.coords``, and ``_propose_legacy`` returns a
            # state carrying it. Exporting only the alive leaves left the
            # head's dead slots at their pre-propose values, which is the
            # whole legacy-vs-orchestrator ``coords`` difference the parity
            # gate was red on (every cold dead slot, on an EMPTY model, with
            # the module-level RNG stream consumed identically at every
            # checkpoint). Shipping the block is also strictly simpler: no
            # local->global leaf-triple remap on the head, and no ordering
            # hazard around releasing the sorter. Size is
            # ``ntemps x B x nleaves_max x ndim`` float64 per rank per propose
            # (a few MB at production shapes, against a propose measured in
            # tens of seconds).
            # TODO(multi-rank, WP7): narrow to keep_all_inds sessions if the
            # [GB_TIMING] head/route budget shows it -- an alive-only session
            # cannot have mutated the dead slots, so it could ship the alive
            # leaves alone. ``nleaves_max`` is exactly what search-mode runs
            # push hard and this rides an MPI pickle.
            block_coords = np.array(_to_numpy(work.coords), copy=True)
            block_inds = np.array(_to_numpy(work.inds), copy=True)
            # ONE-WALKER REPLICA MODE: the OWNERSHIP key for every written-back
            # slot -- the band id of the source now sitting there, -1 where the
            # slot is dead.
            #
            # WHY NOT A SLOT MASK (fix round 1, Critical). GB's
            # ``_write_back_state`` renumbers leaves DENSELY per (rung, walker)
            # in frequency order over the WHOLE alive set, so one birth or
            # death in a low band shifts every higher leaf index -- including
            # this rank's stale copies of the OTHER ranks' sources. A
            # slot-keyed merge therefore collides (or silently overwrites) on a
            # perfectly normal RJ propose. Band ownership is the only key that
            # is stable across the replicas, so the head merges by PHYSICAL
            # SOURCE: each rank contributes the sources whose band it owns, and
            # the union is re-sorted into dense leaves head-side.
            #
            # DERIVED FROM THE SORTER, not recomputed from f0: band assignment
            # is FROZEN per propose, and it is exactly the frozen assignment
            # that decided which rows this rank was allowed to touch
            # (``_owned_rows_mask``). Re-deriving the band from the final f0
            # would disagree with ownership for any source whose in-model step
            # carried it across a band edge -- such a source would be claimed
            # by two ranks or by none. ``_write_back_state``'s return is the
            # alive sources' NEW ``(temp, walker, leaf)`` positions in the same
            # order as ``band_sorter.inds``, so this is an exact scatter.
            block_band_inds = None
            if self._owned_band_range is not None:
                block_band_inds = np.full(work.inds.shape, -1, dtype=np.int64)
                block_band_inds[_wb_inds_new] = np.asarray(
                    _to_numpy(band_sorter.band_inds[_wb_alive])).astype(np.int64)
            sub = new_part.sub_states[self.branch_name]
            d_h = np.array(_to_numpy(sub.d_h), copy=True)
            h_h = np.array(_to_numpy(sub.h_h), copy=True)
            # GB_CHOL_CACHE source IDs of the whole block, as repacked above
            _uid = getattr(sub, "source_uid", None)
            block_source_uid = (None if _uid is None
                                else np.array(_to_numpy(_uid), copy=True))

            num_active_leaves = work.inds[0].sum(axis=-1)
            logger.info(
                f"{self._rank_tag()}Number of active leaves in cold chain "
                f"after proposal: {num_active_leaves}")

            sess.band_sorter = None
            del band_sorter
            with tm.span("mempool_free"):
                self.mempool.free_all_blocks()
            # ONE-WALKER REPLICA MODE: the whole finish-time rebuild is SKIPPED.
            # This rank's branch is authoritative only for the sources in its
            # own bands; the rest are the head's pre-propose copies, so both
            # products of that sorter would be wrong -- ``check_ll_inject``
            # would subtract another replica's stale sources and drop the ones
            # it accepted, and ``band_counts`` would report pre-propose counts
            # outside this rank's range. Both move to ``gb_sync``, which the
            # head issues over the MERGED branch; the reply says so with
            # ``band_counts = None`` / ``log_like_final = None``.
            band_info = None
            log_like_final = None
            if block_band_inds is None:
                with tm.span("sorter_rebuild"):
                    new_band_sorter = BandSorter(
                        work,
                        self.band_edges,
                        self.band_N_vals,
                        force_backend=self.force_backend,
                        transform_fn=self.parameter_transforms,
                        max_data_store_size=self.max_data_store_size,
                        gb=self.gb,
                        gb_wdm_comp=self.gb_wdm_comp,
                        gb_fd_comp=self.gb_fd_comp,
                        wdm_band_slab_layers=self.wdm_band_slab_layers,
                        wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                        psd_shared_mirror=self.psd_shared_mirror,
                        psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                        psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                        waveform_kwargs=self.waveform_kwargs,
                    )
            self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
            self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)
            with tm.span("mempool_free"):
                self.mempool.free_all_blocks()
            if new_band_sorter is not None:
                with tm.span("band_info"):
                    band_info = new_band_sorter.get_band_info()
                with tm.span("mempool_free"):
                    self.mempool.free_all_blocks()
                with tm.span("ll_inject_final"):
                    log_like_final = self.check_ll_inject(model, new_band_sorter)

            # The residual-dependent half of the cap gate, on THIS block. The
            # head concatenates the walker axis and applies the gate once.
            # (Verified: nothing here reads ``band_info`` -- the chain is
            # _band_residual_lls / _window_residual_lls on the ACA and
            # _cap_cell_source_lls on the sub-state's d_h/h_h -- so the
            # band_info-free slice is enough.)
            cap_stats = (
                self._cap_stats_local(model, new_part)
                if want_cap_stats else None
            )
            # NOTE: no per-rank ``[GB_TIMING]`` line here. The propose's wall
            # clock is the HEAD's (it spans the three fan-outs), so a rank has
            # no honest ``total`` to report against; the head prints the one
            # merged line from the ``timing`` snapshots, and per-command load
            # balance is already in fanout.py's ``[FANOUT]`` line.
            return {
                # the block's WHOLE branch, ``(ntemps, B, nleaves_max, ndim)``
                # / ``(ntemps, B, nleaves_max)`` -- dead-slot fill included
                # (see the note at the copy site)
                "block_coords": block_coords,
                "block_inds": block_inds,
                # replica mode only: ``(ntemps, B, nleaves_max)`` band id per
                # written-back slot, -1 where dead -- the head's ownership key
                # for the merge-by-source (``None`` otherwise, where the head
                # writes the whole walker column back as it always has)
                "block_band_inds": block_band_inds,
                # ``(ntemps, B, nleaves_max)`` per-source IDs (-1 = none);
                # the head writes them back with the block like ``inds``
                "block_source_uid": block_source_uid,
                "d_h": d_h,
                "h_h": h_h,
                "band_counts": (None if band_info is None
                                else _gb_host(band_info["band_counts"])),
                "log_like_final": _gb_host(log_like_final),
                "cap_stats": _gb_host(cap_stats),
                "fstat_ctr_fallback_rows": int(
                    getattr(self, "_fstat_ctr_fallback_rows", 0)),
                "band_dof": _gb_host(getattr(self, "_band_dof", None)),
                # the LIVE dicts are cleared by their own report sites inside
                # gb_run_proposal; these are the copies stashed just before
                # (``run_proposal`` / ``_replace_census_report``, both guarded
                # on ``fanout_active`` so single-process output is untouched)
                # The block's cold-lnL peak over every in-model repeat
                # group it ran this propose. -inf where the block observed
                # nothing, which the head's maximum leaves alone.
                "cold_lnl_peak": _gb_host(
                    getattr(self, "_cold_lnl_block_peak", None)),
                "rj_split": _gb_host(getattr(self, "_rj_split_last", None)),
                "replace_census": _gb_host(
                    getattr(self, "_replace_split_last", None)),
                "timing": tm.snapshot(),
            }
        finally:
            # session teardown: the next propose opens a fresh one
            try:
                if new_band_sorter is not None:
                    del new_band_sorter
                self._buffer_cache_teardown()
                # the per-unit F-stat NM lane adapter pins the reference
                # walker's rows on every device until it is released
                self._fstat_nm_lanes = None
            finally:
                self._gb_session = None
                self._exit_rank_block(saved)

    def _gb_neutral_finish_reply(self, sess, B, ntemps, nb, cap_stats=None):
        """Zero reply for a block the head marked neutral (nothing happened).

        The one NON-zero thing a neutral block still owns is ``cap_stats``
        (computed by the caller when the head asked for it): the cap gate's
        statistic has a walker axis, so every block must supply its rows or
        the head's concatenation is short of N and the caps stall.

        ``log_like`` IS NOT REBUILT FROM THE RESIDUAL for a neutral block.
        ``log_like_final`` here is zeros and the head SKIPS the merge for a
        neutral block (see ``_propose_orchestrated``'s NEUTRAL BLOCKS note),
        so those walkers keep the value they carried in. Consequence, stated
        rather than fixed: on a ``use_prior_removal`` / ``rj_replace`` move
        whose block is PERMANENTLY empty, the block's stored ``log_like`` is
        never re-derived by this move -- it is whatever the last move that
        did run wrote. That matches the legacy behaviour (an alive-only move
        on a zero-source block also recomputes nothing) and every other
        branch's move still rebuilds the same walkers' likelihood, so no
        value goes stale in a real recipe; documented so a future reader does
        not mistake the zeros for state.

        Args:
            sess (GBRankSession): The open session.
            B (int): Block width.
            ntemps (int): Rung count.
            nb (int): Band count.
            cap_stats (dict, optional): The block's :meth:`_cap_stats_local`
                dict when the head asked for it. Default None.

        Returns:
            dict: The ``gb_finish`` reply keys with ``None`` block arrays,
            zero ``band_counts`` / ``log_like_final`` and the sub-state's
            ``d_h`` / ``h_h`` (NaN when none are recorded).
        """
        branch = self._work_branch(sess.new_part)
        nleaves = int(branch.coords.shape[-2])
        sub = (getattr(sess.new_part, "sub_states", None) or {}).get(
            self.branch_name)
        if sub is not None and getattr(sub, "d_h", None) is not None:
            d_h = np.array(_to_numpy(sub.d_h), copy=True)
            h_h = np.array(_to_numpy(sub.h_h), copy=True)
        else:  # "nothing recorded" is the sub-state's own sentinel
            d_h = np.full((B, nleaves), np.nan)
            h_h = np.full((B, nleaves), np.nan)
        return {
            # None, not an empty array: a neutral block ran nothing, so the
            # head must KEEP the coords/inds it sliced for those walkers
            # rather than write anything back (the head skips a neutral
            # block's merge anyway; these say so in the reply itself).
            # ``block_band_inds`` says the same thing to the replica-mode
            # merge-by-source, which contributes nothing for a ``None`` key.
            "block_coords": None,
            "block_inds": None,
            "block_band_inds": None,
            "block_source_uid": None,
            "d_h": d_h,
            "h_h": h_h,
            "band_counts": np.zeros((ntemps, B, nb), dtype=int),
            "log_like_final": np.zeros(B),
            "cap_stats": _gb_host(cap_stats),
            "fstat_ctr_fallback_rows": int(
                getattr(self, "_fstat_ctr_fallback_rows", 0)),
            # _cap_stats_local sets _band_dof as a side effect; without it
            # there is nothing this block can honestly report
            "band_dof": (None if cap_stats is None
                         else _gb_host(getattr(self, "_band_dof", None))),
            "rj_split": _gb_host(getattr(self, "_rj_split_last", None)),
            "replace_census": _gb_host(
                getattr(self, "_replace_split_last", None)),
            "timing": None,
        }

    def _gb_serve_sync(self, payload, clock, model):
        """ONE-WALKER REPLICA MODE, 4th command: rebuild from the MERGED branch.

        In replica mode every rank holds a copy of the same walker's residual
        and owns a static band range, so no rank's own branch is the whole
        truth at ``gb_finish``: it carries the sources of ITS bands plus the
        head's pre-propose copies of every other rank's. ``gb_finish``
        therefore SKIPS the authoritative rebuild and the head merges by owned
        physical source (:func:`merge_owned_sources`); this command ships that
        merged branch
        back to EVERY rank so all the replicas end the propose on the same
        residual, and reports the one-walker ``log_like`` / ``band_counts``
        the head then stores.

        NO SESSION. ``gb_finish`` has already torn the session down (and
        released the sorter and the buffer cache), so this must not call
        ``_gb_require_session``: everything it needs rides in the payload,
        except the propose-start non-GB residual snapshot, which
        ``check_ll_inject`` restores and which the teardown deliberately
        leaves on the move (it is not in :data:`_RANK_BLOCK_SAVED` either).
        That snapshot is checked, not assumed: rebuilding against a PREVIOUS
        propose's non-GB residual would be a silent, whole-propose likelihood
        error.

        The ``BandSorter`` here mirrors ``_gb_serve_finish``'s finish-time
        rebuild (same kwargs, no ``rj_prop``): its ``keep_all_inds`` default
        is what makes an all-dead merged branch legal -- an alive-only sorter
        cannot be built from zero sources -- and it changes nothing about what
        is subtracted, because ``add_cold_chain_sources_to_residual`` forces
        ``apply_inds=True`` (alive leaves only) and ``get_band_info`` counts
        ``inds`` rows only.

        Only issued in replica mode (several compute ranks per walker block:
        the launcher-wired ``NGPUS=8 GF_GPU_ROUTING=1`` option; not at the
        launcher defaults).

        Args:
            payload (dict): The head's payload (``merged_state``,
                ``neutral`` and the :meth:`_enter_rank_block` keys).
            clock (dict): The fan-out clock.
            model: This rank's engine model.

        Returns:
            dict: ``log_like_final``, ``band_counts`` and ``residual_hash``
            (the head compares the hashes across replicas); a neutral block
            answers ``{"neutral": True, ...}`` with None values.

        Raises:
            RuntimeError: When the propose-start non-GB residual snapshot is
                missing.
        """
        if (payload or {}).get("neutral"):
            # A NEUTRAL block (several walker blocks, one of them with
            # nothing to act on): it ran nothing this propose, so there is no
            # snapshot to rebuild against and nothing to report. The head
            # keeps the block's input log_like and skips it in the merge.
            return {"neutral": True, "log_like_final": None,
                    "band_counts": None, "residual_hash": None}
        saved = self._enter_rank_block(payload, clock, model)
        sorter = None
        try:
            if getattr(self, "reset_non_gb_linear_data_arr", None) is None:
                raise RuntimeError(
                    f"{self.name} (rank {self.gf_rank}): gb_sync has no non-GB "
                    "residual snapshot to rebuild against -- gb_run_proposal "
                    "takes it once per propose and gb_finish must leave it in "
                    "place. Rebuilding without it would silently score this "
                    "walker against another propose's non-GB residual."
                )
            part = self._make_slice_state(payload, key="merged_state")
            work = self._work_branch(part)
            self.mempool.free_all_blocks()
            sorter = BandSorter(
                work,
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                wdm_band_slab_layers=self.wdm_band_slab_layers,
                wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                psd_shared_mirror=self.psd_shared_mirror,
                psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                waveform_kwargs=self.waveform_kwargs,
            )
            band_counts = sorter.get_band_info()["band_counts"]
            log_like_final = self.check_ll_inject(model, sorter)
            return {
                "log_like_final": _gb_host(log_like_final),
                "band_counts": _gb_host(band_counts),
                # the head compares these across the ranks: a disagreement
                # means the replicas' residuals have drifted apart
                "residual_hash": residual_hash(model.analysis_container_arr),
            }
        finally:
            if sorter is not None:
                del sorter
            self.mempool.free_all_blocks()
            self._exit_rank_block(saved)

    # ---- replica mode (R > 1): the head's finish bookkeeping -------------
    @staticmethod
    def _replica_block_groups(layout):
        """``[(ranks, w0, w1), ...]``: every walker block's replicas, lead first.

        THE UNIT OF EVERY REPLICA MERGE (2026-10-15). Under the
        ``GF_GPU_ROUTING`` layout ``n_compute = n_blocks x R``, so the R
        replicas of a block share ONE block's walkers and different blocks
        hold different walkers: a merge-by-owned-source, a ``gb_sync``
        reference and a residual-hash comparison are all PER BLOCK. The
        pre-2026-10-15 code merged every compute rank as one group, which is
        right only at ``n_blocks == 1`` (one-walker replica mode) and at 4
        walkers x R = 2 shape-failed in :func:`merge_owned_sources` and
        broadcast the head's one walker over all four in the sync.

        ``(w0, w1) = (None, None)`` -- "the whole branch" -- on a layout
        stand-in without the block axis (the one-walker unit-test stubs),
        which is exactly the old single-group behaviour.

        Replica mode only (the opt-in ``NGPUS=8 GF_GPU_ROUTING=1`` launcher
        line; not at the launcher defaults).

        Args:
            layout: The fan-out's rank layout.

        Returns:
            list[tuple]: ``(ranks, w0, w1)`` per walker block, lead rank
            first in ``ranks``.
        """
        n_blocks = getattr(layout, "n_blocks", None)
        if n_blocks is None or not hasattr(layout, "ranks_in_block"):
            return [(tuple(layout.compute_ranks), None, None)]
        groups = []
        for b in range(int(n_blocks)):
            ranks = tuple(int(r) for r in layout.ranks_in_block(b))
            w0, w1 = layout.block_of(ranks[0])
            groups.append((ranks, int(w0), int(w1)))
        return groups

    @staticmethod
    def _replica_is_lead(layout, rank):
        """Replica 0 of its block (the head, on a stub without the block axis).

        Args:
            layout: The fan-out's rank layout.
            rank (int): A compute rank.

        Returns:
            bool: True when ``rank`` leads its block.
        """
        if hasattr(layout, "is_block_lead"):
            return bool(layout.is_block_lead(rank))
        return int(rank) == int(layout.head_rank)

    def _replica_merge_finish(self, work, sub, replies_f, layout, band_ranges):
        """HEAD, replica mode: merge the ``gb_finish`` replies by owned source.

        Split out of ``_propose_orchestrated`` so it can be unit-tested with
        synthetic replies and a stub layout.

        ``band_ranges`` is the head's per-REPLICA list from
        :func:`replica_band_ranges`; the rank -> range mapping goes through
        ``layout.replica_index``. ``d_h``/``h_h`` ride along with the sources
        (cold rung only). See :func:`merge_owned_sources` for the rules.

        ONE MERGE PER WALKER BLOCK (:meth:`_replica_block_groups`): a block's
        R replicas are merged into that block's ``[w0, w1)`` columns of the
        head's branch -- views, so the merge writes in place -- and no rank
        ever contributes to another block's walkers.

        Args:
            work (eryn.state.Branch): The head's working branch (written IN
                PLACE).
            sub (GBState): The GB sub-state (``d_h`` / ``h_h`` /
                ``source_uid`` ride along).
            replies_f (dict): ``{rank: gb_finish reply}``.
            layout: The fan-out's rank layout.
            band_ranges (list): Per-replica owned band ranges.
        """
        f0_col = getattr(self, "_f0_col", None)
        # the sampling-basis frequency column ``_write_back_state`` sorts on;
        # its own expression is the literal 1 of the legacy layout
        col = 1 if f0_col is None else int(f0_col)
        d_h = getattr(sub, "d_h", None)
        h_h = getattr(sub, "h_h", None)
        uid = getattr(sub, "source_uid", None)
        for ranks, w0, w1 in self._replica_block_groups(layout):
            sl = slice(None) if w0 is None else slice(w0, w1)
            ranges = {r: band_ranges[layout.replica_index(r)] for r in ranks}
            merge_owned_sources(
                work.coords[:, sl], work.inds[:, sl], replies_f, ranks, ranges,
                col,
                d_h=None if d_h is None else d_h[sl],
                h_h=None if h_h is None else h_h[sl],
                preserve_leaf_identity=bool(
                    getattr(self, "preserve_leaf_identity", False)),
                source_uid=None if uid is None else uid[:, sl],
            )

    def _replica_apply_sync(self, replies_s, layout, log_like_final, band_counts,
                            neutral=None):
        """HEAD, replica mode: take the ``gb_sync`` products and check the ranks agree.

        PER WALKER BLOCK (:meth:`_replica_block_groups`): each block LEAD's
        reply is the one the state takes for that block's ``[w0, w1)``
        walkers -- every replica of the block rebuilt from the SAME merged
        slice, so they must agree -- and each replica is compared with ITS
        OWN lead (different blocks hold different walkers, so a comparison
        across blocks would always "disagree"). A block the head marked
        ``neutral`` ran nothing, kept its input ``log_like`` and ships no
        products (``neutral`` maps rank -> bool; ``None`` = none neutral).

        THE GUARD IS THE PER-RANK ``log_like_final``, NOT THE HASH. Spec
        decision 3: the replicas agree only to ~1e-12 (the GPU fills are
        ``atomicAdd`` reductions, whose summation order is not reproducible
        across ranks), so a bit-exact residual hash would differ on nearly
        every propose and the alarm would be pure noise. The lnL comparison is
        tolerance-based (``rtol=1e-10``, ``atol=1e-8``) and is the real
        divergence detector; the hash is an exact-match BONUS, logged at INFO
        when it differs.
        Returns the hash map (for tests and the digest lines).

        Args:
            replies_s (dict): ``{rank: gb_sync reply}``.
            layout: The fan-out's rank layout.
            log_like_final (np.ndarray): ``(nwalkers,)`` array written IN
                PLACE from each block lead.
            band_counts (np.ndarray): ``(ntemps, nwalkers, num_bands)``
                written IN PLACE.
            neutral (dict, optional): ``{rank: bool}`` neutral flags.
                Default None (none neutral).

        Returns:
            dict: ``{rank: residual_hash}``.
        """
        neutral = neutral or {}
        hashes = {}
        n_synced, n_rep, max_dev, n_hash_blocks = 0, 0, 0.0, 0
        for b, (ranks, w0, w1) in enumerate(self._replica_block_groups(layout)):
            lead = ranks[0]
            if neutral.get(lead):
                continue
            n_synced += 1
            n_rep = max(n_rep, len(ranks))
            lead_rep = replies_s[lead]
            ref = np.asarray(lead_rep["log_like_final"])
            if w0 is None:
                log_like_final[:] = ref
                band_counts[:] = np.asarray(lead_rep["band_counts"])
            else:
                log_like_final[w0:w1] = ref
                band_counts[:, w0:w1] = np.asarray(lead_rep["band_counts"])

            bad = {}
            for r in ranks:
                ll = np.asarray(replies_s[r]["log_like_final"])
                with np.errstate(invalid="ignore"):
                    _d = np.abs(np.asarray(ll, dtype=float) - np.asarray(ref, dtype=float))
                if _d.size and np.all(np.isfinite(_d)):
                    max_dev = max(max_dev, float(_d.max()))
                if not np.allclose(ll, ref, rtol=1e-10, atol=1e-8):
                    bad[r] = ll
            if bad:
                logger.warning(
                    "[GB_REPLICA %s] log_like_final disagrees after sync "
                    "(block %d lead r%s: %s): %s",
                    self.name,
                    b,
                    lead,
                    np.array2string(ref, precision=6),
                    ", ".join(
                        f"r{r}:{np.array2string(ll, precision=6)}"
                        for r, ll in sorted(bad.items())
                    ),
                )

            block_hashes = {r: replies_s[r]["residual_hash"] for r in ranks}
            hashes.update(block_hashes)
            if len(set(block_hashes.values())) != 1:
                n_hash_blocks += 1
                # INFO, not WARNING: bit-exact agreement is expected only on
                # CPU; on GPU the ~1e-12 atomicAdd spread flips the hash
                # routinely. The message text is the one
                # ``gf_run_log_digest.py`` greps for.
                logger.info(
                    "[GB_REPLICA %s] residual hashes disagree after sync: %s "
                    "(expected on GPU at the ~1e-12 atomicAdd level; the guard "
                    "is the per-rank log_like_final agreement above)",
                    self.name,
                    ", ".join(f"r{r}:{h}" for r, h in sorted(block_hashes.items())),
                )
        # ONE positive line per sync, so a run log shows the merge is live
        # (and how tight the replicas are) without a disagreement to grep for
        logger.info(
            "[GB_REPLICA %s] synced %d walker block(s) x %d replica(s): max "
            "|log_like_final - block lead| = %.3e; residual-hash mismatch in "
            "%d block(s)", getattr(self, "name", type(self).__name__),
            n_synced, n_rep, max_dev, n_hash_blocks)
        return hashes
