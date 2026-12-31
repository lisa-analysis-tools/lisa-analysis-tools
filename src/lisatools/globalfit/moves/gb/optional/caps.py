"""An upper limit on the number of binaries in a piece of frequency (a cell), raised step by
step during a search. Off in the long runs.
"""

from __future__ import annotations

import os
import logging
import numpy as np
from .....utils.device import to_current_device_cached
from .....utils.utility import get_array_module
from ....state import CAP_CELL_PER_WALKER_FIELDS, ensure_cap_cell_fields

from ...common import _compact_index_ranges, _to_numpy

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


# TODO check: keep/remove/document -- only caller needs GB_SEARCH_CAP_HEADROOM>0 (default 0, launchers unset)
def _cap_headroom_short_mask(cap, occ, ceiling, headroom):
    """Occupied cap cells short of ``headroom`` free slots, below the ceiling.

    A cell is SHORT when it holds >= 1 cold leaf (``occ >= 1``), has fewer
    than ``headroom`` free slots (``cap - occ < headroom``), and is below the
    per-cell ceiling (``cap < ceiling``). Empty cells (``occ == 0``) and
    at-ceiling cells are never short. ``headroom <= 0`` -> all-False (the
    cap-headroom stop gate is off). Pure array logic (user 2026-09-06).
    """
    cap = np.asarray(cap)
    occ = np.asarray(occ)
    if headroom <= 0:
        return np.zeros(np.shape(cap), dtype=bool)
    return (occ >= 1) & ((cap - occ) < headroom) & (cap < ceiling)


def tempering_swap_cap_ok(occ_a, occ_b, from_band_a, from_band_b, cap,
                          cap_b=None):
    """Would a band-swap leave every affected cap cell within cap?

    THE HOLE THIS CLOSES (user diagnosis 2026-08-30). Tempering exchanges a
    whole ``(temp, walker, band)`` cell between rungs -- "every source of
    both cells trades its temperature" -- and NOTHING in ~700 lines of
    ``run_tempering`` / ``_vertical_swap_sweep`` / ``_tempering_swap_grid``
    / ``_permute_walkers_for_swaps`` reads a cap. That was SAFE while cap
    cells were ALIGNED with sub-bands: a band swap then moved a cell's
    entire contents, so occupancy transferred exactly and could never
    exceed cap. **Staggering split each band across two cells and silently
    removed that invariant** -- a swap now moves PART of two cells, so
    "swap down from two neighbouring sub-bands" can load two sources into
    one straddling cell with no gate anywhere in the path.

    That is the third route into the cold chain. The RJ birth gate and the
    in-model drift gate both hold (measured: ``capped`` 859,590 births
    rejected in one propose; closing the in-model route changed nothing),
    which is exactly why auditing those two found nothing.

    Arrays are per candidate swap pair, shape ``(npair, ncells_affected)``
    -- at ``cap_divisor == 1`` a band touches exactly the two cells that
    share its edges, so ``ncells_affected == 2``.

    Post-swap each side keeps its non-swapped remainder and receives the
    partner's band contribution. Both sides are checked because search
    caps bind at EVERY temperature -- and each side is checked against
    ITS OWN cap, because after the swap the sources live under the
    receiving side's allowance, not the sending side's.

    THIS IS A SEARCH-ONLY CONSTRAINT, NOT A CORRECTNESS FIX (user
    correction 2026-08-30). The RJ ``curr_logp = -inf`` cap gate is a
    PROPOSAL-level veto on birth rows; it is not a prior term, and
    tempering's ratio is pure likelihood --
    ``(b_cold - b_hot) * (L_with[hot] - L_with[cold])`` -- so the cap has
    never entered a swap's acceptance and cannot be said to be "already in
    the target". Vetoing a swap here ADDS a constraint the sampled density
    does not carry. That is admissible under the search policy (search
    does not need detailed balance) and must NOT be carried into PE.

    DISARMED CAPS ARE UNCONSTRAINED. ``-1`` is the disarmed sentinel, and
    PE runs with every cap disarmed, so a naive ``post <= cap`` would read
    ``post <= -1`` and reject EVERY swap in PE. Negative caps are treated
    as no limit.

    Reached only through ``GBSpecialBase._swap_cap_ok`` when the tempering
    cap gate is on (cap divisor 1 AND ``cap_stagger`` AND leaf caps
    armed). Off in the v9 launchers, which arm no leaf caps
    (``GB_LEAF_CAP_START`` exported empty).

    Args:
        occ_a (xp.ndarray): Current occupancy of the affected cells on side A
            (one ``(temp, walker)``), ``(npair, ncells_affected)``.
        occ_b (xp.ndarray): Same for side B (the other ``(temp, walker)``).
        from_band_a (xp.ndarray): How many of side A's occupants come from the
            band being swapped. Everything else in the cell stays put, which is
            the whole point: the NEIGHBOUR band's contribution does not move.
        from_band_b (xp.ndarray): Same for side B.
        cap (xp.ndarray): Side A's per-cell cap. Caps are per cell and not per
            rung, so with a SHARED cap one array serves both sides and
            ``cap_b`` is left ``None``.
        cap_b (xp.ndarray, optional): Side B's per-cell cap, when the two sides
            can differ. That is the PER-WALKER case (``GB_LEAF_CAP_PER_WALKER``,
            2026-09-22): caps are still temperature-uniform, but they are now
            indexed by walker, and the permuted swap path pairs two DIFFERENT
            walker indices. The vertical sweep shares a walker, so there
            ``cap_b is cap`` and this function's behaviour is unchanged --
            which is the reason the bulk of dimension transport into the cold
            chain (the T0-T1 vertical swaps) is untouched by per-walker caps.
            ``None`` (default) means "same on both sides" and keeps every
            pre-2026-09-22 call site and test working verbatim.

    Returns:
        xp.ndarray: ``(npair,)`` bool; True = the swap is admissible.
    """
    xp = get_array_module(occ_a)
    if cap_b is None:
        cap_b = cap
    post_a = occ_a - from_band_a + from_band_b
    post_b = occ_b - from_band_b + from_band_a
    # The disarmed sentinel is evaluated PER SIDE: with per-walker caps one
    # walker can be disarmed (-1, unconstrained) while its swap partner is
    # capped, and a shared ``free`` mask would export one side's freedom to
    # the other.
    ok_a = (cap < 0) | (post_a <= cap)
    ok_b = (cap_b < 0) | (post_b <= cap_b)
    return xp.all(ok_a & ok_b, axis=-1)


def _cap_diag_on() -> bool:
    """``GB_CAP_DIAG`` (default OFF) -- seam-double forensics.

    WHY THIS EXISTS (2026-08-30). Cap cells are capped at 1 and the
    staggered grid puts each sub-band seam at a cell CENTRE, so a pair
    straddling a seam shares one cell and the cap should forbid it. It
    does not: 528 cells held two leaves, one either side of a seam, at
    5.1x the chance rate at duplication separation. Every static path
    checks out --

      * the cap arms before any birth;
      * the occupancy census is cap-cell indexed end to end
        (``_cap_cell_members`` -> ``_cap_cell_index``, ``_cap_flat_index``
        x ``num_cap_cells``, ``cap[cap_inds]`` on the per-cell array);
      * the scoring gate uses the DRAWN f0 (``_f0_prop``), not the dead
        slot's stale coords, and rejected 859,590 births in one propose;
      * the pick-pool exclusion is applied (``extra_bool``);
      * the two bands that can reach one cell differ by exactly 1 and
        NEVER share a residue mod ``GB_BAND_UNIT_STRIDE``, so they never
        co-open and cannot both birth into the cell in one round;
      * closing the in-model route (``GB_CAP_INMODEL_HEADROOM=0``)
        changed nothing -- 559 -> 531 cells.

    So the route is dynamic, and reading more code has now been wrong
    twice. This counts the thing directly instead of inferring it:
    ACCEPTED BIRTHS WHOSE DESTINATION CELL WAS ALREADY AT CAP in the very
    census the gate scored against. If it is non-zero the gate leaks and
    the log says in which move and how often; if it is zero, births are
    exonerated and the leaves arrive by some third route.

    Read-only: counters only, no proposal, density or acceptance touched.
    Evaluated every RJ accept round. The v9 launchers export ``GB_CAP_DIAG=1``,
    but the census it audits (the move's ``_diag_gate``) is only stashed inside the
    leaf-cap birth gate, and leaf caps are off in v9, so the probe records
    nothing there.

    Returns:
        bool: True when ``GB_CAP_DIAG == "1"``.
    """
    return os.environ.get("GB_CAP_DIAG", "0") == "1"


# TODO check: keep/remove/document -- GB_CAP_DIAG diagnostic; needs leaf caps armed (off in v9)
def cap_diag_birth_violations(counts, cap_per_cell, flat, cells):
    """``(n_births, n_into_at_cap, n_same_flat_repeats)``.

    ``counts`` is the occupancy census the gate scored against, ``flat``
    and ``cells`` the accepted births' flat and cap-cell indices.

    * ``n_into_at_cap`` -- births whose destination cell ALREADY held
      ``>= cap``. The gate sets ``curr_logp = -inf`` for exactly these, so
      a non-zero count means the enforcement was bypassed, not merely
      out-voted.
    * ``n_same_flat_repeats`` -- births beyond the first landing in the
      SAME ``(temp, walker, cell)`` within one scored batch. Serial
      -within-band plus the residue stride is supposed to make this
      impossible; if it fires, the round is racing itself.

    Pure and array-module agnostic so it is unit-testable off-GPU.
    """
    xp = get_array_module(flat)
    n = int(flat.shape[0])
    if n == 0:
        return 0, 0, 0
    into = int((counts[flat] >= cap_per_cell[cells]).sum())
    _, ct = xp.unique(flat, return_counts=True)
    return n, into, int((ct - 1).sum())


def _inmodel_cap_headroom() -> int:
    """``GB_CAP_INMODEL_HEADROOM`` (default 2) -- one reader, two paths.

    Fixed-dimension f0 moves (in-model repeats + the replacement move)
    may enter a foreign cap cell up to this many leaves OVER its cap, so
    a source can relocate across a band/cell edge toward higher
    likelihood even where the cap binds. RJ BIRTH gates are unaffected --
    they read the at-cap masks, not this. ``0`` restores the strict
    destination gate. Read by :func:`_cap_with_inmodel_headroom` and
    ``_cap_new_entry_veto``, i.e. only inside the cap drift gate
    (``GB_CAP_DRIFT_GATE``, stock default on); the v9 launchers export
    ``GB_CAP_DRIFT_GATE=0`` and ``GB_CAP_INMODEL_HEADROOM=0``.

    Returns:
        int: Leaves over cap an in-model move may carry into a foreign cell.
    """
    return int(os.environ.get("GB_CAP_INMODEL_HEADROOM", "2") or 0)


def _cap_dest_band() -> bool:
    """``GB_CAP_DEST_BAND`` (default ``"1"`` -- ON).

    User ruling 2026-08-29: the gate's destination "should always be from
    the candidate f0". So this ships ON; ``GB_CAP_DEST_BAND=0`` is the
    one-line escape hatch back to the legacy source-attributed lookup, kept
    only so the change stays attributable on the cluster.

    Items C + E of the 2026-08-29 contract, which are one mechanism.

    C (destination vs source): ``_cap_cell_index`` maps a frequency to a
    cap cell using the band index it is HANDED. At ``cap_divisor == 1``
    -- the v7 production configuration -- it returns that band index
    immediately and never reads ``freqs_hz`` at all. The in-model drift
    gate passes the source's band ``b_s`` for BOTH endpoints, so the
    current and destination cells are equal by construction, every row
    looks non-crossing, and ``_cap_new_entry_veto`` is a tautology that
    can never fire. Nothing checks the destination band's cap.

    E (mid-propose re-homing): the same tautology disables the
    accept-side ``_cap_covering_transition_scatter``, whose whole job is
    to keep the per-unit occupancy census true after a source drifts
    across an edge ("later rounds of this unit see true occupancy -- the
    sorter's freqs snapshot cannot"). ``band_sorter.band_inds`` is a
    construction-time snapshot and is never recomputed mid-propose, so
    with the transition dead a drifted source keeps being charged to its
    OLD band for the rest of the propose.

    Armed, the in-model gate resolves BOTH endpoints' cells from their
    actual frequencies, which fixes the veto (C) and revives the census
    transition (E) with one change, since both read the same membership
    tuples.

    SCOPE: in-model only, and only the VETO's destination endpoint. The
    census keeps construction-time filing either way (band assignment is
    frozen for the propose -- see the gate-site comment), and the
    replacement move keeps today's source-attributed behaviour bit-for-bit
    (user ruling 2026-08-29: "keep this but we are not using replace right
    now"); it is inert in v7 anyway (``GB_SEARCH_RJ_REPLACE=0``).

    Read only inside the in-model cap drift gate. The v9 launchers export
    ``GB_CAP_DEST_BAND=1`` but ``GB_CAP_DRIFT_GATE=0``, so it is inert there.

    Returns:
        bool: True unless ``GB_CAP_DEST_BAND`` is set to something other than ``"1"``.
    """
    return os.environ.get("GB_CAP_DEST_BAND", "1") == "1"


def _cap_with_inmodel_headroom(cap):
    """``cap`` widened by the in-model headroom, ARMED CELLS ONLY.

    Disarmed cells carry ``cap < 0`` and must stay disarmed -- adding the
    headroom to ``-1`` would arm them at ``+1``. Used by the in-model cap
    drift gate (off in v9: ``GB_CAP_DRIFT_GATE=0``).

    Args:
        cap (xp.ndarray): Per-cell caps (int; ``< 0`` = disarmed).

    Returns:
        xp.ndarray: ``cap`` itself when the headroom is 0, else a new array of
        the same dtype with :func:`_inmodel_cap_headroom` added to armed cells.
    """
    h = _inmodel_cap_headroom()
    if h == 0:
        return cap
    xp = get_array_module(cap)
    return xp.where(cap >= 0, cap + h, cap).astype(cap.dtype)


class CapsMixin:
    """The caps on the number of binaries per cell."""
    _cap_edge_ext = None

    # ------------------------------------------------------------------
    # Leaf-cap CELL grid helpers (user design 2026-08-15)
    # ------------------------------------------------------------------
    # The cell helpers here short-circuit when the cap grid IS the band grid
    # (``_cap_is_band_grid``: divisor 1 WITHOUT stagger; ``_np_cap_cells``
    # gets there by its arithmetic instead of an explicit branch), so the
    # whole cap machinery collapses back onto the band grid bit-identically.
    # Divisor 1 WITH stagger (the 9mo / 12mo GB_CAP_DIVISOR=1 +
    # GB_CAP_STAGGER=1 setting) is a separate midpoint-to-midpoint grid and
    # does not.

    def _cap_table(self, xp, name):
        """``getattr(self, name)`` resident on the CURRENT device.

        MULTI-GPU (2026-10-09, 9mo job 751): the cap-cell tables
        (``_cap_band_lo`` / ``_cap_band_step`` / ``cap_edges`` /
        ``_cap_edge_ext``) and ``band_edges`` are built ONCE, on the device
        current at construction (GPU 0), and indexed with ``band_inds`` that
        live on the rank's own device: a peer read on every cap lookup from
        GPU 1 (cupy "array resides (0) ... current device (1)" at the
        ``_cap_cell_index`` gather). The attribute stays the master; another
        device reads a one-host-hop copy cached per device on
        ``_device_copy_cache`` (dropped by ``__getstate__``), re-copied when
        the master is rebuilt. A no-op on CPU and on the home device.

        Used by :meth:`_cap_cell_index`, :meth:`_cap_cell_members`, the
        fused-kernel cap arrays and the rank-block entry.

        Args:
            xp (module): numpy or cupy (the caller's array module).
            name (str): Attribute name of the table.

        Returns:
            xp.ndarray: The table on the current device.
        """
        (arr,) = to_current_device_cached(xp, self, name, (getattr(self, name),))
        return arr

    def _cap_cell_index(self, band_inds, freqs_hz, resolve_band=False):
        """Cap-cell index of sources at ``freqs_hz`` inside ``band_inds``.

        ``resolve_band`` (opt-in, GB_CAP_DEST_BAND) first re-derives the
        band from ``freqs_hz`` itself instead of trusting the handed-in
        ``band_inds``. Callers that ask "which cell would this frequency
        land in" -- the in-model drift gate's destination endpoint -- need
        this; callers that ask "which cell is this row filed under" must
        NOT use it. Without it the divisor-1 short-circuit below returns
        the caller's own band and the destination is never consulted; at
        divisor > 1 the ``clip`` folds an out-of-band frequency back into
        the SOURCE band's boundary cell, which has the same effect.

        The resolution matches ``BandSorter``'s own labelling exactly
        (``searchsorted(band_edges, freqs, side="right") - 1``), clipped
        to the valid band range so a frequency off the end of the grid
        attributes to the first/last band rather than indexing out of
        bounds.

        Nested grid: containment (cell ``c`` belongs to band ``c // K``)
        makes this a pure per-source arithmetic lookup -- no searchsorted
        over a second edge array, and correct under BOTH band-edge modes.

        Staggered grid (``cap_stagger``): same arithmetic with a half-cell
        offset and NO per-band clip -- a source in the top half-cell of
        band ``b`` gets ``sub == K`` and lands in cell ``(b+1)*K``, the
        cell that physically straddles the seam. Only the global cell
        range is clipped (the very top half-cell of the last band folds
        into its 1.5-wide final cell, matching the stored edge array).
        Both branches agree exactly with ``searchsorted(cap_edges, f)-1``
        over the stored edges.

        Called on every pick through :meth:`_cap_cell_members` (cap indices
        of the picked rows; the staggered arithmetic in the 9mo / 12mo runs)
        and by :meth:`_sorter_cap_cells`. On the plain band grid (divisor 1
        without stagger, the band-grid property) it returns the band index
        itself (re-derived first under ``resolve_band``); without
        frequencies it returns ``band_inds`` unchanged.

        Args:
            band_inds (xp.ndarray): Filed band index per source.
            freqs_hz (xp.ndarray or None): Source frequencies in Hz.
            resolve_band (bool, optional): Re-derive the band from
                ``freqs_hz`` first. Default ``False``.

        Returns:
            xp.ndarray: Cap-cell index per source, same shape and dtype as
            ``band_inds``.
        """
        if resolve_band and freqs_hz is not None:
            xp = get_array_module(band_inds)
            _be = xp.asarray(self._cap_table(xp, "band_edges"))
            band_inds = xp.clip(
                xp.searchsorted(_be, freqs_hz, side="right") - 1,
                0, int(self.num_bands) - 1,
            ).astype(band_inds.dtype)
        if self._cap_is_band_grid or freqs_hz is None:
            return band_inds
        xp = get_array_module(band_inds)
        sub = xp.floor(
            (freqs_hz - self._cap_table(xp, "_cap_band_lo")[band_inds])
            / self._cap_table(xp, "_cap_band_step")[band_inds]
            + (0.5 if self.cap_stagger else 0.0)
        )
        if self.cap_stagger:
            cell = band_inds * self.cap_divisor + sub.astype(band_inds.dtype)
            return xp.clip(cell, 0, self.num_cap_cells - 1)
        sub = xp.clip(sub, 0, self.cap_divisor - 1).astype(band_inds.dtype)
        return band_inds * self.cap_divisor + sub

    def _np_cap_cells(self, f0_hz, band, be):
        """Numpy twin of :meth:`_cap_cell_index` for host-side diagnostics.

        Same nested/staggered arithmetic, taking the band edges as a host
        array (callers already have them) and band indices from a prior
        searchsorted. MUST stay in lockstep with ``_cap_cell_index``.

        Used via :meth:`_np_cap_members` by the source-attributed cap-cell
        statistics (:meth:`_cap_cell_source_lls`), the cold cap-cell
        occupancy and the cap-increment log. Note it has no plain-band-grid
        short-circuit; at divisor 1 without stagger the arithmetic returns
        the band index anyway (step = band width, clipped sub-cell 0).

        Args:
            f0_hz (np.ndarray): Source frequencies in Hz.
            band (np.ndarray): Band index per source.
            be (np.ndarray): Host band edges in Hz.

        Returns:
            np.ndarray: Integer cap-cell index per source.
        """
        step = (be[1:] - be[:-1]) / self.cap_divisor
        sub_i = np.floor(
            (f0_hz - be[:-1][band]) / step[band]
            + (0.5 if self.cap_stagger else 0.0)
        ).astype(int)
        if self.cap_stagger:
            return np.clip(
                band * self.cap_divisor + sub_i, 0, self.num_cap_cells - 1
            )
        sub_i = np.clip(sub_i, 0, self.cap_divisor - 1)
        return band * self.cap_divisor + sub_i

    # ------------------------------------------------------------------
    # OVERLAPPING CAP CELLS (user design 2026-08-23): membership helpers.
    # ------------------------------------------------------------------
    # With cap_overlap_frac = p > 0 every cell's span widens by x on each
    # side (see the ctor block), so a leaf in an overlap zone is a MEMBER
    # of TWO cells. Membership is always (primary, at most one neighbour):
    # primary j = the base-partition cell (unchanged arithmetic), neighbour
    # j-1 if f0 < e_j + x_j, neighbour j+1 if f0 > e_{j+1} - x_{j+1}.
    # p < 0.5 (enforced) keeps the two zones of one cell disjoint, so the
    # two conditions are mutually exclusive. At p == 0 every helper
    # returns (primary, None, None) and all downstream code reduces to the
    # exact-partition expressions bit-identically.

    def _temper_cap_gate_on(self) -> bool:
        """``GB_CAP_TEMPER_GATE`` (default ON at K=1+stagger, else OFF).

        Only the midpoint-to-midpoint grid needs it, and only there is the
        band->cell split cheap: a band touches exactly cells ``b`` and
        ``b+1``. At ``cap_divisor >= 2`` a band spans ``K+1`` cells and the
        census would have to widen -- not built, so the gate stays off
        there rather than silently half-policing.

        DEFENSIVE BY CONVENTION, like ``cap_drift_gate``: a move or a test
        harness that never built the cap machinery must get the gate OFF,
        not an AttributeError. Every missing attribute means off.

        The gate also needs armed leaf caps (``_cap_leaf_cap`` set). The
        9mo / 12mo launchers run the divisor-1 staggered grid with the caps
        off (``GB_LEAF_CAP_START`` empty), so this returns False there.
        Read once per in-model block (:meth:`_run_in_model_repeats`) and
        once per :meth:`run_tempering` unit, to decide whether
        :meth:`_cap_swap_census` is built.

        Returns:
            bool: True when the tempering swap gates must police the caps.
        """
        if int(getattr(self, "cap_divisor", 0) or 0) != 1:
            return False
        if not bool(getattr(self, "cap_stagger", False)):
            return False        # divisor 1 unstaggered IS the band grid
        if getattr(self, "_cap_leaf_cap", None) is None:
            return False
        return os.environ.get("GB_CAP_TEMPER_GATE", "1") == "1"

    def _cap_swap_census(self, band_sorter):
        """Build the ``(counts, band_lo, band_hi, cap)`` census of the tempering cap gate.

        Built ONCE per in-model block / :meth:`run_tempering` unit, and only
        when :meth:`_temper_cap_gate_on` is True; afterwards it is carried
        forward in place by :meth:`_cap_swap_apply` and
        :meth:`_cap_lohi_transition` (it walks every sorter row, so a
        per-swap rebuild was an OOM).

        Args:
            band_sorter (BandSorter): The block's source table.

        Returns:
            tuple: ``(counts, band_lo, band_hi, cap)``, all on the sorter's
            array module:

            * ``counts`` -- ``(ntemps*nwalkers*ncells,)`` alive occupancy, the
              same census the birth gate reads;
            * ``band_lo`` / ``band_hi`` -- ``(ntemps*nwalkers*nbands,)``, how
              many of band ``b``'s alive sources at ``(t, w)`` sit in cell
              ``b`` (its lower half) versus cell ``b+1`` (its upper half).
              A band swap moves exactly these; everything else in the two
              affected cells belongs to the NEIGHBOUR bands and stays put --
              which is the whole reason a swap can overfill a straddling cell;
            * ``cap`` -- the live cap array (``_cap_leaf_cap``).
        """
        xp = get_array_module(band_sorter.band_inds)

        def _bc(sel, n):
            """int32 length-``n`` bincount of ``sel``, zeros for an empty ``sel``."""
            # cupy.bincount computes max(x) first and RAISES on a zero-size
            # array (numpy returns zeros), and every selection below goes
            # empty in ordinary sparse states: no alive sources at all (the
            # zero-leaf search start -- v8 opens gb_search on an EMPTY
            # branch), or every alive leaf in its band's upper/lower half
            # (one source in a band does this constantly; it killed the
            # first v8-parity probe in its opening propose). Same guard,
            # same int32 rationale as _cap_cell_counts: newer cupy dropped
            # int64 from the scatter-add dtypes, and these are per-
            # (temp,walker,cell) leaf COUNTS, so int32 is ample.
            if sel.shape[0] == 0:
                return xp.zeros(n, dtype=xp.int32)
            return xp.bincount(sel, minlength=n)[:n]

        cells = self._sorter_cap_cells(band_sorter)
        flat = self._cap_flat_index(
            band_sorter.temp_inds, band_sorter.walker_inds, cells)
        alive = band_sorter.inds
        nbins = self.ntemps * self.nwalkers * self.num_cap_cells
        counts = _bc(flat[alive], nbins)
        bflat = self._band_flat_index(
            band_sorter.temp_inds, band_sorter.walker_inds,
            band_sorter.band_inds)
        nbb = self.ntemps * self.nwalkers * self.num_bands
        upper = cells > band_sorter.band_inds     # K=1: cell b+1 vs cell b
        lo = _bc(bflat[alive & ~upper], nbb)
        hi = _bc(bflat[alive & upper], nbb)
        return counts, lo, hi, xp.asarray(self._cap_leaf_cap)

    def _cap_lohi_transition(self, lo, hi, t, w, b, cur_cell, new_cell,
                             accept):
        """Keep the per-band lower/upper split current across IN-MODEL drift.

        The third writer of the shared census. ``counts`` is already
        maintained on in-model crossings by
        :meth:`_cap_covering_transition_scatter`, but ``lo``/``hi`` -- how
        many of band ``b``'s sources sit in cell ``b`` versus ``b+1`` --
        were not, and :meth:`_cap_swap_apply` reads them to decide what a
        swap moves. A source drifting across its band's MIDPOINT changes
        that split without changing its band, so leaving lo/hi stale makes
        the swap gate mis-account the very cells it is policing.

        At ``cap_divisor == 1`` a band's sources can only be in cells ``b``
        or ``b+1`` (the in-model window reaches at most N/4 past an edge,
        so the membership formula's ``sub`` is 0 or 1), which is what makes
        a two-bucket split complete.

        Called from the in-model accept block of
        :meth:`_run_in_model_repeats` when both the drift gate and the swap
        census are live.

        Args:
            lo (xp.ndarray): ``band_lo`` of the census, updated IN PLACE.
            hi (xp.ndarray): ``band_hi`` of the census, updated IN PLACE.
            t (xp.ndarray): Temperature index per proposed row.
            w (xp.ndarray): Walker index per proposed row.
            b (xp.ndarray): Band index per proposed row.
            cur_cell (xp.ndarray): Primary cap cell of the current f0.
            new_cell (xp.ndarray): Primary cap cell of the proposed f0.
            accept (xp.ndarray): Bool accept mask per row.
        """
        xp = get_array_module(b)
        m = accept & (new_cell != cur_cell)
        if not bool(m.any()):
            return
        bb = b[m].astype(xp.int64)
        f = self._band_flat_index(t[m], w[m], bb)
        was_up = cur_cell[m] > bb
        now_up = new_cell[m] > bb
        up = (~was_up) & now_up          # lower -> upper
        dn = was_up & (~now_up)          # upper -> lower
        d = up.astype(xp.int64) - dn.astype(xp.int64)
        self._cap_gate_scatter_add(lo, f, -d)
        self._cap_gate_scatter_add(hi, f, d)

    def _cap_swap_apply(self, census, t_a, w_a, t_b, w_b, bands, accepted):
        """Move an accepted swap's occupancy between the two sides, IN PLACE.

        Why this exists: :meth:`_cap_swap_census` walks ~5.5 M sorter rows
        and allocates ~8 arrays of that length. Rebuilding it per call was
        an OOM -- the vertical sweep runs per REPEAT STEP, thousands of
        times a propose, and ``flat[alive]`` varies in size so CuPy's pool
        fragments rather than reuses (measured: GPU0 78.5 -> 95.3 GB,
        GPU1 55.2 -> 91.4 GB, both at the ceiling). The census is now built
        ONCE per block and carried forward by this O(npair) update, the
        same pattern the in-model drift gate already uses.

        A swap trades band ``b``'s sources between the two sides, so each
        side loses its own contribution to cells ``b`` / ``b+1`` and gains
        the partner's; the neighbour bands' shares of those cells do not
        move. Scatter-add because several accepted pairs can touch one
        cell.

        Args:
            census (tuple): The :meth:`_cap_swap_census` tuple; its
                ``counts``, ``band_lo`` and ``band_hi`` are updated IN PLACE.
            t_a (xp.ndarray): Temperature index of side A per swap pair.
            w_a (xp.ndarray): Walker index of side A per swap pair.
            t_b (xp.ndarray): Temperature index of side B per swap pair.
            w_b (xp.ndarray): Walker index of side B per swap pair.
            bands (xp.ndarray): Band index per swap pair.
            accepted (xp.ndarray): Bool accept mask per swap pair.
        """
        counts, lo, hi, _cap = census
        xp = get_array_module(bands)
        if not bool(accepted.any()):
            return
        b = bands[accepted].astype(xp.int64)
        ta, wa = t_a[accepted], w_a[accepted]
        tb, wb = t_b[accepted], w_b[accepted]
        fa = self._band_flat_index(ta, wa, b)
        fb = self._band_flat_index(tb, wb, b)
        lo_a, hi_a = lo[fa].copy(), hi[fa].copy()
        lo_b, hi_b = lo[fb].copy(), hi[fb].copy()
        c0 = xp.clip(b, 0, self.num_cap_cells - 1)
        c1 = xp.clip(b + 1, 0, self.num_cap_cells - 1)
        for (t_, w_, d0, d1) in (
            (ta, wa, lo_b - lo_a, hi_b - hi_a),
            (tb, wb, lo_a - lo_b, hi_a - hi_b),
        ):
            self._cap_gate_scatter_add(
                counts, self._cap_flat_index(t_, w_, c0), d0)
            self._cap_gate_scatter_add(
                counts, self._cap_flat_index(t_, w_, c1), d1)
        lo[fa], hi[fa] = lo_b, hi_b
        lo[fb], hi[fb] = lo_a, hi_a

    def _swap_cap_ok(self, census, t_a, w_a, t_b, w_b, bands):
        """Per-pair bool: may this band swap happen without exceeding cap?

        ``(t_a, w_a)`` and ``(t_b, w_b)`` are the two sides -- the vertical
        sweep shares a walker, the permuted path does not, so both are
        passed explicitly.

        The cap test is :func:`tempering_swap_cap_ok`; the stage gate
        (:meth:`_swap_stage_ok`) and the per-walker valve
        (:meth:`_swap_shutoff_ok`) are AND-ed on, so either can only refuse
        a swap the cap gate allowed. Callers: the vertical sweep
        (:meth:`_vertical_cap_veto`) and :meth:`run_tempering`, both only when
        a census exists (:meth:`_temper_cap_gate_on`).

        Args:
            census (tuple): The :meth:`_cap_swap_census` tuple.
            t_a (xp.ndarray): Temperature index of side A per swap pair.
            w_a (xp.ndarray): Walker index of side A per swap pair.
            t_b (xp.ndarray): Temperature index of side B per swap pair.
            w_b (xp.ndarray): Walker index of side B per swap pair.
            bands (xp.ndarray): Band index per swap pair.

        Returns:
            xp.ndarray: Bool per pair, True when the swap is allowed.
        """
        counts, lo, hi, cap = census
        xp = get_array_module(bands)
        b = bands.astype(xp.int64)
        c0 = xp.clip(b, 0, self.num_cap_cells - 1)
        c1 = xp.clip(b + 1, 0, self.num_cap_cells - 1)
        cells = xp.stack([c0, c1], axis=-1)

        def _occ(t, w):
            """``(npair, 2)`` occupancy of cells ``b`` / ``b+1`` on side ``(t, w)``."""
            return xp.stack([
                counts[self._cap_flat_index(t, w, c0)],
                counts[self._cap_flat_index(t, w, c1)],
            ], axis=-1)

        def _fromband(t, w):
            """``(npair, 2)`` band ``b``'s own share (lower, upper) on side ``(t, w)``."""
            f = self._band_flat_index(t, w, b)
            return xp.stack([lo[f], hi[f]], axis=-1)

        # PER-WALKER: each side is scored against the cap of the walker
        # that will HOLD the sources after the swap. ``cells`` is
        # (npair, ncells_affected), so the walker index needs a trailing
        # axis to gather against it. With a shared (1-D) cap both sides
        # gather the same values and ``cap_b`` is redundant but harmless.
        def _cap_side(w):
            """``(npair, 2)`` cap of the two affected cells for the walker holding them."""
            return self._cap_for_rows(
                cap, w[:, None] if np.ndim(cap) == 2 else None, cells)

        ok = tempering_swap_cap_ok(
            _occ(t_a, w_a), _occ(t_b, w_b),
            _fromband(t_a, w_a), _fromband(t_b, w_b),
            _cap_side(w_a), _cap_side(w_b))
        # The stage gate and the per-walker valve ride here, composed with
        # ``&`` so either can only ever REFUSE a swap the cap gate already
        # allowed. One place, so both _swap_cap_ok call sites (the vertical
        # sweep and the permuted path) inherit them without either being
        # touched, and both are already wrapped in the caller's try/except.
        ok = ok & self._swap_stage_ok(w_a, w_b, b)
        ok = ok & self._swap_shutoff_ok(w_a, w_b, b)
        return ok

    def _cap_cell_members(self, band_inds, freqs_hz, resolve_band=False):
        """``(primary, neighbour, has_neighbour)`` cap-cell membership.

        ``resolve_band`` is forwarded to :meth:`_cap_cell_index`; see
        there. It is opt-in so every existing caller keeps
        source-attributed filing bit-for-bit.

        ``primary`` is exactly :meth:`_cap_cell_index`. ``neighbour`` /
        ``has_neighbour`` are ``None`` when overlap is off (or f0 is not
        sampled); otherwise ``neighbour[i]`` is the second covering cell
        for rows with ``has_neighbour[i]`` (and equals ``primary[i]``,
        harmlessly, elsewhere). End-edge extensions are 0 (ctor), so the
        neighbour index can never leave ``[0, num_cap_cells - 1]`` where
        ``has_neighbour`` is True.

        The 9mo / 12mo launchers run ``GB_CAP_OVERLAP_FRAC=0``, so there the
        result is always ``(primary, None, None)``.

        Args:
            band_inds (xp.ndarray): Band index per row.
            freqs_hz (xp.ndarray or None): f0 per row in Hz; ``None`` when
                f0 is not sampled.
            resolve_band (bool, optional): Forwarded to
                :meth:`_cap_cell_index`. Default False.

        Returns:
            tuple: ``(primary, neighbour, has_neighbour)``; the last two are
            ``None`` without overlap.
        """
        primary = self._cap_cell_index(
            band_inds, freqs_hz, resolve_band=resolve_band)
        # NOTE divisor 1 is a live overlap configuration since 2026-08-26
        # (cells = bands, widened spans): only overlap-off or missing f0
        # short-circuits here.
        if self.cap_overlap_frac <= 0.0 or freqs_hz is None:
            return primary, None, None
        xp = get_array_module(primary)
        cap_edges = self._cap_table(xp, "cap_edges")
        edge_ext = self._cap_table(xp, "_cap_edge_ext")
        e_lo = cap_edges[primary]
        e_hi = cap_edges[primary + 1]
        x_lo = edge_ext[primary]
        x_hi = edge_ext[primary + 1]
        low = freqs_hz < (e_lo + x_lo)
        high = freqs_hz > (e_hi - x_hi)
        has_nb = low | high
        neighbour = xp.where(
            low, primary - 1, xp.where(high, primary + 1, primary)
        )
        return primary, neighbour, has_nb

    def _np_cap_members(self, f0_hz, band, be):
        """Numpy twin of :meth:`_cap_cell_members` for host-side censuses.

        MUST stay in lockstep with the device version (same edge/extension
        arrays, same strict/non-strict comparisons). Used by the
        source-attributed cell lnL path (:meth:`_cap_cell_source_lls`) and
        the cap-gate occupancy / increment helpers (:meth:`_cold_occupancy`,
        :meth:`_log_cap_increments`).

        Args:
            f0_hz (np.ndarray): Source frequencies in Hz.
            band (np.ndarray): Band index per source.
            be (np.ndarray): Host band edges in Hz.

        Returns:
            tuple: ``(primary, neighbour, has_neighbour)`` numpy arrays; the
            last two are ``None`` without overlap.
        """
        primary = self._np_cap_cells(f0_hz, band, be)
        if self.cap_overlap_frac <= 0.0:
            return primary, None, None
        ce = _to_numpy(self.cap_edges)
        ext = _to_numpy(self._cap_edge_ext)
        low = f0_hz < (ce[primary] + ext[primary])
        high = f0_hz > (ce[primary + 1] - ext[primary + 1])
        has_nb = low | high
        neighbour = np.where(low, primary - 1,
                             np.where(high, primary + 1, primary))
        return primary, neighbour, has_nb

    def _row_at_cap(self, counts, cap, temp_inds, walker_inds, cells,
                    nb_cells=None, has_nb=None):
        """Per-row "AT CAP" test under multi-membership.

        A location is at cap when ANY covering cell is at its cap
        (AND-headroom: a birth/entry needs headroom in EVERY covering
        cell). With ``nb_cells is None`` (overlap off, or rows known to be
        single-membership) this is exactly the historical single-cell
        expression, bit-identically.

        PER-WALKER: the cap is gathered through :meth:`_cap_for_rows`, so
        a row is scored against ITS OWN walker's allowance. The occupancy
        side already was per walker -- ``_cap_flat_index`` is keyed on
        ``(temp, walker, cell)`` -- so this closes the asymmetry rather
        than adding one.

        Args:
            counts (xp.ndarray): Flat occupancy census
                (:meth:`_cap_cell_counts`).
            cap (xp.ndarray): Cap array, 1-D per cell or 2-D
                ``(nwalkers, ncells)``.
            temp_inds (xp.ndarray): Temperature index per row.
            walker_inds (xp.ndarray): Walker index per row.
            cells (xp.ndarray): Primary cap cell per row.
            nb_cells (xp.ndarray, optional): Neighbour cell per row (overlap
                mode). Default None.
            has_nb (xp.ndarray, optional): Bool, row has a neighbour cell.
                Default None.

        Returns:
            xp.ndarray: Bool per row, True when the row is at cap.
        """
        flat = self._cap_flat_index(temp_inds, walker_inds, cells)
        at = counts[flat] >= self._cap_for_rows(cap, walker_inds, cells)
        if nb_cells is not None:
            flat_nb = self._cap_flat_index(temp_inds, walker_inds, nb_cells)
            at = at | (has_nb & (
                counts[flat_nb]
                >= self._cap_for_rows(cap, walker_inds, nb_cells)))
        return at

    def _cap_drift_gate_setup(self, band_sorter):
        """``(occupancy, cap_dev)`` for the in-model CAP DRIFT GATE, or None.

        Occupancy is the full alive census over (temp, walker, cap cell)
        at BLOCK START (the same bincount the birth gate reads); ``cap_dev``
        is the live per-cell cap snapshot on device. Returns None whenever
        there is nothing to police: gate disabled, no armed caps, one cell
        per band (cell identity cannot change with f0), or f0 not sampled.

        KNOWN APPROXIMATION: a mid-block VERTICAL temperature swap
        (GB_TEMPER_VERTICAL, code default off; the 9mo / 12mo launchers
        export 1) exchanges two rungs' occupancy without updating this
        census; the error is confined to the swapped rung pair and
        self-corrects at the next block.

        ``GB_CAP_DRIFT_GATE`` (code default 1) sets ``cap_drift_gate``; the
        9mo / 12mo launchers export 0 and run without leaf caps, so this
        returns None there. Called once per in-model block by
        :meth:`_run_in_model_repeats`.

        Args:
            band_sorter (BandSorter): The block's source table.

        Returns:
            tuple or None: ``(counts, cap_dev)`` -- the flat int32 occupancy
            census and the int32 device cap snapshot -- or None.
        """
        if not getattr(self, "cap_drift_gate", False):
            return None
        # At divisor 1 WITHOUT overlap cell identity cannot change with f0
        # (cells = bands, in-model stays in its band window) -- nothing to
        # police. WITH overlap (2026-08-26 config) covering sets DO change
        # across the widened seams, so the gate stays armed.
        #
        # ⚠ THAT PREMISE IS FALSE (2026-08-29). The in-model window is the
        # sub-band widened by N/4 bins per side (``new_bin < lo_s - n4_s``
        # / ``> hi_s + n4_s`` in _run_in_model_repeats), and on
        # RJ-provenance buffers ``frequency_lims`` is itself pre-widened by
        # another N/4 (gbbands: "allow to move over band edge when
        # proposing in-model"). So at cells == bands an in-model move CAN
        # change cell -- by up to N/4 bins (N/2 on RJ buffers) -- and this
        # short-circuit means nothing checks the destination band's cap.
        # That is the 2026-08-20 "in-model repeats walked 29 leaves into a
        # cap-1 cell" failure mode, just confined to the band seams.
        # GB_CAP_DRIFT_GATE_EDGE_LEAK=1 keeps the gate armed here so those
        # crossings are bounded by cap + GB_CAP_INMODEL_HEADROOM rather
        # than unbounded. Default OFF = the historical short-circuit.
        if (
            (self._cap_is_band_grid
             and float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) <= 0.0
             and not bool(getattr(self, "cap_drift_gate_edge_leak", False)))
            or self._f0_col is None
        ):
            return None
        cap_host = getattr(self, "_cap_leaf_cap", None)
        if cap_host is None:
            return None
        cap_np = np.asarray(_to_numpy(cap_host))
        if not bool((cap_np >= 0).any()):
            return None  # every cell disarmed -- nothing to enforce
        _, counts = self._cap_cell_counts(band_sorter)
        return counts, get_array_module(counts).asarray(
            cap_np.astype(np.int32))

    @staticmethod
    def _cap_gate_scatter_add(counts, flat, weights):
        """Add ``weights`` into ``counts`` at ``flat``, duplicate-safe and sync-free.

        ``numpy.add.at`` on the host, ``cupyx.scatter_add`` on device; the
        weights are cast to the census dtype (int32) first.

        Args:
            counts (xp.ndarray): Flat census, updated IN PLACE.
            flat (xp.ndarray): Flat indices (may repeat).
            weights (xp.ndarray): Increment per index.
        """
        # Newer cupy restricts add.at/scatter_add data dtypes to
        # {int32, float16/32/64, uint32/64} -- int64 raises TypeError. The
        # census family is int32 end-to-end; this coercion is the belt for
        # any stray weight dtype (indices may stay int64 -- only the DATA
        # dtype is restricted).
        if weights.dtype != counts.dtype:
            weights = weights.astype(counts.dtype)
        if get_array_module(counts) is np:
            np.add.at(counts, flat, weights)
        else:
            import cupyx

            cupyx.scatter_add(counts, flat, weights)

    def _cap_covering_transition_scatter(self, counts, temp_inds, walker_inds,
                                         cur_memb, new_memb, weight):
        """Accept-time covering-set occupancy transition (04c78c56 logic).

        Per-SIDE set difference between a row's covering-cell sets: +1 into
        every cell the move NEWLY covers (a covering cell of the new f0
        that does not cover the current f0), -1 out of every cell it no
        longer covers. Rows with ``weight`` False (rejected) and
        non-crossing rows contribute exactly 0; the scatter-add keeps seam
        duplicates safe (staggered/overlap cells can be targeted from two
        adjacent bands in one batch). ``cur_memb`` / ``new_memb`` are
        :meth:`_cap_cell_members` tuples; with single membership
        (overlap 0 -- neighbour ``None``) the set difference reduces
        exactly to the partition rule: +1 destination / -1 source on
        crossing rows only.

        Factored out of the ``_run_in_model_repeats`` accept block (fix
        04c78c56) so the replacement move's accept path runs the SAME
        accounting rather than a duplicate.

        Args:
            counts (xp.ndarray): Flat occupancy census, updated IN PLACE.
            temp_inds (xp.ndarray): Temperature index per row.
            walker_inds (xp.ndarray): Walker index per row.
            cur_memb (tuple): Covering set of the current f0.
            new_memb (tuple): Covering set of the proposed f0.
            weight (xp.ndarray): Bool per row; only True rows (accepted
                moves) contribute.
        """
        xp = get_array_module(counts)
        c_p, c_nb, c_hn = cur_memb
        n_p, n_nb, n_hn = new_memb
        if c_nb is None:
            c_nb = c_p
            c_hn = xp.zeros(c_p.shape, dtype=bool)
        if n_nb is None:
            n_nb = n_p
            n_hn = xp.zeros(n_p.shape, dtype=bool)
        ones = xp.ones(n_p.shape, dtype=bool)

        def _in_cur(_c):
            """Bool per row: does cell ``_c`` cover the CURRENT f0?"""
            return (_c == c_p) | (c_hn & (_c == c_nb))

        def _in_new(_c):
            """Bool per row: does cell ``_c`` cover the PROPOSED f0?"""
            return (_c == n_p) | (n_hn & (_c == n_nb))

        for _cell, _memb, _sign, _covered in (
            (n_p, ones, 1, _in_cur),
            (n_nb, n_hn, 1, _in_cur),
            (c_p, ones, -1, _in_new),
            (c_nb, c_hn, -1, _in_new),
        ):
            _w = weight & _memb & ~_covered(_cell)
            self._cap_gate_scatter_add(
                counts,
                self._cap_flat_index(temp_inds, walker_inds, _cell),
                _sign * _w.astype(xp.int32),
            )

    def _cap_new_entry_veto(self, counts, cap, temp_inds, walker_inds,
                            cur_memb, new_memb):
        """Destination-headroom veto for a fixed-dimension f0 move.

        A row is vetoed when ANY covering cell of its NEW position that
        does NOT cover its CURRENT position (a newly-entered cell) is
        armed (``cap >= 0``) and at cap. Cells the row already covers
        never veto: the mover's own -- about to be vacated -- cells are
        legal destinations, so a replacement into cells occupied only by
        the leaf being replaced passes, and drains out of over-full cells
        stay allowed. At overlap 0 memberships are primary-only and this
        is exactly the partition rule (veto iff crossing into an armed
        at-cap cell).

        BOTH fixed-dimension callers route here: the in-model CAP DRIFT
        GATE (``_run_in_model_repeats``) and the replacement move
        (``_run_replace_step``). That was not true before 2026-08-29 --
        the in-model gate carried an inline copy without the headroom
        term, and the replace call was gated on ``cap_divisor > 1``, so
        in the production divisor-1 configuration NOTHING called this and
        the effective in-model headroom was 0. Keep both callers pointed
        here: this is the single definition of the destination rule.

        The headroom is ``GB_CAP_INMODEL_HEADROOM`` (code default 2; the
        9mo / 12mo launchers export 0, and run without leaf caps, so this
        veto is not reached there).

        Args:
            counts (xp.ndarray): Flat occupancy census.
            cap (xp.ndarray): Cap array, 1-D per cell or 2-D
                ``(nwalkers, ncells)``; a negative entry means disarmed.
            temp_inds (xp.ndarray): Temperature index per row.
            walker_inds (xp.ndarray): Walker index per row.
            cur_memb (tuple): Covering set of the current f0.
            new_memb (tuple): Covering set of the proposed f0.

        Returns:
            xp.ndarray: Bool per row, True when the move is vetoed.
        """
        xp = get_array_module(counts)
        c_p, c_nb, c_hn = cur_memb
        n_p, n_nb, n_hn = new_memb
        if c_nb is None:
            c_nb = c_p
            c_hn = xp.zeros(c_p.shape, dtype=bool)
        ones = xp.ones(n_p.shape, dtype=bool)
        pairs = ((n_p, ones),) if n_nb is None else ((n_p, ones), (n_nb, n_hn))
        veto = xp.zeros(n_p.shape, dtype=bool)
        # IN-MODEL HEADROOM (user ruling 2026-08-26, reaffirmed
        # 2026-08-29 "if sources move across the band edge because there
        # is higher likelihood there then so be it (under cap + 2)"):
        # fixed-dimension f0 moves (in-model repeats + the replacement
        # move -- the two callers of this veto) may enter a foreign cell
        # up to GB_CAP_INMODEL_HEADROOM (default 2) leaves OVER its cap,
        # so sources can relocate across the cap barrier even at the
        # highest cap; the surplus occupants count in every census and RJ
        # birth gates stay strict (they use the at-cap masks, not this
        # veto). Effective in-model cap = rj cap + headroom. =0 restores
        # the strict destination gate.
        _h = _inmodel_cap_headroom()
        for _cell, _memb in pairs:
            _foreign = (
                _memb & (_cell != c_p) & (~c_hn | (_cell != c_nb))
            )
            _flat = self._cap_flat_index(temp_inds, walker_inds, _cell)
            # PER-WALKER: the destination's allowance is the MOVING ROW'S
            # OWN walker's, gathered through _cap_for_rows. Both the
            # disarmed test and the headroom test read the same gathered
            # value, so a walker whose cap is disarmed stays unconstrained
            # even while its neighbours are capped.
            _cap_row = self._cap_for_rows(cap, walker_inds, _cell)
            veto = veto | (
                _foreign & (_cap_row >= 0)
                & (counts[_flat] >= _cap_row + _h)
            )
        return veto

    def _replace_cap_state(self, band_sorter):
        """``(counts, cap)`` census for the replacement headroom gate.

        Built lazily ONCE per unit (reset where ``_unit_eligible`` is
        stashed) from the sorter's unit-open alive census -- exact there,
        because the sorter's stored ``freqs`` are fresh at unit open --
        and then maintained on accepted swaps via
        :meth:`_cap_covering_transition_scatter`. A per-round recompute
        would NOT work: ``band_sorter.freqs`` is a construction-time
        snapshot, so accepted swaps would be invisible to it for the rest
        of the unit.

        The cache lives on ``self._replace_cap_census`` (reset by
        :meth:`_run_band_unit`); only :meth:`_run_replace_step` reads it.

        Args:
            band_sorter (BandSorter): The unit's source table.

        Returns:
            tuple: ``(counts, cap)``, both on the sorter's array module.
        """
        st = getattr(self, "_replace_cap_census", None)
        if st is None:
            _, counts = self._cap_cell_counts(band_sorter)
            st = (
                counts,
                get_array_module(counts).asarray(self._cap_leaf_cap),
            )
            self._replace_cap_census = st
        return st

    def _sorter_cap_cells(self, band_sorter):
        """Per-source cap-cell index for every row of ``band_sorter``.

        ALIVE rows are what this is meaningful for: a dead row's stored
        ``freqs`` are stale, and the cell an RJ birth lands in is set by the
        DRAWN frequency (see :meth:`_run_rj_step`'s prior gate), not by this.
        Dead rows are gated on their birth's destination cell
        (:meth:`_cap_at_cap_mask`; the older band-saturation rule,
        :meth:`_band_saturated_flat`, is no longer called).

        Only caller: :meth:`_cap_swap_census`.

        Args:
            band_sorter (BandSorter): The source table.

        Returns:
            xp.ndarray: Cap-cell index per sorter row (the band index on the
            plain band grid).
        """
        if self._cap_is_band_grid:
            return band_sorter.band_inds
        return self._cap_cell_index(band_sorter.band_inds, band_sorter.freqs)

    def _sorter_cap_members(self, band_sorter):
        """``(primary, neighbour, has_neighbour)`` for every sorter row.

        The multi-membership twin of :meth:`_sorter_cap_cells` (same ALIVE
        caveat). ``(cells, None, None)`` when overlap is off. Read by the
        unit-open at-cap census of :meth:`run_proposal`, the live-cap pick
        census and :meth:`_cap_cell_counts`.

        Args:
            band_sorter (BandSorter): The source table.

        Returns:
            tuple: ``(primary, neighbour, has_neighbour)`` per sorter row.
        """
        if self._cap_is_band_grid:
            return band_sorter.band_inds, None, None
        return self._cap_cell_members(band_sorter.band_inds,
                                      band_sorter.freqs)

    def _cap_flat_index(self, temp_inds, walker_inds, cap_inds):
        """Flat ``(temp, walker, cap cell)`` index (the occupancy bincount key).

        ``(temp * nwalkers + walker) * num_cap_cells + cell``, in int64.

        Args:
            temp_inds (xp.ndarray): Temperature index per row.
            walker_inds (xp.ndarray): Walker index per row (block-local on
                a compute rank).
            cap_inds (xp.ndarray): Cap cell per row.

        Returns:
            xp.ndarray: int64 flat index per row.
        """
        xp = get_array_module(cap_inds)
        return (
            (temp_inds.astype(xp.int64) * self.nwalkers + walker_inds)
            * self.num_cap_cells
            + cap_inds
        )

    def _cap_cell_counts(self, band_sorter, cap_inds=None, nb_inds=None,
                         has_nb=None):
        """``(flat, counts)``: the ``(ntemps*nwalkers*num_cap_cells,)`` alive occupancy census.

        OVERLAP MODE (cap_overlap_frac > 0): the census counts every alive
        leaf into EVERY covering cell -- primary always, plus the
        neighbour where the leaf sits in an overlap zone -- so a cell's
        count is the occupancy of its full widened span. Pass the member
        arrays from :meth:`_sorter_cap_members` to reuse them; otherwise
        they are computed here. At overlap 0 this is the historical
        primary-only bincount bit-identically.

        TODO(USER, 2026-08-15, HIGH-PRIORITY CHECK): IN-MODEL DRIFT ACROSS A
        CAP-CELL BOUNDARY WITHIN A BAND IS NOT POLICED. Occupancy is
        censused here at unit open / per pick round from each source's
        CURRENT f0, but an in-model repeat block can move a source's f0
        across a cell boundary mid-unit without any cap re-check -- two
        sources can end up sharing a cell that the cap machinery believes
        holds one, and the drift is only re-censused at the NEXT
        propose. At K=8 on the uniform grid a cell is ~135 FD bins vs
        ~+-16 bins of typical source support, so this should be rare --
        but under the get_n free-frequency bands (NO LONGER one layer
        per band; widths follow 2*get_N and cells shrink accordingly)
        the margin narrows. CHECK: log a per-propose count of sources
        whose cell changed between unit open and unit close, and decide
        whether the in-model accept path needs a cell-cap veto (or
        whether post-hoc re-census suffices). (Since 2026-08-29 the
        in-model CAP DRIFT GATE, :meth:`_cap_drift_gate_setup` +
        :meth:`_cap_new_entry_veto`, polices these crossings when
        ``GB_CAP_DRIFT_GATE`` is on.)

        Args:
            band_sorter (BandSorter): The source table.
            cap_inds (xp.ndarray, optional): Primary cell per sorter row;
                computed from :meth:`_sorter_cap_members` when None.
            nb_inds (xp.ndarray, optional): Neighbour cell per row (overlap
                mode). Default None.
            has_nb (xp.ndarray, optional): Bool, row has a neighbour cell.
                Default None.

        Returns:
            tuple: ``(flat, counts)`` -- the per-row flat index
            (:meth:`_cap_flat_index` of the primary cells) and the int32
            alive occupancy census of shape
            ``(ntemps*nwalkers*num_cap_cells,)``.
        """
        xp = get_array_module(band_sorter.band_inds)
        if cap_inds is None:
            cap_inds, nb_inds, has_nb = self._sorter_cap_members(band_sorter)
        elif nb_inds is None and self.cap_overlap_frac > 0.0:
            # caller had only the primary cells: recover the neighbours
            _, nb_inds, has_nb = self._sorter_cap_members(band_sorter)
        flat = self._cap_flat_index(
            band_sorter.temp_inds, band_sorter.walker_inds, cap_inds
        )
        alive_cells = flat[band_sorter.inds]
        nbins = self.ntemps * self.nwalkers * self.num_cap_cells
        # cupy.bincount computes max(x) first and raises on a zero-size
        # array (the zero-leaf search start hits this on GPU).
        if alive_cells.shape[0] == 0:
            # int32, NOT int64: newer cupy dropped int64 from the
            # cupy.add.at / cupyx.scatter_add supported dtypes (observed on
            # the A100 interactive env, 2026-08-25) -- and these are
            # per-(temp,walker,cell) leaf COUNTS, so int32 is ample.
            counts = xp.zeros(nbins, dtype=xp.int32)
        else:
            counts = xp.bincount(
                alive_cells, minlength=nbins).astype(xp.int32)
        if nb_inds is not None:
            # second membership pass: alive leaves in an overlap zone also
            # count into their neighbour cell
            flat_nb = self._cap_flat_index(
                band_sorter.temp_inds, band_sorter.walker_inds, nb_inds
            )
            alive_nb = flat_nb[band_sorter.inds & has_nb]
            if alive_nb.shape[0] > 0:
                counts = counts + xp.bincount(
                    alive_nb, minlength=nbins).astype(xp.int32)
        return flat, counts

    @property
    def _cap_is_band_grid(self) -> bool:
        """Is the cap grid literally the sub-band grid?

        TRUE only for ``cap_divisor == 1`` WITHOUT stagger. That is the
        pre-2026-08-15 regime where cap cell ``i`` IS sub-band ``i``, so
        every cap computation may short-circuit to the band arrays and the
        band index doubles as the cell index.

        It is NOT true at ``cap_divisor == 1`` WITH stagger. There the cell
        COUNT still equals the band count, but membership is shifted by
        half a sub-band -- cell ``i`` runs midpoint-to-midpoint and holds
        the top half of band ``i-1`` plus the bottom half of band ``i`` --
        so a band index is emphatically not a cell index. Every site that
        used to test ``cap_divisor == 1`` means THIS predicate; testing the
        divisor alone silently mixes the two grids (a birth would be
        censused into one cell and gated on another).

        False in the 9mo / 12mo runs (``GB_CAP_DIVISOR=1`` with
        ``GB_CAP_STAGGER=1``).
        """
        return self.cap_divisor == 1 and not self.cap_stagger

    @staticmethod
    def _cap_budget_transitions(counts_pre, counts_post, flat_acc, cap_acc,
                                alive_acc):
        """``(freed, capped)`` per accepted RJ move, by OWN-CELL capacity.

        The scheduler's finish budget must track the SAME rule the pick
        pool is gated on. Since 2026-08-29 a dead row is gated on the cell
        its birth lands in (:meth:`_cap_at_cap_mask`), so the budget
        transitions are OWN-CELL saturation transitions:

        - ``freed``  -- an accepted DEATH took its cell from at-cap to
          below-cap, so that cell's unpicked staged birth rows rejoin the
          finish budget and become pickable next round;
        - ``capped`` -- an accepted BIRTH took its cell from below-cap to
          at-cap, so they leave the budget again.

        Previously this was computed from BAND saturation at ``K >= 2``
        (``_band_saturated_flat``), which paired with the old band-level
        dead-row gate. With the gate now per-cell, band-level transitions
        would leave the scheduler's budget out of step with what the pick
        pool actually admits -- the budget would keep rows it will never
        hand out (band unsaturated, destination cell full) and would fail
        to release rows it should (destination cell freed inside a band
        that was never fully saturated).

        Reduces EXACTLY to the historical ``cap_divisor == 1`` expressions:
        for a death ``pre >= cap and pre-1 < cap`` is ``pre == cap``; for a
        birth ``pre < cap and pre+1 >= cap`` is the old ``pre + 1 >= cap``
        plus the ``pre < cap`` term, which is implied anyway because the
        gate would not have offered a row whose cell was already full.

        ``counts_post`` is passed in rather than derived so overlap mode
        can apply its multi-membership scatter first.

        Args:
            counts_pre (xp.ndarray): Flat occupancy census before the
                accepted moves.
            counts_post (xp.ndarray): Flat occupancy census after them.
            flat_acc (xp.ndarray): Flat cell index of each accepted move.
            cap_acc (xp.ndarray): Cap of that cell.
            alive_acc (xp.ndarray): Bool, the row was alive before the move
                (True = a death, False = a birth).

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(freed, capped)`` bool masks per
            accepted move.
        """
        sat_pre = counts_pre[flat_acc] >= cap_acc
        sat_post = counts_post[flat_acc] >= cap_acc
        freed = alive_acc & sat_pre & ~sat_post
        capped = (~alive_acc) & ~sat_pre & sat_post
        return freed, capped

    # TODO check: keep/remove/document -- no src callers since the 2026-08-29 per-cell dead-row gate; tests only (test_cap_stagger, test_gb_cap_per_walker, test_gb_cap_cell_grid)
    def _band_saturated_flat(self, counts, cap):
        """``(ntemps*nwalkers*num_bands,)`` bool: EVERY cap cell of the band full.

        The at-cap test for a DEAD row. A dead slot is tied to a band, not
        to a cap cell -- its birth draw covers the whole band -- so a birth
        is impossible only when every one of the band's cells is at
        capacity. At ``cap_divisor == 1`` this is exactly the old per-band
        ``counts >= cap``.

        Staggered grid: band ``b``'s frequency range [lo_b, hi_b) is
        covered by its K owned cells PLUS cell ``(b+1)*K`` (the straddling
        cell owned by the next band, which holds the top half-cell of
        ``b``) -- a birth into that top half-cell is possible while that
        cell has room, so it joins the all-full test. The last band has no
        upper neighbour (its top half-cell folds into its own final cell).
        """
        xp = get_array_module(counts)
        k = self.cap_divisor
        nb = self.num_bands
        # PER-WALKER: ``counts``' flat leading axis is ``temp * nwalkers``
        # (see _cap_flat_index), while a per-walker cap carries only the
        # walker axis -- the cap is walker-indexed and temperature-UNIFORM.
        # Tile it over the rungs once, here, so every reshape below keeps
        # its historical shape and the broadcast against ``counts`` lines
        # the two axes up correctly. Getting this wrong is invisible: a
        # (nwalkers, ncells) array broadcasts against (ntemps*nwalkers, ...)
        # without error whenever ntemps happens to equal nwalkers.
        if np.ndim(cap) == 2:
            _nw = int(cap.shape[0])
            _nt = max(int(counts.shape[0]) // max(_nw * nb * k, 1), 1)
            cap = xp.broadcast_to(
                cap.reshape(1, _nw, nb * k), (_nt, _nw, nb * k)
            ).reshape(_nt * _nw, nb * k)
            if self._cap_is_band_grid:
                return counts >= cap.reshape(-1)
            full = counts.reshape(-1, nb, k) >= cap.reshape(-1, nb, k)
        else:
            if self._cap_is_band_grid:
                return counts >= cap
            full = counts.reshape(-1, nb, k) >= cap.reshape(1, nb, k)
        sat = full.all(axis=2)
        if self.cap_stagger and nb > 1:
            full_flat = (counts.reshape(-1, nb * k)
                         >= (cap.reshape(-1, nb * k) if np.ndim(cap) == 2
                             else cap.reshape(1, nb * k)))
            # boundary cell (b+1)*K for bands b = 0 .. nb-2
            sat = xp.concatenate(
                [sat[:, :-1] & full_flat[:, k::k], sat[:, -1:]], axis=1
            )
        return sat.reshape(-1)

    def _band_flat_index(self, temp_inds, walker_inds, band_inds):
        """Flat ``(temp, walker, band)`` index (matches ``_band_saturated_flat``).

        ``(temp * nwalkers + walker) * num_bands + band``, in int64; the key
        of the swap census's ``band_lo`` / ``band_hi`` arrays.

        Args:
            temp_inds (xp.ndarray): Temperature index per row.
            walker_inds (xp.ndarray): Walker index per row.
            band_inds (xp.ndarray): Band index per row.

        Returns:
            xp.ndarray: int64 flat index per row.
        """
        xp = get_array_module(band_inds)
        return (
            (temp_inds.astype(xp.int64) * self.nwalkers + walker_inds)
            * self.num_bands
            + band_inds
        )

    def _cap_at_cap_mask(self, band_sorter, counts, cap, flat, cap_inds,
                         nb_inds=None, has_nb=None):
        """Per-row at-cap mask: EVERY row is gated on ITS OWN cap cell.

        - alive row: is MY cap cell at capacity (drives the in-model pool
          gate -- an at-cap cell never freezes sources into the pool);
        - dead row: is the cell MY BIRTH WOULD LAND IN at capacity. A dead
          row's ``cap_inds`` is the destination cell computed from its
          pre-drawn birth f0, so this is exactly "is this birth possible".

        DEAD ROWS USED TO BE GATED ON BAND SATURATION and that was a real
        defect (fixed 2026-08-29). The old rule asked "is EVERY cap cell of
        my band at capacity", on the reasoning that a birth SOMEWHERE in
        the band is impossible only then. But a band's ownership of cells
        ``b*K .. b*K+K-1`` is INDEX ARITHMETIC, not geometry: under a
        staggered grid the cell a birth physically lands in may be the
        straddling cell shared with the neighbour band. So a band could
        read "unsaturated" on the strength of an empty owned cell while the
        birth's actual destination was already full, and the birth was
        waved through.

        MEASURED (3-month v7, rows 5 and 6): cap cell 2284 straddles the
        1141/1142 seam at 20.381944 mHz, ``cap_cell_leaf_cap`` was 1.0 for
        all 2464 cells, no sub-band ever held more than one leaf -- and 4
        of 24 cold walkers held TWO leaves in that cap-1 cell, one from
        each side of the seam. That is the whole anti-bimodality mechanism
        failing to engage: the stagger correctly put both modes in ONE
        cell and the gate declined to fire.

        Gating a dead row on its destination cell is strictly MORE
        accurate, not more conservative -- it forbids exactly the births
        that are impossible and no others (a dead row whose f0 lands in a
        below-cap cell of a partly-full band stays proposable). It also
        makes ``_precompute_fstat_centers``' countable-row test sharper,
        since ``countable = subset.inds | ~cap_m[ids]`` now excludes
        birth rows whose own destination is full rather than only those in
        wholly-saturated bands.

        ``_band_saturated_flat`` is retained (and still tested): it is the
        honest answer to "can this band accept any birth at all", which is
        a different question from "can THIS row be born".

        OVERLAP MODE: a row is at cap when ANY of its covering cells is at
        cap (pass ``nb_inds``/``has_nb`` from
        :meth:`_sorter_cap_members`) -- now applied uniformly to alive and
        dead rows, where before the neighbour union reached alive rows
        only.

        At ``cap_divisor == 1`` this is the same expression the
        pre-2026-08-15 code used, so the per-band mask is unchanged there.

        Args:
            band_sorter (BandSorter): The source table (its walker / temp
                indices are read).
            counts (xp.ndarray): Flat occupancy census.
            cap (xp.ndarray): Cap array, 1-D per cell or 2-D
                ``(nwalkers, ncells)``.
            flat (xp.ndarray): Flat index of each row's primary cell.
            cap_inds (xp.ndarray): Primary cell per row.
            nb_inds (xp.ndarray, optional): Neighbour cell per row (overlap
                mode). Default None.
            has_nb (xp.ndarray, optional): Bool, row has a neighbour cell.
                Default None.

        Returns:
            xp.ndarray: Bool per sorter row, True when the row is at cap.
        """
        _w = band_sorter.walker_inds
        own = counts[flat] >= self._cap_for_rows(cap, _w, cap_inds)
        if nb_inds is not None:
            flat_nb = self._cap_flat_index(
                band_sorter.temp_inds, _w, nb_inds
            )
            own = own | (has_nb & (
                counts[flat_nb] >= self._cap_for_rows(cap, _w, nb_inds)))
        return own

    # TODO check: keep/remove/document -- only the _cap_ll_check log line (GB_CAP_LL_CHECK diagnostic; skipped on the staggered grid)
    def _cap_cells_of_band(self, band_index: int):
        """``(lo, hi)`` cap-cell index range owned by sub-band ``band_index``."""
        k = self.cap_divisor
        return band_index * k, (band_index + 1) * k

    def _mirror_band_leaf_cap(self, bi) -> None:
        """Refresh the legacy per-band ``band_leaf_cap`` from the cell caps.

        The band arrays stay written so the monitor / diag scripts keep
        working unchanged. The band value is the MAX over the band's cells
        -- the answer to "how many leaves may a single spot in this band
        hold", which is what the cap plot and the band-shutoff rule both
        ask. (SUM would report the band-total allowance, which is not what
        any existing consumer means by ``band_leaf_cap``.)

        PER-WALKER (2026-09-22): the ``_w`` family is the gate's state and
        the three 1-D cap-cell arrays become MAX-OVER-WALKERS SUMMARIES,
        refreshed here before the band mirror is taken from them. Every
        existing reader then keeps its meaning -- "the largest allowance
        any walker holds in this cell / band" -- which is what the cap plot
        and the band-shutoff rule ("could this band hold a second source
        anywhere") both actually ask. The band mirror runs at EVERY
        divisor in this mode, including the band grid, where
        ``band_leaf_cap`` stops being the gate array and becomes a mirror
        like the rest.

        Called when the caps are armed (the arm blocks of the propose
        bodies), by :meth:`_cap_state_arrays` and by
        :meth:`_update_band_leaf_caps`; not reached without leaf caps.

        Args:
            bi (dict): The GB ``band_info`` dict; its cap arrays are written
                IN PLACE.
        """
        if self._cap_per_walker:
            cap_w = bi.get("cap_cell_leaf_cap_w")
            if cap_w is None:
                return
            for _w_name, _shared in CAP_CELL_PER_WALKER_FIELDS:
                _src, _dst = bi.get(_w_name), bi.get(_shared)
                if _src is None or _dst is None:
                    continue
                _dst[:] = np.asarray(_src).max(axis=0)
            band_cap = bi.get("band_leaf_cap")
            if band_cap is not None:
                band_cap[:] = np.asarray(
                    bi["cap_cell_leaf_cap"]
                ).reshape(self.num_bands, self.cap_divisor).max(axis=1)
            return
        if self._cap_is_band_grid:
            return
        cell_cap = bi.get("cap_cell_leaf_cap")
        if cell_cap is None:
            return
        bi["band_leaf_cap"][:] = np.asarray(cell_cap).reshape(
            self.num_bands, self.cap_divisor
        ).max(axis=1)

    def _track_band_best_ll(self, bi, band_lls) -> None:
        """Keep ``band_best_ll`` tracking when the caps run on a CELL grid.

        On the band grid (:meth:`_cap_is_band_grid`) the cap gate itself
        owns ``band_best_ll`` -- running max plus reset-on-increment -- so
        this is a no-op there. On every cell grid the gate reads and writes
        the ``cap_cell_*`` arrays instead, and ``band_best_ll`` would
        otherwise keep its ``-inf`` fill forever (measured on the v8
        production store 2026-09-02: all 1232 bands at every stored row).
        Maintained as a pure monitor series -- the running max over
        iterations of the per-band cold-walker residual ll -- with NO
        reset: band caps are a mirror on cell grids and never gate, so
        there is no increment to re-converge after.

        Called by :meth:`_update_band_leaf_caps` (caps armed only).

        Args:
            bi (dict): The GB ``band_info`` dict; ``band_best_ll`` and
                ``band_best_ll_w`` are updated IN PLACE.
            band_lls (np.ndarray): Cold-chain residual lnL per
                ``(walker, band)``.
        """
        lls = np.asarray(band_lls)
        # PER-WALKER mirror (2026-09-22). ``band_best_ll`` is a max over
        # walkers and so is blind to exactly the spread the per-walker caps
        # produce; ``band_best_ll_w`` is the per-walker running max, the
        # only per-band series a snapshot can read the divergence from.
        # Maintained at EVERY divisor (unlike the shared mirror below,
        # which the band-grid gate owns) because on the band grid the
        # per-walker gate reads the cap-cell arrays, not these.
        best_w = bi.get("band_best_ll_w")
        if best_w is not None and lls.ndim == 2 and best_w.shape == lls.shape:
            np.maximum(
                best_w, np.where(np.isnan(lls), -np.inf, lls), out=best_w)
        if self._cap_is_band_grid and not self._cap_per_walker:
            return
        best = bi.get("band_best_ll")
        if best is None or lls.ndim != 2 or best.shape != (lls.shape[1],):
            return
        # NaN statistics (degenerate residual windows) must never poison
        # the running max -- fold them to -inf before the column max.
        cur = np.max(np.where(np.isnan(lls), -np.inf, lls), axis=0)
        np.maximum(best, cur, out=best)

    @property
    def _cap_per_walker(self) -> bool:
        """Do the caps carry a WALKER axis? (``GB_LEAF_CAP_PER_WALKER``)

        The single switch every per-walker branch tests. Gated on
        ``_leaf_cap_enabled`` as well as the flag so a cap-free branch
        (VGB) can never allocate the family, and so PE -- where caps are
        disarmed -- is untouched.
        """
        return bool(getattr(self, "leaf_cap_per_walker", False)) and bool(
            getattr(self, "_leaf_cap_enabled", False)
        )

    def _cap_table_for_block(self, cap, w0, w1):
        """The read-only cap table one rank's walker block should receive.

        SHARED cap (1-D, per cell): every rank gets the whole thing -- a
        cap indexed by cell alone means the same for every walker.

        PER-WALKER cap (2-D): the rank gets rows ``[w0, w1)`` and nothing
        else. A rank runs with ``self.nwalkers = B`` and every cap lookup
        goes through ``cap[BLOCK-LOCAL walker, cell]``, so an unsliced
        table would gate block-local walker 0 against GLOBAL walker 0's
        allowance on every rank. Nothing raises when that happens -- the
        indices stay in range on every rank -- so the failure would be a
        silently wrong gate, not a crash. The slice is the same rule
        ``_sched_block`` applies to the per-walker scan schedule.

        Read-only, like every other shipped table: the head arms, advances
        and persists the caps, and a rank must never see them move under
        it mid-propose. Called by the orchestrated head's per-rank payload;
        returns None in the 9mo / 12mo runs (no leaf caps).

        Args:
            cap (np.ndarray or None): The live cap table (``_cap_leaf_cap``).
            w0 (int): First global walker of the block.
            w1 (int): One past the last global walker of the block.

        Returns:
            np.ndarray or None: A host copy (:meth:`_ro_table`; rows
            ``[w0, w1)`` of a per-walker cap), or None.
        """
        if cap is None:
            return None
        if np.ndim(cap) == 1:
            return self._ro_table(cap)
        return self._ro_table(cap[int(w0):int(w1)])

    def _check_rank_cap_table(self, cap, block_width) -> None:
        """The RECEIVING end of :meth:`_cap_table_for_block`.

        Every other ``[GB_CAP_PW]`` line is head-side. A rank simply takes
        ``tables["cap_leaf_cap"]`` out of its payload and runs, so if the
        head shipped the full N-row table (or the wrong block) the rank
        gates BLOCK-LOCAL walker 0 against GLOBAL walker 0's allowance --
        every index in range, nothing raised, nothing logged. On a
        multi-rank run that is the one place the slice can be wrong
        invisibly, which is exactly why it gets a check rather than a
        comment.

        Refuses on a row-count mismatch and logs once per process what
        this rank actually received, so a 4-GPU launch can be confirmed
        from the rank logs instead of inferred.

        A SHARED (1-D) cap is correct at any block width -- a cap indexed
        by cell alone means the same thing for every walker. Called by
        :meth:`_enter_rank_block`; returns at once in the 9mo / 12mo runs
        (no leaf caps).

        Args:
            cap (np.ndarray or None): The shipped cap table.
            block_width (int): This rank's walker block width.

        Raises:
            RuntimeError: When a 2-D cap's walker rows differ from
                ``block_width``.
        """
        if cap is None or np.ndim(cap) == 1:
            return
        _b = int(block_width)
        if int(np.shape(cap)[0]) != _b:
            raise RuntimeError(
                f"{self.name}: this rank was shipped a per-walker cap "
                f"table with {int(np.shape(cap)[0])} walker rows but its "
                f"walker block is {_b} wide. A rank indexes the cap with "
                f"BLOCK-LOCAL walker indices, so it would gate its "
                f"walkers against another block's allowances. The head "
                f"must slice the table with _cap_table_for_block(cap, "
                f"w0, w1) before shipping it."
            )
        if not getattr(self, "_cap_pw_rank_logged", False):
            self._cap_pw_rank_logged = True
            logger.info(
                "[GB_CAP_PW %s] rank cap table: PER WALKER, %d walkers x "
                "%d cap cells for this block (caps %d-%d).",
                self.name, _b, int(np.shape(cap)[1]),
                int(np.min(cap)), int(np.max(cap)),
            )

    def _log_per_walker_arm(self, cap_arr) -> None:
        """``[GB_CAP_PW]`` one line, ONCE per process, when the caps bind.

        States plainly which cap layout this process is running, how wide
        the table is, and what the caps looked like when it adopted them
        -- all-sentinel (fresh), uniform (a broadcast seed from a store
        written before the flag, or a fresh arm) or already spread (a
        genuine resume of per-walker state). A run whose per-walker caps
        silently failed to allocate is the failure this makes impossible
        to miss: the line simply says ``SHARED``. Called from the cap-arming
        blocks of the propose bodies (leaf caps armed only).

        Args:
            cap_arr (np.ndarray): The cap table just bound.
        """
        if getattr(self, "_cap_pw_armed_logged", False):
            return
        self._cap_pw_armed_logged = True
        cap_arr = np.asarray(cap_arr)
        if not self._cap_per_walker:
            logger.info(
                "[GB_CAP_PW %s] leaf caps are SHARED across walkers "
                "(GB_LEAF_CAP_PER_WALKER off); table %s.",
                self.name, tuple(cap_arr.shape),
            )
            return
        if bool(np.all(cap_arr < 0)):
            _origin = "fresh (all disarmed)"
        elif int(cap_arr.shape[0]) > 1 and bool(
                np.any(cap_arr.max(axis=0) != cap_arr.min(axis=0))):
            _origin = "resumed (walkers already differ)"
        else:
            _origin = "uniform (fresh arm, or seeded by broadcast from a "
            _origin += "store written without the flag)"
        logger.info(
            "[GB_CAP_PW %s] leaf caps are PER WALKER: %d walkers x %d cap "
            "cells, caps %d-%d, %s.",
            self.name, int(cap_arr.shape[0]), int(cap_arr.shape[1]),
            int(cap_arr.min()), int(cap_arr.max()), _origin,
        )

    # TODO check: keep/remove/document -- per-walker leaf caps only; GB_LEAF_CAP_PER_WALKER unset (default off) and caps off in launchers
    def _log_per_walker_increments(self, converged, cap, cap_pre, iters_pre,
                                   best_pre, cur, occ) -> None:
        """``[GB_CAP_PW]``: who incremented, and on what evidence.

        WHY THIS IS NOT OPTIONAL. The shared-cap gate has twice produced
        increments that could not be explained after the fact from the
        store -- most recently snapshot 19, where the occupancy-at-cap
        condition held for 2 of 54 observed increments under every census
        and grid tried, because the store records the state at SAVE time
        and the decision was taken against an occupancy that had moved on.
        The only fix is to log the decision's own inputs at the moment it
        is taken, from the arrays the gate actually read.

        The INFO line is the per-walker breakdown (cheap, one line per
        iteration that increments). ``GB_CAP_PW_DIAG=1`` adds one DEBUG-
        level-detail line per increment carrying the full tuple --
        walker, cell, the cell's frequency edges, occupancy, cap before,
        patience, running best and current statistic -- capped at
        ``GB_CAP_PW_DIAG_MAX`` rows (default 20) so a lockstep iteration
        cannot flood the run log.
        """
        w_idx, c_idx = np.where(converged)
        per_w = np.bincount(w_idx, minlength=cap.shape[0])
        logger.info(
            "[GB_CAP_PW %s] leaf cap incremented for %d (walker, cell) "
            "pairs across %d cell(s); per walker %s -> new caps %d-%d "
            "(ensemble cap min/max %d/%d).",
            self.name, int(w_idx.size), int(np.unique(c_idx).size),
            ", ".join(f"w{w}:{int(n)}" for w, n in enumerate(per_w)),
            int(cap[w_idx, c_idx].min()), int(cap[w_idx, c_idx].max()),
            int(cap.min()), int(cap.max()),
        )
        if os.environ.get("GB_CAP_PW_DIAG", "0") != "1":
            return
        _max = int(os.environ.get("GB_CAP_PW_DIAG_MAX", "20") or 20)
        _edges = np.asarray(getattr(self, "cap_edges", []), dtype=float)
        for _i in range(min(_max, int(w_idx.size))):
            w, c = int(w_idx[_i]), int(c_idx[_i])
            _lo = float(_edges[c]) if _edges.size > c else float("nan")
            _hi = float(_edges[c + 1]) if _edges.size > c + 1 else float("nan")
            logger.info(
                "[GB_CAP_PW %s]   w%d cell %d [%.6f, %.6f] mHz: occ=%s "
                "cap %s -> %d, iters=%s, best=%.4f, cur=%.4f",
                self.name, w, c, _lo * 1e3, _hi * 1e3,
                (int(np.asarray(occ)[w, c]) if occ is not None else "n/a"),
                (int(cap_pre[w, c]) if cap_pre is not None else "n/a"),
                int(cap[w, c]),
                (int(iters_pre[w, c]) if iters_pre is not None else "n/a"),
                (float(best_pre[w, c]) if best_pre is not None
                 else float("nan")),
                float(np.asarray(cur)[w, c]),
            )
        if int(w_idx.size) > _max:
            logger.info(
                "[GB_CAP_PW %s]   ... %d further increments suppressed "
                "(GB_CAP_PW_DIAG_MAX=%d).",
                self.name, int(w_idx.size) - _max, _max,
            )

    # TODO check: keep/remove/document -- per-walker leaf caps only; GB_LEAF_CAP_PER_WALKER unset (default off) and caps off in launchers
    def _log_per_walker_cap_spread(self, cap) -> None:
        """``[GB_CAP_PW]`` divergence summary -- is this mode doing anything?

        If every walker ramps in lockstep the per-walker caps are inert and
        the run should say so in one line rather than leave it to be
        discovered by a snapshot analysis. Reports the number of cells
        where the walkers disagree and the largest disagreement.
        """
        cap = np.asarray(cap)
        if cap.ndim != 2 or cap.shape[0] < 2:
            return
        span = cap.max(axis=0) - cap.min(axis=0)
        n_div = int((span > 0).sum())
        if n_div == 0:
            logger.info(
                "[GB_CAP_PW %s] cap spread: every walker holds the SAME cap "
                "in all %d cells (per-walker caps are currently inert).",
                self.name, int(cap.shape[1]),
            )
            return
        _worst = int(np.argmax(span))
        logger.info(
            "[GB_CAP_PW %s] cap spread: %d/%d cells differ between walkers, "
            "max spread %d (cell %d: %s).",
            self.name, n_div, int(cap.shape[1]), int(span.max()), _worst,
            np.asarray(cap[:, _worst]).astype(int).tolist(),
        )

    def _cap_state_arrays(self, bi):
        """``(cap, iters, best)`` for whichever grid drives the caps.

        At ``cap_divisor == 1`` these ARE the band arrays -- no cap-cell
        arrays are allocated at all, so a store written before the cap grid
        existed resumes untouched and the whole gate is bit-identical.

        PER-WALKER (2026-09-22) returns the ``(nwalkers, ncells)`` ``_w``
        family instead, at EVERY divisor. The divisor-1 short circuit below
        cannot serve it: the band arrays it hands back have no walker axis
        to stand in for. The 1-D arrays are still maintained, as
        max-over-walkers mirrors (:meth:`_mirror_band_leaf_cap`), so the
        monitor and the diagnostic scripts keep reading what they always
        have.

        Allocates the cap-cell fields on first use
        (:func:`ensure_cap_cell_fields`). Used by the cap arming and
        :meth:`_update_band_leaf_caps` (leaf caps armed only).

        Args:
            bi (dict): The GB ``band_info`` dict.

        Returns:
            tuple: ``(cap, iters, best)`` arrays, live references into
            ``bi``.
        """
        if self._cap_per_walker:
            ensure_cap_cell_fields(bi, self.num_cap_cells,
                                   staggered=self.cap_stagger,
                                   per_walker=True)
            return (
                bi["cap_cell_leaf_cap_w"], bi["cap_cell_iters_w"],
                bi["cap_cell_best_ll_w"],
            )
        if self._cap_is_band_grid:
            return (
                bi["band_leaf_cap"], bi["band_cap_iters"], bi["band_best_ll"],
            )
        ensure_cap_cell_fields(bi, self.num_cap_cells,
                               staggered=self.cap_stagger)
        return (
            bi["cap_cell_leaf_cap"], bi["cap_cell_iters"],
            bi["cap_cell_best_ll"],
        )

    @staticmethod
    def _cap_for_rows(cap, walker_inds, cells):
        """Per-row cap value: ``cap[cells]`` or ``cap[walker_inds, cells]``.

        THE SINGLE PLACE the two cap layouts are distinguished. Keyed on
        ``cap.ndim`` rather than on the move's flag, deliberately: the cap
        reaches some gates as a device-side snapshot taken earlier in the
        propose (``_cap_drift_gate_setup``, ``_replace_cap_state``,
        ``_live_cap_state``), and a snapshot that carried its layout in one
        place and its indexing rule in another is exactly how a gate ends
        up scoring against the wrong walker's allowance while every index
        stays in range and nothing raises.

        1-D is the historical expression, bit-identically.

        Args:
            cap (xp.ndarray): Cap table, 1-D ``(ncells,)`` or 2-D
                ``(nwalkers, ncells)``.
            walker_inds (xp.ndarray or None): Walker index per row (ignored
                for a 1-D cap).
            cells (xp.ndarray): Cap cell per row.

        Returns:
            xp.ndarray: Cap value per row.
        """
        if np.ndim(cap) == 1:
            return cap[cells]
        return cap[walker_inds, cells]

    def _cap_cells_resolvable(self, acs) -> bool:
        """Can the RESIDUAL resolve one cap cell from the next?

        The cap-gate statistic is the residual ll per cap cell when the
        domain can actually separate the cells, and a source-attributed
        statistic when it cannot. The floor is the domain's frequency
        resolution: FD bins are ``1/Tobs`` wide (a band/8 cell at the
        production 3-month config is ~135 bins, comfortably resolved),
        but WDM's is one ``layer_df``, and the production band grid was
        ONE LAYER PER BAND when this was written -- so every K > 1 cap cell
        there is SUB-LAYER and its residual window comes back empty (the
        current WDM sub-band grids are finer still: under the centres rule
        most 9mo sub-bands own no layer centre). This detects that from
        the window bin ranges themselves rather than assuming a domain.

        ``GB_CAP_LL_SOURCE=residual|source`` forces either branch (default
        ``auto``; unset in the 9mo / 12mo launchers). The answer is cached
        on the move and logged once (``cap-cell ll source = ...``).

        Args:
            acs: The analysis container array whose residual windows are
                tested.

        Returns:
            bool: True for the residual-window statistic, False for the
            source-attributed one.
        """
        forced = os.environ.get("GB_CAP_LL_SOURCE", "auto").lower()
        if forced == "residual":
            return True
        if forced == "source":
            return False
        cached = getattr(self, "_cap_resolvable_cache", None)
        if cached is not None:
            return cached
        # The CENTRES rule (cover=False): a cap cell with no layer centre of
        # its own has no window -- the test this method makes. The covering
        # rule would hand every sub-layer cell its tile's layer, shared with
        # its neighbours, and call every grid resolvable.
        _, dof = self._window_residual_lls(acs, self.cap_edges, cover=False)
        ok = bool(np.all(np.asarray(dof) > 0))
        self._cap_resolvable_cache = ok
        logger.info(
            "%s: cap-cell ll source = %s (divisor %d; %d/%d cap cells have a "
            "non-empty residual window).",
            self.name, "residual" if ok else "source-attributed",
            self.cap_divisor, int(np.sum(np.asarray(dof) > 0)),
            int(np.size(dof)),
        )
        return ok

    def _cap_cell_lls(self, model, new_state, band_lls):
        """``(lls, dof)`` cold-walker cap-cell statistic for the cap gate.

        Two sources, picked by :meth:`_cap_cells_resolvable`:

        **residual** -- ``-1/2<r|r>`` over the cell's own frequency window,
        the EXACT quantity the per-band gate uses, just on a finer grid. No
        new kernel: the per-band reduction was already a per-bin ll plus a
        cumulative-sum window difference, so the window grid is a parameter
        (:meth:`_window_residual_lls`).

        **source-attributed** -- the sum over the cell's ALIVE COLD sources
        of their own likelihood contribution ``d_h - h_h/2``, which the GB
        kernels already produce per source (``self._sorter_dh`` / ``_hh``,
        mirrored into the sub-state's ``d_h`` / ``h_h``). Used when the cap
        cells are narrower than the domain can resolve (WDM sub-layer
        cells), where NO residual-based per-cell absolute ll exists at all.

        WHY THE ATTRIBUTION IS VALID (the project's verified orthogonality
        ruling, same bilinearity argument as the ``[GB_ORTHO_LL]`` monitor):
        two sources separated by ``|df| * Tobs >> 1`` have ``<h_i|h_j> ~ 0``,
        so likelihood contributions add. Cap cells are tens of microHz =
        hundreds of FD bins apart, so a cell's realized ll change is the sum
        of its own sources' contributions to within cross-terms that are
        ~0. Sources INSIDE one cell are exactly the ones the cap is
        throttling and their (possibly non-orthogonal) joint contribution is
        attributed to that one cell -- which is the intended behaviour, not
        an approximation.

        LIMITATION (documented, not silent): the source statistic sees only
        sources; a cell whose improvement comes from a tempering swap
        importing a better hot-rung configuration registers that change only
        through the resulting cold-chain sources, which is the same thing
        the band gate would see one iteration later.

        Called by :meth:`_cap_stats_local` whenever the cap grid is not the
        band grid (the 9mo / 12mo staggered grid included, where the result
        is not used for gating: caps are off). The residual branch also
        runs the ``GB_CAP_LL_CHECK`` diagnostic (:meth:`_cap_ll_check`).

        Args:
            model: The engine model (``analysis_container_arr`` is read).
            new_state (GFState): The propose's output state.
            band_lls (np.ndarray): Per-band cold residual lnL, for the
                tiling check.

        Returns:
            tuple: ``(lls, dof)`` -- ``(nwalkers, num_cap_cells)`` statistic
            and the per-cell window size (zeros on the source branch).
        """
        if self._cap_cells_resolvable(model.analysis_container_arr):
            # the PARTITION windows (centres rule): see _cap_cell_source_lls
            lls, dof = self._window_residual_lls(
                model.analysis_container_arr, self.cap_edges, cover=False
            )
            self._cap_ll_check(lls, band_lls)
            return lls, dof
        return self._cap_cell_source_lls(new_state), np.zeros(
            self.num_cap_cells
        )

    def _cap_cell_source_lls(self, new_state):
        """``(nwalkers, num_cap_cells)`` sum of ``d_h - h_h/2`` per cap cell.

        The source-attributed branch of :meth:`_cap_cell_lls`: each alive
        cold-chain source's own likelihood contribution (the sub-state's
        ``d_h`` / ``h_h``, non-finite values folded to 0), filed by f0 into
        its covering cap cells (both cells in overlap mode). Zeros when the
        sub-state carries no ``d_h`` / ``h_h``.

        Args:
            new_state (GFState): The propose's output state.

        Returns:
            np.ndarray: float ``(nwalkers, num_cap_cells)``.
        """
        sub = new_state.sub_states[self.branch_name]
        branch = self._work_branch(new_state)
        # cold row of the module ladder = the joint solution
        coords = _to_numpy(branch.coords[0])           # (nw, nleaves, ndim)
        inds = _to_numpy(branch.inds[0]).astype(bool)  # (nw, nleaves)
        d_h = _to_numpy(getattr(sub, "d_h", None))
        h_h = _to_numpy(getattr(sub, "h_h", None))
        out = np.zeros((coords.shape[0], self.num_cap_cells))
        if d_h is None or h_h is None:
            return out
        contrib = np.nan_to_num(d_h - 0.5 * h_h, nan=0.0,
                                posinf=0.0, neginf=0.0)
        f0_hz = coords[..., 1] / 1e3
        be = _to_numpy(self.band_edges)
        band = np.clip(np.searchsorted(be, f0_hz, side="right") - 1,
                       0, self.num_bands - 1)
        # Overlap mode: a source in an overlap zone is attributed to BOTH
        # covering cells -- the same multi-membership convention as the
        # occupancy census, so the cap-increment demand signal sees every
        # source the cell actually polices. (Documented choice: the
        # residual-window branch of _cap_cell_lls deliberately keeps the
        # PARTITION windows -- widened windows would double-count residual
        # bins and break the per-band tiling identity.)
        cell, nb, has_nb = self._np_cap_members(f0_hz, band, be)
        for w in range(coords.shape[0]):
            m = inds[w]
            if not m.any():
                continue
            np.add.at(out[w], cell[w][m], contrib[w][m])
            if nb is not None:
                m2 = m & has_nb[w]
                if m2.any():
                    np.add.at(out[w], nb[w][m2], contrib[w][m2])
        return out

    def _cold_occupancy(self, band_counts, new_state):
        """Cold-chain per-unit occupancy for the ``require_occupancy`` test.

        On the band grid this is ``band_counts[0]``; on a cell grid the cold
        sources are re-filed by f0 into their (multi-membership) cap cells.
        Used by :meth:`_update_band_leaf_caps` (leaf caps armed only).

        Args:
            band_counts (np.ndarray): ``(ntemps, nwalkers, num_bands)``
                alive-source census.
            new_state (GFState): The propose's output state.

        Returns:
            np.ndarray: int ``(nwalkers, num_bands)`` or
            ``(nwalkers, num_cap_cells)``.
        """
        if self._cap_is_band_grid:
            return _to_numpy(band_counts[0])  # (nwalkers, num_bands)
        branch = self._work_branch(new_state)
        coords = _to_numpy(branch.coords[0])
        inds = _to_numpy(branch.inds[0]).astype(bool)
        be = _to_numpy(self.band_edges)
        f0_hz = coords[..., 1] / 1e3
        band = np.clip(np.searchsorted(be, f0_hz, side="right") - 1,
                       0, self.num_bands - 1)
        # Overlap mode: multi-membership occupancy, matching the census the
        # cap gates enforce with.
        cell, nb, has_nb = self._np_cap_members(f0_hz, band, be)
        out = np.zeros((coords.shape[0], self.num_cap_cells), dtype=int)
        for w in range(coords.shape[0]):
            m = inds[w]
            if m.any():
                np.add.at(out[w], cell[w][m], 1)
                if nb is not None:
                    m2 = m & has_nb[w]
                    if m2.any():
                        np.add.at(out[w], nb[w][m2], 1)
        return out

    def _log_cap_increments(self, new_state, band_counts, inc, cap, iters,
                            best, cur_max, occ_w, max_cells=24, max_src=8):
        """Log, for every cell whose cap is about to rise, what drove it.

        One ``[GB_CAP_INC <move>]`` line per cell: the cell index and its
        edges (mHz), the cap before -> after, the per-cold-walker occupancy
        the gate USED (``gate_occ``, None outside the improvement gate),
        an independent RECOUNT of the same census from the state as it
        stands, the patience counter, the running best / current max cell
        lnL, and the cold sources inside the cell per walker as
        ``f0[mHz]/col0`` (col 0 is the first sampling column: distance in
        the 9-column basis). ``gate_occ != recount`` on a line is the
        smoking gun for the census question; the source lists say which
        binaries are asking for room.

        Diagnostic only -- reads the state, mutates nothing. Volume is
        bounded (``max_cells`` cells per call, ``max_src`` sources per
        walker); increments run 2-6 cells per iteration in production.
        Called by :meth:`_update_band_leaf_caps` under ``GB_CAP_INC_DIAG``
        (default 1) when cells increment (leaf caps armed only).

        Args:
            new_state (GFState): The propose's output state.
            band_counts (np.ndarray): Alive-source census (unused here).
            inc (np.ndarray): Indices of the incrementing cells.
            cap (np.ndarray): Cap per cell before the increment.
            iters (np.ndarray): Patience counter per cell.
            best (np.ndarray): Running best cell lnL.
            cur_max (np.ndarray): Current max-over-walkers cell lnL.
            occ_w (np.ndarray or None): Per-walker occupancy the gate used.
            max_cells (int, optional): Cells detailed per call. Default 24.
            max_src (int, optional): Sources listed per walker. Default 8.
        """
        branch = self._work_branch(new_state)
        coords = _to_numpy(branch.coords[0])
        inds = _to_numpy(branch.inds[0]).astype(bool)
        be = _to_numpy(self.band_edges)
        f0_hz = coords[..., 1] / 1e3
        band = np.clip(np.searchsorted(be, f0_hz, side="right") - 1,
                       0, self.num_bands - 1)
        if self._cap_is_band_grid:
            cell, edges = band, be
        else:
            cell, _nb, _has_nb = self._np_cap_members(f0_hz, band, be)
            edges = _to_numpy(self.cap_edges)
        nw = coords.shape[0]
        occ_w = None if occ_w is None else np.asarray(occ_w)
        logger.info(
            f"[GB_CAP_INC {self.name}] {len(inc)} cell(s) incrementing; "
            f"branch coords {tuple(branch.coords.shape)}, cold census over "
            f"{nw} walker(s), grid={'band' if self._cap_is_band_grid else 'cap cells'}"
        )
        for k in inc[:max_cells]:
            k = int(k)
            lo = float(edges[k]) * 1e3
            hi = float(edges[k + 1]) * 1e3 if k + 1 < len(edges) else float("nan")
            recount = [int(((cell[w] == k) & inds[w]).sum()) for w in range(nw)]
            gate = None if occ_w is None else [int(v) for v in occ_w[:, k]]
            parts = []
            for w in range(nw):
                m = (cell[w] == k) & inds[w]
                if not m.any():
                    continue
                rows = coords[w][m]
                order = np.argsort(rows[:, 1])[:max_src]
                parts.append(
                    f"w{w}: "
                    + " ".join(f"{rows[i, 1]:.5f}/{rows[i, 0]:.3g}" for i in order)
                    + (" ..." if int(m.sum()) > max_src else "")
                )
            logger.info(
                f"[GB_CAP_INC {self.name}] cell {k} [{lo:.4f},{hi:.4f}) mHz "
                f"cap {int(cap[k])}->{int(cap[k]) + 1} gate_occ={gate} "
                f"recount={recount} iters={int(iters[k])} "
                f"best={float(best[k]):.2f} cur_max={float(cur_max[k]):.2f} | "
                + (" | ".join(parts) if parts else "NO cold sources in cell")
            )
        if len(inc) > max_cells:
            logger.info(
                f"[GB_CAP_INC {self.name}] ... {len(inc) - max_cells} more "
                "cell(s) not detailed (max_cells)")

    def _survivor_pool_mask(self, alive_now, picked):
        """Which picked rows may enter the end-of-unit in-model pool.

        USER RULING 2026-08-26 (reverses the 2026-08-13 at-cap exclusion):
        alive GBs in the sampler get their in-model moves every round —
        an at-cap cell is exactly where a mis-seated source needs polish,
        and the cap gate's source-attributed statistic reads the d_h/h_h
        that only this polish captures. Excluding at-cap cells starved
        that statistic to zero and froze the cap ramp (the highf-grid
        probe deadlock: at-cap → no pool → no capture → statistic 0 → no
        evidence → cap never increments → still at-cap).

        ``GB_INMODEL_POOL_AT_CAP=0`` restores the 2026-08-13 exclusion
        (only below-cap cells' survivors pool), with the live-state /
        unit-open-snapshot precedence unchanged. At the default (1; unset
        in the 9mo / 12mo launchers) this returns ``alive_now`` unchanged.
        Called by :meth:`_run_band_unit` when it pools each RJ pick round's
        survivors (both pooling paths).

        Args:
            alive_now (xp.ndarray): Bool per picked row, alive after the RJ
                step.
            picked (dict): The pick-round row dict (``ids``, ``temp_inds``,
                ``walker_inds``, ``cap_inds`` and the optional neighbour
                keys).

        Returns:
            xp.ndarray: Bool per picked row, True when it joins the pool.
        """
        if os.environ.get("GB_INMODEL_POOL_AT_CAP", "1") == "1":
            return alive_now
        _lcs = getattr(self, "_live_cap_state", None)
        if _lcs is not None:
            _counts_pre, _cap_arr = _lcs
            # Overlap mode: at-cap = ANY covering cell at cap.
            return alive_now & ~self._row_at_cap(
                _counts_pre, _cap_arr,
                picked["temp_inds"], picked["walker_inds"],
                picked["cap_inds"],
                picked.get("cap_nb_inds"),
                picked.get("cap_has_nb"),
            )
        _at_cap_m = getattr(self, "_rj_at_cap_mask", None)
        if _at_cap_m is not None:
            return alive_now & ~_at_cap_m[picked["ids"]]
        return alive_now

    # TODO check: keep/remove/document -- diagnostic; only the residual branch of _cap_cell_lls, and it returns at once on a staggered grid
    def _cap_ll_check(self, cell_lls, band_lls) -> None:
        """[GB_CAP_LL_CHECK] does the cap grid partition the band ll? (default OFF)

        The user's "check the LL diff in those new sub-band widths" made
        concrete and free of new kernels: sum each band's cap-cell residual
        lls and compare against the band's own residual ll. A faithful
        refinement telescopes exactly (the per-bin cumulative sum is the
        same, only the difference points move); a discrepancy means the cap
        windows do not tile their band -- e.g. the WDM boundary layer that
        adjacent windows SHARE by construction, which this reports rather
        than hides. ``GB_CAP_LL_CHECK_TOL`` (default 1e-6) sets the warning
        threshold. The 9mo / 12mo launchers export ``GB_CAP_LL_CHECK=1``,
        but their grid is staggered, so the check only logs that it was
        skipped (and only when the residual branch is taken).
        """
        if os.environ.get("GB_CAP_LL_CHECK", "0") != "1":
            return
        if self.cap_stagger:
            # Staggered cells straddle band seams by design, so the owned-K
            # sum is NOT expected to tile the band ll -- the check would
            # fire on every boundary cell with cross-band occupants.
            logger.info(
                "[GB_CAP_LL_CHECK %s] skipped: cap grid is STAGGERED "
                "(cells straddle band seams; the per-band tiling identity "
                "does not hold).", self.name,
            )
            return
        summed = cell_lls.reshape(
            cell_lls.shape[0], self.num_bands, self.cap_divisor
        ).sum(axis=2)
        diff = np.abs(summed - band_lls)
        tol = float(os.environ.get("GB_CAP_LL_CHECK_TOL", "1e-6"))
        scale = np.maximum(np.abs(band_lls), 1.0)
        rel = diff / scale
        k = int(np.argmax(rel))
        w, b = np.unravel_index(k, rel.shape)
        logger.info(
            "[GB_CAP_LL_CHECK %s] sum over %d cap cells vs band ll: max abs "
            "diff %.3e (rel %.3e) at walker %d band %d (cells %d-%d); mean "
            "abs %.3e.",
            self.name, self.cap_divisor, float(diff.max()), float(rel[w, b]),
            int(w), int(b), *self._cap_cells_of_band(int(b)),
            float(diff.mean()),
        )
        if float(rel[w, b]) > tol:
            logger.warning(
                "[GB_CAP_LL_CHECK %s] the cap-cell windows do not tile band "
                "%d: sum of cells %.6e vs band %.6e (rel %.3e > tol %.3e). "
                "The per-cell cap gate is reading a different likelihood "
                "than the per-band one.",
                self.name, int(b), float(summed[w, b]), float(band_lls[w, b]),
                float(rel[w, b]), tol,
            )

    # TODO check: keep/remove/document -- only with GB_LEAF_CAP_ALL_WALKERS=1 (default 0, unset in launchers) and leaf caps on
    def _cap_all_walkers_converged(self, lls, occ_w, thresh, tol):
        """Per-cell mask: has EVERY engaged cold walker plateaued here?

        The aggregate gate in :meth:`_update_band_leaf_caps` runs one
        patience clock per cell on ``lls.max(axis=0)``. This runs the
        SAME criterion once per walker on that walker's own series, and
        reports the cells where no engaged walker is still improving.

        Per walker ``w`` and cell ``c``, mirroring the aggregate exactly:

        * engagement: ``|lls[w, c] - prev[w, c]| > tol`` latches ``seen``
          (first update: engaged where the walker holds a source);
        * improvement: ``lls[w, c] > best[w, c] + thresh`` resets the clock
          and raises ``best``;
        * patience accrues only while engaged AND occupied for that
          walker, so a walker whose source died stops the clock rather
          than ratcheting it.

        A cell is returned True when at least one walker has engaged and
        NO engaged walker is still inside its patience window. Walkers
        that never engaged are ignored -- they have no plateau to post,
        and demanding one would freeze the cell permanently.

        All state is per-instance and in-memory (see the call site); the
        arrays reshape themselves if the walker or cell count changes,
        which is what a resume or a walker rescale looks like from here.
        """
        lls = np.asarray(lls)
        occ_w = np.asarray(occ_w)
        shape = lls.shape
        best = getattr(self, "_cap_best_w", None)
        if best is None or best.shape != shape:
            best = np.full(shape, -np.inf)
            self._cap_iters_w = np.zeros(shape, dtype=int)
            self._cap_seen_w = np.zeros(shape, dtype=bool)
            self._cap_prev_w = None
        self._cap_best_w = best
        iters_w, seen_w = self._cap_iters_w, self._cap_seen_w

        prev = getattr(self, "_cap_prev_w", None)
        occ_any_w = occ_w > 0
        if prev is None or prev.shape != shape:
            changed = occ_any_w.copy()
        else:
            both = np.isfinite(prev) & np.isfinite(lls)
            # -inf minus -inf is nan and numpy warns eagerly even though
            # ``both`` masks it out; an empty cell is exactly that case
            # every iteration, so silence it rather than spam the run log.
            with np.errstate(invalid="ignore"):
                changed = np.where(
                    both, np.abs(lls - prev) > tol,
                    np.isfinite(lls) != np.isfinite(prev),
                )
        self._cap_prev_w = np.array(lls, copy=True)
        seen_w |= changed

        improved_w = lls > (best + thresh)
        np.maximum(best, lls, out=best)
        iters_w[improved_w] = 0
        iters_w[~improved_w & seen_w & occ_any_w] += 1

        blocking = (seen_w & (iters_w < self.leaf_cap_min_iters)).any(axis=0)
        return seen_w.any(axis=0) & ~blocking

    def _update_band_leaf_caps(self, model, new_state, band_counts, *,
                               precomputed=None) -> None:
        """Advance the progressive leaf caps (once per iteration).

        Runs at the very end of ``propose`` (after the final
        ``check_ll_inject`` rebuild, so the parent residual reflects the
        accepted state). Bands increment independently; nothing waits on
        other bands. On increment the iteration counter and running best
        reset, so the next level must re-converge on its own evidence.
        Every cold walker's per-band ll is stored in
        ``band_info['band_cold_ll']`` each step, whichever gate runs, so
        any criterion can be replayed on the trace post hoc.

        DEFAULT gate (``leaf_cap_ll_improve``, on since 2026-08-12): a
        band's cap increments once its cold-chain MAX ll has failed to
        improve on the stored best by ``leaf_cap_ndim / 2`` (D/2 = 4.0
        for GBs -- the logL a genuinely new D-parameter source has to
        buy) for ``leaf_cap_min_iters`` CONSECUTIVE iterations; any
        qualifying improvement zeroes the counter.

        Legacy gate (``leaf_cap_ll_improve=False``): the cap increments
        when ALL of:

        1. ``band_cap_iters[b] >= leaf_cap_min_iters`` at the current cap;
        2. every cold walker's band residual ll sits within
           ``leaf_cap_ll_nsigma * sqrt(N_b / 2)`` of the running best
           (``N_b`` = real dof in the band -- for a whitened residual
           ``-1/2<r|r>`` fluctuates with sigma ~ sqrt(N_b/2), so this is the
           "converged up to statistical change" test);
        3. (optional, ``leaf_cap_require_occupancy``) at least one cold
           walker actually holds ``cap[b]`` leaves in the band -- an
           exhausted band with free headroom keeps its cap.

        With ``leaf_cap_iter_only`` the gate is ONLY test 1 (a fixed
        annealing schedule): the lnL-plateau and occupancy tests are
        skipped; the ``cap < nleaves_max`` guard and the log-line format
        are unchanged.

        OVERLAP MODE (cap_overlap_frac > 0) -- the minimal consistent
        treatment, documented choice 2026-08-23: the per-cell increment
        machinery itself is UNCHANGED (same counters, same gates, one cap
        per stored cell). What changes is only what already changed
        elsewhere: the demand signals. The source-attributed cell ll and
        the ``require_occupancy`` census both run on MULTI-MEMBERSHIP
        (a source in an overlap zone feeds both covering cells' signals,
        because both cells police it), while the residual-window cell ll
        keeps the PARTITION windows (widened windows would double-count
        residual bins and break the band-tiling identity the
        [GB_CAP_LL_CHECK] audit relies on).

        ``precomputed`` (multi-rank fan-out only) supplies the
        :meth:`_cap_stats_local` dict the head assembled from the rank
        blocks; ``None`` -- single process -- computes it here, which is
        exactly what this method has always done inline.

        Every call site is gated on armed caps (``_band_leaf_cap`` set) and
        the designated ``leaf_cap_update`` move, so the 9mo / 12mo runs
        (``GB_LEAF_CAP_START`` empty) never reach it; there the orchestrated
        head stashes the valve statistic from the shipped ``cap_stats``
        instead. Besides the cap arrays it writes ``band_cold_ll`` /
        ``cap_cell_cold_ll`` and the valve stash (``_stage_band_lls``,
        ``_stage_band_gain``, stamped with ``num_proposals``). Env knobs
        read here (code defaults): ``GB_LEAF_CAP_REQUIRE_IMPROVEMENT`` (0),
        ``GB_LEAF_CAP_ENGAGE_TOL`` (0.1), ``GB_LEAF_CAP_ALL_WALKERS`` (0),
        ``GB_CAP_CELL_MAX`` (0), ``GB_SEARCH_CAP_HEADROOM`` (0) and
        ``GB_CAP_INC_DIAG`` (1).

        Args:
            model: The engine model.
            new_state (GFState): The propose's output state; its GB
                ``band_info`` is updated IN PLACE.
            band_counts (np.ndarray): ``(ntemps, nwalkers, num_bands)``
                alive-source census.
            precomputed (dict, optional): The assembled
                :meth:`_cap_stats_local` dict (fan-out). Default None.
        """
        bi = new_state.sub_states[self.branch_name].band_info
        cap, iters, best = self._cap_state_arrays(bi)
        # The residual-dependent statistics: computed here in single
        # process (``precomputed=None``, identical to what this method
        # always computed inline), or supplied by the head under the
        # multi-rank fan-out with the per-rank walker blocks already
        # concatenated back to the N-walker arrays.
        stats = (self._cap_stats_local(model, new_state)
                 if precomputed is None else precomputed)
        band_dof = stats.get("band_dof")
        if band_dof is not None:
            self._band_dof = band_dof
        band_lls = stats["band_lls"]
        is_cells = stats["is_cells"]
        lls, dof = stats["lls"], stats["dof"]

        # The per-band residual lls are stored EVERY step regardless of
        # which grid drives the caps: they are the monitor's series and the
        # auditable trace.
        if ("band_cold_ll" in bi
                and bi["band_cold_ll"].shape == band_lls.shape):
            bi["band_cold_ll"][:] = band_lls
        # STASH for the per-(walker, band) RJ shutoff valve, which runs
        # immediately after this gate and needs the SAME per-band cold lnL.
        # Handing it over here rather than letting it re-derive the
        # statistic keeps one residual pass per iteration and guarantees
        # the two features can never disagree about what this iteration's
        # lnL was. Stamped so a stale stash (this gate skipped) is
        # detectable rather than silently replayed. The valve judges the
        # GAIN formed from it (user ruling 2026-10-10); this gate keeps
        # ``band_lls``.
        self._stage_band_lls = np.array(band_lls, copy=True)
        _gain = stats.get("band_gain")
        self._stage_band_gain = (None if _gain is None
                                 else np.array(_gain, dtype=float, copy=True))
        self._stage_band_lls_stamp = int(getattr(self, "num_proposals", 0))
        # Cell grids: the gate below never touches the band-level running
        # best, so track it here (no-op on the band grid, where the gate
        # owns it). User ask 2026-09-02.
        self._track_band_best_ll(bi, band_lls)

        if is_cells:
            if ("cap_cell_cold_ll" in bi
                    and bi["cap_cell_cold_ll"].shape == lls.shape):
                bi["cap_cell_cold_ll"][:] = lls
            if (self._cap_is_band_grid and "band_cold_ll" in bi
                    and bi["band_cold_ll"].shape == lls.shape):
                # divisor 1: cells == bands and there is no cap_cell_cold_ll
                # storage -- record WHAT THE GATE READ in band_cold_ll
                # (overwriting the residual-window series written above,
                # which is empty/degenerate on sub-layer band grids).
                bi["band_cold_ll"][:] = lls
        # THE WALKER-AXIS COLLAPSE, and the one place it is skipped.
        # Shared caps reduce the (nwalkers, ncells) statistic to one series
        # per cell; per-walker caps keep it, and every term below is
        # elementwise either way, so the whole gate is shape-polymorphic
        # from here on. ``_pw`` is read once so the two layouts cannot
        # disagree mid-gate.
        _pw = self._cap_per_walker
        if _pw and np.shape(lls)[0] != np.shape(cap)[0]:
            # ROW ALIGNMENT IS NOW LOAD-BEARING. The shared cap reduced
            # this statistic with ``max(axis=0)``, which is indifferent to
            # how many rows arrive and in what order -- a duplicated or
            # missing walker changed nothing. Per-walker caps index
            # ``cap[w, c]`` against ``lls[w, c]`` POSITIONALLY, so a row
            # count that disagrees with the cap table means the gate would
            # score walker w on some other walker's series, in range and
            # without raising.
            #
            # The realistic source is the multi-rank merge, which
            # concatenates each compute rank's block on the walker axis.
            # That is exactly N rows only while ``layout.block_of``
            # PARTITIONS the walker axis. A layout where several ranks
            # share a walker block (GPUs > walkers) would deliver N x R
            # rows, and this is where that has to stop.
            #
            # SCOPE, honestly: this checks the row COUNT, not the row
            # ORDER. A merge that returned N rows permuted would still
            # mis-gate silently. The count is what the shared-block layout
            # actually breaks; ordering is guaranteed upstream by the
            # merge iterating ``layout.compute_ranks`` over contiguous
            # ascending blocks, and there is no cheap invariant to assert
            # here that would add to it.
            raise RuntimeError(
                f"{self.name}: the cap gate received "
                f"{np.shape(lls)[0]} walker rows of the cell statistic but "
                f"the per-walker cap table has {np.shape(cap)[0]} walkers. "
                "With GB_LEAF_CAP_PER_WALKER the two are matched row by "
                "row, so this would gate a walker against another "
                "walker's evidence. If the rank layout now has several "
                "compute ranks sharing one walker block, the cap-stats "
                "merge must reduce over ONE rank per block rather than "
                "concatenate every compute rank's reply."
            )
        cur_max = lls if _pw else lls.max(axis=0)
        _occ_max = None
        _occ_w = None   # per-cold-walker census the gate used (diag below)

        if self.leaf_cap_ll_improve:
            # Coarse likelihood-based gate: a band's cap holds while the
            # cold chain keeps finding a max that beats the stored best by
            # at least D/2 -- the log-likelihood a genuinely new source of
            # D parameters has to buy to be worth admitting. Once no such
            # improvement appears for ``leaf_cap_min_iters`` consecutive
            # iterations, the band has stopped paying for its current
            # allowance and the cap increments.
            #
            # Deliberately MAX-only: it asks "is the best walker still
            # finding better fits", not "have all walkers converged
            # together" (the older nsigma test below).
            #
            # TODO(leaf-cap-min-ll): consider the MIN over cold walkers too.
            # Max-only cannot tell a band where every walker is climbing
            # from one where a single walker carries the band while the
            # rest are stuck -- the second case is a mixing problem the cap
            # will happily paper over by incrementing on schedule.
            # GHOST-INCREMENT GUARD (user ruling 2026-08-16): the patience
            # counter only runs for a cell whose max ll has improved AT
            # LEAST ONCE, mirroring ``changed_once`` in the PSD max-logL
            # search (``psdmove.py::run_move_max_likelihood``), which will
            # not count a plateau iteration until the chain has moved at
            # all.
            #
            # WHY. An EMPTY cell can never improve -- there is no source in
            # it to find a better fit for -- so under the bare counter it
            # accrued patience every iteration and promoted itself on a
            # fixed clock alongside cells doing real work. Measured on the
            # 3-month run: of ~820 empty cells only 1-16 improved per
            # iteration (0.1-2%), against 22-26% of OCCUPIED cells, and 920
            # of 1,232 cells incremented in lockstep at iteration 10. That
            # made the cap a wall-clock ratchet: protection strongest early
            # when the model is empty and needs none, weakest late when it
            # is full and confusion is worst -- backwards. Freezing the
            # never-improved cells leaves the cap where it belongs until
            # something is actually found there.
            #
            # The flag is deliberately in-memory only (a restart re-earns
            # it, pausing a cell's ramp until it shows an improvement --
            # the conservative direction), matching the band-shutoff
            # streak bookkeeping in ``_update_band_shutoff``.
            thresh = 0.5 * float(self.leaf_cap_ndim)
            improved = cur_max > (best + thresh)
            # OPT-IN (user ruling 2026-08-16): hold at GB_CAP_DIVISOR=8 with
            # the guard OFF for now. The guard and a finer cell grid are
            # COUPLED -- freezing empty cells at cap 1 while the cell is
            # still 135 FD bins wide would re-impose the 24.5% structural
            # exclusion the census measured. Default 0 reproduces today's
            # ratchet exactly; flip to 1 in the same change as K.
            if os.environ.get("GB_LEAF_CAP_REQUIRE_IMPROVEMENT", "0") != "1":
                best[:] = np.maximum(best, cur_max)
                iters[improved] = 0
                iters[~improved] += 1
                converged = iters >= self.leaf_cap_min_iters
                self._cap_ll_improved_once = None
                _skip_guard = True
            else:
                _skip_guard = False
            _seen = getattr(self, "_cap_ll_improved_once", None)
            if _seen is None or _seen.shape != improved.shape:
                _seen = np.zeros(improved.shape, dtype=bool)
            # ENGAGEMENT (user spec 2026-08-26, supersedes the D/2
            # first-improvement guard): a ONE-SHOT latch per cell. The
            # >GB_LEAF_CAP_ENGAGE_TOL (default 0.1) change test exists
            # only to detect the very BEGINNING of a cell's activity — a
            # source landing there — and a source already present at the
            # first update counts ("if a source is added that counts",
            # from the very start). Once the latch is set it is sticky:
            # later >tol changes do NOTHING (no re-engage, no reset —
            # the `_seen |= changed` below is a no-op for engaged
            # cells), only the D/2 HOLD test drives the clock from then
            # on (improvement >= D/2 resets patience: cap held; a full
            # patience window without one: increment). The latch also
            # survives cap increments — a cell never re-earns
            # engagement. An EMPTY cell's flat statistic never engages,
            # preserving the ghost-increment guard's purpose without
            # demanding the D/2 jump that a cell seated near-converged
            # at birth can never post (the frozen highf-grid probe).
            # Latch and baseline stay in-memory only (a restart
            # re-baselines; an occupied cell re-engages on the first
            # post-restart update).
            if not _skip_guard:
                _tol = float(os.environ.get("GB_LEAF_CAP_ENGAGE_TOL", "0.1"))
                _occ_w = _to_numpy(
                    self._cold_occupancy(band_counts, new_state)
                )
                # PER-WALKER: no reduction. ``_occ_max`` keeps its name
                # (it is the occupancy the gate scores against) but is the
                # full (nwalkers, ncells) array, so engagement and the
                # occupancy-at-cap term below both run per walker.
                _occ_max = _occ_w if _pw else _occ_w.max(axis=0)
                _occ_any = _occ_max > 0
                _prev = getattr(self, "_cap_ll_prev_stat", None)
                if _prev is None or _prev.shape != cur_max.shape:
                    changed = _occ_any.copy()
                else:
                    _both = np.isfinite(_prev) & np.isfinite(cur_max)
                    changed = np.where(
                        _both, np.abs(cur_max - _prev) > _tol,
                        np.isfinite(cur_max) != np.isfinite(_prev),
                    )
                self._cap_ll_prev_stat = np.array(cur_max, copy=True)
                _seen |= changed
                self._cap_ll_improved_once = _seen
                best[:] = np.maximum(best, cur_max)
                iters[improved] = 0
                # Patience accrues only while the cell is OCCUPIED on the
                # cold chain: a cell whose occupants died goes quiet
                # (clock holds) instead of ratcheting its cap on a
                # schedule.
                iters[~improved & _seen & _occ_any] += 1
                converged = iters >= self.leaf_cap_min_iters
                # OCCUPANCY-AT-CAP increment condition (user-approved
                # 2026-08-26): a cap only rises when its allowance is
                # actually USED -- some cold walker holds >= cap leaves in
                # the cell. Without this, any engaged converged cell
                # ratchets +1 every min_iters forever (the late-run
                # runaway: in production, cells whose source converged
                # early would reach nleaves_max long before the run ends).
                # Armed cells only (cap >= 1; -1 = disarmed sentinel).
                #
                # MAX over walkers is DELIBERATE here and must stay (user
                # ruling 2026-09-19, asked and answered). It reads as the
                # same "one walker speaks for all" shape as the lnL test
                # below, but it is not: this is a DEMAND signal, not a
                # readiness one. Walkers are expected to disagree about how
                # many sources a cell holds once the fit approaches the true
                # count, and most of all in crowded cells -- that is the
                # posterior, not a pathology. A single walker pressed
                # against its allowance is exactly the evidence that the
                # cell needs more room, whether or not the others agree, so
                # taking the max is the correct reduction. Do not "fix" this
                # to min/all; the readiness question is the lnL gate's job
                # and is handled by GB_LEAF_CAP_ALL_WALKERS below.
                converged &= (cap >= 1) & (_occ_max >= cap)
                # ALL-WALKERS CONVERGENCE (user ruling 2026-09-19,
                # GB_LEAF_CAP_ALL_WALKERS=1, default OFF). The test above
                # runs on ``cur_max = lls.max(axis=0)`` -- ONE series that
                # tracks whichever walker is on top. Because it compares a
                # running best over TIME it is level-invariant, so a
                # constant offset between walkers does not blind it; what
                # it cannot see is a LAGGARD still climbing while the
                # leader sits flat. The cap it then opens applies to every
                # walker, including the ones that were not done. This is
                # the standing TODO(leaf-cap-min-ll) above, in the form
                # the user specified: require each walker to satisfy the
                # convergence criterion in its OWN series before the cell
                # is allowed to ramp.
                #
                # Composed with ``&=`` so it can only ever TIGHTEN the
                # gate -- a bug here delays a cap, never opens one early.
                #
                # Only ENGAGED walkers can block: a walker that has never
                # had a source in this cell has no plateau to post, and
                # requiring one would freeze the cell forever (its
                # per-walker clock would sit at 0 and never reach
                # min_iters). ``sw.any()`` keeps the cell ramping once at
                # least one walker has engaged, exactly as the aggregate
                # latch does.
                #
                # State is IN-MEMORY ONLY, matching _cap_ll_improved_once
                # and the engage baseline: a restart re-earns every
                # walker's plateau, which holds caps LONGER -- the
                # conservative direction. Nothing is added to the store,
                # so this changes no on-disk layout and no resume.
                if os.environ.get("GB_LEAF_CAP_ALL_WALKERS", "0") == "1":
                    if _pw:
                        # SUBSUMED (2026-09-22). This flag's whole job was
                        # to make a SHARED cap wait for every walker's own
                        # plateau. Per-walker caps do not share, so there
                        # is nothing left for it to tighten -- and its
                        # reduction (``.any(axis=0)`` over walkers) would
                        # silently broadcast one walker's readiness across
                        # the walker axis it no longer collapses. Honored
                        # as a no-op, loudly and once, so an existing
                        # runbook that still exports it does not quietly
                        # change meaning.
                        # getattr, not attribute access: the move is
                        # deepcopied and rebuilt across resumes, and a
                        # once-only log latch must never be the thing that
                        # raises inside the cap gate.
                        if not getattr(
                                self, "_cap_pw_warned_all_walkers", False):
                            self._cap_pw_warned_all_walkers = True
                            logger.warning(
                                "[GB_CAP_PW %s] GB_LEAF_CAP_ALL_WALKERS=1 is "
                                "IGNORED while GB_LEAF_CAP_PER_WALKER=1: the "
                                "per-walker caps already run one plateau "
                                "clock per walker, which is what that flag "
                                "approximated on a shared cap. Remove it "
                                "from the launch environment.", self.name,
                            )
                    else:
                        converged &= self._cap_all_walkers_converged(
                            lls, _occ_w, thresh, _tol)
        elif self.leaf_cap_iter_only:
            best[:] = np.maximum(best, cur_max)
            iters += 1
            # Iteration-only mode (see ctor): a fixed schedule -- every band
            # increments after ``leaf_cap_min_iters`` iterations at its
            # current cap, regardless of lnL plateau or occupancy.
            converged = iters >= self.leaf_cap_min_iters
        else:
            best[:] = np.maximum(best, cur_max)
            iters += 1
            tol = self.leaf_cap_ll_nsigma * np.sqrt(np.maximum(dof, 0) / 2.0)
            # PER-WALKER: the spread test is per walker against its own
            # running best, and the occupancy test against its own cap --
            # the same two reductions dropped from the default gate above.
            converged = (iters >= self.leaf_cap_min_iters) & (
                (best - (lls if _pw else lls.min(axis=0))) <= tol
            )
            if self.leaf_cap_require_occupancy:
                cold_counts = _to_numpy(
                    self._cold_occupancy(band_counts, new_state))
                converged &= (
                    cold_counts if _pw else cold_counts.max(axis=0)
                ) >= cap
        # THE PER-CELL CEILING IS THE FULL BRANCH ``nleaves_max``, NOT
        # ``nleaves_max / K`` (user intent 2026-08-15: caps SMALLER locally,
        # but the band-level TOTAL allowance never TIGHTER than today). A
        # band's total allowance therefore GROWS from ``cap`` to ``K * cap``
        # once its cells are all at the same level -- removing the
        # band-total throttle, which is the first-run watch (leaf growth /
        # memory), not a regression. Dividing the ceiling down would cap a
        # band below what it can hold today and is explicitly not what was
        # asked for.
        nleaves_max = self._work_branch(new_state).shape[2]
        # Per-cell ceiling: nleaves_max by default; GB_CAP_CELL_MAX (>0)
        # lowers it -- belt against any residual ratchet (no physical cap
        # cell needs anywhere near the branch-wide leaf budget).
        _cell_max = int(os.environ.get("GB_CAP_CELL_MAX", "0") or 0)
        _ceiling = nleaves_max if _cell_max <= 0 else min(
            nleaves_max, _cell_max)
        converged &= cap < _ceiling

        _unit = "cap cells" if not self._cap_is_band_grid else "bands"
        if np.any(converged):
            _cap_pre = np.array(cap, copy=True) if _pw else None
            _iters_pre = np.array(iters, copy=True) if _pw else None
            _best_pre = np.array(best, copy=True) if _pw else None
            if not _pw:
                inc = np.where(converged)[0]
                # Per-cell increment diagnostic (user request 2026-09-22):
                # the store cannot say which sources drive a cap rise, and
                # on the 6mo snapshot-19 store the occupancy-at-cap
                # condition could not be reproduced for 52 of 54 increments
                # under any census. Runs BEFORE the counters are mutated so
                # it reports the state the gate actually judged.
                # GB_CAP_INC_DIAG=0 silences it.
                #
                # SHARED-CAP ONLY, and that guard is load-bearing rather
                # than tidy: this diagnostic takes ``inc`` as a CELL index
                # vector, but under per-walker caps ``converged`` is
                # (nwalkers, ncells) and ``np.where(converged)[0]`` is the
                # WALKER axis -- in range, never raising, and reporting
                # walker indices as cells. The per-walker path has its own
                # (walker, cell) diagnostic below, which is strictly more
                # informative anyway.
                if os.environ.get("GB_CAP_INC_DIAG", "1") == "1":
                    try:
                        self._log_cap_increments(
                            new_state, band_counts, inc, cap, iters, best,
                            cur_max, _occ_w)
                    except Exception as exc:  # diag must never break the gate
                        logger.warning(
                            f"{self.name}: [GB_CAP_INC] diagnostic failed: "
                            f"{exc!r}")
            cap[converged] += 1
            iters[converged] = 0
            best[converged] = -np.inf
            if _pw:
                # (walker, cell) pairs, not cells: the increment is a
                # per-walker event now and a cell-only count would hide
                # exactly the divergence this mode exists to produce.
                self._log_per_walker_increments(
                    converged, cap, _cap_pre, _iters_pre, _best_pre,
                    cur_max, _occ_max)
            else:
                inc = np.where(converged)[0]
                # The per-walker clocks follow the aggregate one: the next
                # allowance must be re-earned by every engaged walker.
                _iw = getattr(self, "_cap_iters_w", None)
                if _iw is not None and _iw.shape[-1] == converged.shape[0]:
                    _iw[:, converged] = 0
                    self._cap_best_w[:, converged] = -np.inf
                logger.info(
                    f"{self.name}: leaf cap incremented for {len(inc)} "
                    f"{_unit} {_compact_index_ranges(inc)} -> caps "
                    f"{int(cap[inc].min())}-{int(cap[inc].max())}."
                )
        self._mirror_band_leaf_cap(bi)
        if _pw:
            self._log_per_walker_cap_spread(cap)
        # Publish the RAMP-PENDING count for the search-stage convergence
        # veto (recipe.RJRecipeStep.stopping_function reads it off the
        # move): cells actively counting toward a REAL increment -- armed,
        # mid patience window, allowance in use, below ceiling. Evaluated
        # on the POST-increment state, so a cell that just incremented
        # (iters reset to 0) is not pending.
        # PENDING = engaged & occupied-at-cap & below ceiling — NOT
        # "iters > 0" (2026-08-26 aligned-probe regression: a cell whose
        # clock keeps RESETTING on genuine improvements is the LEAST
        # converged cell of all, yet its iters read 0 at the stage check
        # and the quiescence veto waved the handoff through). An engaged
        # at-cap cell is mid-ramp whether it is improving (clock resets)
        # or stagnating (counting to increment); it stops pending when an
        # increment leaves it below-cap or it hits the ceiling.
        _seen_pub = getattr(self, "_cap_ll_improved_once", None)
        if (
            _occ_max is not None
            and _seen_pub is not None
            and _seen_pub.shape == np.shape(cap)
        ):
            # PER-WALKER: every term is already (nwalkers, ncells), so this
            # counts (walker, cell) pairs still mid-ramp. That is the right
            # generalization for the stage veto, which only asks "is
            # anything still ramping"; a cell-only count would hide a
            # single laggard walker still climbing.
            self._cap_ramp_pending = int(np.sum(
                (cap >= 1) & _seen_pub & (_occ_max >= cap)
                & (cap < _ceiling)
            ))
        else:
            self._cap_ramp_pending = 0
        # The old tail read "at min-iters gate: {(iters < min_iters).sum()}",
        # which is TAUTOLOGICAL -- it is logged after ``iters[converged] = 0``,
        # and every non-converged cell is below the gate by definition, so it
        # printed the cell count every single iteration and carried no
        # information. Report the split that actually explains the ramp:
        # how many cells are frozen because they have never improved (the
        # ghost-increment guard) versus how many are running a live clock.
        _seen = getattr(self, "_cap_ll_improved_once", None)
        if _seen is not None and _seen.shape == iters.shape:
            _frozen = int((~_seen).sum())
            _running = int(_seen.sum())
            # Per-walker the counts are over (walker, cell) pairs, not
            # cells -- say so, or the number reads as a cell count that is
            # nwalkers times too large.
            _u = "(walker, cell) pairs" if _pw else "cells"
            _tail = (f"; {_frozen} never-engaged {_u} (clock frozen), "
                     f"{_running} accruing patience")
        else:
            _tail = ""
        # ``cap.size`` not ``len(cap)``: per-walker the first axis is the
        # walker count, so len() would report "over 4 cap cells" for a
        # 1232-cell grid.
        _n_units = (f"{cap.shape[0]} walkers x {cap.shape[1]}" if _pw
                    else f"{cap.size}")
        logger.info(
            f"{self.name}: leaf caps min/max = {int(cap.min())}/{int(cap.max())}"
            f" over {_n_units} {_unit}{_tail}."
        )

        # CAP-HEADROOM stop gate (user 2026-09-06): before gb_search may
        # advance, every OCCUPIED sub-band must carry >= GB_SEARCH_CAP_HEADROOM
        # free slots (cap - maxocc >= headroom) or sit at the ceiling. The
        # lnL-gated ramp above can leave a converged-at-cap band saturated
        # and -- if it never engaged -- invisible to the ramp-pending veto,
        # so the stage can hand off with sub-bands pinned at their cap. The
        # DEFICIT (published every iteration while armed) drives the stopping
        # veto in recipe.RJRecipeStep; the +1 GRANT fires ONLY when the recipe
        # set the one-shot ``_grant_cap_headroom`` flag -- i.e. the stage is
        # otherwise ready to stop -- so the anti-confusion cap throttle is
        # untouched during active search. GB_SEARCH_CAP_HEADROOM=0 (default)
        # -> deficit 0, no grant: bit-identical.
        _headroom = int(os.environ.get("GB_SEARCH_CAP_HEADROOM", "0") or 0)
        if _headroom > 0:
            _occ_hr = _occ_max
            if _occ_hr is None or np.shape(_occ_hr) != np.shape(cap):
                _occ_hr = _to_numpy(
                    self._cold_occupancy(band_counts, new_state)
                )
                # PER-WALKER: keep the walker axis, so a walker short of
                # headroom in its OWN cell is the one granted the extra
                # slot. Reducing here would broadcast the ensemble-max
                # occupancy against every walker's cap and grant on another
                # walker's crowding -- which is the exact reduction this
                # whole mode removes.
                if not _pw:
                    _occ_hr = _occ_hr.max(axis=0)
            if getattr(self, "_grant_cap_headroom", False):
                _short = _cap_headroom_short_mask(
                    cap, _occ_hr, _ceiling, _headroom)
                if np.any(_short):
                    cap[_short] += 1
                    iters[_short] = 0
                    best[_short] = -np.inf
                    self._mirror_band_leaf_cap(bi)
                    logger.info(
                        f"{self.name}: cap HEADROOM grant (+1) for "
                        f"{int(_short.sum())} occupied {_unit} short of "
                        f"{_headroom} free slots (stage-stop confirmation)."
                    )
                self._grant_cap_headroom = False
            self._cap_headroom_deficit = int(np.sum(
                _cap_headroom_short_mask(cap, _occ_hr, _ceiling, _headroom)
            ))
        else:
            self._cap_headroom_deficit = 0
