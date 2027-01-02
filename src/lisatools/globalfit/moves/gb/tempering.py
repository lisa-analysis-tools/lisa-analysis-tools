"""How temperatures exchange within a frequency band: the vertical swaps of one walker,
the permuted swaps between walkers, and the ladder of each band.
"""

from __future__ import annotations

import functools
import os
import logging
import numpy as np
from scipy.special import gammaln
from ....utils.utility import asnumpy, get_array_module
from .bands import BandScheduler, open_band_range, pack_special_index, unpack_special_index

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .timing import _tmark_end, _tmark_start, _tspan

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def _tempering_open_remainder(start: int, units: int, first_band: int = 1) -> int:
    """Band-index remainder class opened for tempering unit ``start``.

    The tempering grid selects the open bands ``arange(first_band, stop)
    [start::units]`` (:func:`~.gbbands.open_band_range`); those are exactly the bands
    with ``band % units == (start + first_band) % units``. The residual
    open/close for the unit must expose the SAME class, so this mapping
    is the single source of truth. At ``units == 2`` and ``first_band == 1``
    it reproduces the legacy ``bool_remainder = 1 if start == 0 else 0``. Used
    by ``run_tempering`` (permuted swaps; only ``vgb_pe`` runs them in v9,
    since ``GB_RUN_FANCY_TEMPERING=0`` turns them off on the gb moves).

    Args:
        start: Tempering unit index.
        units: Band-unit stride.
        first_band: First open band. Default 1 (the first band is closed).

    Returns:
        int: ``(start + first_band) % units``.
    """
    return (int(start) + int(first_band)) % int(units)


def _resolve_temper_vertical(branch_name, kwarg_value, default=False):
    """Resolve ``temper_vertical`` for a move (kwarg > env > ``default``).

    Mirrors :func:`_resolve_rj_flip_fraction`. ``{BRANCH}_TEMPER_VERTICAL``
    turns on the per-repeat VERTICAL band-temperature swap inside the
    in-model repeat loop (same walker, adjacent temperatures). Default
    ``False`` reproduces today's behavior exactly.

    Vertical swaps are ADDITIVE to -- never a replacement for -- the
    permuted ("fancy") swaps in :meth:`run_tempering` (user ruling
    2026-08-18). That ruling also kept the ladder off the vertical counters;
    since 2026-09-24 ``GBSpecialBase._vertical_adapt_ladder`` adapts the band
    ladder from the vertical census too, because with
    ``{BRANCH}_RUN_FANCY_TEMPERING=0`` (the v9 GB setting) ``run_tempering``
    no longer runs and the ladder would otherwise freeze.

    The v9 launchers export ``GB_TEMPER_VERTICAL=1`` (``VGB_TEMPER_VERTICAL``
    unset, so ``vgb_pe`` stays non-vertical). Called once by the
    :class:`GBSpecialBase` constructor.

    Args:
        branch_name (str): Move branch; names the env knob.
        kwarg_value (bool or str or None): The ``temper_vertical`` kwarg.
        default (bool): Fallback. Default ``False``.

    Returns:
        bool: Whether the vertical swap runs inside the in-model repeats.

    Raises:
        ValueError: On a string other than ``0`` / ``1`` / ``true`` / ``false``.
    """
    value = kwarg_value
    if value is None:
        value = os.environ.get(
            f"{str(branch_name).upper()}_TEMPER_VERTICAL", None
        )
    if value is None:
        return bool(default)
    if isinstance(value, str):
        if value.strip().lower() not in ("0", "1", "true", "false"):
            raise ValueError(
                f"temper_vertical must be 0/1, got {value!r}."
            )
        return value.strip().lower() in ("1", "true")
    return bool(value)


def _resolve_temper_cell_order(branch_name, kwarg_value, default="band"):
    """Resolve ``temper_cell_order`` for a move (kwarg > env > ``default``).

    ``{BRANCH}_TEMPER_CELL_ORDER`` selects how :class:`BandScheduler` orders
    cells into buffer slots: ``"band"`` (sub-band columns contiguous, the
    DEFAULT) or ``"count"`` (historical best-packing).

    ⚠ HARD RULE (user ruling 2026-09-25): "all temperatures in (band,
    walker) move together as a block at all times ... into the current
    computation buffers." Only ``"band"`` can honour that -- under
    ``"count"`` a column's cells are scattered through ``cell_specials``
    and no contiguous staging slice keeps them together, so
    ``BandScheduler.column_atomic`` switches itself off. The default was
    ``"count"`` until 2026-09-25, which made the invariant an opt-in env
    var. The constructor of the moves now takes ``"band"`` as the default
    with vertical swaps and ``"count"`` without them, where nothing needs a
    whole column. ``"count"`` with vertical swaps warns
    (:meth:`GBSpecialBase._warn_if_columns_are_split`). The v9 launchers
    export ``GB_TEMPER_CELL_ORDER=band``.

    Args:
        branch_name (str): Move branch; names the env knob.
        kwarg_value (str or None): The ``temper_cell_order`` kwarg.
        default (str): Fallback. Default ``"band"``.

    Returns:
        str: One of ``BandScheduler.CELL_ORDERS`` (lower-cased).

    Raises:
        ValueError: On a value not in ``BandScheduler.CELL_ORDERS``.
    """
    value = kwarg_value
    if value is None:
        value = os.environ.get(
            f"{str(branch_name).upper()}_TEMPER_CELL_ORDER", None
        )
    if value is None:
        value = default
    value = str(value).strip().lower()
    if value not in BandScheduler.CELL_ORDERS:
        raise ValueError(
            f"temper_cell_order must be one of "
            f"{BandScheduler.CELL_ORDERS}, got {value!r}."
        )
    return value


#: Branches for which :meth:`GBSpecialBase._warn_if_columns_are_split` has warned.
_SPLIT_COLUMNS_REPORTED: set = set()


def _temper_census_hoist_on() -> bool:
    """Whether the tempering occupancy census is hoisted to per-unit.

    ``GB_TEMPER_CENSUS_HOIST`` (default ``"0"`` -- OFF). The per-chunk
    census answers "how many live sources sit in each of THIS chunk's
    ~1200 cells", but it does so by gathering the WHOLE source table
    (``special_band_inds[inds]``, 1e6-1e7 rows) and sorting it
    (``cp.unique(..., return_counts=True)``) -- once per chunk, ~590
    chunks per move. Only the final ``searchsorted`` is chunk-sized.

    Hoisting the gather+sort to once per UNIT is exact. Two facts, both
    verified against the code rather than assumed:

    * ``inds`` -- the alive mask the gather selects on -- is never
      written anywhere inside ``run_tempering``. Births and deaths happen
      in ``run_proposal``/``_run_rj_step``; the only reachable write is
      the copy constructor in ``get_subset``, which writes a fresh
      deep-copied subset object, not the parent's buffer.
    * ``special_band_inds`` IS written inside the loop -- every chunk
      ends in ``flush_cell_labels()``, which relabels the rows of cells
      that swapped. (Note this is stronger than "the table is
      unchanged": when a 3-source cell swaps with an empty one the label
      MULTISET changes, so the counts genuinely move.) It is still safe
      to hoist, because a swap only ever exchanges two temperatures OF
      THE SAME ROW, every row of a chunk belongs to that chunk, and
      chunks slice the grid into DISJOINT cell sets. So a flush can only
      redistribute labels among cells the loop has already finished
      with; the counts for every cell a LATER chunk queries are
      untouched. Packed labels are unique per (temp, walker, band), so
      no relabelled cell can collide with a future chunk's label either.

    Bit-identical: every chunk sees the same ``_occ_now`` it would have
    computed for itself. Guarded at the unit boundary by an
    ``inds.sum()`` invariant check (one reduction per unit).

    Read per call so tests can flip it. The v9 launchers export 1; it acts
    only where ``run_tempering`` runs (``vgb_pe`` in v9).

    Returns:
        bool: True when ``GB_TEMPER_CENSUS_HOIST == "1"``.
    """
    return os.environ.get("GB_TEMPER_CENSUS_HOIST", "0") == "1"


def _temper_batch_perms_on() -> bool:
    """Whether the tempering walker permutations are drawn in one batch.

    ``GB_TEMPER_BATCH_PERMS`` (default ``"0"`` -- OFF). When off,
    ``_tempering_swap_grid`` builds its ``(band, temp)`` walker
    permutations one ``cp.random.permutation`` call at a time in a python
    list comprehension -- ``ntemps * num_bands_tempered`` calls per unit
    (24 * 1230 = 29,520 on the v6 production grid), of which the
    ``[start::units]`` slice immediately discards all but ``1/units``.
    Across a ``units``-pass move that is ~265,680 draws to keep ~29,520:
    the stage is kernel-LAUNCH bound, not sort bound.

    When on, only the KEPT ``(band, temp)`` rows are drawn, as one
    ``(n_rows, nwalkers)`` uniform matrix plus one ``argsort`` -- 1-2
    launches per unit instead of 29,520.

    NOT bit-identical: an argsort of iid uniforms is a uniform random
    permutation (so the swap-grid DISTRIBUTION is exactly preserved), but
    it consumes a different RNG stream than ``cp.random.permutation``, so
    the realized permutations -- and therefore every downstream swap
    decision -- differ draw for draw. Distribution-identical, not
    bit-identical.

    Read per call so tests can flip it. Unset in the v9 launchers (off).

    Returns:
        bool: True when ``GB_TEMPER_BATCH_PERMS == "1"``.
    """
    return os.environ.get("GB_TEMPER_BATCH_PERMS", "0") == "1"


def _temper_compact_rows_on() -> bool:
    """Whether inert grid rows are compacted out before chunking.

    ``GB_TEMPER_COMPACT_ROWS`` (default ``"0"`` -- OFF). A grid ROW is one
    (band, walker-permutation) column of the ladder, and a swap only ever
    exchanges two TEMPERATURES OF THE SAME ROW -- so a row with no source
    at any temperature can never acquire one. ``GB_TEMPER_SKIP_EMPTY``
    already proves exactly this set and uses it to skip slab traffic
    (``_fill_slots``), but NOT to schedule: chunks are still cut from the
    grid in raw order, so a chunk of ~1200 cells holds ~44% live rows and
    still pays a full bind plus all ``ntemps - 1`` rung iterations.

    Compacting the unit's grid to its active rows before the chunk loop
    makes every chunk full of work.

    NOT bit-identical. The per-rung Metropolis draw
    ``cp.random.uniform(size=paccept.shape)`` is sized by the chunk's row
    count, so dropping rows shifts the RNG stream; retained pairs still
    draw iid uniforms, so their decisions are distribution-identical.

    The LADDER, however, is preserved EXACTLY. An inert pair has
    ``paccept == 0.0``, which beats ``log(u)`` unconditionally, so today
    every inert row contributes ``+1`` to BOTH ``band_swaps_accepted``
    and ``band_swaps_proposed`` at EVERY rung -- and that ratio drives
    ``_adapt_band_temps``. Dropping the rows silently would move the
    temperature ladder of every PARTIALLY occupied band. The deterministic
    contribution is added back analytically (``bincount`` of the dropped
    rows' bands, broadcast over all ``ntemps - 1`` rungs).

    Read per call so tests can flip it. The v9 launchers export 1 (acts in
    ``run_tempering``, i.e. ``vgb_pe`` in v9).

    Returns:
        bool: True when ``GB_TEMPER_COMPACT_ROWS == "1"``.
    """
    return os.environ.get("GB_TEMPER_COMPACT_ROWS", "0") == "1"


def _temper_skip_shutoff_bands_on() -> bool:
    """Whether shut-off bands are excluded from the tempering grid.

    ``GB_TEMPER_SKIP_SHUTOFF_BANDS`` (default ``"0"`` -- OFF). USER RULING
    2026-08-28: the high-frequency barren-band shutoff became a FULL
    FREEZE -- "we want to shutoff that band for RJ and fancy swaps until
    it resets". A shut-off band takes no RJ of any kind at any
    temperature (enforced in ``run_proposal``); this knob extends the
    same freeze to the swap machinery, so no cell of a shut-off band is
    built, scored or swapped until the band is revived.

    Cousin of ``GB_TEMPER_COMPACT_ROWS``, NOT a duplicate: compaction
    drops rows that are inert because no temperature holds a source,
    whereas a shut-off band is frozen even when hot chains DO hold
    prior-drawn junk leaves in it -- exactly the case compaction keeps.

    ⚠ LADDER SEMANTICS DIFFER FROM COMPACTION, DELIBERATELY. Inert rows
    are always-accepted, so their counter contribution is deterministic
    and is added back exactly. A shut-off band's rows may hold real
    templates whose swaps would have been scored, so there is no
    contribution to restore: the band simply stops producing swap
    statistics. That leaves its ``accepted/proposed`` ratio at 0 for
    every rung, and ``_adapt_band_temps`` turns an all-equal ratio column
    into ``dSs == 0`` -- i.e. the band's ladder FREEZES while it is shut
    off, which is the intent. ``_adapt_band_temps`` is per-band
    (independent columns), so no other band's ladder is touched.

    Safe only because shutoff is no longer permanent
    (``_band_shutoff_revive`` on a new F-stat epoch, or after
    ``GB_RJ_BAND_SHUTOFF_RESET_ITERS``): a frozen band is released
    periodically. Do not disable revival without reconsidering this.

    Read per call so tests can flip it. The v9 launchers export 1; it acts in
    ``run_tempering`` (``vgb_pe`` in v9, where the barren-band valve is not
    enabled, so nothing is skipped there).

    Returns:
        bool: True when ``GB_TEMPER_SKIP_SHUTOFF_BANDS == "1"``.
    """
    return os.environ.get("GB_TEMPER_SKIP_SHUTOFF_BANDS", "0") == "1"


class _FreePlaces:
    """The free places of the rungs, and their part in the decision of a swap.

    A proposal tries each of the ``L`` places of a rung at most once: a birth
    when it is free, a death when it holds a source. It may leave places out
    (``rj_flip_fraction``), as long as free and taken ones have the same chance.
    With ``n`` sources this keeps the posterior times ``L! / (L - n)!``. A swap
    of ONE band changes ``n`` on both rungs, so its ratio has the factor::

        (L - n_c)! (L - n_h)! / ((L - n_c')! (L - n_h')!)

    and no rung can get more than ``L`` sources. A swap of whole rungs, or of
    sources whose number is fixed, does not have it. Until 2026-12-31 it was
    missing here: a rung with fewer sources than its neighbours held too few,
    and a swap could put more on a rung than it has places. The factor belongs
    to the decision only, never to a likelihood.

    WHEN BIRTHS FOLLOW IN THE SAME PROPOSAL, the free places of a band go along
    with its sources, because they hold the births that are still to be tried.
    A rung that gets ``g`` rows more than it gives then hands over ``g`` of its
    free places in the bands that are not open now, drawn at random
    (:meth:`GBSpecialBase._even_out_the_places`). So every rung keeps its ``L``
    places, and no birth can be one too many. With ``e`` such places on a rung
    there are ``e_c! / (g! (e_c - g)!)`` ways to choose them, and ``(e_h + g)! /
    (g! e_h!)`` for the way back. The ratio of the swap has the quotient, which
    is the factor above when ``n`` is ``L - e`` and the ROWS of a cell are
    counted instead of its sources.

    MANY BANDS SWAP IN ONE STEP, and the factor of each depends on the sources
    that the others have moved. :meth:`accept` decides them as if one after the
    other, in the order of the rows, each with the counts that the ones before
    have left. That is exact, whatever the order, as long as it does not depend
    on the outcome.

    One walker on several ranks: a rank knows the births, deaths and swaps of the
    other ranks only from the next proposal on, so ``n`` lacks them for the length
    of one proposal.

    Host arrays: the tables are small, and :meth:`accept` looks at its own result.

    Args:
        places (int): ``L``, the same for every rung (``nleaves_max``).
        n (np.ndarray): ``(ntemps, nwalkers)``, live sources of the WHOLE rung,
            or ``L - e`` when births follow.
        held (np.ndarray, optional): ``(n_cols, ntemps)``, live sources (or rows)
            per cell of the ladders of one block.
        walker (np.ndarray, optional): ``(n_cols,)``, walker of each ladder.
    """

    def __init__(self, places, n, held=None, walker=None):
        self.n = np.array(n, dtype=np.int64)
        self.n_at_start = self.n.copy()
        self.held, self.walker = held, walker
        #: ln (L - n)! for n = 0 ... L, and infinity for L + 1: no such state
        self._ln_free = _ln_factorial_of_the_free(int(places))

    def accept(self, decide, gain, cold, hot):
        """Decide the swaps of one step, one after the other.

        All are decided at once, with the counts that follow from the decisions
        before, and again until nothing changes. The first row is right after the
        first round, the second one after the second: the end is what a loop over
        the rows gives. It takes two or three rounds, because the factor hardly
        depends on a few sources more or less.

        Args:
            decide (callable): ``ln_factor -> accepted``, for all rows, a new array.
            gain (np.ndarray): ``(n,)``, how many sources the colder rung gains.
            cold (tuple): ``(rung, walkers)`` of the colder side, ``walkers`` ``(n,)``.
            hot (tuple): The same of the hotter side.

        Returns:
            np.ndarray: ``(n,)`` bool. :meth:`move` is to be called afterwards.
        """
        if not gain.any():
            return decide(0.0)
        ln = functools.partial(self._ln_free.take, mode="clip")
        n_cold, n_hot = start_cold, start_hot = self.n[cold], self.n[hot]
        moved_cold = self._moved_before(cold[1])
        moved_hot = moved_cold if hot[1] is cold[1] else self._moved_before(hot[1])
        accepted = None
        while True:
            with np.errstate(invalid="ignore"):     # a full rung among decisions still to change
                ln_factor = ln(n_cold) - ln(n_cold + gain) + ln(n_hot) - ln(n_hot - gain)
            before, accepted = accepted, decide(ln_factor)
            if before is not None and (before == accepted).all():
                return accepted
            moved = accepted * gain
            n_cold = start_cold + moved_cold(moved)
            n_hot = start_hot - moved_hot(moved)

    def _moved_before(self, w):
        """A function: for each row the sum of ``moved`` over the rows before it with its walker."""
        nw = self.n.shape[1]
        if nw == 1:
            return lambda moved: np.cumsum(moved) - moved
        begins = np.append(0, np.cumsum(np.bincount(w, minlength=nw)))
        if (w[1:] >= w[:-1]).all():                 # the ladders of a block are in order
            order, first = slice(None), begins[w]
        else:
            order = np.argsort(w, kind="stable")
            first = begins[w[order]]

        def moved_before(moved):
            total = np.cumsum(moved[order]) - moved[order]
            out = np.empty_like(total)
            out[order] = total - total[first]
            return out
        return moved_before

    def move(self, moved, cold, hot):
        """Count the sources that have gone from the hotter to the colder rung.

        Args:
            moved (np.ndarray): ``(n,)``, the gain of the accepted rows, 0 elsewhere.
            cold, hot (tuple): As in :meth:`accept`.
        """
        for (t, w), sign in ((cold, 1), (hot, -1)):
            self.n[t] += sign * np.bincount(w, moved, self.n.shape[1]).astype(np.int64)


@functools.lru_cache(maxsize=8)
def _ln_factorial_of_the_free(places):
    """``ln (places - n)!`` for ``n = 0 ... places``, then infinity."""
    return np.append(gammaln(places - np.arange(places + 1) + 1.0), np.inf)


def _vert_ladder_pass(L, occupied, scorable, dbeta, log_u, xp, veto=None, places=None):
    """One pass of vertical swaps down every ladder, the hottest pair first.

    The pairs are ``(T-2, T-1), ..., (1, 2), (0, 1)``, each decided with the
    contents that the pair before has left: the order of Eryn's
    ``temperature_swaps`` and of :meth:`GBSpecialBase.run_tempering`. A state
    can come from the hottest rung to the cold chain in one pass, also through
    empty rungs. (Until 2026-12 a sweep took every second pair, and a short
    block never took the others.)

    A swap only relabels cells, so a total travels with its cell and nothing
    is computed anew. In this order the colder rung of a pair always holds what
    it held before the pass. One cell per column is therefore enough to
    remember: the one that has come down so far.

    TWO KINDS OF PAIR ARE NOT PROPOSED, and the pass goes on below them with
    the cell of the colder rung:

    * two empty cells (``empty``). They are the same cell twice: a swap would
      always be accepted and change nothing. They are counted on their own and
      are no tries for the ladder adaptation, by the owner's decision; the
      reason is in :meth:`GBSpecialBase._adapt_band_temps`;
    * a total is not known (``unpriced``, from ``scorable``): the pair is left
      out, not guessed. Nothing gets past such a rung.

    Args:
        L (xp.ndarray): ``(n_cols, ntemps)`` total log-likelihood per cell.
        occupied (xp.ndarray): Same shape, bool: the cell holds a live source.
        scorable (xp.ndarray): Same shape, bool: ``L`` is known.
        dbeta (xp.ndarray): ``(n_cols, ntemps - 1)``, inverse temperature of
            the colder minus that of the hotter rung of each pair.
        log_u (xp.ndarray): Same shape, the log of one uniform per pair.
        xp (module): Array module.
        veto (callable, optional): ``(t_cold, accepted) -> accepted``, called
            once per pair step; may only refuse.
        places (_FreePlaces, optional): The sources per cell and per rung, for a
            branch with births and deaths (NumPy arrays only). Its count per rung
            is carried on; ``held`` is only read.

    Returns:
        tuple: ``came_from``, ``(n_cols, ntemps)`` int64, and the masks
        ``proposed``, ``accepted``, ``unpriced`` and ``empty``,
        ``(n_cols, ntemps - 1)``. The cell labelled rung ``t`` after the pass
        is the one that was rung ``came_from[c, t]``.
    """
    n_cols, nt = L.shape
    came_from = xp.zeros((n_cols, nt), dtype=xp.int64)
    proposed, accepted, unpriced, empty = (
        xp.zeros((n_cols, nt - 1), dtype=bool) for _ in range(4))
    # the cell on the hotter rung of the pair
    cell = xp.full(n_cols, nt - 1, dtype=xp.int64)
    L_h, occ_h, known_h = (a[:, -1] for a in (L, occupied, scorable))
    held_h = None if places is None else places.held[:, -1]
    for c in range(nt - 2, -1, -1):
        real = occ_h | occupied[:, c]
        known = known_h & scorable[:, c]
        prop = real & known
        ratio = dbeta[:, c] * (L_h - L[:, c])
        if places is None:
            acc = prop & (ratio >= log_u[:, c])
        else:
            cold, hot = (c, places.walker), (c + 1, places.walker)
            gain = np.where(prop, held_h - places.held[:, c], 0)
            acc = places.accept(
                lambda ln_factor: prop & (ratio + ln_factor >= log_u[:, c]), gain, cold, hot)
        if veto is not None:
            acc = veto(c, acc)
        if places is not None:
            places.move(np.where(acc, gain, 0), cold, hot)
            held_h = np.where(acc, held_h, places.held[:, c])
        proposed[:, c], accepted[:, c] = prop, acc
        unpriced[:, c], empty[:, c] = real & ~known, ~real
        came_from[:, c + 1] = xp.where(acc, c, cell)
        cell = xp.where(acc, cell, c)
        L_h = xp.where(acc, L_h, L[:, c])
        occ_h = xp.where(acc, occ_h, occupied[:, c])
        known_h = xp.where(acc, known_h, scorable[:, c])
    came_from[:, 0] = cell
    return came_from, proposed, accepted, unpriced, empty


def _vert_all_rungs_on() -> bool:
    """``GB_TEMPER_ALL_RUNGS`` -- the all-rungs vertical swap. DEFAULT OFF.

    Off by default on the spec's own instruction ("Gate the whole thing
    behind an env knob, default OFF"), because both of its silent-corruption
    routes are invisible in aggregate logs. The instrument that catches them
    is ``[GB_CELL_LL]``'s sampled-vs-realized reconciliation: require a
    clean line on a real run before considering this default. The v9
    launchers export ``GB_TEMPER_ALL_RUNGS=1``. The pass down the ladder is
    the same either way; this decides which rungs have a known total
    (:meth:`GBSpecialBase._vertical_block_table`).

    Returns:
        bool: True for ``1`` / ``true`` / ``yes`` / ``on``.
    """
    return os.environ.get("GB_TEMPER_ALL_RUNGS", "0").strip() in (
        "1", "true", "True", "yes", "on")


def _vert_exact_price_on() -> bool:
    """``GB_VERT_EXACT_PRICE`` -- price vertical swaps with EXACT cell totals.

    The vertical swap compares whole-cell likelihoods ``L_free + ll_ref``
    across rungs. ``L_free`` is measured from the slab (exact); ``ll_ref``
    is the sig-het RUNNING value. Inside one rung's MH ratio the sig-het
    anchor offset cancels (two values against the same reference); between
    cells it does not -- and against an exactly measured (cached,
    non-resident) rung it is the entire error. Measured on the 6mo
    replica_pe (job 715, 2026-10-04): end-of-block |sig-het - exact| has a
    block-max p90 of 40-77 nats and a max of 43,000 on the hot rungs, while
    the cold chain lost ~1,400 lnL per walker on every prior-RJ iteration
    and won it back on the F-stat ones -- the signature of swaps carrying
    over-valued hot states down the ladder. With the knob on, every sweep
    (and the all-rungs frozen-row cache) prices the picked rows with an
    exact ``get_add_ll`` through the chunked engine, one batched call per
    sweep; ``ll_ref`` itself, and so every in-rung MH ratio, is untouched.
    DEFAULT OFF until the cluster comparison confirms it (2026-10-04). The
    v9 launchers export ``GB_VERT_EXACT_PRICE=0``.

    Returns:
        bool: True for ``1`` / ``true`` / ``yes`` / ``on``.
    """
    return os.environ.get("GB_VERT_EXACT_PRICE", "0").strip() in (
        "1", "true", "True", "yes", "on")


def _vert_at_refit_on() -> bool:
    """``GB_TEMPER_VERTICAL_AT_REFIT`` -- swap only on refit repeats.

    DEFAULT OFF. With it on, the per-repeat vertical sweep runs only on
    repeats that re-anchored the sig-het references, so the swap and the
    refit land in the SAME repeat (user ruling 2026-09-28: "I just want
    the swap and refit to happen the same iteration"). Order within the
    repeat is unchanged -- sample, then refit, then swap.

    THE REASONING. A cold row that swaps up and down across 25-50
    proposals against references anchored somewhere else can lose proper
    dll tracking: ``ll_ref`` is an add-delta against the reference it was
    built on, and the further a row has walked since, the more the swap
    ratio is comparing two cells through slightly different expansion
    points. Swapping right after every active row has been re-anchored
    removes that drift from the comparison.

    ⚠ ONLY MEANINGFUL WITH SIG-HET ACTIVE. The chunked-het / FD engines
    carry exact references and never refresh, so there are no refit
    repeats and this gate would disable vertical swapping outright. The
    caller must AND it with ``sighet_active``; see the sweep gate.

    ⚠ The refresh condition carries ``move_i + 1 < n_rep``, so the LAST
    repeat of a block never refits and therefore never swaps under this
    knob. A block of ``every`` repeats or fewer has no tick at all; every
    block therefore opens with a sweep of its own, a full pass down the
    ladder. The v9 launchers export ``GB_TEMPER_VERTICAL_AT_REFIT=1`` with
    ``GB_SIGHET_REFRESH_EVERY=25``.

    Returns:
        bool: True for ``1`` / ``true`` / ``yes`` / ``on``.
    """
    return os.environ.get("GB_TEMPER_VERTICAL_AT_REFIT", "0").strip() in (
        "1", "true", "True", "yes", "on")


def _ar_slot_of_rung(carrier_col, ar_slot_col, slots, xp):
    """One authoritative slot per rung: the carrier's, else the map.

    Args:
        carrier_col (xp.ndarray): Carrier block row per rung (``-1`` = none).
        ar_slot_col (xp.ndarray): The all-rung slot map for the same rungs.
        slots (xp.ndarray): Buffer slot of every block row.
        xp (module): Array module.

    Returns:
        xp.ndarray: Slot per rung; ``-1`` where the cell is not in the buffer at all.
    """
    rows = xp.asarray(carrier_col)
    have = rows >= 0
    return xp.where(have, slots[xp.maximum(rows, 0)], xp.asarray(ar_slot_col))


def _ar_rebase_slot_labels(ar, slots, spec_final, get_special, num_bands, xp):
    """``(slots, specials)``: the label EVERY resident rung's slot must claim
    after a block's vertical sweeps -- carriers AND resident non-carriers.

    THE BUG THIS CLOSES (2026-10-04, 6mo replica_pe job 715). The block-end
    slot-map re-base (2026-09-10) re-labelled the buffer's special -> slot
    map and the scheduler from the CARRIER rows only (``slots`` +
    ``spec_final``). That was complete while only picked rows swapped, i.e.
    carriers. With all rungs in play (2026-09-26) a pass also swaps a carrier
    with a RESIDENT NON-CARRIER cell (a cell whose pick this round was a
    rejected birth, an empty dead-row cell, an unpicked occupied cell):
    the sorter re-labels both cells, the carrier's slot was re-based, the
    non-carrier's was not. Afterwards two slots claim the carrier's new
    label and none claims the non-carrier's, so the next RJ round on this
    residency resolves picks through ``get_index`` (searchsorted over a
    duplicated map) into the WRONG slab: hot births were scored on, and
    written into, a cold cell's slab. The ledger then credits slab changes
    the parent never sees (per-propose drift -1,400..-1,900 per walker on
    prior-RJ iterations, tiny on deaths-only ones) and the cold chain's
    later moves are scored against a corrupted residual.

    ``ar`` is the block's all-rung state ``(cols, carrier, occupied, cached,
    scorable, frozen, ar_slot, bare)`` AFTER its sweeps (``carrier`` / ``ar_slot``
    permute with every accepted swap, so ``(ci, t)`` names the cell now
    labelled rung ``t``). The slot of each resident rung comes from
    :func:`_ar_slot_of_rung` (the carrier row's slot, else the map); its
    label is ``get_special(t, w, b)``. The carrier entries are merged with
    ``(slots, spec_final)`` and must AGREE where both name a slot -- a
    disagreement means the table and the rows diverged, and is refused.

    Args:
        ar (tuple): The block's all-rung state (see above).
        slots (xp.ndarray): Carrier rows' buffer slots.
        spec_final (xp.ndarray): Carrier rows' final labels.
        get_special (callable): ``(t, w, b) -> label`` (the sorter's packer).
        num_bands (int): Number of sub-bands (to split column ids).
        xp (module): Array module.

    Returns:
        tuple[xp.ndarray, xp.ndarray]: ``(slots, specials)``, one entry per
        distinct slot, sorted by slot.

    Raises:
        RuntimeError: When two entries name one slot with different labels.
    """
    cols, carrier, _occ, _cached, _scor, _frozen, ar_slot, _bare = ar
    slots = xp.asarray(slots)
    spec_final = xp.asarray(spec_final)
    n_cols, ntemps = int(carrier.shape[0]), int(carrier.shape[1])
    if n_cols == 0:
        return slots, spec_final
    s_rung = _ar_slot_of_rung(carrier, ar_slot, slots, xp)
    t_grid = xp.broadcast_to(xp.arange(ntemps)[None, :], (n_cols, ntemps))
    w_grid = xp.broadcast_to((xp.asarray(cols) // int(num_bands))[:, None],
                             (n_cols, ntemps))
    b_grid = xp.broadcast_to((xp.asarray(cols) % int(num_bands))[:, None],
                             (n_cols, ntemps))
    res = s_rung >= 0
    s_tab = s_rung[res].astype(slots.dtype)
    sp_tab = xp.asarray(get_special(t_grid[res], w_grid[res], b_grid[res]))
    s_all = xp.concatenate([slots, s_tab])
    sp_all = xp.concatenate([spec_final.astype(sp_tab.dtype), sp_tab])
    order = xp.argsort(s_all, kind="stable")
    s_sorted, sp_sorted = s_all[order], sp_all[order]
    first = xp.ones(int(s_sorted.shape[0]), dtype=bool)
    first[1:] = s_sorted[1:] != s_sorted[:-1]
    # every entry must carry the label of the FIRST entry for its slot
    grp = xp.cumsum(first) - 1
    if not bool(xp.all(sp_sorted == sp_sorted[first][grp])):
        raise RuntimeError(
            "vertical sweep: the all-rung table and the block rows disagree "
            "on a slot's final label; refusing to re-base the slot maps.")
    return s_sorted[first], sp_sorted[first]


def _assert_active_slot_labels_unique(scheduler, name, xp):
    """Raise if two ACTIVE scheduler slots claim one cell label.

    Every active slot holds a distinct cell, and a cell label packs
    ``(temp, walker, band)``, so a duplicate is always a stale slot map --
    exactly the state that routes later picks into the wrong slab (see
    :func:`_ar_rebase_slot_labels`). Checked once per block after the
    re-base; a few thousand labels.

    Args:
        scheduler (BandScheduler or None): No-op when None or lacking
            ``active_slot_specials``.
        name (str): Move name for the message.
        xp (module): Array module.

    Raises:
        AssertionError: On a duplicated active label.
    """
    if scheduler is None or not hasattr(scheduler, "active_slot_specials"):
        return
    act = xp.asarray(scheduler.active_slot_specials)
    n = int(act.shape[0])
    if n and int(xp.unique(act).shape[0]) != n:
        raise AssertionError(
            f"{name}: after the vertical sweep {n - int(xp.unique(act).shape[0])} "
            "active buffer slot(s) share a cell label with another slot -- the "
            "slot -> cell map is stale, and the next pick would read the wrong "
            "slab.")


def _ar_move_cell_ll(st, slot_new, slot_old, bare, labels, booked, brought, xp):
    """Let every label keep its opening values through a pass; what each label is credited now.

    ``_cell_ll_finalize`` credits ``ll_change_log[spec] = led0 + (lls - ll0)``
    per open slot: what the LABEL was credited when its cell came into the
    buffer, plus the change of its total since then, the jumps of the swaps
    included. So the opening values (``ll0``, ``led0``) stay with the label, and
    the slot whose cell now carries that label takes them over. The count of
    repeats travels with the cell, so its opening value ``rep0`` stays in the slot.
    Every piece of this has been wrong before, and each showed up as a drift
    between the credited and the recomputed likelihood (``[GB_ORTHO_LL]``): a
    slot that was not touched (2026-09-28), a label that moved without its
    opening values (finding A, 2026-09-28), a partner without a slot whose
    opening value counted as unknown (2026-12-30).

    A rung without a slot is empty (:func:`_vert_all_rung_cached` leaves out
    all others), so its opening value is known: the total of the empty cell,
    and what the label is credited now. The other way round, a label that is
    left without a slot is worth the empty cell from now on. No later step
    would credit that, so the value returned here is final for it.

    A label with a slot is credited the jump as well: the total that the steps of
    the new cell add up to, minus the total that the label opened with.
    ``_cell_ll_finalize`` replaces this by the measured change, but compares the
    two first (``[GB_CELL_LL]``). Until January 2027 the jump was missing there, and
    every cell with an accepted swap gave a warning.

    Args:
        st (dict): The cell-ll state, edited in place.
        slot_new (xp.ndarray): ``(K,)`` slot of the cell that has got each
            label, ``-1`` for an empty cell without a slot.
        slot_old (xp.ndarray): ``(K,)`` slot of the cell that had it.
        bare (xp.ndarray): ``(K,)`` total of the empty cell in each column.
        labels (xp.ndarray): ``(K,)`` the labels.
        booked (xp.ndarray): ``(K,)`` ``ll_change_log`` of each label before
            the pass.
        brought (xp.ndarray): ``(K,)`` ``ll_change_log`` of the label that the
            new cell had before the pass.
        xp (module): Array module.

    Returns:
        xp.ndarray: ``(K,)`` the new ``ll_change_log`` of each label.
    """
    had, has = slot_old >= 0, slot_new >= 0
    opened = {key: xp.where(had, st[key][slot_old], other)
              for key, other in (("ll0", bare), ("led0", booked))}
    # what the cell is worth by its own steps, in the terms of the label it had
    worth = xp.where(has, st["ll0"][slot_new] + (brought - st["led0"][slot_new]), bare)
    st["spec"][slot_new[has]] = labels[has]
    for key, value in opened.items():
        st[key][slot_new[has]] = value[has]
    return opened["led0"] + (worth - opened["ll0"])


def _vert_all_rung_cached(cols, carrier, occupied, slots, num_bands, nwalkers,
                          buffer_obj, scheduler, xp):
    """``(cached, scorable, ar_slot, bare)``: the totals of the rungs without a picked row.

    USER RULING 2026-09-27: "all of the rungs should perform vertical
    tempering swaps everywhere that happens. The likelihood for non-active
    rows does not change so it does not need to persist, just needs one
    compute."

    That is the whole design. Between ``remove_sources_from_band_buffer``
    and the write-back, a cell with no picked row is NOT TOUCHED -- only
    picked sources move -- so its whole-cell likelihood is a BLOCK
    CONSTANT, and one value per block prices it for every repeat:

    * a cell with a buffer slot is measured, all of them in one
      ``band_likelihoods`` call, a pure read of the slabs as they stand;
    * an EMPTY cell without a slot is worth ``bare``, the likelihood of the
      window without any source of its own. That number is the same for every
      rung of a (walker, band); the buffer notes it when it fills a slot
      (:meth:`SubBandBuffer.measure_bare_slabs`, with the reason). Such cells
      are the rule in the in-model moves, which stage only cells with a
      source. Until 2026-12-30 they had no total, and nothing could pass an
      empty rung there.

    STILL WITHOUT A TOTAL, hence left out of the swaps and counted, never
    guessed: an occupied cell without a slot, and an empty one that has a place
    of its own in the unit's list (it waits for a slot or has given it back;
    with a new label its turn would go to another cell). Neither exists while
    whole columns are staged, i.e. with ``GB_TEMPER_CELL_ORDER=band`` and a
    buffer that holds at least one column.

    ⚠ THE SLOT LABELS COME FROM THE ``scheduler``, NOT THE BUFFER.
    ``slot_specials`` / ``slot_active`` are :class:`BandScheduler`
    properties; ``SubBandBuffer`` has never had either, and reading them there
    switched this function off for a whole run (2026-09-27). The slot INDEX
    space is shared between the two objects.

    When the measurement fails, only the picked rows swap in this block and a
    warning says so.

    Args:
        cols (xp.ndarray): ``(n_cols,)`` column ids (``walker * num_bands + band``).
        carrier (xp.ndarray): ``(n_cols, ntemps)`` block row per rung (``-1`` = none).
        occupied (xp.ndarray): ``(n_cols, ntemps)`` bool.
        slots (xp.ndarray): Buffer slot of every block row.
        num_bands (int): Number of sub-bands.
        nwalkers (int): Walkers (for the packing of the labels).
        buffer_obj (SubBandBuffer): Source of the likelihoods.
        scheduler (BandScheduler): Source of the slot labels.
        xp (module): Array module.

    Returns:
        tuple[xp.ndarray, xp.ndarray, xp.ndarray, xp.ndarray]: ``cached``
        ``(n_cols, ntemps)`` float64, ``scorable`` bool and ``ar_slot`` int64 of
        the same shape (the slot of each rung, ``-1`` = none), and ``bare``
        ``(n_cols,)``, NaN where the buffer has not noted it.
    """
    live = carrier >= 0
    n_cols, ntemps = carrier.shape
    try:
        # pack_special_index, NOT a re-derivation: it is the function
        # the sorter itself labels slots with, so the lookup cannot
        # drift from the labels it is matching against.
        want = pack_special_index(
            xp.arange(ntemps, dtype=xp.int64)[None, :],
            (cols // int(num_bands)).astype(xp.int64)[:, None],
            (cols % int(num_bands)).astype(xp.int64)[:, None],
            int(nwalkers)).astype(xp.int64)
        labels = xp.asarray(scheduler.slot_specials).astype(xp.int64)
        order = xp.argsort(labels)
        pos = xp.searchsorted(labels[order], want, side="left")
        slot = order[xp.minimum(pos, int(labels.shape[0]) - 1)]
        resident = (labels[slot] == want) & scheduler.slot_active[slot]
        cached = xp.zeros((n_cols, ntemps), dtype=xp.float64)
        need = resident & ~live
        if bool(need.any()):
            cached[need] = xp.asarray(buffer_obj.band_likelihoods(
                source_only=True, slots=slot[need])).astype(xp.float64)
        # any row of a column will do, they all sit on the same window
        bare = xp.full(n_cols, xp.nan)
        if buffer_obj.bare_ll is not None:
            bare = buffer_obj.bare_ll[slots[carrier.max(axis=1)]]
        absent = (~resident & ~live & ~occupied & ~scheduler.knows(want)
                  & xp.isfinite(bare)[:, None])
        cached = xp.where(absent, bare[:, None], cached)
        return (cached, live | resident | absent,
                xp.where(resident, slot, -1), bare)
    except Exception as exc:   # noqa: BLE001 -- never break a block on this
        # Loud on the first hit, then every 1000th: a run with this in every
        # block once wrote 4,532 identical lines.
        hits = _vert_all_rung_cached._failures = getattr(
            _vert_all_rung_cached, "_failures", 0) + 1
        if hits == 1 or hits % 1000 == 0:
            logger.warning(
                "[GB_VERT] all-rung measurement unavailable (%r) [hit %d]; only "
                "the picked rows swap in this block. THIS IS A DEFECT, not a "
                "tuning state: with GB_TEMPER_ALL_RUNGS=1 every rung is supposed "
                "to take part.", exc, hits)
    return (xp.zeros((n_cols, ntemps), dtype=xp.float64), live.copy(),
            xp.full((n_cols, ntemps), -1, dtype=xp.int64),
            xp.full(n_cols, xp.nan))


def _sources_in(q, labels, counts, xp):
    """Live sources of the cells ``q``, from the sorted ``labels`` and their ``counts``."""
    if int(labels.shape[0]) == 0:
        return xp.zeros(q.shape, dtype=xp.int64)
    j = xp.clip(xp.searchsorted(labels, q), 0, int(labels.shape[0]) - 1)
    return xp.where(labels[j] == q, counts[j], 0)


def _vert_all_rung_tables(t_i, w_i, b_i, ntemps, nwalkers, num_bands,
                          alive_counts, xp):
    """``(cols, carrier, occupied)`` over EVERY rung of every column.

    Columns are the distinct ``(walker, band)`` of the block's picked
    rows. ``carrier[c, t]`` is the block row index sitting on rung ``t``
    of column ``c``, or ``-1``. ``occupied[c, t]`` says whether that rung
    holds any ALIVE source, picked or not -- it is read from
    ``alive_counts``, a per-packed-special count over the whole sorter,
    so it sees the unpicked sources the block itself cannot.

    ``occupied`` and ``carrier`` are INDEPENDENT: a rung can be occupied
    with no carrier (an alive source that was not picked this round),
    and -- because an RJ subset carries DEAD rows whose band comes from a
    drawn f0 -- a cell can exist in the scheduler while holding nothing
    alive. Only ``carrier`` may be used to decide whether a rung is
    scored live; only ``occupied`` may be used to decide whether a pair
    is a real move. Conflating them is how the empty<->empty hazard gets
    back in.

    Args:
        t_i, w_i, b_i (xp.ndarray): Per-row temperature / walker / band indices.
        ntemps (int): Ladder length.
        nwalkers (int): Walkers (for label packing).
        num_bands (int): Number of sub-bands.
        alive_counts (callable): ``packed labels -> alive-source counts``.
        xp (module): Array module.

    Returns:
        tuple: ``(cols, carrier, occupied)``; ``cols`` ``(n_cols,)``, the
        others ``(n_cols, ntemps)``.
    """
    n = int(t_i.shape[0])
    col_key = (w_i.astype(xp.int64) * int(num_bands)
               + b_i.astype(xp.int64))
    cols, inv = xp.unique(col_key, return_inverse=True)
    n_cols = int(cols.shape[0])
    carrier = xp.full((n_cols, int(ntemps)), -1, dtype=xp.int64)
    carrier[inv, t_i.astype(xp.int64)] = xp.arange(n, dtype=xp.int64)
    w_of = cols // int(num_bands)
    b_of = cols % int(num_bands)
    tt = xp.arange(int(ntemps), dtype=xp.int64)
    # One packer, one convention: never re-derive the packing here.
    spec = pack_special_index(
        xp.broadcast_to(tt[None, :], (n_cols, int(ntemps))),
        xp.broadcast_to(w_of[:, None], (n_cols, int(ntemps))),
        xp.broadcast_to(b_of[:, None], (n_cols, int(ntemps))),
        int(nwalkers),
    )
    return cols, carrier, xp.asarray(alive_counts(spec)) > 0


def _ar_freeze_rows(ar, rows, t_i, w_i, b_i, cell_ll_base, ll_ref,
                    num_bands, xp, name="?"):
    """Move rows from LIVE pricing to the CACHED CONSTANT. Returns #frozen.

    USER RULING 2026-09-27. A converged row stops proposing but keeps
    transporting: "you still swap the converged rows even if they are
    turned off since their likelihood is frozen and just a label switch."
    This records that explicitly -- the rung's total is pinned to what it
    was at the instant it froze, and the sweep prices it from the cache
    from then on.

    ⚠ PRICING FLAG ONLY. The row REMAINS the carrier, so an accepted swap
    still rewrites its ``t_i``/``beta``. Three readers depend on that
    being current for frozen rows: the cold-lnL peak fold at the
    add-back (it selects cold slots with ``t_i == 0``, and a stale label
    would fold a hot slab into the cold peak), and
    ``_converge_gate_mask`` both at the poll and in ``absorb``. Setting
    ``carrier = -1`` here would break all three.

    ⚠ GUARDED, NOT TRUSTED. Only a row that IS its rung's carrier may be
    frozen. A mismatch means the all-rung tables and the block disagree
    about who lives where, and writing a cache entry on that belief would
    price the swap off another row's likelihood -- silently. Those rows
    are skipped and reported.

    Idempotent: a rung already frozen is left alone, so repeated polls
    cost nothing and cannot re-pin a value.

    Args:
        ar (tuple): The block's all-rung state ``(cols, carrier, occupied,
            cached, scorable, frozen, ar_slot, bare)``; ``cached`` / ``frozen`` /
            ``scorable`` are edited in place.
        rows (xp.ndarray): Block rows to freeze.
        t_i, w_i, b_i (xp.ndarray): Per-row temperature / walker / band indices.
        cell_ll_base (xp.ndarray): Per-row cell-ll base.
        ll_ref (xp.ndarray): Per-row running sig-het ``ll_ref``.
        num_bands (int): Number of sub-bands.
        xp (module): Array module.
        name (str): Move name for the warning. Default ``"?"``.

    Returns:
        int: Number of rungs newly frozen.
    """
    cols, carrier, occupied, cached, scorable, frozen, *_ = ar
    rows = xp.asarray(rows)
    if int(rows.shape[0]) == 0:
        return 0
    col_key = (w_i[rows].astype(xp.int64) * int(num_bands)
               + b_i[rows].astype(xp.int64))
    ci = xp.searchsorted(cols, col_key)
    ci = xp.clip(ci, 0, max(int(cols.shape[0]) - 1, 0))
    t = t_i[rows].astype(xp.int64)
    ok = (cols[ci] == col_key) & (carrier[ci, t] == rows)
    if not bool(ok.all()):
        logger.warning(
            "[GB_VERT %s] %d row(s) asked to freeze are not their rung's "
            "carrier (or their column is absent from the all-rung table); "
            "skipped. The tables and the block disagree about who lives "
            "where, and caching on that belief would price a swap off "
            "another row's likelihood.",
            name, int((~ok).sum()))
    fresh = ok & ~frozen[ci, t]
    if not bool(fresh.any()):
        return 0
    _ci, _t, _r = ci[fresh], t[fresh], rows[fresh]
    cached[_ci, _t] = (xp.asarray(cell_ll_base)[_r].astype(xp.float64)
                       + xp.asarray(ll_ref)[_r].astype(xp.float64))
    frozen[_ci, _t] = True
    # Already true for a carrier; set it so the invariant is local to
    # this function rather than inherited from how the row got here.
    scorable[_ci, _t] = True
    return int(fresh.sum())


def _vert_all_rung_L(carrier, cached, cell_ll_base, ll_ref, ci, t, xp,
                     frozen=None):
    """Whole-cell likelihood of rung ``t`` of column ``ci``.

    A rung carrying a picked row is scored LIVE (``cell_ll_base + ll_ref``
    -- it moves as the repeats proceed); any other rung is scored from the
    block-constant
    ``cached`` total. ``cached`` is authoritative only where
    ``carrier < 0``; the two are kept in step by permuting BOTH on an
    accepted swap.

    Args:
        carrier (xp.ndarray): ``(n_cols, ntemps)`` carrier row per rung.
        cached (xp.ndarray): ``(n_cols, ntemps)`` cached totals.
        cell_ll_base (xp.ndarray): Per-row cell-ll base.
        ll_ref (xp.ndarray): Per-row running ``ll_ref``.
        ci (xp.ndarray): Column index per query.
        t (xp.ndarray): Rung per query.
        xp (module): Array module.
        frozen (xp.ndarray, optional): ``(n_cols, ntemps)`` bool; frozen rungs are
            priced from ``cached``.

    Returns:
        xp.ndarray: float64 whole-cell lnL per query.
    """
    c = carrier[ci, t]
    live = c >= 0
    if frozen is not None:
        # A FROZEN row is priced from the cache, not from its live arrays
        # (user ruling 2026-09-27: "you still swap the converged rows even
        # if they are turned off since their likelihood is frozen and just
        # a label switch").
        #
        # Numerically this is a no-op BY CONSTRUCTION: a frozen row is out
        # of ``_half_pre`` so no proposal is ever accepted for it, and its
        # ``ll_ref`` therefore cannot move -- the cache was written from
        # ``cell_ll_base + ll_ref`` at the moment it froze and stays equal
        # to it. What it buys is representational: the sweep stops READING
        # a frozen row's live arrays, which is the prerequisite for
        # evicting frozen rows from the buffer at all (1-yr TODO 7/8), and
        # it makes "frozen rungs still swap" an explicit, tested property
        # rather than an accident of the row still being a carrier.
        live = live & ~frozen[ci, t]
    out = xp.asarray(cached[ci, t]).astype(xp.float64).copy()
    if bool(live.any()):
        cl = c[live]
        out[live] = (xp.asarray(cell_ll_base)[cl].astype(xp.float64)
                     + xp.asarray(ll_ref)[cl].astype(xp.float64))
    return out


class TemperingMixin:
    """Swaps between the temperatures of a band, and its ladder."""

    @staticmethod
    def _make_temper_rng(move):
        """The vertical-swap ``Generator``: ONE derivation, both bodies.

        Three cases, in order, and the ordering is the contract:

        1. ``_rank_rng_seed`` set -- a MULTI-rank compute rank. The head
           ships one derived seed per rank per propose
           (``derive_rank_seed(...) + 1000003 * num_proposals``); unchanged.
        2. ``gf_temper_seed_base`` set -- every other caller: a single-rank
           run through ``_propose_legacy`` AND the orchestrator at one
           compute rank, which stamps ``_rank_rng_seed = None`` precisely so
           it lands HERE. This does NOT reseed per propose the way the rank
           path does: ``_run_in_model_repeats`` builds the Generator only
           when it is still ``None`` and keeps it after that, so it is
           seeded ONCE -- at whichever propose first arms the vertical
           swap -- from ``SeedSequence([base, num_proposals])`` with
           ``num_proposals`` read AT THAT MOMENT, then persists for the
           rest of the run. Parity between the two bodies only needs both
           to take this same path (review N-2); it is not a per-propose
           refresh.
        3. neither -- ``random_seed`` is unset for the run: today's entropy.

        Before fix round 5 the orchestrator always took (1) while the legacy
        body always took (3), so the two bodies drew DIFFERENT vertical-swap
        streams at one rank and the legacy side was not even reproducible
        against itself there.

        Args:
            move (GBSpecialBase): The move (``_rank_rng_seed``,
                ``gf_temper_seed_base`` and ``num_proposals`` are read).

        Returns:
            numpy.random.Generator: The vertical-swap generator.
        """
        seed = getattr(move, "_rank_rng_seed", None)
        if seed is not None:
            return np.random.default_rng(int(seed))
        base = getattr(move, "gf_temper_seed_base", None)
        if base is None:
            return np.random.default_rng()
        return np.random.default_rng(
            np.random.SeedSequence([int(base), int(getattr(move, "num_proposals", 0))])
        )

    def _warn_if_columns_are_split(self) -> None:
        """Say once per branch that vertical swaps run with the cell order ``"count"``.

        A vertical swap needs two temperatures of one ``(walker, band)`` column in the
        buffer, and ``"count"`` scatters them. Nothing else needs a whole column.
        """
        if (
            not getattr(self, "temper_vertical", False) or self.ntemps < 2
            or getattr(self, "temper_cell_order", "count") == "band"
            or self.branch_name in _SPLIT_COLUMNS_REPORTED
        ):
            return
        _SPLIT_COLUMNS_REPORTED.add(self.branch_name)
        logger.warning(
            "[GB_COLUMN] vertical temperature swaps run with the cell order 'count', which "
            "scatters the temperatures of a (walker, band) over the buffer: many swaps find "
            "no partner. Set %s_TEMPER_CELL_ORDER=band.", str(self.branch_name).upper(),
        )

    def _tempering_open_close_mask(self, band_sorter, units, remainder):
        """``extra_bool`` for ``run_tempering``'s cold-chain OPEN/CLOSE pair.

        The historical mask is the unit's BAND RESIDUE CLASS
        (``band_inds % units == remainder``) over the whole sorter. In
        ONE-WALKER REPLICA MODE that is wrong: the per-unit ledger reconciles
        the shared RESIDUAL, never this rank's ``band_sorter``, which stays at
        its session-build values for every band another rank owns. A
        full-width OPEN with that stale sorter would restore a foreign
        source's stale template -- and for a source that DIED on its owner
        this propose, would add it back a second time. The swap grid already
        drops unowned rows (``_unowned_row``), so nothing needs a foreign band
        exposed; narrowing the open/close to the owned range is also where the
        replica tempering saving comes from.

        Outside replica mode ``_owned_band_row_mask`` is ``None`` and this
        returns the plain residue expression, unchanged in dtype and device.
        Reached only by the permuted ("fancy") swaps of :meth:`run_tempering`
        (``vgb_pe`` in the 9mo / 12mo runs; the GB moves run
        ``GB_RUN_FANCY_TEMPERING=0``).

        Args:
            band_sorter (BandSorter): The propose's sorter.
            units (int): Number of parity units (band residue classes).
            remainder (int): The unit's residue.

        Returns:
            xp.ndarray: Bool mask over sorter rows.
        """
        residue = band_sorter.band_inds % units == remainder
        owned = self._owned_band_row_mask(band_sorter.band_inds)
        if owned is None:
            return residue
        return residue & owned

    @staticmethod
    def _vertical_census_new(ntemps):
        """Per-block vertical-swap census (host ints; one log line per block).

        ``rows`` / ``paired`` are what the ``GB_TEMPER_CELL_ORDER`` knob
        moves: a vertical pair needs both cells resident SIMULTANEOUSLY, so
        ``paired/rows`` is the availability the band ordering exists to
        raise (simulated 18.5% -> 94.0% at production scale). Measuring it
        on the real run is the only way to confirm that carries over.

        Built once per in-model block by :meth:`_run_in_model_repeats` when
        vertical swaps are on (``GB_TEMPER_VERTICAL=1`` in the 9mo / 12mo
        runs); the sweeps fill it, :meth:`_vertical_census_flush` folds the
        device counters in, and :meth:`_vertical_ladder_bank` banks the
        per-(band, rung) counts. The sweep adds further keys
        (e.g. ``cap_vetoed``) on the fly.

        Args:
            ntemps (int): Number of rungs.

        Returns:
            dict: Fresh census (host ints, ``(ntemps - 1,)`` int64 arrays,
            ``None`` placeholders for the lazily created device arrays).
        """
        return {
            "sweeps": 0, "rows": 0, "paired": 0,
            "proposed": 0, "accepted": 0,
            # Pairs DROPPED because one side's total is not known (a rung
            # without a picked row when GB_TEMPER_ALL_RUNGS is off; otherwise
            # see _vert_all_rung_cached). Reported, never guessed -- a wrong
            # total is a silently mis-weighted swap.
            "unscorable": 0,
            # Pairs of two EMPTY cells: swapping them changes nothing. Kept
            # apart, so that neither the acceptance per pair nor the ladder
            # adaptation is fed by them.
            "empty_pairs": 0,
            "acc_by_rung": np.zeros(max(int(ntemps) - 1, 1), dtype=np.int64),
            "prop_by_rung": np.zeros(max(int(ntemps) - 1, 1), dtype=np.int64),
            # Device-side per-sweep accumulators (created lazily by the
            # sweep; merged into the host arrays by _vertical_census_flush
            # exactly once, at the block-end log).
            "prop_by_rung_dev": None,
            "acc_by_rung_dev": None,
            # PER-(BAND, RUNG-PAIR) counts, the shape _adapt_band_temps
            # consumes: (num_bands, ntemps - 1), summed over WALKERS (user
            # ruling 2026-09-24 -- "the tuning should be across walkers per
            # band"; the band ladder has no walker axis). These exist so the
            # ladder can be adapted from the VERTICAL swaps when the
            # permuted ones are off -- see _vertical_ladder_counts.
            "prop_by_bandrung_dev": None,
            "acc_by_bandrung_dev": None,
        }

    def _vertical_ladder_bank(self, census) -> None:
        """Bank one block's per-(band, rung) vertical swap counts.

        Accumulated across the whole PROPOSE (reset in
        :meth:`_vertical_ladder_reset`) because ``_adapt_band_temps`` runs
        once per propose and a single block's counts are far too sparse to
        steer a ladder with.

        Called at each block end by :meth:`_run_in_model_repeats`; the banked
        ``_vert_ladder_prop`` / ``_vert_ladder_acc`` arrays (shape
        ``(num_bands, ntemps - 1)``) are read by
        :meth:`_vertical_adapt_ladder` (on the head after the rank replies
        are merged, or in-process on the legacy path).

        Args:
            census (dict): A block census from :meth:`_vertical_census_new`.
        """
        for key, attr in (("prop_by_bandrung_dev", "_vert_ladder_prop"),
                          ("acc_by_bandrung_dev", "_vert_ladder_acc")):
            blk = census.get(key)
            if blk is None:
                continue
            cur = getattr(self, attr, None)
            setattr(self, attr, blk.copy() if cur is None else cur + blk)
        if census.get("wanted") is not None:
            new = census["wanted"].sum(axis=0)
            old = getattr(self, "_vert_ladder_wanted", None)
            self._vert_ladder_wanted = new if old is None else old + new

    @staticmethod
    def _vertical_note_wanted(census, occupied) -> None:
        """Note which pairs of rungs of a new block have something to swap.

        For :meth:`_warn_untried_pairs`. Taken from the block's table when the
        block opens, on purpose not from the sweep: a sweep that leaves out a
        pair, or does not run at all, cannot hide it. The sweep only takes back
        a pair that it found empty on both sides, because the source had gone up
        just before.

        Args:
            census (dict): The block's census. ``wanted`` is set,
                ``(n_cols, ntemps - 1)`` bool.
            occupied (xp.ndarray): ``(n_cols, ntemps)`` bool, the cells that
                take part and hold a source. With ``GB_TEMPER_ALL_RUNGS`` a
                source on either side is enough; without it both sides must be
                picked.
        """
        cold, hot = occupied[:, :-1], occupied[:, 1:]
        census["wanted"] = (cold | hot) if _vert_all_rungs_on() else (cold & hot)

    def _vertical_ladder_reset(self) -> None:
        """Clear the per-propose vertical ladder counts.

        Called at the start of every rank-side propose
        (:meth:`_gb_serve_run_proposal`), by :meth:`_propose_legacy`, and on
        the head after the ladder adaptation of the orchestrated propose.
        Also resets the per-block adaptation cadence counter.
        """
        self._vert_ladder_prop = None
        self._vert_ladder_acc = None
        self._vert_ladder_wanted = None
        # The local per-block adaptation cadence counter rides with them:
        # left running it would make GB_TEMPER_VERT_ADAPT_EVERY count
        # blocks across the whole RUN, so which block inside a propose
        # takes the step would drift with the propose index.
        self._vert_block_i = 0

    def _vertical_adapt_ladder(self, band_temps) -> bool:
        """Adapt the band temperature ladder from the VERTICAL swaps.

        Between walkers: carries counts of accepted swaps (``all``).

        USER REQUEST 2026-09-24, and it closes a hole that
        ``{BRANCH}_RUN_FANCY_TEMPERING=0`` would otherwise open:
        ``_adapt_band_temps`` is called from exactly ONE place --
        ``run_tempering`` -- so turning the permuted swaps off does not
        merely stop those swaps, it FREEZES THE LADDER for the whole run.
        Nothing would have logged that; the ladder would simply stop
        moving. This routes the same adaptation off the vertical rung
        swaps instead, which are still running.

        The statistic is the vertical sweep's own per-``(band, rung-pair)``
        accepted/proposed census, summed over WALKERS ("the tuning should
        be across walkers per band") -- which is both the right pooling
        (the band ladder has no walker axis) and the same
        ``(num_bands, ntemps - 1)`` shape ``run_tempering`` hands over, so
        ``_adapt_band_temps`` is reused verbatim rather than reimplemented.

        A vertical pair and a permuted pair are the same MH question --
        "should these two adjacent rungs of this band exchange?" -- so
        their acceptance ratios drive the ladder the same way. What differs
        is only WHICH pairs get asked, and the vertical sweep asks far more
        of them per propose.

        Returns True when the ladder was adapted (so the caller can log it).

        Callers: the head of the orchestrated propose, on the counts pooled
        over every rank's walkers, whenever the permuted swaps did not
        already adapt this propose (the only GB ladder adaptation in the
        9mo / 12mo runs, which set ``GB_RUN_FANCY_TEMPERING=0``); and
        :meth:`_propose_legacy` under ``{BRANCH}_VERTICAL_ADAPT_LADDER``
        (``auto``: on when the permuted swaps are off and vertical swaps are
        on). Skipped without counts, without a temperature control, or with a
        single rung; warns below 100 pooled proposals.

        Args:
            band_temps (xp.ndarray): The per-band ladder, adapted in place by
                :meth:`_adapt_band_temps`.

        Returns:
            bool: True when the ladder was adapted.
        """
        prop = getattr(self, "_vert_ladder_prop", None)
        acc = getattr(self, "_vert_ladder_acc", None)
        if prop is None or acc is None:
            return False
        if self.temperature_control is None or self.ntemps <= 1:
            return False
        n_prop = int(prop.sum())
        if n_prop <= 0:
            # Nothing was proposed anywhere -- adapting on an all-zero
            # ratio column would drag every rung toward each other for a
            # reason that is an absence of data, not a measurement.
            logger.info(
                "[GB_TEMPER %s] vertical ladder adaptation SKIPPED: no "
                "vertical swap was proposed this propose.", self.name)
            return False
        # SMALL-SAMPLE WARNING, not a behaviour change. Under
        # GB_TEMPER_VERTICAL_AT_REFIT the sweep runs ~refresh_every times
        # less often, so this pooled count drops by roughly that factor.
        # It does not bind at production scale -- 6mo v9 job 655 pooled
        # 21.75 M proposed pairs for rj_warm_search across 2844 blocks,
        # so /25 still leaves ~870 k -- but a short block list or a small
        # test run can land somewhere the ratio is noise, and adapting a
        # ladder on noise is how rungs get dragged together for no
        # measured reason. Say so rather than adapt silently.
        if n_prop < 100:
            logger.warning(
                "[GB_TEMPER %s] vertical ladder adapting on only %d "
                "pooled proposal(s) -- the acceptance ratio is noise at "
                "this count. Expected with GB_TEMPER_VERTICAL_AT_REFIT "
                "on AND a short propose; if it persists, widen the "
                "adaptation window (GB_TEMPER_VERT_ADAPT_EVERY) so more "
                "blocks pool into one adaptation.", self.name, n_prop)
        self._adapt_band_temps(band_temps, acc, prop)
        _r = float(acc.sum()) / max(n_prop, 1)
        logger.info(
            "[GB_TEMPER %s] ladder adapted from VERTICAL swaps "
            "(fancy tempering off): %d proposed / %d accepted (%.1f%%) "
            "over %d band(s) x %d rung pair(s), pooled across walkers.",
            self.name, n_prop, int(acc.sum()), 100.0 * _r,
            int(prop.shape[0]), int(prop.shape[1]),
        )
        return True

    @staticmethod
    def _vertical_census_flush(census) -> None:
        """Merge the device-side rung accumulators into the host census
        arrays (one D2H per block instead of two per sweep). Idempotent.

        Called at each block end by :meth:`_run_in_model_repeats`, before
        the [GB_VERT] census line.

        Args:
            census (dict or None): A block census; ``None`` is a no-op.
        """
        if census is None:
            return
        for key in ("prop_by_rung", "acc_by_rung"):
            dev = census.get(key + "_dev")
            if dev is not None:
                n = len(census[key])
                census[key] += np.asarray(
                    _to_numpy(dev), dtype=np.int64)[:n]
                census[key + "_dev"] = None

    def _ladder_debug_target(self):
        """``(band, walker)`` from ``GB_LADDER_DEBUG_BAND`` / ``_WALKER``.

        Returns ``None`` (disabled) unless ``GB_LADDER_DEBUG_BAND`` is set;
        the walker defaults to 0. Cached so the hot loop pays one dict read.
        Evaluated on every :meth:`_vertical_swap_sweep` call; both knobs are
        unset in the 9mo / 12mo launchers.

        Returns:
            tuple[int, int] or None: ``(band, walker)``, or ``None``.
        """
        c = getattr(self, "_ladder_dbg_target_cache", "unset")
        if c != "unset":
            return c
        b = os.environ.get("GB_LADDER_DEBUG_BAND")
        if not b:
            self._ladder_dbg_target_cache = None
        else:
            w = int(os.environ.get("GB_LADDER_DEBUG_WALKER", "0") or 0)
            self._ladder_dbg_target_cache = (int(b), w)
        return self._ladder_dbg_target_cache

    # TODO check: keep/remove/document -- debug log line; only with GB_LADDER_DEBUG_BAND set (unset by default and in launchers)
    def _ladder_debug_line(self, t_i, w_i, b_i, ll_ref, band, walker):
        """``walker``'s per-temperature cell ll at ``band``, cold(t0)->hot.

        Read off the vertical swap's ``L_with = base + ll_ref`` (the
        per-cell ll WITH its whole model in; the ``ll_ref`` parameter name
        is historical). The store keeps NO per-temp per-walker
        log_like -- ``band_cold_ll`` / ``cap_cell_cold_ll`` are COLD-only
        (per walker) and the band-swap counts are aggregated over walkers
        -- so a stuck walker's VERTICAL ladder is otherwise invisible.
        Returns ``None`` if no row matches. User ask 2026-09-03.
        """
        ti = np.asarray(_to_numpy(t_i)).ravel()
        wi = np.asarray(_to_numpy(w_i)).ravel()
        bi = np.asarray(_to_numpy(b_i)).ravel()
        lr = np.asarray(_to_numpy(ll_ref)).ravel()
        m = (bi == int(band)) & (wi == int(walker))
        if not m.any():
            return None
        tt = ti[m]
        ll = lr[m]
        order = np.argsort(tt)
        parts = " ".join(f"t{int(tt[i])}:{float(ll[i]):+.2f}" for i in order)
        return f"[GB_LADDER band {band} walker {walker}] {parts}"

    def _alive_per_cell(self, band_sorter):
        """The cells with live sources: ``(labels, counts)``, sorted by label."""
        return self.xp.unique(
            band_sorter.special_band_inds[band_sorter.inds], return_counts=True)

    def _free_places(self, band_sorter, alive=None, cols=None):
        """The :class:`_FreePlaces` of all rungs, ``None`` when no source can be born or die.

        ``n`` counts the whole rung: also the sources of bands that are closed,
        shut or in another block, because a birth can take any free place. In a
        block of a move with births (:meth:`_births_follow`) the rows of a cell
        are counted, sources and free places, and ``n`` is what is left of the
        places without the free ones outside the unit.

        Args:
            band_sorter (BandSorter): The propose's sorter.
            alive (tuple, optional): :meth:`_alive_per_cell`, when it is there already.
            cols (xp.ndarray, optional): Ladders of a block, ``walker * num_bands +
                band``. With it ``held`` and ``walker`` are filled.

        Returns:
            _FreePlaces or None: With host arrays.
        """
        if getattr(self, "preserve_leaf_identity", False):
            return None
        xp = self.xp
        nt, nw = int(self.ntemps), int(band_sorter.nwalkers)
        if cols is not None and self._births_follow():
            nb, open_ = int(self.num_bands), self._unit_pairs
            cell = (band_sorter.temp_inds * nw + band_sorter.walker_inds) * nb + band_sorter.band_inds
            rows, free = (xp.bincount(c, minlength=nt * nw * nb).reshape(nt, nw, nb)
                          for c in (cell, cell[~band_sorter.inds]))
            w_col, b_col = cols // nb, cols % nb
            return _FreePlaces(
                band_sorter.nleaves_max,
                band_sorter.nleaves_max - _to_numpy((free * ~open_[None]).sum(axis=-1)),
                _to_numpy(rows[:, w_col, b_col].T), _to_numpy(w_col))
        labels, counts = self._alive_per_cell(band_sorter) if alive is None else alive
        n = np.zeros((nt, nw))
        if int(labels.shape[0]):
            t, w, _ = unpack_special_index(labels, nw)
            n = _to_numpy(xp.bincount(
                t * nw + w, weights=counts.astype(xp.float64), minlength=nt * nw)).reshape(nt, nw)
        held = walker = None
        if cols is not None:
            w_col, b_col = cols // int(self.num_bands), cols % int(self.num_bands)
            held = _to_numpy(_sources_in(pack_special_index(
                xp.arange(nt)[None, :], w_col[:, None], b_col[:, None], nw), labels, counts, xp))
            walker = _to_numpy(w_col)
        return _FreePlaces(band_sorter.nleaves_max, n, held, walker)

    def _births_follow(self):
        """Does this unit still try births after a block of in-model steps?"""
        return (getattr(self, "_unit_pairs", None) is not None and self.is_rj_prop
                and not self.rj_removal_only and not self.rj_replace)

    def _even_out_the_places(self, band_sorter, gained):
        """Give every rung its ``nleaves_max`` places back after the swaps of a block.

        A swap exchanges whole cells: the sources, and the free places with the
        births still to be tried. A rung that has got ``g`` rows more than it has
        given hands over ``g`` free places here, drawn at random, to the rungs of
        the same walker that have fewer. They come from the bands outside the
        unit: there either all births have been tried or none.

        This is exact, with the factor of :class:`_FreePlaces`. The coordinates
        of the free places are independent draws from one distribution, the same
        for all rungs. Until 2026-12-31 the rungs were left with more or fewer
        places, so that later births were too many or too few, and one of them
        could be one too many for the rung.

        TWO SIMPLER WAYS ARE WRONG. If the free places of a swapped cell stay on
        their rung, sources and births that are still to be tried no longer match
        in a cell. The same if places of the open bands are handed over.

        Args:
            band_sorter (BandSorter): The propose's main sorter; the labels of the
                chosen free places are changed in place.
            gained (np.ndarray): ``(ntemps, nwalkers)`` ints, how many rows each
                rung has gained. Every column adds up to zero.
        """
        if not gained.any():
            return
        xp, nt, nw = self.xp, *gained.shape
        w, b = band_sorter.walker_inds, band_sorter.band_inds
        free, u = ~band_sorter.inds & ~self._unit_pairs[w, b], xp.random.rand(int(band_sorter.num_sources))
        rung = band_sorter.temp_inds * nw + w
        n_free = xp.bincount(rung[free], minlength=nt * nw)
        take = xp.asarray(np.maximum(gained, 0).ravel())
        # the ``take`` smallest random numbers of each rung; only few rows are sorted
        for share in ((2 * take + 20) / xp.maximum(n_free, 1), xp.ones(nt * nw)):
            rows = xp.where(free & (take[rung] > 0) & (u < share[rung]))[0]
            rows = rows[xp.lexsort(xp.stack((u[rows], rung[rows])))]
            place = xp.arange(rows.shape[0]) - xp.searchsorted(rung[rows], rung[rows])
            rows = rows[place < take[rung[rows]]]
            if int(rows.shape[0]) == int(gained[gained > 0].sum()):
                break
        rows = rows[xp.argsort(w[rows])]
        to = xp.asarray(np.concatenate(
            [np.arange(nt).repeat(np.maximum(-g, 0)) for g in gained.T]))
        band_sorter.temp_inds[rows] = to
        band_sorter.special_band_inds[rows] = band_sorter.get_special_band_index(to, w[rows], b[rows])

    def _vertical_block_table(self, band_sorter, buffer_obj, scheduler,
                              slots, t_i, w_i, b_i, alive=None):
        """The table of cells that one block's vertical passes work on.

        One row per (walker, band) column of the block's picked rows, one
        entry per rung. Built once per BLOCK, between the removal and the
        write-back of the picked rows, where the total of a cell without a
        picked row is constant. Per-propose caching would be WRONG -- a later
        RJ round can birth or kill in an unpicked cell.

        ``GB_TEMPER_ALL_RUNGS`` (default off; the 9mo / 12mo launchers export 1)
        measures the total of every rung (:func:`_vert_all_rung_cached`).
        Without it a rung without a picked row counts as neither occupied nor
        known, so only picked rows swap.

        Args:
            band_sorter (BandSorter): The propose's sorter.
            buffer_obj (SubBandBuffer): Source of ``band_likelihoods``.
            scheduler (BandScheduler or None): Source of the slot labels.
            slots (xp.ndarray): Buffer slot per row.
            t_i, w_i, b_i (xp.ndarray): Temperature / walker / band per row.
            alive (tuple, optional): :meth:`_alive_per_cell`, when it is there already.

        Returns:
            tuple: ``(cols, carrier, occupied, cached, scorable, frozen,
            ar_slot, bare)``. ``frozen`` starts all-False; rows move into it as
            they converge (:func:`_ar_freeze_rows`). ``bare`` is the total of an
            empty cell of each column.
        """
        xp = self.xp
        shape = (int(self.ntemps), int(self.nwalkers), int(self.num_bands))
        if not _vert_all_rungs_on():
            cols, carrier, _ = _vert_all_rung_tables(
                t_i, w_i, b_i, *shape,
                lambda q: xp.zeros(q.shape, dtype=xp.int64), xp)
            picked = carrier >= 0
            return (cols, carrier, picked, xp.zeros(carrier.shape),
                    picked.copy(), xp.zeros(carrier.shape, dtype=bool),
                    xp.full_like(carrier, -1), xp.full(carrier.shape[0], xp.nan))
        # whole-sorter, so it sees the UNPICKED sources the block cannot
        labels, counts = self._alive_per_cell(band_sorter) if alive is None else alive
        cols, carrier, occupied = _vert_all_rung_tables(
            t_i, w_i, b_i, *shape, lambda q: _sources_in(q, labels, counts, xp), xp)
        cached, scorable, ar_slot, bare = _vert_all_rung_cached(
            cols, carrier, occupied, slots, int(self.num_bands),
            int(band_sorter.nwalkers), buffer_obj, scheduler, xp)
        return (cols, carrier, occupied, cached, scorable,
                xp.zeros(carrier.shape, dtype=bool), ar_slot, bare)

    def _vertical_swap_sweep(self, band_sorter, band_temps, t_i, w_i, b_i,
                             slots, beta, ll_ref, ll_change_log, prop_counts,
                             acc_counts, cell_ll_state, ar, census=None,
                             swap_census=None, cell_ll_base=None, places=None):
        """One vertical pass down every ladder of the block. Accepted count.

        A pass takes ALL pairs of neighbouring rungs, from the hottest to the
        coldest, each with the contents as the pair before has left them (user
        ruling 2026-12-30: "it needs to proceed all the way down the ladder").
        It is decided on the table of the cells' totals
        (:func:`_vert_ladder_pass`), and its result, one permutation of the
        rungs per (walker, band) column, is applied once at the end. A pass so
        costs one relabel of the sorter, not one per pair.

        Pure RELABEL: no buffer is touched and no likelihood is evaluated.
        ``swap_template_slots`` is deliberately NOT
        used -- in ``run_tempering`` it is a SCORING device (permuted walkers
        sit on different slabs, so the swapped ll must be measured), and the
        in-model buffer has no template twin at all (``use_template_arr``
        is True at exactly one call site, inside ``run_tempering``).

        Same walker is what makes the swap free: every buffer fill index map
        addresses the parent ACA by WALKER, never by temperature, so two cells
        of one (walker, band) read a bit-identical data slab and the
        likelihoods after a swap are the ones before it, exchanged. The
        acceptance ratio is the closed form the permuted path computes
        numerically::

            paccept = b1*(L1' - L1) + b2*(L2' - L2)
                    = (b1 - b2) * (L2 - L1)          [L1' = L2, L2' = L1]

        **What ``L`` is (the 2026-09-10 correction).** Every row of the
        block is one picked source ``h`` in one cell. At block open that
        source is taken OUT of its cell slab, so the slab holds the cell's
        SOURCE-FREE residual ``r`` (data minus every OTHER resident of the
        cell), and the repeat loop's ``ll_ref`` is the add-delta of ``h``
        against it::

            ll_ref  = <r|h> - <h|h>/2                     (get_add_ll)

        The likelihood of the cell WITH its whole model in is::

            L_with  = -<r - h | r - h>/2
                    = -<r|r>/2 + <r|h> - <h|h>/2
                    = L_free + ll_ref,     L_free = -<r|r>/2

        ``L_free`` is the slab likelihood measured ONCE per block right
        after the removal (``cell_ll_base``, per row = per slot). It is a
        constant of the block: the slab is never touched between repeats,
        only the tracked coordinates move. INSIDE a cell it cancels --
        ``new_ll - ll_ref = L_with(new) - L_with(ref)`` exactly -- which is
        why the in-model MH ratio is right with the delta alone. BETWEEN
        two cells it does NOT cancel: ``r_hot`` and ``r_cold`` differ by
        the two cells' other residents (and by which source each cell
        picked), so a swap has to compare ``L_with``.

        The 2026-08-18 form used ``ll_ref`` alone. The missing term pushed the
        ratio toward accepting the sparser hot cell INTO the cold chain:
        measured on the 3mo v8 10-walker run (job 467), cold leaves 822 -> 790
        with ZERO RJ deaths, lnL -3,100 in two iterations. ``cell_ll_base`` is
        therefore REQUIRED: a sweep without it cannot form the ratio and raises
        rather than fall back to the delta.

        WHICH RUNGS TAKE PART is decided by ``ar``, the table that
        :meth:`_vertical_block_table` builds when the block opens:
        ``(cols, carrier, occupied, cached, scorable, frozen, ar_slot, bare)``
        (``frozen``: price this rung from the cache; ``ar_slot``: the buffer
        slot of each rung, ``-1`` when not resident; ``bare``: the total of an
        empty cell). With
        ``GB_TEMPER_ALL_RUNGS=1``, as in the 9mo / 12mo launchers, that is every
        rung: one that holds an unpicked source, or none, "still holds a total
        likelihood and should get swapped accordingly" (user), and a cold cell
        whose whole model is net-harmful against the bare slab is evicted
        upward. Without it only the picked rows take part. All per-(column,
        rung) arrays are permuted on accept, together: a flag left behind would
        price the cell that arrives with the total of another one. ``carrier``
        is the single source of truth for which rung is scored live.

        Every ledger keyed by a cell label follows the MODEL: the change log
        and the counts and the rows' own labels and betas. What a label is
        credited in the end is settled by the opening values, which stay with
        the label (:func:`_ar_move_cell_ll`). ``cell_ll_base`` and ``ll_ref`` are
        per ROW and rows keep their slots, so neither moves. The buffer's own
        slot -> special map is re-based once per block by the caller
        (:func:`_ar_rebase_slot_labels`).

        Called by :meth:`_run_in_model_repeats` once per repeat step; under
        ``GB_TEMPER_VERTICAL_AT_REFIT`` with sig-het active when the block opens
        and on the repeats that refresh the reference. Uniforms come from the
        move's own ``_temper_rng`` stream, one per column and pair, whether the
        pair is proposed or not: the draws of the repeat loop must not change
        with the swaps.

        Args:
            band_sorter (BandSorter): The propose's sorter; accepted cells
                exchange their labels in it.
            band_temps (xp.ndarray): Inverse temperatures, indexed
                ``[band, temp]``.
            t_i (xp.ndarray): Temperature label per block row (updated in
                place on accept).
            w_i (xp.ndarray): Walker index per block row.
            b_i (xp.ndarray): Band index per block row.
            slots (xp.ndarray): Buffer slot per block row.
            beta (xp.ndarray): Per-row inverse temperature (updated in place).
            ll_ref (xp.ndarray): Per-row add-delta of the current point.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``
                ledger; swapped cells trade entries.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``;
                row 1 (in-model) trades entries.
            acc_counts (xp.ndarray): Same shape; row 1 trades entries.
            cell_ll_state (dict or None): Cell-ll bracket state
                (``spec``, ``ll0``, ``led0``, ``rep0`` per slot).
            ar (tuple): The block's table, see above; edited in place.
            census (dict, optional): Block census from
                :meth:`_vertical_census_new`. Default ``None``.
            swap_census (optional): Tempering cap-gate census, built once per
                block; accepted swaps then also face :meth:`_swap_cap_ok`.
                Default ``None`` (no cap gate).
            cell_ll_base (xp.ndarray): Per-row source-free slab likelihood.
                Required despite the ``None`` default.
            places (_FreePlaces, optional): The sources per cell and per rung
                (:meth:`_free_places`), carried on in place. Default ``None``:
                a branch with a fixed number of sources.

        Returns:
            int: Number of accepted swaps.

        Raises:
            ValueError: When ``cell_ll_base`` is ``None``.
        """
        # Checked BEFORE touching any instance state, so that the block's
        # state is untouched.
        if cell_ll_base is None:
            raise ValueError(
                f"{type(self).__name__}: _vertical_swap_sweep needs "
                "cell_ll_base (the per-row source-free slab likelihood "
                "-<r|r>/2): the ratio compares L_with = base + ll_ref between "
                "two cells, and ll_ref alone is an add-delta against "
                "DIFFERENT residuals.")
        xp = self.xp
        cols, carrier, occupied, cached, scorable, frozen, ar_slot, bare = ar
        n_cols, nt = int(carrier.shape[0]), int(carrier.shape[1])
        if n_cols == 0 or nt < 2:
            return 0
        w_col = (cols // int(self.num_bands)).astype(t_i.dtype)
        b_col = (cols % int(self.num_bands)).astype(t_i.dtype)
        rungs = xp.arange(nt, dtype=xp.int64)[None, :]
        L = _vert_all_rung_L(
            carrier, cached, cell_ll_base, ll_ref,
            xp.arange(n_cols, dtype=xp.int64)[:, None], rungs, xp,
            frozen=frozen)
        # LADDER DEBUG (default off): one line/propose with a target walker's
        # per-temp cell ll at a target band -- the vertical-ladder view the
        # store cannot hold. Guarded by env; fires once per propose.
        _lt = self._ladder_debug_target()
        if _lt is not None and not getattr(self, "_ladder_dbg_fired", False):
            _line = self._ladder_debug_line(
                t_i, w_i, b_i, xp.asarray(cell_ll_base) + ll_ref, _lt[0], _lt[1])
            if _line is not None:
                logger.info("%s: %s", self.name, _line)
                self._ladder_dbg_fired = True
        temps = band_temps[b_col]
        u = self._temper_rng.random((n_cols, nt - 1))
        veto = (None if swap_census is None else
                self._vertical_cap_veto(swap_census, w_col, b_col, census))
        # decided on the host: the table is small, and the decisions of a step
        # depend on each other (_FreePlaces.accept)
        came_from, prop, acc, unpriced, empty = (xp.asarray(a) for a in _vert_ladder_pass(
            *(_to_numpy(a) for a in (L, occupied, scorable, temps[:, :-1] - temps[:, 1:])),
            np.log(u), np, places=places,
            veto=veto and (lambda c, mask: _to_numpy(veto(c, xp.asarray(mask))))))
        picked = carrier >= 0
        n_prop, n_acc, n_unpriced, n_empty, n_pairs = (
            int(v) for v in _to_numpy(xp.stack([m.sum() for m in (
                prop, acc, unpriced, empty,
                picked[:, 1:] & picked[:, :-1])])))
        if census is not None:
            census["sweeps"] += 1
            census["rows"] += int(t_i.shape[0])
            # every pair covers TWO rows; this is the co-residency fraction
            census["paired"] += 2 * n_pairs
            census["proposed"] += n_prop
            census["accepted"] += n_acc
            census["unscorable"] = census.get("unscorable", 0) + n_unpriced
            census["empty_pairs"] = census.get("empty_pairs", 0) + n_empty
            if census.get("wanted") is not None:
                census["wanted"] = census["wanted"] & ~empty
            # counts per (band, rung pair) for the ladder, on the device;
            # _vertical_census_flush merges once at the block end
            flat = (b_col.astype(xp.int64)[:, None] * (nt - 1)
                    + rungs[:, :-1]).ravel()
            for mask, name in ((prop, "prop"), (acc, "acc")):
                by_band = xp.bincount(
                    flat, weights=mask.ravel().astype(xp.float64),
                    minlength=int(self.num_bands) * (nt - 1),
                ).reshape(int(self.num_bands), nt - 1).astype(xp.int64)
                for key, new in ((f"{name}_by_bandrung_dev", by_band),
                                 (f"{name}_by_rung_dev", by_band.sum(axis=0))):
                    old = census.get(key)
                    census[key] = new if old is None else old + new
        if n_acc == 0:
            return 0

        # --- apply: the cell now on rung t_new was on rung t_old ---------
        col, t_new = xp.where(came_from != rungs)
        t_old = came_from[col, t_new]
        w, b = w_col[col], b_col[col]
        label = band_sorter.get_special_band_index(t_new, w, b)
        band_sorter.relabel_cells_batch(
            band_sorter.get_special_band_index(t_old, w, b), label, t_new, w,
            bands=b)
        credit = None
        if cell_ll_state is not None:
            slot = _ar_slot_of_rung(carrier, ar_slot, slots, xp)
            credit = _ar_move_cell_ll(
                cell_ll_state, slot[col, t_old], slot[col, t_new], bare[col], label,
                ll_change_log[t_new, w, b], ll_change_log[t_old, w, b], xp)
        for arr in (ll_change_log, prop_counts[1], acc_counts[1]):
            arr[t_new, w, b] = arr[t_old, w, b]
        if credit is not None:
            ll_change_log[t_new, w, b] = credit
        for table in (carrier, cached, occupied, scorable, frozen, ar_slot):
            table[col, t_new] = table[col, t_old]
        if places is not None:
            places.held = np.take_along_axis(places.held, _to_numpy(came_from), axis=1)
        rows = carrier[col, t_new]
        has = rows >= 0
        rows = rows[has]
        t_i[rows] = t_new[has].astype(t_i.dtype)
        beta[rows] = band_temps[b_i[rows], t_i[rows]]
        return n_acc

    def _vertical_cap_veto(self, swap_census, w_col, b_col, census):
        """The tempering cap gate as the ``veto`` of :func:`_vert_ladder_pass`.

        A swap trades EVERY source of both (temp, walker, band) cells. While
        cap cells were ALIGNED with sub-bands that moved a cell's whole
        contents and occupancy transferred exactly. STAGGERING splits a band
        across two cells, so "a swap down from two neighbouring sub-bands" can
        load two sources into one straddling cell (user diagnosis 2026-08-30).

        SEARCH-ONLY, and deliberately so: the RJ ``-inf`` cap is a PROPOSAL
        veto on birth rows, not a prior, and the swap ratio is pure likelihood
        -- so the cap was never in the swap's target and this ADDS a
        constraint. Admissible because search does not need detailed balance;
        inert in PE, where every cap is disarmed.

        ``swap_census`` is built ONCE PER BLOCK by the caller and carried
        forward here (:meth:`_cap_swap_apply`), pair step by pair step. Never
        rebuild it per sweep: it walks ~5.5 M sorter rows, and that was an OOM.

        Args:
            swap_census (tuple): The :meth:`_cap_swap_census` tuple.
            w_col (xp.ndarray): Walker of each column.
            b_col (xp.ndarray): Band of each column.
            census (dict or None): Block census (``cap_vetoed``).

        Returns:
            callable: ``(t_cold, accepted) -> accepted``.
        """
        def veto(t_cold, accepted):
            t_c = self.xp.full_like(w_col, t_cold)
            t_h = t_c + 1
            try:
                ok = self._swap_cap_ok(swap_census, t_h, w_col, t_c, w_col, b_col)
                n_vetoed = int((accepted & ~ok).sum())
                if n_vetoed and census is not None:
                    census["cap_vetoed"] = census.get("cap_vetoed", 0) + n_vetoed
                accepted = accepted & ok
                self._cap_swap_apply(
                    swap_census, t_h, w_col, t_c, w_col, b_col, accepted)
            except Exception as exc:  # never break a sweep on the gate
                logger.warning(
                    "[GB_CAP_TEMPER %s] vertical swap cap gate skipped: %r",
                    self.name, exc)
            return accepted

        return veto

    def _permute_walkers_for_swaps(self):
        """One walker permutation for a (band, temp) tempering row.

        Global permutation on a single device; per-device-block permutation
        when the model ACA shards walkers across GPUs (set by
        ``run_tempering``), so a swap pair's parent walkers always share a
        device (parallel-resources plan P1). Row positions in a block only
        ever hold walkers from that block, so every adjacent-temperature
        pair within a row is device-local.

        Called once per (band, temp) row by :meth:`_tempering_swap_grid`
        unless ``GB_TEMPER_BATCH_PERMS=1`` (unset in the 9mo / 12mo
        launchers, so this is the path ``vgb_pe`` takes).

        Returns:
            cupy.ndarray: Shape ``(nwalkers,)`` walker permutation.
        """
        groups = getattr(self, "_tempering_walker_groups", None)
        if not groups:
            return cp.random.permutation(cp.arange(self.nwalkers))
        out = cp.empty(self.nwalkers, dtype=int)
        for g in groups:
            g_dev = cp.asarray(g)
            out[g_dev] = g_dev[cp.random.permutation(len(g))]
        return out

    # TODO check: keep/remove/document -- only with GB_TEMPER_BATCH_PERMS=1 (default 0, unset in launchers)
    def _batched_walker_permutations(self, n_rows):
        """``(n_rows, nwalkers)`` independent walker permutations, batched.

        The batched form of :meth:`_permute_walkers_for_swaps`
        (``GB_TEMPER_BATCH_PERMS``): one uniform draw plus one
        ``argsort`` for ALL rows, instead of one
        ``cp.random.permutation`` launch per row.

        An ``argsort`` of ``nwalkers`` iid continuous uniforms is a
        uniformly-distributed random permutation -- all ``nwalkers!``
        orderings are equally likely, because the uniforms are almost
        surely distinct and every ordering of iid exchangeable variates
        has equal probability. So each row here has exactly the same
        distribution as one ``cp.random.permutation(nwalkers)``, and rows
        are independent. The RNG STREAM differs, so realized values do
        not match call for call -- distribution-identical, not
        bit-identical.

        The multi-GPU (``_tempering_walker_groups``) case keeps its
        per-device-block structure: each block is permuted within itself,
        so a swap pair's parent walkers still share a device.
        """
        groups = getattr(self, "_tempering_walker_groups", None)
        if not groups:
            return cp.argsort(
                cp.random.uniform(size=(n_rows, self.nwalkers)), axis=1
            )
        out = cp.empty((n_rows, self.nwalkers), dtype=int)
        for g in groups:
            g_dev = cp.asarray(g)
            n_g = int(g_dev.shape[0])
            order = cp.argsort(cp.random.uniform(size=(n_rows, n_g)), axis=1)
            out[:, g_dev] = g_dev[order]
        return out

    def _tempering_swap_grid(self, band_sorter, start, units=2):
        """Permuted (band, walker, temp) cell grid for one tempering unit.

        Open bands only (:func:`~.gbbands.open_band_range`: without the first and the
        last band unless ``edge_bands_open``), every
        temperature, and an independent random walker permutation per
        (band, temp) -- adjacent temperature columns of a grid row are the
        cells whose templates may exchange. Only the ``start``-unit
        open bands (``arange(first, stop)[start::units]``) are kept;
        ``units = 2`` (the default) is the legacy parity behavior,
        bit-identical. Swaps exchange templates BETWEEN TEMPERATURES of
        one band -- never across bands -- so a unit's concurrently-open
        bands only need the same orthogonality separation the proposal
        units use (stride guard in the ctor).

        Returns ``(band_index, temp_index, walkers_permuted, special_index,
        num_bands_unit)``; the first four are shaped
        ``(bands_this_unit, nwalkers, ntemps)``.

        Called once per unit by :meth:`run_tempering`. Permutations come from
        :meth:`_permute_walkers_for_swaps` (one per row) or, with
        ``GB_TEMPER_BATCH_PERMS=1``, :meth:`_batched_walker_permutations`.

        Args:
            band_sorter (BandSorter): The propose's sorter (packs the
                special cell index).
            start (int): The unit's offset into the open bands.
            units (int): Number of tempering units (band stride). Default 2.

        Returns:
            tuple: ``band_index``, ``temp_index``, ``walkers_permuted`` and
            ``special_index`` (``cupy.ndarray``, shape
            ``(num_bands_unit, nwalkers, ntemps)``), then the int
            ``num_bands_unit``.
        """
        first_band, stop_band = open_band_range(
            self.num_bands, getattr(self, "edge_bands_open", False))
        num_bands_tempered = stop_band - first_band
        band_index_arr = cp.arange(first_band, stop_band)

        num_bands_unit = np.arange(num_bands_tempered)[start::units].shape[0]

        if _temper_batch_perms_on():
            # Draw ONLY the kept (band, temp) rows. The legacy path below
            # builds all ``num_bands_tempered * ntemps`` permutations and
            # then throws away all but every ``units``-th band.
            walkers_permuted = (
                self._batched_walker_permutations(
                    num_bands_unit * self.ntemps
                )
                .reshape(num_bands_unit, self.ntemps, self.nwalkers)
                .transpose(0, 2, 1)
            )
        else:
            walkers_permuted = (
                cp.asarray(
                    [
                        self._permute_walkers_for_swaps()
                        for _ in range(self.ntemps * num_bands_tempered)
                    ]
                )
                .reshape(num_bands_tempered, self.ntemps, self.nwalkers)
                .transpose(0, 2, 1)[start::units]
            )
        temp_index = (
            cp.repeat(cp.arange(self.ntemps), num_bands_tempered * self.nwalkers)
            .reshape(self.ntemps, num_bands_tempered, self.nwalkers)
            .transpose(1, 2, 0)[start::units]
        )
        band_index = (
            cp.repeat(band_index_arr, self.ntemps * self.nwalkers)
            .reshape(num_bands_tempered, self.ntemps, self.nwalkers)
            .transpose(0, 2, 1)[start::units]
        )
        special_index = band_sorter.get_special_band_index(
            temp_index, walkers_permuted, band_index
        )
        return band_index, temp_index, walkers_permuted, special_index, num_bands_unit

    def _adapt_band_temps(self, band_temps, band_swaps_accepted, band_swaps_proposed):
        """Per-band temperature-ladder adaptation, in place on ``band_temps``.

        Hyperbolic-decay adjustment of the inverse-temperature ladder from
        the just-collected swap acceptance ratios (hottest and coldest
        chains pinned) -- the standard eryn/ptemcee adaptation applied
        band-by-band.

        The clock of the decay belongs to the LADDER, as in eryn's
        ``TemperatureControl``, not to the move: ``_ladder_clock`` holds, per
        band, in how many proposals of any move a swap was tried
        (``band_info["band_ladder_clock"]``, stored with every row). It
        therefore goes on when a run restarts and when the next stage brings
        new moves. A band whose clock is at 0, or in which no swap was tried,
        keeps its ladder to the last bit.

        PAIRS OF TWO EMPTY CELLS COUNT AS NOT ACCEPTED, on purpose (owner's
        decision of 2026-12-30). The vertical counts hold the swaps with a
        source on at least one side, and a pair without any such try in a
        proposal enters with ratio 0. Such a swap could also be called an
        accepted one, because the two likelihoods are equal. But near the
        temperature where the rungs of a band change from filled to empty, most
        pairs are empty twice. Counted as accepted they bring every ratio close
        to 1 while few of the real swaps there succeed, and the ladder adapts
        much less. In a model of one band a state then gets from the hottest
        rung to the cold chain and back two to eight times less often (a binary
        is found for the first time as soon, or a little sooner). The permuted
        swaps (:meth:`run_tempering`) do count them as accepted; the long runs
        use those only for the verification binaries, whose ladders are never
        partly empty.

        TODO: change temperature adaptation.

        The decay uses the move's ``temperature_control`` (``adaptation_lag``,
        ``adaptation_time``). Callers: :meth:`run_tempering` (permuted swaps;
        ``vgb_pe`` in the 9mo / 12mo runs), :meth:`_vertical_adapt_ladder`
        (the pooled vertical counts, the GB route in those runs), the
        orchestrated head's pooled permuted-swap step, and the optional
        local per-block step of :meth:`_run_in_model_repeats`. Count arrays
        may be numpy or cupy; they are coerced to ``band_temps``'s module.

        Args:
            band_temps (xp.ndarray): ``(num_bands, ntemps)`` inverse
                temperatures, updated in place.
            band_swaps_accepted (array-like): ``(num_bands, ntemps - 1)``
                accepted swaps per band and adjacent rung pair.
            band_swaps_proposed (array-like): Same shape, proposed swaps
                (0 entries are treated as 1, so they adapt at ratio 0, see
                above).
        """
        # ---- ARRAY-MODULE COERCION (job 627, rj_replace) -----------------
        # BOTH orchestrated callers pool their per-(band, rung) counts on
        # the HOST: the ranks ship them over MPI, so ``_propose_orchestrated``
        # builds ``np.zeros(...)`` and accumulates ``np.asarray(rep[...])``
        # into it -- for the permuted swaps AND for the vertical ones. This
        # body was written in ``cp``, which is real cupy on a GPU run, and
        #     cp.maximum(<numpy array>, 1)
        #     TypeError: Unsupported type <class 'numpy.ndarray'>
        # killed the first rj_replace any job has ever reached. The
        # vertical route fired first only because GB_RUN_FANCY_TEMPERING=0
        # keeps the permuted one dormant -- the defect is identical there
        # and would have surfaced the moment fancy tempering was re-armed.
        # Coerce to whatever module ``band_temps`` lives in (the array this
        # function mutates in place) and use it throughout, which also
        # makes the body correct on a CPU-resolved run on a cupy machine,
        # where ``cp`` is cupy but ``self.xp`` is numpy.
        _xp = get_array_module(band_temps)
        band_swaps_accepted = _xp.asarray(band_swaps_accepted)
        band_swaps_proposed = _xp.asarray(band_swaps_proposed)
        # Closed bands (open_band_range) never receive swap proposals, so
        # guard the 0/0: an unproposed (band, pair) adapts with ratio 0
        # instead of propagating NaN into the ladder (at ntemps > 2 a NaN
        # here corrupts band_temps for the edge bands' middle temps, which
        # then NaN-poisons every acceptance in those bands).
        _prop_safe = _xp.maximum(band_swaps_proposed, 1)
        ratios = (band_swaps_accepted / _prop_safe).T
        betas0 = band_temps.copy().T
        betas1 = betas0.copy()

        clock = _xp.asarray(self._ladder_clock)
        moves = (clock > 0) & (band_swaps_proposed.sum(axis=1) > 0)

        # Modulate temperature adjustments with a hyperbolic decay.
        decay = self.temperature_control.adaptation_lag / (
            clock + self.temperature_control.adaptation_lag
        )
        kappa = decay / self.temperature_control.adaptation_time

        # Construct temperature adjustments.
        dSs = kappa * (ratios[:-1] - ratios[1:])

        # Compute new ladder (hottest and coldest chains don't move).
        deltaTs = _xp.diff(1 / betas1[:-1], axis=0)

        deltaTs *= _xp.exp(dSs)
        betas1[1:-1] = 1 / (_xp.cumsum(deltaTs, axis=0) + 1 / betas1[0])

        band_temps[moves] = betas1.T[moves]

    def run_tempering(self, model, state, band_sorter, band_temps, *,
                      tmp_start=None, adapt_band_temps=True):
        """Permuted ("fancy") parallel-tempering swaps between band rungs.

        For each of ``band_units`` tempering units (starting at
        ``tmp_start``): take the unit's band class of the cold chain out of
        the parent residual (:meth:`remove_cold_chain_sources_from_residual`
        with :meth:`_tempering_open_close_mask`), build the permuted
        (band, walker, temp) grid (:meth:`_tempering_swap_grid`), drop inert,
        shut-off and (replica mode) unowned grid rows, then for each chunk of
        ``GB_TEMPER_PRELOAD_CELLS`` cells (code default 1200; launchers 4800)
        fill a swap buffer and run the descending rung-pair MH swaps
        (empty-vs-empty pairs skipped under ``GB_TEMPER_SKIP_EMPTY``, default
        1; the tempering cap gate when :meth:`_temper_cap_gate_on`); accepted
        swaps exchange cell labels in the sorter. The class is then closed
        back into the residual and the label consistency asserted. Counters
        and the [GB_TEMPER_EMPTY] / [GB_TEMPER_CHECK] / [GB_TEMPER_SKIP]
        lines are emitted, and the ladder is adapted from the swap counts
        when ``adapt_band_temps``.

        Other knobs read here (global ``GB_TEMPER_*`` names, also for VGB):
        ``GB_TEMPER_CENSUS_HOIST``, ``GB_TEMPER_COMPACT_ROWS``,
        ``GB_TEMPER_SKIP_SHUTOFF_BANDS`` (all default 0; launchers 1),
        ``GB_TEMPER_BATCH_PERMS`` (default 0), ``GB_TEMPER_AUDIT`` (default
        0: per-unit residual reconcile). In the 9mo / 12mo runs only
        ``vgb_pe`` reaches this: the GB moves run
        ``GB_RUN_FANCY_TEMPERING=0`` (vertical swaps instead). Called by the
        rank-side ``_gb_serve_run_tempering`` (with ``tmp_start`` from the
        head and ``adapt_band_temps=False``) and by :meth:`_propose_legacy`.

        Args:
            model (eryn.model.Model): Carries the parent ACA (its
                ``gpu_splits`` set the device-local walker groups).
            state (GFState): The propose's state (not read by the body).
            band_sorter (BandSorter): The propose's sorter; cell labels are
                exchanged in it.
            band_temps (xp.ndarray): ``(num_bands, ntemps)`` inverse
                temperatures; adapted in place when ``adapt_band_temps``.
            tmp_start (int, optional): First unit; ``None`` draws one.
                Default ``None``.
            adapt_band_temps (bool, optional): Adapt the ladder at the end.
                Default ``True``.

        Returns:
            tuple: ``ll_change_sum_temp`` (per-(temp, walker) credited
            log-likelihood change, shape ``(ntemps, nwalkers)``), then
            ``band_swaps_accepted`` and ``band_swaps_proposed`` (int,
            ``(num_bands, ntemps - 1)``).
        """
        # ``tmp_start`` (default None = draw here, today's behaviour) takes
        # the head's per-propose start class under the multi-rank fan-out so
        # every rank sweeps the same band classes in the same order; an int
        # is used as is and consumes no draw.
        #
        # ``adapt_band_temps=False`` skips the ladder adaptation at the end.
        # The band ladder has NO walker axis and is head-owned: a rank that
        # adapted it from its own block's swap counts would silently diverge
        # from the head's ladder with nothing to catch it, so the rank path
        # must always pass False (spec ruling, Plan 4).
        #
        # Per-GPU temperature permutation (parallel-resources plan P1): when
        # the model ACA splits the cold-chain walkers across devices, swap
        # partners are drawn WITHIN each device's walker block so no swap
        # couples residuals on different GPUs. Walkers are exchangeable, so
        # a device-local permutation is still a correct swap kernel; single
        # device -> one global block (behavior unchanged).
        # Propose timer, bound once for the coverage marks below (the older
        # spans in this method each re-read it inline).
        tm = getattr(self, "_prop_timer", None)
        _aca = getattr(model, "analysis_container_arr", None)
        _splits = getattr(_aca, "gpu_splits", None)
        self._tempering_walker_groups = (
            [np.asarray(asnumpy(s), dtype=int) for s in _splits]
            if _splits is not None and len(_splits) > 1
            else None
        )
        ll_change_log_temp = cp.zeros((self.ntemps, self.nwalkers, self.num_bands))
        # a swap of one band changes the number of sources on two rungs
        _places = self._free_places(band_sorter.main_band_sorter)

        band_swaps_accepted = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)
        band_swaps_proposed = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)

        # EMPTY-PAIR CENSUS (2026-08-18). A swap between two EMPTY cells has
        # L2 - L1 == 0, so paccept == 0, which beats log(u) unconditionally:
        # it is recorded as an accepted swap and moves nothing, while still
        # paying the buffer chunk build and the per-cell likelihood. This
        # counts how much of run_tempering's cost buys vacuous swaps.
        _empty_census = {"pairs": 0, "both_empty": 0, "acc": 0,
                         "acc_both_empty": 0}

        # EMPTY-CELL SKIP (GB_TEMPER_SKIP_EMPTY, default ON; user ruling
        # 2026-08-22). The census above measured 10.4% of (band, temp,
        # walker) cells holding a source on the 1232-sub-band production
        # grid, yet the stage built twin slabs and scored likelihoods for
        # ALL of them -- the cost tracked the TOTAL band count, not the
        # occupancy. Two exact skips, no approximation:
        #
        #   FILLS -- a grid ROW is one (band, walker-permutation) column of
        #   the ladder, and ``swap_template_slots`` only ever exchanges two
        #   TEMPERATURES OF THE SAME ROW (slots ``r*ntemps + t`` and
        #   ``r*ntemps + t-1``). A row whose every temperature is sourceless
        #   therefore can never acquire a template, so its cells need no
        #   residual/PSD slab and no template reset. This subsumes the
        #   "entire sub-band empty" case (every row of an empty band is an
        #   empty row) and extends it to the empty rows of occupied bands.
        #
        #   SCORING -- a pair whose two cells are BOTH sourceless AT THE
        #   TIME IT IS PROPOSED trades zero templates: both cells' lls are
        #   unchanged by the exchange, so ``paccept`` is exactly 0.0, which
        #   is what the skip substitutes (new_lls := old_lls) without
        #   touching the likelihood engine. Occupancy is tracked DYNAMICALLY
        #   (``_occ_dyn`` below) because an accepted swap carries a template
        #   into a statically-empty cell, and the descending pair loop can
        #   walk it all the way down the ladder.
        #
        # Everything else is untouched: the swap grid, the walker
        # permutations, the RNG draw count and order, the MH arithmetic for
        # pairs with any occupancy, the accepted/proposed counters, the
        # label exchange and the [GB_TEMPER_EMPTY] census (which keeps its
        # STATIC-occupancy definition of "both empty").
        _skip_empty = os.environ.get("GB_TEMPER_SKIP_EMPTY", "1") == "1"
        _skip_census = {"cells": 0, "occ_cells": 0, "filled": 0,
                        "pairs": 0, "pairs_scored": 0}

        # GB_TEMPER_AUDIT=1: reconcile the credited per-cold-walker ll
        # deltas (what lands in ll_change_log_temp[0] and, from there, in
        # state.log_like[0]) against the TRUE parent-residual likelihood at
        # every unit boundary, and print each ACCEPTED cold-pair swap with
        # its credited diff. Chasing the after-tempering incremental-ll
        # drift (sign-consistent ~ -<h|h>/2 per walker; reproduces on ONE
        # GPU, so it is accounting, not a device race). Successor to the
        # ll_before3/ll_after3 remnants below.
        _audit = os.environ.get("GB_TEMPER_AUDIT", "0") == "1"
        if _audit:
            _audit_true_prev = _to_numpy(model.analysis_container_arr.likelihood())
            _audit_cred_prev = np.zeros(self.nwalkers)

        # Band-unit stride (GB_BAND_UNIT_STRIDE / band_units ctor kwarg):
        # generalizes the historical hard-coded parity 2. Same stride as
        # the proposal units in run_proposal, so the concurrently-open
        # band separation guarantee -- (stride - 1) bands >= 1 WDM layer
        # (orthogonality; see check_band_support_separation) -- holds
        # here too. Swaps only exchange templates between temperatures
        # WITHIN a band, so every band still receives its swaps across
        # the ``units`` sequential passes. num_bands == 1 keeps the
        # legacy 2-pass loop verbatim (degenerate single-band case).
        units = self.band_units if self.num_bands > 1 else 2
        tmp_start = np.random.randint(units) if tmp_start is None else int(tmp_start)
        for tmp in range(units):
            remainder = (tmp_start + tmp) % units
            start = remainder
            # Open exactly the band class the grid below selects:
            # open bands arange(first, stop)[start::units] have
            # band % units == (start + first) % units. At units == 2 with
            # the first band closed this is the legacy
            # ``bool_remainder = 1 if start == 0 else 0``.
            bool_remainder = _tempering_open_remainder(
                start, units, first_band=open_band_range(
                    self.num_bands, self.edge_bands_open)[0])

            with _tspan(getattr(self, "_prop_timer", None), "temper_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model,
                    band_sorter,
                    extra_bool=self._tempering_open_close_mask(
                        band_sorter, units, bool_remainder),
                )

            # SPAN ADDED 2026-09-23 for the band-dispersal ceiling. This
            # build is WHOLE-GRID: it draws a walker permutation for every
            # open band of the unit at every rung, and the owned-band
            # filter is applied afterwards (``_unowned_row`` below). So its
            # cost does NOT divide by the replica count R, and it is one of
            # the two terms that set ``f_fixed`` -- the R-invariant fraction
            # of a GB propose, hence the 1/f_fixed ceiling on what band
            # dispersal can ever buy. ``sorter_build`` is the other and is
            # already instrumented; the empty-pair census beside it is a
            # counter dict, not compute, so it needs no span.
            with _tspan(getattr(self, "_prop_timer", None), "temper_swap_grid"):
                (band_index, temp_index, walkers_permuted, special_index,
                 num_bands_unit) = self._tempering_swap_grid(
                     band_sorter, start, units=units)

            # ---- DEFERRED CELL RELABELS (orchestration audit 2026-08-27,
            # candidate 2; GB_CELL_LABEL_DEFERRED, default ON since the
            # 2026-08-28 ruling -- see gbbands._cell_label_deferred) ----
            # Every cell this unit's rung-pair loop can name is in
            # ``special_index`` -- it IS the unit's swap grid -- so it is
            # exactly the universe the window needs. Inside the window an
            # accepted swap composes in O(K) instead of scanning the flat
            # source table (~40k accepted pairs/iteration, each an isin over
            # 1e6-1e7 rows plus a syncing boolean getitem).
            band_sorter.begin_cell_label_window(special_index)

            # ---- OCCUPANCY CENSUS HOIST (GB_TEMPER_CENSUS_HOIST, default
            # OFF; see _temper_census_hoist_on for why this is exact) ----
            # The gather+sort below is invariant across the unit's chunks;
            # only the searchsorted against ``special_inds_now`` is
            # chunk-specific, and that stays in the loop.
            _census_hoist = _temper_census_hoist_on()
            _u_sp_unit = None
            _u_ct_unit = None
            _inds_sum_unit = None
            if _census_hoist:
                _mbs_unit = band_sorter.main_band_sorter
                _u_sp_unit, _u_ct_unit = cp.unique(
                    _mbs_unit.special_band_inds[_mbs_unit.inds],
                    return_counts=True,
                )
                # Invariant guard: the hoist is only valid while the alive
                # mask holds still. A birth/death reaching this loop would
                # silently poison every later chunk's occupancy.
                _inds_sum_unit = int(_mbs_unit.inds.sum())

            # Tempering chunk size as a CELL budget (rows x ntemps), not a
            # row count: the historic hardcoded 200 rows meant 200*ntemps
            # cells, which scaled the buffer (and its host-side staging)
            # linearly with the temperature ladder -- a 24-temp run built
            # 4800-cell chunks and OOM-killed a 64 GB host allocation
            # (2026-07-23). Default 1200 cells == the validated 6-temp size.
            _cell_budget = int(os.environ.get("GB_TEMPER_PRELOAD_CELLS", "1200"))
            num_bands_preload_temp = max(1, _cell_budget // self.ntemps)

            # ---- ROW FILTER: INERT-ROW COMPACTION (GB_TEMPER_COMPACT_ROWS)
            #      + SHUT-OFF BAND EXCLUSION (GB_TEMPER_SKIP_SHUTOFF_BANDS)
            # Both drop whole grid ROWS before the grid is chunked, so
            # every chunk is cut from rows that do real work. The two
            # reasons are tracked SEPARATELY because their ladder
            # corrections differ (see the knob docstrings): inert rows are
            # always-accepted and their counter contribution is restored
            # exactly; shut-off rows contribute nothing by design.
            _n_rows_unit = self.nwalkers * num_bands_unit
            _inert_bands_unit = None      # bands of dropped INERT rows
            _n_inert_rows_unit = 0
            _compact_rows = _temper_compact_rows_on()
            _skip_shut_bands = _temper_skip_shutoff_bands_on()
            # one-walker replica mode: this rank owns only a static band
            # range, so unowned rows must drop out of the swap grid exactly
            # as shut-off rows do (no counter restoration -- they belong to
            # another rank, not to this run).
            _owned_mode = self._owned_band_range is not None
            if (_compact_rows or _skip_shut_bands or _owned_mode) and _n_rows_unit > 0:
                _grid_sp = special_index.reshape(-1, self.ntemps)
                _grid_bd = band_index.reshape(-1, self.ntemps)
                _grid_wk = walkers_permuted.reshape(-1, self.ntemps)
                _row_band = _grid_bd[:, 0]

                # Shut-off rows first: the band is frozen whatever its
                # occupancy, and these rows get NO counter restoration.
                _shut_row = cp.zeros(_n_rows_unit, dtype=bool)
                if _skip_shut_bands:
                    _shut_u = getattr(self, "_rj_band_shutoff", None)
                    if (_shut_u is not None and bool(_shut_u.any())
                            and self._band_shutoff_enabled()):
                        _shut_row = cp.asarray(_shut_u)[_row_band]

                # Unowned rows: the band is outside this replica's static
                # range, so this rank never swaps it -- same "no counter
                # restoration" treatment as shut-off rows.
                # the SORTER's array module, not the module-level ``cp``
                # alias (which is numpy in a CPU-only install)
                _xp_row = getattr(band_sorter, "xp", self.xp)
                _owned_rows_row = self._owned_band_row_mask(_row_band)
                _unowned_row = (
                    ~_xp_row.asarray(_owned_rows_row) if _owned_rows_row is not None
                    else _xp_row.zeros(_n_rows_unit, dtype=bool)
                )

                # Inert rows: no source at ANY temperature. Same proof the
                # _fill_slots skip already uses, applied to scheduling.
                _inert_row = cp.zeros(_n_rows_unit, dtype=bool)
                if _compact_rows:
                    if _census_hoist:
                        _u_sp_f, _u_ct_f = _u_sp_unit, _u_ct_unit
                    else:
                        _mbs_f = band_sorter.main_band_sorter
                        _u_sp_f, _u_ct_f = cp.unique(
                            _mbs_f.special_band_inds[_mbs_f.inds],
                            return_counts=True,
                        )
                    if int(_u_sp_f.shape[0]) > 0:
                        _pos_f = cp.clip(
                            cp.searchsorted(_u_sp_f, _grid_sp),
                            0, max(int(_u_sp_f.shape[0]) - 1, 0),
                        )
                        _occ_f = cp.where(
                            _u_sp_f[_pos_f] == _grid_sp, _u_ct_f[_pos_f], 0
                        )
                    else:
                        _occ_f = cp.zeros_like(_grid_sp)
                    # A shut-off row is accounted for as shut-off, never
                    # as inert, so the two corrections cannot double-count.
                    # Same for an unowned row (replica mode).
                    _inert_row = (
                        (_occ_f.sum(axis=1) == 0) & (~_shut_row) & (~_unowned_row)
                    )

                _drop_row = _inert_row | _shut_row | _unowned_row
                if bool(_drop_row.any()):
                    _keep_row = ~_drop_row
                    _inert_bands_unit = _row_band[_inert_row]
                    _n_inert_rows_unit = int(_inert_row.sum())
                    band_index = _grid_bd[_keep_row]
                    walkers_permuted = _grid_wk[_keep_row]
                    special_index = _grid_sp[_keep_row]
                    _n_rows_unit = int(band_index.shape[0])

            # TEMPERING CAP GATE census -- ONE build for this whole unit,
            # carried by _cap_swap_apply on every accepted swap. It walks
            # ~5.5 M sorter rows; rebuilding it per rung pair (ntemps-1 per
            # while-iteration) was the other half of the OOM.
            _swap_cens_t = (
                self._cap_swap_census(band_sorter)
                if self._temper_cap_gate_on() else None)
            num_bands_run = 0
            while num_bands_run < _n_rows_unit:
                # COVERAGE MARK (2026-08-28 audit): run_tempering ran ~185 s
                # per move with only ~97 s inside named spans -- ~287 s per
                # ITERATION unmeasured, 15% of the wall. temper_chunk_setup
                # covers the per-chunk slicing + the alive-source occupancy
                # census below, up to the temper_buffer span.
                _tm_chunk = _tmark_start(tm)
                start_ind = num_bands_run
                end_ind = start_ind + num_bands_preload_temp

                band_inds_now = band_index.reshape(-1, self.ntemps)[start_ind:end_ind].copy()
                walker_inds_now = walkers_permuted.reshape(-1, self.ntemps)[
                    start_ind:end_ind
                ].copy()
                special_inds_now = special_index.reshape(-1, self.ntemps)[start_ind:end_ind].copy()
                special_inds_now_flat = special_inds_now.flatten()
                # per-cell ALIVE source counts for this chunk (empty-pair
                # census below); one sorted lookup, no kernel. The count is
                # taken on the MAIN sorter -- the same set ``get_buffer``
                # injects into the twin (``main_band_sorter.inds``), so a
                # zero here means the slot's template slab is provably
                # untouched.
                _main_bs = band_sorter.main_band_sorter
                if _census_hoist:
                    # Hoisted at the unit boundary above -- bit-identical
                    # for this chunk's cells (disjoint-chunk argument).
                    _u_sp, _u_ct = _u_sp_unit, _u_ct_unit
                else:
                    _alive_sp = _main_bs.special_band_inds[_main_bs.inds]
                    _u_sp, _u_ct = cp.unique(_alive_sp, return_counts=True)
                _pos = cp.searchsorted(_u_sp, special_inds_now)
                _pos = cp.clip(_pos, 0, max(int(_u_sp.shape[0]) - 1, 0))
                _occ_now = cp.where(
                    _u_sp[_pos] == special_inds_now, _u_ct[_pos], 0
                ) if int(_u_sp.shape[0]) > 0 else cp.zeros_like(special_inds_now)

                _n_rows = int(special_inds_now.shape[0])
                _skip_census["cells"] += _n_rows * self.ntemps
                _skip_census["occ_cells"] += int((_occ_now > 0).sum())

                # Rows with no source at ANY temperature: no slabs, no
                # scoring, ever (see the skip note above).
                _rows_active = (
                    (_occ_now.sum(axis=1) > 0) if _skip_empty
                    else cp.ones(_n_rows, dtype=bool)
                )
                _all_rows_active = bool(_rows_active.all())
                _fill_slots = None
                if not _all_rows_active:
                    _fill_slots = (
                        cp.where(_rows_active)[0][:, None] * self.ntemps
                        + cp.arange(self.ntemps)[None, :]
                    ).flatten()
                _skip_census["filled"] += (
                    _n_rows * self.ntemps if _fill_slots is None
                    else int(_fill_slots.shape[0])
                )
                if getattr(self, "_prop_timer", None) is not None:
                    self._prop_timer.count("temper_cells", _n_rows * self.ntemps)
                    self._prop_timer.count(
                        "temper_cells_filled",
                        _n_rows * self.ntemps if _fill_slots is None
                        else int(_fill_slots.shape[0]),
                    )

                _tmark_end(tm, "temper_chunk_setup", _tm_chunk)

                with _tspan(getattr(self, "_prop_timer", None), "temper_buffer"):
                    buffer_obj = self._cached_get_buffer(
                        band_sorter, model.analysis_container_arr,
                        special_inds_now_flat,
                        fill_slots=_fill_slots,
                        use_template_arr=True,
                    )

                with _tspan(getattr(self, "_prop_timer", None), "temper_swap_score"):
                    if _fill_slots is None:
                        current_lls = buffer_obj.band_likelihoods(
                            source_only=True).reshape(-1, self.ntemps)
                    else:
                        # Unfilled rows never hold a template and never
                        # enter a scored pair; their ll is a constant that
                        # cancels in every diff, so a placeholder 0 keeps
                        # ``diffs`` exactly zero for them (a stale slab must
                        # never reach the reduction -- it could be inf/NaN).
                        current_lls = cp.zeros(
                            (_n_rows, self.ntemps), dtype=cp.float64)
                        if int(_fill_slots.shape[0]) > 0:
                            current_lls[_rows_active] = (
                                buffer_obj.band_likelihoods(
                                    source_only=True, slots=_fill_slots
                                ).reshape(-1, self.ntemps)
                            )
                current_lls_orig = current_lls.copy()
                # Dynamic per-cell occupancy: templates ride accepted swaps.
                _occ_dyn = _occ_now.copy() if _skip_empty else None
                if _places is not None:
                    _held_h = _to_numpy(_occ_now).copy()
                    _walkers_h = _to_numpy(walker_inds_now)
                # PAIR-LOOP DE-SYNC (2026-08-27 tempering audit): the loop
                # below paid ~10 host syncs per rung pair (~40k pairs per
                # iteration): boolean-getitem gathers, .all()/.sum() pulls,
                # asnumpy of device index arrays inside swap_rows, and the
                # per-pair empty-census int() pulls. Rework: HOST column
                # index arrays built once per chunk (swap_rows' asnumpy is
                # then free), ONE host pull of the live set and ONE of the
                # accept mask per pair (everything host-side derives from
                # those), and the census accumulates in a device buffer
                # flushed once per chunk. All values are identical -- index
                # representation changes only; the RNG stream is untouched.
                _cols_h = np.arange(int(buffer_obj.num_bands_now))
                _ec_dev = cp.zeros(2, dtype=cp.int64)  # both_empty, acc_be
                for t in range(self.ntemps)[1:][::-1]:
                    i1 = t
                    i2 = t - 1

                    # Buffer slots interleave temperatures: column t of a
                    # grid row is slot (row * ntemps + t).
                    buffer_i1_h = _cols_h[i1 :: self.ntemps]
                    buffer_i2_h = _cols_h[i2 :: self.ntemps]
                    _n_pairs = int(buffer_i1_h.shape[0])

                    # Pairs with at least one occupied cell RIGHT NOW (a
                    # template may have ridden an accepted swap down the
                    # ladder into a statically-empty cell).
                    if _skip_empty:
                        _pair_live = (
                            (_occ_dyn[:, i1] > 0) | (_occ_dyn[:, i2] > 0)
                        )
                        _rows_live = cp.where(_pair_live)[0]
                        _rows_live_h = _to_numpy(_rows_live)
                        _n_live = int(_rows_live_h.shape[0])
                    else:
                        _pair_live = None
                        _rows_live = None
                        _rows_live_h = None
                        _n_live = _n_pairs
                    _skip_census["pairs"] += _n_pairs
                    _skip_census["pairs_scored"] += _n_live
                    if getattr(self, "_prop_timer", None) is not None:
                        self._prop_timer.count("temper_pairs", _n_pairs)
                        self._prop_timer.count("temper_pairs_scored", _n_live)

                    if _pair_live is None:
                        buffer_obj.swap_template_slots(buffer_i1_h, buffer_i2_h)
                    else:
                        # Sourceless pairs exchange two zero templates: a
                        # no-op on the slabs, so it is simply not done.
                        buffer_obj.swap_template_slots(
                            buffer_i1_h[_rows_live_h],
                            buffer_i2_h[_rows_live_h])

                    # TODO: C-side vectorized temperature-pair swap kernel
                    # (batch the template exchange + per-cell likelihoods).
                    old_lls = current_lls[:, i2 : i1 + 1]
                    with _tspan(getattr(self, "_prop_timer", None), "temper_swap_score"):
                        if _skip_empty:
                            # Only the pair's TWO columns are ever read, and
                            # only for live pairs. Skipped rows keep their
                            # current values, which is exactly what a
                            # zero-vs-zero exchange would have returned ->
                            # paccept == 0.0, bit-identical to the full path.
                            new_lls = old_lls.copy()
                            if _n_live > 0:
                                _pair_slots = (
                                    _rows_live[:, None] * self.ntemps
                                    + cp.asarray([i2, i1])[None, :]
                                ).flatten()
                                new_lls[_rows_live] = (
                                    buffer_obj.band_likelihoods(
                                        source_only=True, slots=_pair_slots
                                    ).reshape(-1, 2)
                                )
                        else:
                            new_lls = buffer_obj.band_likelihoods(source_only=True).reshape(-1, self.ntemps)[
                                :, i2 : i1 + 1
                            ]

                    beta1 = band_temps[(band_inds_now[:, 0], i1)]
                    beta2 = band_temps[(band_inds_now[:, 0], i2)]

                    # COVERAGE MARK: the accept/apply half of each rung pair
                    # -- MH ratio, the host sync on the selection mask, the
                    # swap application and the per-band bookkeeping. Runs
                    # ntemps-1 times per chunk, so it accumulates.
                    _tm_acc = _tmark_start(tm)
                    paccept = beta1 * (new_lls[:, 1] - old_lls[:, 1]) + beta2 * (
                        new_lls[:, 0] - old_lls[:, 0]
                    ) # ! this is changed because it think this was wrong, below is the previous paccept (comparing with paccept in paper, it should now be good)
                    # paccept = bi * (band_here_i1->swapped_like - band_here_i->current_like) + bi1 * (band_here_i->swapped_like - band_here_i1->current_like);

                    raccept = cp.log(cp.random.uniform(size=paccept.shape))
                    if _places is None:
                        sel = paccept > raccept
                    else:
                        _ratio, _ln_u = _to_numpy(paccept), _to_numpy(raccept)
                        _cold, _hot = (i2, _walkers_h[:, i2]), (i1, _walkers_h[:, i1])
                        _gain = _held_h[:, i1] - _held_h[:, i2]
                        sel = cp.asarray(_places.accept(
                            lambda ln_factor: _ratio + ln_factor > _ln_u, _gain, _cold, _hot))
                    # ONE host pull of the accept mask per pair; every
                    # host-side consumer below derives from it.
                    # ---- CAP GATE on the permuted swap ------------------
                    # Same hole as the vertical sweep (see there): a band
                    # swap moves PART of two staggered cells, so two
                    # neighbouring sub-bands can swap a pair into one
                    # straddling cell with no cap anywhere in the path.
                    # Rejected pairs fall through to the existing revert
                    # below (``~_sel_h`` -> swap_template_slots), so this
                    # needs no new unwind. Search-only; vacuous in PE.
                    if _swap_cens_t is not None:
                        try:
                            _cens = _swap_cens_t
                            _bnd = band_inds_now[:, 0]
                            _n = int(_bnd.shape[0])
                            _ok = self._swap_cap_ok(
                                _cens,
                                cp.full(_n, i2, dtype=cp.int64),
                                walker_inds_now[:, i2],
                                cp.full(_n, i1, dtype=cp.int64),
                                walker_inds_now[:, i1],
                                _bnd,
                            )
                            _nv = int((sel & ~_ok).sum())
                            if _nv:
                                self._temper_cap_vetoed = (
                                    getattr(self, "_temper_cap_vetoed", 0)
                                    + _nv)
                            sel = sel & _ok
                            self._cap_swap_apply(
                                _cens,
                                cp.full(_n, i2, dtype=cp.int64),
                                walker_inds_now[:, i2],
                                cp.full(_n, i1, dtype=cp.int64),
                                walker_inds_now[:, i1],
                                _bnd, sel,
                            )
                        except Exception as _e:
                            logger.warning(
                                "[GB_CAP_TEMPER %s] permuted swap cap gate "
                                "skipped: %r", self.name, _e)
                    _sel_h = _to_numpy(sel)
                    _sel_idx_h = np.where(_sel_h)[0]
                    _sel_idx = cp.asarray(_sel_idx_h)
                    if _places is not None:
                        _places.move(np.where(_sel_h, _gain, 0), _cold, _hot)
                        _held_h[_sel_idx_h, i2 : i1 + 1] = _held_h[_sel_idx_h, i2 : i1 + 1][:, ::-1]

                    _be = (_occ_now[:, i1] == 0) & (_occ_now[:, i2] == 0)
                    _empty_census["pairs"] += _n_pairs
                    _empty_census["acc"] += int(_sel_idx_h.shape[0])
                    # both_empty terms accumulate on device; flushed once
                    # per chunk (was 2 int() syncs per pair).
                    _ec_dev[0] += _be.sum()
                    _ec_dev[1] += (sel & _be).sum()

                    # Audit BEFORE current_lls is overwritten: old_lls is a
                    # VIEW into current_lls, so accepted rows lose their old
                    # values at the update below. Cold pair only (i2 == 0):
                    # column 0 of the slice is the cold cell whose diff is
                    # credited to log_like[0].
                    if _audit and i2 == 0:
                        if _sel_h.any():
                            _bh = _to_numpy(band_inds_now[:, 0])
                            _w0 = _to_numpy(walker_inds_now[:, i2])
                            _w1 = _to_numpy(walker_inds_now[:, i1])
                            _oldh = _to_numpy(old_lls)
                            _newh = _to_numpy(new_lls)
                            for _r in np.where(_sel_h)[0]:
                                logger.info(
                                    "[TEMPER_AUDIT] accepted cold swap band=%d: "
                                    "(T0,w%d) ll %.3f -> %.3f (credit %+.3f) | "
                                    "(T1,w%d) ll %.3f -> %.3f",
                                    int(_bh[_r]), int(_w0[_r]),
                                    float(_oldh[_r, 0]), float(_newh[_r, 0]),
                                    float(_newh[_r, 0] - _oldh[_r, 0]),
                                    int(_w1[_r]),
                                    float(_oldh[_r, 1]), float(_newh[_r, 1]),
                                )

                    current_lls[_sel_idx, i2 : i1 + 1] = new_lls[_sel_idx]

                    # Reverse the swaps that were not accepted. A skipped
                    # (sourceless) pair has paccept == 0.0 > log(u), i.e. it
                    # is always "accepted", so ``~sel`` is already a subset
                    # of the live pairs -- the mask below is a guard, not a
                    # behavior change (reverting an un-done zero exchange
                    # would be a no-op anyway). Host mask arithmetic: the
                    # slab swap wants host indices anyway (swap_rows'
                    # asnumpy is then free).
                    _rej_h = ~_sel_h
                    if _rows_live_h is not None:
                        _live_mask_h = np.zeros(_n_pairs, dtype=bool)
                        _live_mask_h[_rows_live_h] = True
                        _rej_h &= _live_mask_h
                    buffer_obj.swap_template_slots(
                        buffer_i1_h[_rej_h], buffer_i2_h[_rej_h])

                    if _skip_empty:
                        # Accepted swaps move the templates, so the cells'
                        # occupancy moves with them (this is what makes the
                        # pair-level skip exact further down the ladder).
                        _o1 = _occ_dyn[:, i1].copy()
                        _occ_dyn[_sel_idx, i1] = _occ_dyn[_sel_idx, i2]
                        _occ_dyn[_sel_idx, i2] = _o1[_sel_idx]

                    # bincount accumulation: several grid rows share a band
                    # (one per walker), and fancy-index ``+=`` collapses
                    # duplicate indices (arr[[1,1,1]] += 1 increments ONCE).
                    # The counters must add one per row, not one per band.
                    # NOTE: guard empty inputs — numpy.bincount([]) returns
                    # zeros, but CuPy's bincount computes max(x) first and
                    # raises on a zero-size array (no accepted swaps in a
                    # chunk is the common case).
                    _nb_tot = band_swaps_accepted.shape[0]
                    if _sel_idx_h.size:
                        band_swaps_accepted[:, i2] += cp.bincount(
                            band_inds_now[_sel_idx, 0], minlength=_nb_tot
                        ).astype(band_swaps_accepted.dtype)
                    if band_inds_now.size:
                        band_swaps_proposed[:, i2] += cp.bincount(
                            band_inds_now[:, 0], minlength=_nb_tot
                        ).astype(band_swaps_proposed.dtype)

                    # Accepted cells trade their (temp, walker) labels in the
                    # sorter so the sources follow their templates.
                    if _sel_idx_h.size:
                        specials_i1 = band_sorter.get_special_band_index(
                            i1, walker_inds_now[_sel_idx, i1],
                            band_inds_now[_sel_idx, i1]
                        )
                        specials_i2 = band_sorter.get_special_band_index(
                            i2, walker_inds_now[_sel_idx, i2],
                            band_inds_now[_sel_idx, i2]
                        )
                        band_sorter.exchange_cell_labels(
                            specials_i1, i1, walker_inds_now[_sel_idx, i1],
                            specials_i2, i2, walker_inds_now[_sel_idx, i2],
                            bands=band_inds_now[_sel_idx, i2],
                        )
                    _tmark_end(tm, "temper_accept", _tm_acc)

                # COVERAGE MARK: per-chunk teardown -- census sync, the
                # ll_change_log scatter and the deferred-label flush.
                _tm_teardown = _tmark_start(tm)
                # Flush the device-accumulated census terms: ONE sync per
                # chunk instead of two per rung pair.
                _ec_h = _to_numpy(_ec_dev)
                _empty_census["both_empty"] += int(_ec_h[0])
                _empty_census["acc_both_empty"] += int(_ec_h[1])

                diffs = current_lls - current_lls_orig
                # ``=`` (not ``+=``): each (temp, walker, band) cell is
                # visited exactly once per tempering pass.
                ll_change_log_temp[
                    (
                        buffer_obj.unique_band_combos[:, 0],
                        buffer_obj.unique_band_combos[:, 1],
                        buffer_obj.unique_band_combos[:, 2],
                    )
                ] = diffs.flatten()
                # CHUNK-BOUNDARY FLUSH (GB_CELL_LABEL_DEFERRED): the next
                # chunk opens by reading the labels -- the alive-cell
                # occupancy census above and ``_cached_get_buffer``, whose
                # ``sources_now_map`` is a row-index map built FROM them
                # and then frozen on the buffer. Both must see materialized
                # labels, so the window flushes here (staying open: the
                # slots re-anchor onto the labels the table now holds).
                band_sorter.flush_cell_labels()
                _tmark_end(tm, "temper_teardown", _tm_teardown)
                num_bands_run += num_bands_preload_temp

            # ---- LADDER RESTORATION for compacted INERT rows ----
            # THE CORRECTNESS TRAP of GB_TEMPER_COMPACT_ROWS. An inert
            # pair scores ``paccept == 0.0``, and ``0.0 > log(u)`` holds
            # unconditionally (``cp.random.uniform`` is [0, 1), so
            # ``log(u) < 0`` always), so today every inert row is recorded
            # as an ACCEPTED swap that moves nothing -- +1 to both
            # ``band_swaps_accepted`` and ``band_swaps_proposed``, at every
            # one of the ``ntemps - 1`` rungs. Those counters drive
            # ``_adapt_band_temps``, so dropping the rows without this
            # restoration would move the temperature ladder of every
            # PARTIALLY occupied band (a fully inert band is unaffected
            # either way -- its ratio column is all-ones, whose
            # differences are already zero).
            #
            # The contribution is deterministic, so it is added back
            # analytically rather than simulated. Shut-off rows are
            # deliberately NOT restored (see the knob docstring).
            if _n_inert_rows_unit > 0 and _inert_bands_unit is not None:
                _nb_tot_u = band_swaps_accepted.shape[0]
                _inert_bc = cp.bincount(
                    _inert_bands_unit, minlength=_nb_tot_u
                ).astype(band_swaps_accepted.dtype)
                # Same +1 at every rung -> one broadcast column add.
                band_swaps_accepted += _inert_bc[:, None]
                band_swaps_proposed += _inert_bc[:, None]
                # Keep the two independent accept counters reconciled:
                # the always-on [GB_TEMPER_CHECK] cross-check compares the
                # host census against band_swaps_accepted.sum(), and an
                # unrestored census would trip a spurious MISMATCH warning.
                _n_rungs_u = self.ntemps - 1
                _inert_pairs_u = _n_inert_rows_unit * _n_rungs_u
                _empty_census["pairs"] += _inert_pairs_u
                _empty_census["acc"] += _inert_pairs_u
                _empty_census["both_empty"] += _inert_pairs_u
                _empty_census["acc_both_empty"] += _inert_pairs_u

            # CENSUS-HOIST INVARIANT (GB_TEMPER_CENSUS_HOIST): the hoisted
            # occupancy is only valid while the alive mask is frozen for
            # the whole unit. Checked here rather than trusted -- one
            # reduction + one sync per unit, against ~590 full-table
            # sorts saved.
            if _census_hoist:
                _inds_sum_end = int(band_sorter.main_band_sorter.inds.sum())
                assert _inds_sum_end == _inds_sum_unit, (
                    f"{self.name}: alive-source count changed inside "
                    f"run_tempering unit {tmp} "
                    f"({_inds_sum_unit} -> {_inds_sum_end}) -- the hoisted "
                    f"occupancy census (GB_TEMPER_CENSUS_HOIST) is invalid. "
                    f"Births/deaths must not reach the tempering loop."
                )

            # UNIT-BOUNDARY FLUSH + CLOSE: everything below reads labels --
            # add_cold_chain_sources_to_residual goes through get_subset
            # (temp == 0) and reads subset.walker_inds, and the standing
            # special_index_check alarm must judge FLUSHED state.
            band_sorter.flush_cell_labels(close=True)

            with _tspan(getattr(self, "_prop_timer", None), "temper_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model,
                    band_sorter,
                    extra_bool=self._tempering_open_close_mask(
                        band_sorter, units, bool_remainder),
                )
            # Once-per-unit label-consistency alarm: replaces the per-pair
            # device asserts inside exchange_cell_labels (now gated behind
            # GB_INDEX_ASSERTS -- 2026-08-27 pair-loop de-sync). One kernel
            # + one sync per unit instead of two per rung pair.
            assert bool(band_sorter.special_index_check), (
                f"{self.name}: sorter special-index inconsistency after "
                f"tempering unit {tmp} -- a permuted-swap relabel diverged."
            )
            if _audit:
                # Per-unit reconcile: with this parity class closed back
                # into the parent residual, the TRUE cold-walker ll delta
                # across the unit must equal the credited delta
                # (ll_change_log_temp[0] growth). A nonzero MISMATCH row
                # localizes the drift to this unit's bands and walker.
                _true_now = _to_numpy(model.analysis_container_arr.likelihood())
                _cred_now = _to_numpy(ll_change_log_temp[0].sum(axis=-1))
                _dtrue = _true_now - _audit_true_prev
                _dcred = _cred_now - _audit_cred_prev
                logger.info(
                    "[TEMPER_AUDIT] unit %d (bands %% %d == %d): true cold "
                    "delta %s | credited %s | MISMATCH %s",
                    tmp, units, bool_remainder,
                    np.array2string(_dtrue, precision=3),
                    np.array2string(_dcred, precision=3),
                    np.array2string(_dtrue - _dcred, precision=3),
                )
                _audit_true_prev = _true_now
                _audit_cred_prev = _cred_now

        _ec = _empty_census
        if _ec["pairs"]:
            logger.info(
                f"[GB_TEMPER_EMPTY {self.name}] permuted swap pairs "
                f"{_ec['pairs']}: BOTH CELLS EMPTY "
                f"{_ec['both_empty']} ({100.0 * _ec['both_empty'] / _ec['pairs']:.1f}%); "
                f"accepted {_ec['acc']} of which "
                f"{_ec['acc_both_empty']} "
                f"({100.0 * _ec['acc_both_empty'] / max(_ec['acc'], 1):.1f}%) "
                f"were empty-vs-empty and moved NOTHING (paccept==0 always "
                f"passes). This is the share of run_tempering's cost that "
                f"buys no mixing."
            )
            # ALWAYS-ON cross-check (2026-08-27 pair-loop de-sync): the
            # census 'acc' above is accumulated on the HOST from the
            # per-pair accept pulls; band_swaps_accepted is accumulated on
            # the DEVICE by per-pair bincounts over the same accept sets.
            # Two independent counters of the same events -- if the index
            # rework ever miscounts or misroutes an accepted swap, they
            # cannot agree. (The per-unit special_index_check assert and
            # the after-tempering ledger-vs-residual drift guard cover the
            # relabel and the credit respectively.)
            try:
                _bs_acc = int(_to_numpy(band_swaps_accepted.sum()))
                _bs_cold = int(_to_numpy(band_swaps_accepted[:, 0].sum()))
                if _bs_acc == _ec["acc"]:
                    logger.info(
                        f"[GB_TEMPER_CHECK {self.name}] census/device accept "
                        f"counters MATCH: {_ec['acc']} accepted "
                        f"({_bs_cold} at the cold pair); unit label checks "
                        f"passed; cap-vetoed so far this process "
                        f"{int(getattr(self, '_temper_cap_vetoed', 0))}"
                        f"{'' if _swap_cens_t is not None else ' (gate off)'}.")
                else:
                    logger.warning(
                        f"[GB_TEMPER_CHECK {self.name}] accept-counter "
                        f"MISMATCH: host census {_ec['acc']} vs device "
                        f"band counter {_bs_acc} -- the permuted-swap "
                        f"index plumbing disagrees with itself; treat this "
                        f"propose's swaps as suspect and report.")
            except Exception:
                pass

        _sc = _skip_census
        if _sc["cells"]:
            _skipped = _sc["cells"] - _sc["filled"]
            _mb = band_sorter.main_band_sorter
            _bands_occ = int(cp.unique(_mb.band_inds[_mb.inds]).shape[0]) if int(
                _mb.inds.sum()) else 0
            logger.info(
                f"[GB_TEMPER_SKIP {self.name}] empty-cell skip "
                f"{'ON' if _skip_empty else 'OFF'}: cells {_sc['cells']} "
                f"(occupied {_sc['occ_cells']}, "
                f"{100.0 * _sc['occ_cells'] / _sc['cells']:.1f}%), "
                f"slabs filled {_sc['filled']}, skipped {_skipped} "
                f"({100.0 * _skipped / _sc['cells']:.1f}%); swap pairs "
                f"{_sc['pairs']}, scored {_sc['pairs_scored']} "
                f"({100.0 * _sc['pairs_scored'] / max(_sc['pairs'], 1):.1f}%); "
                f"sub-bands with any source {_bands_occ} of "
                f"{len(self.band_edges) - 1}."
            )

        if adapt_band_temps:
            self._adapt_band_temps(band_temps, band_swaps_accepted, band_swaps_proposed)

        ll_change_sum_temp = ll_change_log_temp.sum(axis=-1)

        return ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed

    def _swap_shutoff_ok(self, w_a, w_b, bands):
        """Per-pair bool: is neither side of this band swap frozen?

        A shut-off (walker, band) is frozen whole -- "no RJ of any kind, at
        any temperature, and no tempering swaps", the per-band valve's own
        rule (2026-08-28), applied to its per-walker twin. Transporting a
        band INTO a frozen pair would hand it sources it has decided it is
        done with, and OUT of one would undo the freeze by the back door.

        Vacuously True with the valve off (``_rj_band_shutoff_w`` unbound).
        Only reached through :meth:`_swap_cap_ok`.

        Args:
            w_a (xp.ndarray): Walker index of side A per swap pair.
            w_b (xp.ndarray): Walker index of side B per swap pair.
            bands (xp.ndarray): Band index per swap pair.

        Returns:
            xp.ndarray or bool: Bool per pair (True = neither side shut), or
            the scalar True when no shut table is bound.
        """
        shut = getattr(self, "_rj_band_shutoff_w", None)
        if shut is None:
            return True
        xp = get_array_module(bands)
        b = xp.asarray(bands).astype(xp.int64)
        s = xp.asarray(shut)
        return ~(s[xp.asarray(w_a), b] | s[xp.asarray(w_b), b])
