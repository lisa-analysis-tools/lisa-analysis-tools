"""The loop of in-model repeats over many binaries at once, and when a binary stops.
"""

from __future__ import annotations

import itertools
import os
import logging
import numpy as np
from ....utils.utility import asnumpy
from .bands import pack_special_index

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _env_int, _to_numpy
from .common import _CONVERGE_POLL_EVERY
from .diagnostics import _inmodel_trace_knobs_active
from .optional.caps import _cap_dest_band, _cap_with_inmodel_headroom
from .tempering import (
    _ar_freeze_rows,
    _ar_rebase_slot_labels,
    _assert_active_slot_labels_unique,
    _vert_all_rungs_on,
    _vert_at_refit_on,
    _vert_exact_price_on,
)
from .timing import _tmark_end, _tmark_start, _tspan

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def _resolve_inmodel_repeats(branch_name, class_name, kwarg_value, default):
    """Resolve a per-provenance-class in-model repeat count.

    Mirrors :func:`_resolve_rj_flip_fraction` (kwarg > env > ``default``):
    ``default`` is the mode default the caller chose (user ruling
    2026-08-15 — search: newborn 200 / survivor 25; PE: the move's
    ``num_repeat_proposals``, stock 100, for BOTH classes); a user env
    ``{BRANCH}_INMODEL_REPEATS_{CLASS}`` overrides it, an explicit kwarg
    (``inmodel_repeats_newborn`` / ``inmodel_repeats_survivor``)
    overrides both. Budgets are FIXED — never adaptive or early-exit —
    so the per-class chunk sequences keep the rigid shapes CUDA-graph
    capture needs (the level-1 convergence rule, ``GB_INMODEL_CONVERGE``,
    is the separate mechanism that may retire rows early). Called twice by
    the :class:`GBSpecialBase` constructor; the v9 launchers export
    ``GB_INMODEL_REPEATS_NEWBORN=100`` / ``GB_INMODEL_REPEATS_SURVIVOR=50``
    (``recipe.apply_inmodel_repeats`` sets 25 / 25 at the ``full_pe`` entry).

    Args:
        branch_name (str): Move branch; names the env knob.
        class_name (str): ``"newborn"`` or ``"survivor"``.
        kwarg_value (int or None): The explicit constructor kwarg.
        default (int): The mode default (:func:`_inmodel_repeats_mode_defaults`).

    Returns:
        int: Repeats per pass for that class, ``>= 1``.

    Raises:
        ValueError: When the resolved value is ``< 1``.
    """
    value = kwarg_value
    if value is None:
        value = os.environ.get(
            f"{str(branch_name).upper()}_INMODEL_REPEATS_"
            f"{str(class_name).upper()}",
            None,
        )
    if value is None:
        value = default
    value = int(value)
    if value < 1:
        raise ValueError(
            f"inmodel_repeats_{class_name} must be >= 1, got {value}."
        )
    return value


def _resolve_converge_knob(branch_name, knob, kwarg_value, default, cast,
                           family: str = "INMODEL_CONVERGE"):
    """Resolve one ``{BRANCH}_{FAMILY}[_<KNOB>]`` setting.

    Same precedence as every other move knob (:func:`_resolve_rj_flip_fraction`,
    :func:`_resolve_inmodel_repeats`): explicit kwarg > environment >
    ``default``. ``knob`` is the suffix ("" for a family's master switch),
    ``cast`` the value constructor -- :func:`_converge_cast_mode`,
    ``int``, ``float`` or :func:`_converge_cast_classes`.

    One generic resolver rather than a dozen near-identical ones: these
    knobs are two features' surface and their only difference is the cast.

    TWO FAMILIES, and they are deliberately siblings rather than nested:

    * ``INMODEL_CONVERGE`` -- the per-ROW newborn rule (scope 1);
    * ``INMODEL_GROUP``    -- the per-(walker, band) in-GROUP rule (scope 2).

    ⚠ ``family`` exists because the group knobs were briefly resolved under
    the convergence family, i.e. as ``GB_INMODEL_CONVERGE_GROUP_*``, while
    every docstring, every ``[GB_IMGROUP]`` log line and the v9 submit
    script said ``GB_INMODEL_GROUP_*``. An unrecognized env var is SILENTLY
    IGNORED, so that mismatch did not fail anything -- it just left the
    whole group rule off in a run whose script, log header and drift guard
    all claimed it was on. The documented spelling is now the real one, and
    the old one is still honoured (with a warning) so no draft runbook
    written against it silently does nothing either.

    Called by the :class:`GBSpecialBase` constructor for the whole
    ``GB_INMODEL_CONVERGE*`` / ``GB_INMODEL_GROUP*`` surface, and by the
    launcher preflight heredoc, which resolves the exported knobs against
    sentinel defaults and refuses to launch if a value does not come back.

    Args:
        branch_name (str): Move branch; the env prefix (``GB`` / ``VGB``).
        knob (str): Suffix, e.g. ``"iters"`` -> ``GB_INMODEL_CONVERGE_ITERS``;
            ``""`` for the family's master switch.
        kwarg_value: Explicit constructor kwarg, or ``None``.
        default: Value used when neither the kwarg nor the env var is set.
        cast (callable): Applied to the chosen value.
        family: ``"INMODEL_CONVERGE"`` (default) or ``"INMODEL_GROUP"``.

    Returns:
        object: The cast value (its type is set by ``cast``).
    """
    value = kwarg_value
    if value is None:
        base = f"{str(branch_name).upper()}_{family}"
        env = f"{base}_{str(knob).upper()}" if knob else base
        value = os.environ.get(env, None)
        if value is None and family == "INMODEL_GROUP":
            legacy_base = f"{str(branch_name).upper()}_INMODEL_CONVERGE_GROUP"
            legacy = (f"{legacy_base}_{str(knob).upper()}" if knob
                      else legacy_base)
            value = os.environ.get(legacy, None)
            if value is not None:
                logger.warning(
                    "%s is the OLD spelling of %s and is honoured here, but "
                    "it is not the documented name -- export %s instead.",
                    legacy, env, env)
    if value is None:
        value = default
    return cast(value)


def _converge_cast_mode(value):
    """``off`` / ``observe`` / ``on`` -- the master switch is TRI-state.

    ``observe`` runs the whole rule under the UNCHANGED fixed budget and
    nothing else: no freezing, no early exit, no change to a single
    proposal. It only reports the repeat distribution the rule WOULD have
    produced. That is the paired negative control this feature needs
    before its defaults can be argued from anything but synthetic traces
    (``feedback_paired_negative_controls``), and it answers the one
    question that decides whether the mode is worth arming at all: if
    every row would retire at exactly the patience window, the rule is a
    constant budget of ``window`` and ``GB_INMODEL_REPEATS_NEWBORN`` says
    the same thing for free.

    ``0``/``false`` and ``1``/``true`` are accepted for ``off``/``on`` so
    the knob reads like every other switch in this file. Cast of the
    ``GB_INMODEL_CONVERGE`` master switch (stock default ``off``; the v9
    launchers export ``on``).

    Args:
        value (str or bool): Raw value.

    Returns:
        str: ``"off"``, ``"observe"`` or ``"on"``.

    Raises:
        ValueError: On any other value.
    """
    if isinstance(value, bool):
        return "on" if value else "off"
    v = str(value).strip().lower()
    alias = {"0": "off", "false": "off", "1": "on", "true": "on"}
    v = alias.get(v, v)
    if v not in ("off", "observe", "on"):
        raise ValueError(
            "inmodel_converge must be off/observe/on (0/1 accepted), "
            f"got {value!r}."
        )
    return v


def _converge_stage_allows(move) -> bool:
    """Is this move a SEARCH-stage move, i.e. may it stop on a plateau?

    A convergence-plateau stopping rule is OPTIONAL STOPPING on the
    chain's own likelihood trajectory: the law of the chain at that
    stopping time is not the target. Search is allowed to do that
    (``feedback_search_no_detailed_balance``); PE is not
    (``feedback_no_pe_maximization``), and the PE stages
    (``rj_fstat_pe`` / ``rj_prior_pe`` / ``rj_replace_pe``) are
    ``is_rj_prop`` moves on the same direct-batch path, so
    ``is_rj_prop`` alone is NOT a sufficient gate.

    The test is deliberately a DENY-list on the pe-named stage rather than
    the allow-list ``"search" in name`` that ``GB_REPLACE_FSTAT_MAX=auto``
    uses (``_replace_fstat_max``). An allow-list would silently disable
    the mode on the configurations that run a GB_MODE=search campaign
    THROUGH moves that are not search-named (the search cycle's own
    ``rj_prior_removal`` is one, and recipe.py documents whole campaigns
    doing it) -- a knob that quietly does nothing is worse here than one
    that arms a move the user did not picture, because the user exports it
    per RUN and the log line below names every move that armed. Called by
    the level-1 convergence and level-2 group gates, and imported by the
    launcher preflight.

    Args:
        move (GBSpecialBase): Any object with a ``name`` attribute.

    Returns:
        bool: False when the lower-cased name ends in ``_pe`` or contains
        ``_pe_`` (e.g. ``rj_fstat_pe``, ``rj_fstat_pe_residual``), else True.
    """
    name = str(getattr(move, "name", "") or "").lower()
    if name.endswith("_pe") or "_pe_" in name:
        return False
    return True


def _converge_cast_classes(value):
    """``"newborn,mature"`` -> ``frozenset``, validated against the two
    provenance classes :func:`_split_by_newborn` can emit.

    Cast of ``GB_INMODEL_CONVERGE_CLASSES`` (constructor default ``"newborn"``;
    the v9 launchers export ``newborn,mature``).

    Args:
        value (str or iterable of str): Comma-separated string or names.

    Returns:
        frozenset[str]: Non-empty subset of ``{"newborn", "mature"}``.

    Raises:
        ValueError: On an empty set or an unknown class name.
    """
    if isinstance(value, str):
        names = [v.strip().lower() for v in value.split(",") if v.strip()]
    else:
        names = [str(v).strip().lower() for v in value]
    bad = sorted(set(names) - {"newborn", "mature"})
    if bad or not names:
        raise ValueError(
            "inmodel_converge_classes must be a non-empty subset of "
            f"{{newborn, mature}}, got {value!r}."
        )
    return frozenset(names)


def _converge_cast_refill(value):
    """0/1/true/false -> bool for the column-refill switch.

    Also the cast of the ``GB_INMODEL_GROUP`` master switch. The v9 launchers
    export ``GB_INMODEL_GROUP=1`` and ``GB_INMODEL_CONVERGE_REFILL=1`` (the
    refill is used only by the direct RJ batch path, which v9 turns off with
    ``GB_RJ_DIRECT_BATCH=0``, so it is inert there).

    Args:
        value (str or bool): Raw value.

    Returns:
        bool: The switch.

    Raises:
        ValueError: On a string other than ``0`` / ``1`` / ``true`` / ``false``.
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v not in ("0", "1", "true", "false"):
            raise ValueError(
                f"inmodel_converge_refill must be 0/1, got {value!r}."
            )
        return v in ("1", "true")
    return bool(value)


def _converge_cast_scale(value):
    """``flat`` | ``per_source`` for the group threshold's normalization.

    Cast of ``GB_INMODEL_GROUP_SCALE`` (default ``flat``; v9 exports ``flat``).
    See :class:`_InModelGroupState` for what each mode does.

    Args:
        value (str): Raw value.

    Returns:
        str: ``"flat"`` or ``"per_source"``.

    Raises:
        ValueError: On any other value.
    """
    v = str(value).strip().lower()
    if v not in ("flat", "per_source"):
        raise ValueError(
            f"inmodel_group_scale must be flat/per_source, got {value!r}.")
    return v


def _scale_dll_with_window(branch_name=None) -> bool:
    """Should the SURVIVOR threshold be rescaled with its window?

    Default FALSE (user ruling 2026-09-27: "keep this at 4"). The
    rescaling held ``thresh/window`` constant, which left the survivor
    class judged at 0.80 lnL while the newborn class and the per-(walker,
    band) valve both used D/2 = 4.0. Three gates asking the same question
    with two different thresholds is what let a band full of converged
    rows keep clearing the valve's tolerance.

    ``{BRANCH}_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW=1`` (or the
    ``GB_``-prefixed or unprefixed name, checked in that order) restores the
    old behaviour. Unset in the v9 launchers.

    Args:
        branch_name (str, optional): Move branch for the first lookup.

    Returns:
        bool: True when the first set name holds a value other than
        ``0`` / ``""`` / ``false`` / ``no`` / ``off``; False when none is set.
    """
    for _n in ((f"{branch_name.upper()}_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW",)
               if branch_name else ()) + (
                   "GB_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW",
                   "INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW"):
        v = os.environ.get(_n)
        if v is not None:
            return v.strip() not in ("0", "", "false", "False", "no", "off")
    return False


def _converge_cast_window(value):
    """Cast a patience window (``*_ITERS`` knobs) to ``int >= 1``.

    Used for ``GB_INMODEL_CONVERGE_ITERS`` (v9: 250; ``gb_search_2``: 100) and
    ``GB_INMODEL_GROUP_ITERS`` (v9: 3; ``gb_search_2``: 1, from
    ``GB_SEARCH_2_INMODEL_GROUP_ITERS``); imported by the launcher preflight.

    Raises:
        ValueError: When the value is ``< 1``.
    """
    value = int(value)
    if value < 1:
        raise ValueError(
            f"inmodel_converge_iters must be >= 1, got {value}."
        )
    return value


def _converge_cast_swap_frac(value):
    """Cast a fraction knob to ``float`` in ``(0, 1]``.

    Used for ``GB_INMODEL_CONVERGE_STOP_FRAC`` and
    ``GB_INMODEL_CONVERGE_GATE_FRAC`` (both 0.5 in v9).

    Raises:
        ValueError: When the value is outside ``(0, 1]``.
    """
    value = float(value)
    if not (0.0 < value <= 1.0):
        raise ValueError(
            f"inmodel_converge_swap_frac must be in (0, 1], got {value}."
        )
    return value


def _inmodel_accept_kernel_on() -> bool:
    """Whether the fused in-model gate/accept kernels are armed.

    ``GB_INMODEL_ACCEPT_KERNEL`` (default ``"0"`` -- OFF). When off, the
    in-model repeat loop runs the historical python chain byte-for-byte; when
    on, the ~110-150 per-repeat array-library launches of the pre-score gate
    chain and the post-score accept/bookkeeping chain collapse into 3 backend
    calls (``gb_inmodel_gate_compact`` + ``gb_inmodel_accept_apply``, see
    ``cutils/gf_routing_kernels.cu``).

    Read per call so tests can flip it; the read is nanoseconds against a
    block of kernel launches. The v9 launchers export
    ``GB_INMODEL_ACCEPT_KERNEL=0`` (python chain).

    Returns:
        bool: True when ``GB_INMODEL_ACCEPT_KERNEL == "1"``.
    """
    return os.environ.get("GB_INMODEL_ACCEPT_KERNEL", "0") == "1"


def _inmodel_repeats_mode_defaults(branch_name, num_repeat_proposals):
    """``(newborn, survivor)`` mode defaults for the per-class budgets.

    USER RULING 2026-08-15: search mode polishes newborns hard and mature
    survivors lightly (200 / 25); PE uses the move's plain
    ``num_repeat_proposals`` (stock 100) for BOTH classes -- which also
    keeps lite presets (``num_repeat_proposals=2``) cheap. The mode is
    read from ``{BRANCH}_MODE`` (the same env that seeds the stock
    ``gb.mode`` field; default ``"pe"``); a builder that sets the mode
    programmatically should pass ``inmodel_repeats_*_default`` kwargs
    instead (see the ctor resolution). In v9 the driver sets
    ``GB_MODE=search``, so the defaults are ``(200, 25)``, then overridden by
    ``GB_INMODEL_REPEATS_NEWBORN`` / ``_SURVIVOR`` (100 / 50) in
    :func:`_resolve_inmodel_repeats`.

    Args:
        branch_name (str): Move branch; names ``{BRANCH}_MODE``.
        num_repeat_proposals (int): The move's ``num_repeat_proposals``.

    Returns:
        tuple[int, int]: ``(newborn, survivor)`` default repeat counts.
    """
    if os.environ.get(f"{str(branch_name).upper()}_MODE", "pe") == "search":
        return 200, 25
    n = int(num_repeat_proposals)
    return n, n


def _split_by_newborn(merged, xp):
    """Partition a pooled-survivor dict by pick-time provenance.

    ``merged`` must carry a boolean ``"newborn"`` entry (True = the row
    was DEAD at pick time, i.e. an accepted birth; False = mature /
    death-rejected survivor). Compression is one ``xp.where`` per class (a
    single device sync each on CuPy) followed by integer gathers.

    Args:
        merged (dict): Parallel per-row arrays, including ``"newborn"``.
        xp (module): Array module of the arrays.

    Returns:
        list[tuple[str, dict]]: ``[(class_name, class_dict), ...]`` for the
        non-empty classes (``"newborn"`` first, then ``"mature"``), with the
        ``"newborn"`` key stripped and row order preserved within each class.
    """
    nb_mask = merged["newborn"]
    rest = {k: v for k, v in merged.items() if k != "newborn"}
    out = []
    for cls_name, cls_mask in (("newborn", nb_mask), ("mature", ~nb_mask)):
        idx = xp.where(cls_mask)[0]
        if int(idx.size) == 0:
            continue
        out.append((cls_name, {k: v[idx] for k, v in rest.items()}))
    return out


def _picked_batches(picked, cap):
    """Split a picked pool into sequential sub-blocks of at most ``cap`` rows.

    The STAGING batch cap (``GB_INMODEL_SETUP_BATCH``, 2026-08-21, user
    directive after the 1-yr OOM): the sig-het in-model reference stash is
    resident for every picked source of a repeat block SIMULTANEOUSLY and
    scales linearly with the picked count, so without a cap the stash
    residency is bounded only by the buffer capacity (``GB_N_SUBBANDS``) --
    at 1-yr Tobs that is ~71 GB and OOMs the device. Splitting the pool is
    EXACT: slabs are per-slot and same-band sources are never co-picked
    (serial-within-band invariant), so each sub-block's removal / setup /
    repeats / write-back touches only its own slots. Statistically
    identical, NOT bit-identical to the unbatched run (the accept-draw
    stream re-shapes per batch).

    ``cap <= 0`` or a pool already within the cap yields the ORIGINAL dict
    (identity -- the unbatched path is untouched); otherwise yields
    contiguous slices of every parallel array, order preserved.

    Used by ``_run_in_model_repeats`` for NON-vertical blocks only (vertical
    / converge blocks use :func:`_column_chunks`). In v9
    (``GB_INMODEL_SETUP_BATCH=2048``) that is ``vgb_pe``; the split fires only
    when one of its blocks exceeds the cap.

    Args:
        picked (dict): Parallel per-row arrays (must hold ``"ids"``).
        cap (int): Maximum rows per sub-block; ``<= 0`` disables.

    Yields:
        dict: The original dict, or contiguous row slices of it.
    """
    n = int(picked["ids"].shape[0])
    if cap <= 0 or n <= cap:
        yield picked
        return
    for start in range(0, n, cap):
        yield {k: v[start:start + cap] for k, v in picked.items()}


def _pool_column_key(pool, num_bands):
    """Per-row (walker, band) COLUMN id: ``walker * num_bands + band``.

    A vertical ladder column is every temperature of one walker's one
    sub-band; the in-model vertical swap pairs rows within a column only
    (same walker, same band, adjacent temps).

    Args:
        pool (dict): Must hold ``"walker_inds"`` and ``"band_inds"`` (xp arrays).
        num_bands (int): Number of sub-bands.

    Returns:
        xp.ndarray: Per-row int64 column id.
    """
    w = pool["walker_inds"]
    b = pool["band_inds"]
    return w.astype(np.int64) * int(num_bands) + b.astype(np.int64)


def _order_pool_by_column(pool, xp, num_bands):
    """Reorder a picked pool by ``(band, walker, temp)`` -- temperature LAST.

    User requirement 2026-09-10: when one (walker, band) column is run,
    ALL of its rungs must be staged together. With temperature as the
    innermost key a column is one contiguous run of rows in ladder order,
    so any contiguous cut that lands on a column boundary keeps every
    rung of every column in one block (:func:`_column_chunks`). Identity
    (the same dict object) when the pool is already in that order, so a
    pool the RJ direct path pre-ordered costs one comparison here.
    Row order carries no meaning for the repeat block itself: every
    per-row array is gathered by row, and the RNG stream is re-shaped per
    block exactly as it is by the staging cap.

    Args:
        pool (dict): Parallel per-row arrays with ``"ids"``, ``"temp_inds"``,
            ``"walker_inds"``, ``"band_inds"``.
        xp (module): Array module.
        num_bands (int): Number of sub-bands (unused by the sort itself).

    Returns:
        dict: ``pool`` itself when already ordered (or ``<= 1`` row), else a new
        dict with every array reordered.
    """
    n = int(pool["ids"].shape[0])
    if n <= 1:
        return pool
    t = xp.asarray(pool["temp_inds"]).astype(xp.int64)
    w = xp.asarray(pool["walker_inds"]).astype(xp.int64)
    b = xp.asarray(pool["band_inds"]).astype(xp.int64)
    # lexsort: the LAST key is primary -> (band, walker, temp).
    order = xp.lexsort(xp.stack((t, w, b)))
    if bool(xp.all(order == xp.arange(n))):
        return pool
    return {k: v[order] for k, v in pool.items()}


def _column_chunks(pool, width, num_bands):
    """Contiguous chunks of a COLUMN-ORDERED pool, at most ``width`` rows
    each, that NEVER split a (walker, band) column.

    The pool must come from :func:`_order_pool_by_column`. A chunk closes
    at the last column boundary within ``width`` rows of its start; a
    column wider than ``width`` (impossible once the caller floors
    ``width`` to a multiple of ``ntemps``, since a column holds at most
    one row per rung) is taken whole rather than split. Yields the
    original dict when it already fits. Used for the staging batch cap
    (``GB_INMODEL_SETUP_BATCH``, v9: 2048) on vertical / converge blocks.

    Args:
        pool (dict): Column-ordered parallel per-row arrays.
        width (int): Maximum rows per chunk; ``<= 0`` disables.
        num_bands (int): Number of sub-bands.

    Yields:
        dict: The original dict, or contiguous column-aligned row slices.
    """
    n = int(pool["ids"].shape[0])
    if width <= 0 or n <= width:
        yield pool
        return
    key = np.asarray(_to_numpy(_pool_column_key(pool, num_bands)))
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    bounds = np.r_[starts, n]
    s = 0
    while s < n:
        inside = bounds[(bounds > s) & (bounds <= s + width)]
        if inside.size:
            e = int(inside.max())
        else:  # a single column wider than the cap: never split it
            e = int(bounds[bounds > s].min())
        yield {k: v[s:e] for k, v in pool.items()}
        s = e


def _column_atomic_newborn(pool, xp, num_bands):
    """Lift the ``newborn`` flag to whole columns.

    The RJ direct path polishes newborn survivors and mature survivors in
    separate blocks (different repeat budgets). Splitting a column across
    the two classes would strand its rungs in different blocks; with
    vertical swaps on, a column with ANY newborn row is polished as a
    whole in the newborn class (the mature rungs simply get the newborn
    budget). Also used by the grouped flush (:func:`_grouped_flush_classes`),
    the production path.

    Args:
        pool (dict): Parallel per-row arrays with ``"newborn"``,
            ``"walker_inds"``, ``"band_inds"``.
        xp (module): Array module.
        num_bands (int): Number of sub-bands.

    Returns:
        dict: Shallow copy of ``pool`` with ``"newborn"`` replaced by the
        per-column OR of the flag.
    """
    nb = xp.asarray(pool["newborn"]).astype(bool)
    key = xp.asarray(_pool_column_key(pool, num_bands))
    uni, inv = xp.unique(key, return_inverse=True)
    col_nb = xp.zeros(int(uni.shape[0]), dtype=bool)
    col_nb[inv[nb]] = True
    out = dict(pool)
    out["newborn"] = col_nb[inv]
    return out


def _grouped_flush_classes(merged, xp, num_bands, column_atomic):
    """``[(class_name, class_dict), ...]`` for the GROUPED path's flush.

    THE BUG THIS CLOSES (2026-10-04, 6mo replica_pe relaunch). The grouped
    path (production: ``GB_RJ_DIRECT_BATCH=0``) split its pooled survivors
    by provenance PER ROW, so one (walker, band) column could put its
    newborn rungs in the first block and its mature rungs in the second.
    Every pooled row carries its PICK-TIME ``temp_inds``. With all-rungs
    swaps the first block swaps its carriers with RESIDENT NON-CARRIER
    rungs of the same column -- exactly the cells whose rows wait in the
    second class -- so those rows reach their block with a label the sorter
    no longer gives them. That block then priced and credited the wrong
    rung, and its all-rung table named one slot twice; the 2026-10-04
    re-base guard refused it ("the all-rung table and the block rows
    disagree"). Before that guard it ran silently, and births are what
    create the two-class columns: the prior-RJ sawtooth.

    With vertical swaps on, the pool is ordered by column and the newborn
    flag is lifted to whole columns -- the rule the RJ direct path has had
    since 2026-09-10 (:func:`_column_atomic_newborn`) -- so the classes are
    column-disjoint and no block can relabel a cell another block's rows
    still name. A mature rung in a newborn column takes the newborn budget
    (equal in PE, 25/25).

    Args:
        merged (dict): The pooled survivors (parallel per-row arrays with
            ``"newborn"``).
        xp (module): Array module.
        num_bands (int): Number of sub-bands.
        column_atomic (bool): Order by column and lift the newborn flag first
            (the caller passes ``temper_vertical and ntemps > 1``).

    Returns:
        list[tuple[str, dict]]: As :func:`_split_by_newborn`.
    """
    if column_atomic:
        merged = _order_pool_by_column(merged, xp, num_bands)
        merged = _column_atomic_newborn(merged, xp, num_bands)
    return _split_by_newborn(merged, xp)


def _converge_column_spans(pool, num_bands):
    """``[(col_id, start, stop), ...]`` for a COLUMN-ORDERED pool.

    One entry per ``(walker, band)`` column, in pool order, each naming the
    contiguous row range it occupies. The pool must have been through
    :func:`_order_pool_by_column`; a column that is not contiguous is a
    staging bug, not something to paper over, so it raises.

    Helper of ``GBSpecialBase._converge_refill_loop`` (direct RJ batch path,
    ``GB_RJ_DIRECT_BATCH`` stock default 1, with ``GB_INMODEL_CONVERGE`` on and
    refill); the v9 launchers run the grouped path (``GB_RJ_DIRECT_BATCH=0``),
    so it is not reached there.

    Args:
        pool (dict): Column-ordered parallel per-row arrays.
        num_bands (int): Number of sub-bands.

    Returns:
        list[tuple[int, int, int]]: ``(col_id, start, stop)`` per column.

    Raises:
        RuntimeError: When a column appears in more than one contiguous run.
    """
    key = np.asarray(_to_numpy(_pool_column_key(pool, num_bands)))
    n = int(key.shape[0])
    if n == 0:
        return []
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    bounds = np.r_[starts, n]
    spans = [
        (int(key[bounds[i]]), int(bounds[i]), int(bounds[i + 1]))
        for i in range(len(starts))
    ]
    if len({c for c, _, _ in spans}) != len(spans):
        raise RuntimeError(
            "convergence-driven in-model polish: the pool is not "
            "column-ordered -- a (walker, band) column appears in more "
            "than one contiguous run."
        )
    return spans


def _converge_refill(active, queue, width):
    """Top ``active`` up from ``queue`` without ever splitting a column.

    ``active`` / ``queue`` are lists of ``(col_id, start, stop)`` spans (see
    :func:`_converge_column_spans`). Columns move from the front of the
    queue into ``active`` while the total row count stays within ``width``;
    a single column wider than ``width`` is taken whole (the rule
    :func:`_column_chunks` already uses) but only into an EMPTY active set,
    so it never evicts carried-over work. Returns new lists; the inputs are
    not mutated. Helper of ``_converge_refill_loop`` (direct RJ batch path
    only; not reached in v9).

    Args:
        active (list[tuple[int, int, int]]): Spans being polished.
        queue (list[tuple[int, int, int]]): Pending spans.
        width (int): Row budget of the active set.

    Returns:
        tuple[list, list]: The new ``(active, queue)``.
    """
    active = list(active)
    queue = list(queue)
    rows = sum(stop - start for _, start, stop in active)
    while queue:
        _, start, stop = queue[0]
        w = stop - start
        if rows + w <= width or not active:
            active.append(queue.pop(0))
            rows += w
        else:
            break
    return active, queue


def _converge_take(pool, spans, xp):
    """The sub-pool holding exactly the rows of ``spans``, in span order.

    Helper of ``_converge_refill_loop`` (direct RJ batch path only; not
    reached in v9).

    Args:
        pool (dict): Parallel per-row arrays.
        spans (list[tuple[int, int, int]]): ``(col_id, start, stop)`` spans.
        xp (module): Array module.

    Returns:
        dict or None: Gathered sub-pool, or ``None`` for no spans.
    """
    if not spans:
        return None
    idx = np.concatenate(
        [np.arange(s, e, dtype=np.int64) for _, s, e in spans]
    )
    idx = xp.asarray(idx)
    return {k: v[idx] for k, v in pool.items()}


def _converge_gate_mask(t_i, n_gate, xp):
    """Which rows the ladder gate is allowed to wait on.

    ``True`` for rows currently on rung ``t < n_gate`` -- the COLD half by
    default. Evaluated on the live ``t_i``, because a vertical swap moves
    rows between rungs: the gate is a property of the rung, not of the row.

    ``n_gate=None`` (the whole ladder) and the degenerate case where the
    block happens to hold no gated row both fall back to "every row
    gates", so the gate can only ever shorten a block that has a cold rung
    to shorten it on -- never end one early because the pool's columns
    happen to be hot-only. ``n_gate`` comes from
    ``GB_INMODEL_CONVERGE_GATE_RUNGS`` (v9: 4). Imported by the launcher
    preflight.

    Args:
        t_i (xp.ndarray): Per-row current rung.
        n_gate (int or None): Number of gating rungs from the cold end.
        xp (module): Array module.

    Returns:
        xp.ndarray: Boolean mask, shape of ``t_i``.
    """
    if n_gate is None:
        return xp.ones(t_i.shape, dtype=bool)
    mask = t_i < int(n_gate)
    if not bool(mask.any()):
        return xp.ones(t_i.shape, dtype=bool)
    return mask


class _InModelConvergeState:
    """Per-ROW convergence bookkeeping, retired a COLUMN at a time.

    USER SPEC 2026-09-24 (two rulings, both load-bearing):

    * "convergence is determined for each individual temperature set per
      (band, walker)" -- the test runs on EVERY ROW (one ``(temp, walker,
      band)`` cell), on that row's own cell likelihood;
    * "they move on and off from the search together ... you can turn them
      off after they converged but cannot be removed from the active
      computing area until all temperatures have converged" -- a converged
      row is FROZEN (it stops proposing) but stays resident, and the whole
      ``(walker, band)`` column leaves the block only once every one of its
      rows is done. That is what keeps the vertical rung swaps legal: a
      swap needs both partners co-resident.

    The rule per row::

        G_row = running sum of ACCEPTED delta_ll     # lnL gained so far
        best  = max(best, G_row)                     # monotone
        converged when  seen >= window  and
                        best - best_at(seen - window) <= thresh

    ``best_at(seen - window)`` comes from a ``(window, n_rows)`` ring
    buffer. Read ``(thresh, window)`` as a RATE: a row is retired once its
    best improves by less than ``thresh / window`` lnL per repeat --
    D/2 = 4.0 over 50 repeats is 0.08 lnL/repeat.

    **Why the GAIN and not the cell likelihood itself.** ``G_row`` equals
    ``L_with(i) - L_with(0)`` exactly: every accepted move changes the
    cell's whole-model likelihood by precisely its ``delta_ll`` and a
    rejected one changes nothing. So the two differ by a per-row constant
    and the rule above is identical either way -- except where the
    constant MOVES, and it moves twice:

    * ``ll_ref`` is a SIG-HET value. Its absolute offset from exact is
      1-17 lnL on cold rungs (see the ``[GB_SIGHET ... AUDIT]`` line this
      method emits, and ``sighet_inmodel_accuracy_law``), i.e. well ABOVE
      a 4.0 threshold. That offset cancels in a delta and only in a delta
      -- ``_anchor_err`` exists to report exactly this.
    * production re-anchors that reference MID-BLOCK
      (``GB_SIGHET_REFRESH_EVERY=25``, ``..._DPHASE=0`` -> every source,
      every rung) and re-bases ``ll_ref`` against the new expansion point.
      An absolute statistic takes a discontinuity there every 25 repeats
      -- at the same cadence as the patience window.

    ``G_row`` is immune to both: it accumulates only MH deltas, each taken
    against whatever reference was live when the move was made. It is also
    free -- ``delta_ll`` and ``accept`` already exist at the accept site,
    where ``ll_change_log`` accumulates the same product per CELL. This
    keeps a per-ROW copy instead, because a vertical swap exchanges the
    per-cell ledgers while rows keep their own coordinates.

    Why NOT the cap gate's literal form (``improved = L > best + thresh``
    with a patience counter): that gate's clock is one whole sampler
    iteration, so a steadily improving cell posts > D/2 per tick. A tick
    HERE is one unthinned MH step, which turns the same code into a
    per-step test that retires a row mid-climb (measured: a trace gaining
    30 lnL over 60 repeats was retired at repeat 26 with 17.3 lnL still to
    come -- see ``tests/test_inmodel_converge.py``).

    State is keyed by SOURCE ID (the row's index in the band sorter), which
    a vertical swap does not touch -- the swap exchanges temperature
    LABELS, so a ``(temp, walker, band)`` key would follow the wrong row.
    It PERSISTS across generations, ring buffer included, or a carried-over
    row would have to re-earn the ``seen >= window`` warm-up before it
    could ever be retired.

    Built per provenance class by ``GBSpecialBase._converge_state_for`` for
    the search-stage RJ moves (grouped flush) when ``GB_INMODEL_CONVERGE`` is
    ``on`` or ``observe`` and the move is not PE-named. v9 values:
    ``GB_INMODEL_CONVERGE_ITERS=250`` (``gb_search_2``: 100),
    ``_ITERS_SURVIVOR=25``, ``_DLL=4.0``, ``_MAX=20000``, ``_STOP_FRAC=0.5``,
    ``_GATE_RUNGS=4``. Imported by the launcher preflight.

    Args:
        window (int): Patience window in repeats.
        thresh (float): Gain threshold over the window (lnL).
        max_repeats (int): Per-row repeat ceiling.
        stop_frac (float): Block stop fraction (read by the driver). Default ``1.0``.
        observe (bool): Observe-only mode (report, never freeze). Default False.
        n_gate (int, optional): Gating rungs from the cold end; ``None`` = all.
        refill (bool): Column refill (direct batch path only). Default False.
        cls_name (str, optional): Provenance class of this block.
        post_gate_repeats (int, optional): Repeats owed to an ungated row once
            its column's gated rungs are done; ``None`` = pre-2026-09-27 behaviour.

    Attributes:
        converged (set): Row ids retired by the rule.
        capped (set): Row ids retired by the ``max_repeats`` ceiling.
        released (set): Ungated row ids the block ended under (not judged).
        generations (int): Set by the driver, for the report.
    """

    def __init__(self, window, thresh, max_repeats, stop_frac=1.0,
                 observe=False, n_gate=None, refill=False,
                 cls_name=None, post_gate_repeats=None):
        self.window = int(window)
        self.thresh = float(thresh)
        self.max_repeats = int(max_repeats)
        self.stop_frac = float(stop_frac)
        #: which provenance class this block is (one class per block --
        #: ``_converge_state_for`` builds a state per class), and how many
        #: repeats an UNGATED row of that class is owed once its column's
        #: gated rungs have all finished.
        #:
        #: USER RULING 2026-09-27, the two-phase block: "up until then
        #: everything should be running until convergence based on its
        #: row"; then, once the coldest ``n_gate`` chains of a column are
        #: all either unpicked or converged, "the other rungs have births
        #: run minimum 100 steps and survivors run none".
        #:
        #: ``None`` restores the pre-ruling behaviour (ungated rows simply
        #: ride along until the block stops on stop_frac).
        self.cls_name = cls_name
        self.post_gate_repeats = (None if post_gate_repeats is None
                                  else max(0, int(post_gate_repeats)))
        self.observe = bool(observe)
        # LADDER GATE (user ruling 2026-09-24: "make sure the upper half of
        # temperatures do not hold us up, so once the lower have converged
        # we can move on"). Only rungs ``t < n_gate`` are tested, frozen and
        # allowed to gate the block's exit; hotter rungs keep sampling for
        # the whole block and are released unfrozen when it ends.
        #
        # WHY the hot rungs cannot be held to this test: a hot chain accepts
        # freely, so its gain RANDOM-WALKS rather than climbing, and the
        # running max of a random walk keeps creeping (record statistics) --
        # over a 50-repeat window that creep is easily > D/2. The hot rungs
        # would therefore be the last to "converge" while being the rungs
        # whose convergence means least, and the cold sources that ARE done
        # would wait on them.
        #
        # WHY they are not frozen either: they are the transport that feeds
        # good states down the ladder to the cold rungs still working. And
        # it is nearly free -- the gate is what ends the block early, so the
        # hot rungs were never going to run long once it fires.
        self.n_gate = None if n_gate is None else max(1, int(n_gate))
        self.refill = bool(refill)
        self.generations = 0     # filled in by the driver, for the report
        self.released = set()    # ungated rows the block ended under
        self._gated = {}         # row id -> was it gated at block end
        self._best = {}          # row id -> running max of G_row
        self._ring = {}          # row id -> (window,) best-at-repeat ring
        self._seen = {}          # row id -> repeats the row was PRESENT for
        self._at = {}            # row id -> repeat at which it froze
        self._gain = {}          # row id -> running sum of accepted deltas
        self.converged = set()   # rows retired by the rule
        self.capped = set()      # rows retired by the max_repeats ceiling

    # -- block plumbing -------------------------------------------------
    def gather(self, rows):
        """Host arrays for ``rows`` (source ids), in that order.

        Args:
            rows (list[int]): Source ids.

        Returns:
            tuple[np.ndarray, ...]: ``(best, ring, seen, gain, done, at)``; ``ring``
            is ``(window, n)``, the rest ``(n,)``. Unseen rows get ``-inf`` /
            0 / False.
        """
        n = len(rows)
        best = np.empty(n, dtype=np.float64)
        ring = np.empty((self.window, n), dtype=np.float64)
        seen = np.empty(n, dtype=np.int64)
        gain = np.empty(n, dtype=np.float64)
        done = np.empty(n, dtype=bool)
        at = np.zeros(n, dtype=np.int64)
        for i, r in enumerate(rows):
            best[i] = self._best.get(r, -np.inf)
            hist = self._ring.get(r)
            ring[:, i] = -np.inf if hist is None else hist
            seen[i] = self._seen.get(r, 0)
            gain[i] = self._gain.get(r, 0.0)
            done[i] = r in self.converged
            at[i] = self._at.get(r, 0)
        return best, ring, seen, gain, done, at

    def absorb(self, rows, best, ring, seen, gain, done, at=None,
               gated=None):
        """Fold a finished block's arrays back into the persistent state.

        ``gated`` is the ladder-gate mask as it stood when the block ended
        (rung membership moves under the vertical swaps, so it is a
        block-end fact, not a property of the row). Ungated rows are
        recorded as RELEASED rather than converged or capped: the block
        stopped because the cold half was done, and nothing was concluded
        about them.

        Args:
            rows (list[int]): Source ids, aligned with the arrays.
            best, ring, seen, gain, done (array-like): As :meth:`gather` returns
                them, after the block (numpy or cupy).
            at (array-like, optional): Repeat at which each row froze (0 = not).
            gated (array-like, optional): Block-end ladder-gate mask; default
                all True.
        """
        best = np.asarray(_to_numpy(best), dtype=np.float64)
        ring = np.asarray(_to_numpy(ring), dtype=np.float64)
        seen = np.asarray(_to_numpy(seen), dtype=np.int64)
        gain = np.asarray(_to_numpy(gain), dtype=np.float64)
        done = np.asarray(_to_numpy(done), dtype=bool)
        at = (np.zeros(len(rows), dtype=np.int64) if at is None
              else np.asarray(_to_numpy(at), dtype=np.int64))
        gated = (np.ones(len(rows), dtype=bool) if gated is None
                 else np.asarray(_to_numpy(gated), dtype=bool))
        for i, r in enumerate(rows):
            self._best[r] = float(best[i])
            self._ring[r] = ring[:, i].copy()
            self._seen[r] = int(seen[i])
            self._gain[r] = float(gain[i])
            self._gated[r] = bool(gated[i])
            if at[i]:
                self._at[r] = int(at[i])
            if done[i] and gated[i]:
                self.converged.add(r)
            elif not gated[i]:
                self.released.add(r)
            elif self._seen[r] >= self.max_repeats:
                self.capped.add(r)
                self._at.setdefault(r, self._seen[r])

    def row_retired(self, row):
        """Is this ROW frozen (converged by the rule, or at the ceiling)?

        ``released`` does NOT count: an ungated hot rung the block ended
        under was never judged, and must not be reported as if it had
        converged.
        """
        return row in self.converged or row in self.capped

    def column_retired(self, rows):
        """Can this COLUMN leave? When every GATED rung of it is done.

        "All temperatures travel together" still holds -- the column leaves
        whole, and nothing is removed from the buffer while the block runs.
        What the ladder gate changes is only WHICH rungs get a vote: the
        cold half decides, the hot half comes along.
        """
        gated = [r for r in rows if self._gated.get(r, True)]
        if not gated:          # a column with no cold rung in this pool
            gated = list(rows)
        return all(self.row_retired(r) for r in gated)

    def clock(self, row):
        """Repeats this row was PRESENT for -- what the ring and the
        ceiling are measured in. Advances for frozen rows too."""
        return int(self._seen.get(row, 0))

    def repeats(self, row):
        """Repeats this row NEEDED: where it froze, or the clock if it is
        still running. This is the number the report and any cost
        comparison against the fixed budget want."""
        if self.row_retired(row) and row in self._at:
            return int(self._at[row])
        return self.clock(row)

    def gain(self, row):
        """Return the running sum of accepted ``delta_ll`` for ``row`` (0.0 if unseen)."""
        return float(self._gain.get(row, 0.0))

    def report(self, name, cls_name, col_of_row, rows, budget,
               observe=False):
        """One ``[GB_IMCONV]`` line for a finished in-model phase.

        ``col_of_row`` maps each row id to its ``(walker, band)`` column id,
        so the line can say how many COLUMNS fully retired (the unit the
        user's "all temperatures travel together" rule is about) alongside
        the per-row repeat distribution. Emitted from the grouped RJ flush
        (and a calibration line follows the headline). Logging only.

        Args:
            name (str): Move name.
            cls_name (str): Provenance class.
            col_of_row (dict): ``{row id: column id}``.
            rows (list[int]): Row ids of the phase; no-op when empty.
            budget (int): The fixed repeat budget the mode replaces.
            observe (bool): Tag the line OBSERVE-ONLY. Default False.
        """
        if not rows:
            return
        reps = np.array([self.repeats(r) for r in rows], dtype=np.int64)
        gains = np.array([self.gain(r) for r in rows], dtype=np.float64)
        conv = np.array([r in self.converged for r in rows])
        capd = np.array([r in self.capped for r in rows])
        rel = np.array([r in self.released for r in rows])
        gated = np.array([self._gated.get(r, True) for r in rows])
        cols = {}
        for r in rows:
            cols.setdefault(col_of_row[r], []).append(r)
        col_done = sum(1 for rs in cols.values() if self.column_retired(rs))
        budget = int(budget)
        floor = self.window + 1          # the earliest the rule can fire

        def _pc(a, q):
            """``q``-th percentile of ``a`` as a float (NaN when empty)."""
            return float(np.percentile(a, q)) if a.size else float("nan")

        # ---- LINE 1: what happened, and what it cost -------------------
        # ``work`` is against the FIXED budget this mode replaces: below
        # 1.0 the phase did less in-model work than the budget would have.
        # Repeats only -- a refill's extra block setups are reported
        # separately because they are priced in setups, not repeats.
        logger.info(
            "[GB_IMCONV %s] %s%s: %d row(s) in %d column(s) over %d "
            "generation(s) -- converged %d (%.1f%%), at the %d-repeat "
            "ceiling %d (%.1f%%), released unjudged (hot rungs) %d "
            "(%.1f%%); columns fully retired %d/%d; work = %.2fx a fixed "
            "%d-repeat budget, plus %d extra block setup(s) from the "
            "refill (window %d, dll %.2f = %.3f lnL/repeat, floor %d).",
            name, cls_name, " OBSERVE-ONLY" if observe else "",
            len(rows), len(cols), max(self.generations, 1),
            int(conv.sum()), 100.0 * conv.mean(),
            self.max_repeats, int(capd.sum()), 100.0 * capd.mean(),
            int(rel.sum()), 100.0 * rel.mean(),
            col_done, len(cols),
            float(reps.sum()) / max(len(rows) * max(budget, 1), 1),
            budget, max(self.generations - 1, 0),
            self.window, self.thresh,
            self.thresh / max(self.window, 1), floor,
        )

        # ---- THE CEILING TRIPWIRE --------------------------------------
        # At GB_INMODEL_CONVERGE_MAX=20000 the ceiling is no longer a cost
        # bound, it is a tripwire (user ruling 2026-09-25). The measured
        # need is p50 260 / p90 400 repeats at W=100, so a row reaching
        # 20000 has run ~50x the p90 without its accumulated accepted
        # delta_ll ever going 250 repeats without a new best. That is not
        # "needs a bigger budget" -- it is a row whose gain never flattens,
        # which means either the THRESHOLD is too tight for this data or
        # the row is not converging at all (a hot rung that slipped the
        # ladder gate, or a source oscillating between modes).
        # Warned per (move, class) block, not per row, so a pathological
        # block says so once and loudly.
        _n_cap = int(capd.sum())
        if _n_cap:
            _B = str(getattr(self, "branch_name", "gb")).upper()
            logger.warning(
                "\n"
                "########################################################\n"
                "##  [GB_IMCONV %s] %s: %d ROW(S) HIT THE %d-REPEAT     \n"
                "##  CEILING (%.1f%% of the block).                      \n"
                "##                                                      \n"
                "##  The CEILING ended these rows, not the evidence. At  \n"
                "##  this size that is a tripwire, not a budget: the     \n"
                "##  measured need is p50 260 / p90 400 repeats, so these\n"
                "##  rows ran ~50x the p90 without ever going %d repeats \n"
                "##  without a new best accumulated delta_ll.            \n"
                "##                                                      \n"
                "##  DO NOT just raise it again. Look at %s_INMODEL_     \n"
                "##  CONVERGE_DLL (threshold too tight -> nothing ever   \n"
                "##  counts as flat) and at whether these rows are on    \n"
                "##  gated rungs at all -- a hot rung random-walks and    \n"
                "##  its running max creeps forever by construction.     \n"
                "########################################################",
                name, cls_name, _n_cap, self.max_repeats,
                100.0 * capd.mean(), self.window, _B)

        # ---- LINE 2: THE CALIBRATION LINE ------------------------------
        # The one readout that says whether the rule MEANS anything. Two
        # degenerate outcomes look identical in the repeat percentiles
        # alone and are told apart only by the GAIN:
        #   * everything piling up at the floor (W+1) with ~zero gain = the
        #     rule never fired on evidence, it just ran the window out. That
        #     is a constant budget of W, and GB_INMODEL_REPEATS_NEWBORN=W
        #     buys it for free. A newborn born at an F-stat peak under phase
        #     maximization is ALREADY at its ML point, which is exactly how
        #     this arises -- the same shape as the leaf cap's
        #     ghost-increment defect (_update_band_leaf_caps).
        #   * a broad repeat spread with gains of order D/2 and up = rows
        #     genuinely climbing at their own rates, which is the point.
        # ``at floor`` is the headline: if it is ~100%, stop and recalibrate
        # the threshold against a measured delta_ll distribution rather than
        # the cap gate's per-ITERATION D/2.
        _at_floor = int(np.count_nonzero(reps <= floor))
        logger.info(
            "[GB_IMCONV %s] %s calibration: repeats p10/p50/p90/max = "
            "%.0f/%.0f/%.0f/%d, AT FLOOR (<=%d) %d (%.1f%%); lnL gained "
            "per row p10/p50/p90 = %.2f/%.2f/%.2f (max %.1f), rows gaining "
            "< dll(%.2f) = %d (%.1f%%); hist %s.",
            name, cls_name,
            _pc(reps, 10), _pc(reps, 50), _pc(reps, 90), int(reps.max()),
            floor, _at_floor, 100.0 * _at_floor / len(rows),
            _pc(gains, 10), _pc(gains, 50), _pc(gains, 90),
            float(gains.max()),
            self.thresh, int(np.count_nonzero(gains < self.thresh)),
            100.0 * np.count_nonzero(gains < self.thresh) / len(rows),
            self._hist(reps, budget),
        )

        # ---- LINE 3: cold (gated) vs hot (released) --------------------
        # The ladder gate means these two populations are judged by
        # different rules, so a pooled number hides which one is paying.
        if gated.any() and (~gated).any():
            logger.info(
                "[GB_IMCONV %s] %s by rung: GATED %d row(s) repeats p50 "
                "%.0f, lnL p50 %.2f, converged %.1f%% | RELEASED %d row(s) "
                "repeats p50 %.0f, lnL p50 %.2f (never judged).",
                name, cls_name,
                int(gated.sum()), _pc(reps[gated], 50),
                _pc(gains[gated], 50),
                100.0 * conv[gated].mean(),
                int((~gated).sum()), _pc(reps[~gated], 50),
                _pc(gains[~gated], 50),
            )

    @staticmethod
    def _hist(reps, budget):
        """Compact repeat histogram -- a pile-up is obvious at a glance.

        Args:
            reps (np.ndarray): Per-row repeat counts (non-empty).
            budget (int): Unused (kept for the call signature).

        Returns:
            str: ``"lo-hi:n ..."`` over fixed edges up to the largest repeat count,
            or ``"-"``.
        """
        edges = [0, 25, 50, 75, 100, 150, 200, 300, 400]
        edges = sorted({e for e in edges if e <= max(int(reps.max()), 1)}
                       | {max(int(reps.max()), 1)})
        out, lo = [], 0
        for hi in edges[1:] if len(edges) > 1 else edges:
            n = int(np.count_nonzero((reps > lo) & (reps <= hi)))
            if n:
                out.append(f"{lo + 1}-{hi}:{n}")
            lo = hi
        return " ".join(out) or "-"

    # -- the rule -------------------------------------------------------
    @staticmethod
    def step(xp, gain, best, ring, seen, rows_ar, window, thresh, done,
             at=None):
        """ONE repeat's update, vectorized over the block's rows.

        ``gain`` is the running per-row sum of accepted ``delta_ll``.
        ``ring`` and ``seen`` are updated IN PLACE; ``best`` and ``done``
        are returned. ``done`` LATCHES -- a frozen row stops proposing, so
        its gain no longer moves, and un-latching on a vertical swap would
        be wrong anyway (the swap is a pure relabel: the row keeps its own
        coordinates and its own likelihood).

        Frozen rows are still stepped here. Their ``gain`` cannot move (no
        proposal is made for them), so the update is a no-op that keeps
        every per-row array the same length as the block -- cheaper and far
        less error-prone than compacting the state arrays mid-block. Called
        once per in-model repeat by ``_run_in_model_repeats``.

        Args:
            xp (module): Array module.
            gain (xp.ndarray): ``(n,)`` running gain.
            best (xp.ndarray): ``(n,)`` running max of the gain.
            ring (xp.ndarray): ``(window, n_total)`` ring, updated in place at
                ``rows_ar``.
            seen (xp.ndarray): ``(n,)`` int repeats present, incremented in place.
            rows_ar (xp.ndarray): Column indices of these rows in ``ring``.
            window (int): Patience window.
            thresh (float): Gain threshold over the window.
            done (xp.ndarray): ``(n,)`` bool latch.
            at (xp.ndarray, optional): ``(n,)`` repeat at which each row froze.

        Returns:
            tuple: ``(best, done)``, or ``(best, done, at)`` when ``at`` is given.
        """
        best = xp.maximum(best, gain)
        slot = seen % int(window)
        old = ring[slot, rows_ar]
        ring[slot, rows_ar] = best
        fresh = (
            (seen >= int(window)) & ((best - old) <= float(thresh)) & ~done
        )
        done = done | fresh
        if at is not None:
            # The repeat a row froze at, for the report's "repeats needed"
            # column -- ``seen`` keeps advancing for frozen rows (the ring
            # is a sliding window over the block, not over the row's own
            # activity), so it cannot answer that question itself.
            at = xp.where(fresh, seen + 1, at)
        seen += 1
        return (best, done) if at is None else (best, done, at)


class InModelMixin:
    """The loop of in-model repeats."""

    def _sighet_drift_metrics(self, curr, ref_track, leaf_inds):
        """Per-source drift vs the heterodyne expansion point, PHYSICAL basis.

        Returns ``(drift, damp)``: accumulated carrier-phase drift
        ``2*pi*|df0|*Tobs + pi*|dfdot|*Tobs**2`` (rad) and the amplitude
        ratio ``|ln(A/A_ref)|``. Computed by transforming BOTH coordinate
        sets to physical parameters, so it is branch-agnostic: reduced
        sampling bases (e.g. VGB's 5-col, where f0/sky are per-leaf fills)
        get exactly-zero contributions from the fixed parameters. Reading
        sampling columns directly (the old form) silently misread reduced
        bases -- VGB's column 1 is not f0, which made the drift audit
        report ~1e13 rad of impossible "drift".

        Used inside :meth:`_run_in_model_repeats` by the mid-block sig-het
        reference refresh (``GB_SIGHET_REFRESH_EVERY``, launchers 25) and
        the end-of-block drift audit (``GB_SIGHET_DRIFT_CHECK``, launchers
        1). Physical columns 0 / 1 / 2 are amplitude, f0 (Hz) and fdot
        (Hz/s); ``Tobs`` comes from the move's domain settings.

        Args:
            curr (xp.ndarray): Current sampling-basis rows, ``(n, ndim)``.
            ref_track (xp.ndarray): The reference (expansion-point) rows,
                same shape.
            leaf_inds (xp.ndarray or None): Per-row leaf indices (used only
                on a per-leaf-fill branch).

        Returns:
            tuple[cupy.ndarray, cupy.ndarray]: ``(drift, damp)``, each of
            length ``n``: phase drift in rad and ``|ln(A / A_ref)|``.
        """
        li = leaf_inds if self._per_leaf_fill else None
        pc = self.transform_fn.both_transforms(curr, xp=cp, leaf_inds=li)
        pr = self.transform_fn.both_transforms(ref_track, xp=cp, leaf_inds=li)
        Tobs = float(self._basis_settings.Tobs)
        drift = (2.0 * np.pi * cp.abs(pc[:, 1] - pr[:, 1]) * Tobs
                 + np.pi * cp.abs(pc[:, 2] - pr[:, 2]) * Tobs**2)
        damp = cp.abs(cp.log(cp.abs(pc[:, 0]) / cp.abs(pr[:, 0])))
        return drift, damp

    def _sighet_trust_dphase_vec(self, buffer_obj, n):
        """Per-source phase gate ``clip(C_phase/snr_ref, dphase, dphase_max)``.

        Exact counterpart of :meth:`_sighet_trust_dlna_vec`, reading the same
        reference template power ``h_h_out`` the block's ``ll_ref`` call
        stashed. ``C_phase = 0`` (the default) returns the uniform gate, so
        this is inert until armed. See the ctor comment for why a constant
        phase offset is the wrong gate shape and how to pick ``C_phase``.

        ``C_phase`` is ``sighet_trust_phase_c`` (``GB_SIGHET_TRUST_PHASE_C``;
        the launchers export 49 for runs with the old centre); the clip bounds are ``sighet_trust_dphase`` and
        ``sighet_trust_dphase_max``. Only with ``sighet_gate_center="start"``.
        Called once per sig-het in-model block
        by :meth:`_run_in_model_repeats`.

        Args:
            buffer_obj (SubBandBuffer): Bound buffer whose ``h_h_out`` holds
                the reference ``<h|h>``.
            n (int): Number of block sources.

        Returns:
            cupy.ndarray: Shape ``(n,)`` per-source phase gate in rad.
        """
        if self.sighet_trust_phase_c <= 0.0:
            return cp.full(n, self.sighet_trust_dphase)
        hh = cp.asarray(buffer_obj.h_h_out).real
        snr_ref = cp.sqrt(cp.clip(hh, 0.0, None))
        return cp.clip(
            self.sighet_trust_phase_c / cp.maximum(snr_ref, 1e-30),
            self.sighet_trust_dphase, self.sighet_trust_dphase_max,
        )

    def _sighet_trust_dlna_vec(self, buffer_obj, n):
        """Per-source amplitude gate ``clip(C/snr_ref, dlna_min, dlna_cap)``.

        Reads the reference template power ``h_h_out`` stashed on the
        buffer by the most recent ``get_ll``/``get_add_ll`` call (i.e. the
        block's ``ll_ref`` evaluation, or a refresh's re-basing call for
        the refreshed subset). ``C = 0`` returns the uniform cap.

        ``C`` is ``sighet_trust_snr_c`` (``GB_SIGHET_TRUST_SNR_C``), the cap
        ``sighet_trust_dlna`` (``GB_SIGHET_TRUST_DLNA``) and the floor
        ``sighet_trust_dlna_min`` (``GB_SIGHET_TRUST_DLNA_MIN``), read by
        :func:`~lisatools.globalfit.recipe.build_gb_moves` and
        :func:`~lisatools.globalfit.recipe.build_vgb_moves` with defaults 30,
        1.5 and 0.3; the 9mo / 12mo launchers leave all three unset. Only with
        ``sighet_gate_center="start"``. Called
        by :meth:`_run_in_model_repeats` at each sig-het block start and for
        the re-anchored rows after a mid-block reference refresh.

        Args:
            buffer_obj (SubBandBuffer): Bound buffer whose ``h_h_out`` holds
                the reference ``<h|h>``.
            n (int): Number of sources gated.

        Returns:
            cupy.ndarray: Shape ``(n,)`` per-source ``|d ln A|`` gate.
        """
        if self.sighet_trust_snr_c <= 0.0:
            return cp.full(n, self.sighet_trust_dlna)
        hh = cp.asarray(buffer_obj.h_h_out).real
        snr_ref = cp.sqrt(cp.clip(hh, 0.0, None))
        return cp.clip(
            self.sighet_trust_snr_c / cp.maximum(snr_ref, 1e-30),
            self.sighet_trust_dlna_min, self.sighet_trust_dlna,
        )

    def _sighet_gate_around(self, state_phys, tobs):
        """Draw the centre of the trust region uniformly in the region around the source.

        The region is a set in ``(ln A, f0, fdot)``: ``|d ln A|`` at most
        ``sighet_trust_dlna`` and ``2 pi |df0| T + pi |dfdot| T**2`` at most
        ``sighet_trust_dphase_max``. The centre is an extra variable with the
        density ``1 / volume`` where the source is inside, and 0 elsewhere. The
        volume is the same everywhere, so with the centre fixed the source has
        its posterior, cut to the region, and the steps of the block keep that
        exactly. This is why the size must not depend on the source, not even on
        its SNR. A swap of temperatures passes the source on together with its
        region and changes nothing in this.

        The reference of the heterodyne stays at the source. A step can end up to
        two sizes away from it.

        Args:
            state_phys (tuple): ``(|A|, f0 (Hz), fdot (Hz/s))`` of the sources,
                from :meth:`_sighet_anchor_phys`.
            tobs (float): Observation time (s).

        Returns:
            tuple: ``(|A|, f0, fdot)`` of the centres.
        """
        amp, f0, fdot = state_phys
        a, b, c = self.xp.random.rand(3, int(amp.shape[0]))
        size = self.sighet_trust_dphase_max
        return (amp * cp.exp(self.sighet_trust_dlna * (2.0 * c - 1.0)),
                f0 + size * (a + b - 1.0) / (2.0 * np.pi * tobs),    # a uniform point of the
                fdot + size * (a - b) / (np.pi * tobs ** 2))         # square |x| + |y| < size

    def _sighet_anchor_phys(self, ref_track, leaf_inds):
        """Anchor-side physical quantities for the trust-region gate.

        Returns ``(|A|, f0, fdot)`` of the heterodyne expansion points so
        the per-repeat gate only transforms the CANDIDATES (the anchor side
        is fixed for the block, modulo mid-block refresh).

        Called by :meth:`_run_in_model_repeats` when the sig-het trust gate
        is armed (``sighet_trust_dlna > 0``; 1.5 in the 9mo / 12mo runs).

        Args:
            ref_track (xp.ndarray): Expansion-point rows, ``(n, ndim)``.
            leaf_inds (xp.ndarray or None): Per-row leaf indices (used only
                on a per-leaf-fill branch).

        Returns:
            tuple[cupy.ndarray, cupy.ndarray, cupy.ndarray]: ``|A|``, f0 (Hz)
            and fdot (Hz/s) of the anchors, each of length ``n``.
        """
        li = leaf_inds if self._per_leaf_fill else None
        pr = self.transform_fn.both_transforms(ref_track, xp=cp, leaf_inds=li)
        return cp.abs(pr[:, 0]), pr[:, 1].copy(), pr[:, 2].copy()

    def _free_inmodel_batch_pools(self, model, where: str) -> None:
        """Return CuPy's cached free blocks to the driver between sub-blocks.

        WHY (production OOM, 1-yr run 2026-08-22): the sig-het
        ``make_reference`` setup issues RAW C-side ``cudaMalloc``s
        (``gb_tdi_on_the_fly.cu`` 3341-3355, ~25 MB of transients) which
        CANNOT draw on the CuPy pool. The ``[GF_TIMING]`` snapshot taken
        just before the failure showed ``gpu_used=51.8 GB`` against
        ``gpu_pool=66.6 GB`` -- ~15 GB of the card sat in the pool as CACHED
        FREE BLOCKS inherited from the preceding ``noise_vgb_joint_search``
        move, so a 25 MB raw allocation still hit ``GPUassert: out of
        memory`` on the FIRST staging sub-block's ``setup_in_model``.
        Sweeping the cache before each sub-block is what makes those raw
        allocations satisfiable. Cost is at most one free per sub-block
        (the pool re-acquires on demand) -- negligible against the run
        dying.

        Multi-GPU: ``free_all_blocks()`` releases only the CURRENT device's
        pool, so every device in the ACA's ``gpus`` list is visited (same
        pattern as ``_purge_and_free`` around the sig-het arm sweep).
        ``GB_INMODEL_BATCH_MEMPOOL_FREE=0`` restores the previous behavior.

        ``GB_INMODEL_BATCH_MEMPOOL_FREE`` defaults to 1 (the 9mo / 12mo
        launchers export 1). Called by :meth:`_run_in_model_repeats` around
        the ``GB_INMODEL_SETUP_BATCH`` staging sub-blocks, and by the F-stat
        move's ``_setup_epoch`` before an epoch refit. No-op on a CPU
        backend; failures are logged at DEBUG and swallowed.

        Args:
            model (eryn.model.Model): Its ``analysis_container_arr.gpus``
                lists the devices to sweep (current device only when absent).
            where: Label for the DEBUG log line.
        """
        if not self.backend.uses_cupy:
            return
        if os.environ.get("GB_INMODEL_BATCH_MEMPOOL_FREE", "1") != "1":
            return
        devs = list(
            getattr(getattr(model, "analysis_container_arr", None), "gpus", None)
            or []
        )
        freed = 0
        try:
            if not devs:
                _before = int(self.mempool.total_bytes())
                self.mempool.free_all_blocks()
                freed = _before - int(self.mempool.total_bytes())
            else:
                main_dev = self.xp.cuda.runtime.getDevice()
                try:
                    for d in devs:
                        with self.xp.cuda.Device(int(d)):
                            _before = int(self.mempool.total_bytes())
                            self.mempool.free_all_blocks()
                            freed += _before - int(self.mempool.total_bytes())
                finally:
                    self.xp.cuda.runtime.setDevice(main_dev)
        except Exception as exc:
            # A cache sweep must never be what kills a proposal.
            logger.debug("%s: [GB_INMODEL_BATCH] pool free failed (%s).",
                         self.name, exc)
            return
        logger.debug(
            "%s: [GB_INMODEL_BATCH] %s: freed %.2f GB of cached pool blocks "
            "across %d device(s) -- headroom for the raw C-side "
            "make_reference cudaMallocs.",
            self.name, where, freed / 1e9, max(len(devs), 1),
        )

    # ==================================================================
    # FUSED IN-MODEL GATE / ACCEPT KERNELS (GB_INMODEL_ACCEPT_KERNEL)
    # ==================================================================
    # The in-model repeat step is launch-bound, not compute-bound: the
    # pre-score gate chain and the post-score accept/bookkeeping chain
    # together pay ~110-150 separate array-library launches per repeat
    # around ONE real scoring call. At 2e4-7e4 repeat steps per row that is
    # order 1e2 s/row of pure overhead.
    #
    # These helpers marshal that whole chain into the two backend entry
    # points in ``cutils/gf_routing_kernels.cu``. Everything that is
    # python-object-shaped or RNG-stream-relevant stays here: the proposal,
    # the prior logpdf, ``both_transforms``, eryn's ``periodic.wrap``, the
    # phase-maximization write-back and the uniform draws. The kernels take
    # those OUTPUTS as inputs.
    #
    # LAYOUT CONTRACT. The kernels take raw pointers, so every array must be
    # C-contiguous and of the documented dtype. Block-invariant arrays are
    # validated once in :meth:`_imk_block_setup` (a failure falls back to the
    # python chain with a warning); the per-repeat arrays are validated on
    # every call and RAISE, because silently copying them would desync the
    # phase-maximization write-back that mutates ``new`` in place.

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    def _imk_warn_once(self, msg):
        """One WARNING per distinct fallback reason, per move."""
        if getattr(self, "_imk_warned", None) == msg:
            return
        self._imk_warned = msg
        logger.warning("%s: [GB_INMODEL_ACCEPT_KERNEL] %s", self.name, msg)

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    @staticmethod
    def _imk_layout_problem(pairs):
        """First ``(name, array, dtype)`` triple that is not kernel-ready, or None."""
        for name, arr, dt in pairs:
            if arr is None:
                return f"{name} is None"
            if arr.dtype != dt:
                return f"{name} has dtype {arr.dtype}, expected {dt}"
            if not arr.flags.c_contiguous:
                return f"{name} is not C-contiguous"
        return None

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    def _imk_require(self, pairs):
        """Per-repeat layout check that raises rather than silently copying."""
        bad = self._imk_layout_problem(pairs)
        if bad is not None:
            raise RuntimeError(
                f"{self.name}: GB_INMODEL_ACCEPT_KERNEL is armed but {bad}. "
                "The fused in-model kernel takes raw pointers and cannot copy "
                "this array without desyncing the in-place phase-maximization "
                "write-back. Unset GB_INMODEL_ACCEPT_KERNEL to fall back to "
                "the python chain."
            )

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    @staticmethod
    def _imk_real_1d(xp, a):
        """``(contiguous float64 array, stride)`` for the real parts of ``a``.

        A real float64 contiguous input passes through with ZERO launches
        (``.real`` is the array itself and ``ascontiguousarray`` is a no-op);
        a complex one pays a single compaction copy. The kernels also accept
        an interleaved complex buffer with stride 2 -- that path is exercised
        by the unit tests but not taken here, because the strided view is not
        uniformly available across array-library versions.
        """
        arr = xp.asarray(a).ravel()
        return xp.ascontiguousarray(arr.real, dtype=xp.float64), 1

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    def _imk_halves(self, xp, half_pre):
        """Int32/uint8 casts of the per-half gathers the kernels index with.

        Rebuilt whenever ``_build_half_pre`` is (an accepted vertical swap
        rewrites ``t_s``), and never inside the repeat loop: the casts are
        block-scope, so the hot path spends nothing on them.
        """
        out = []
        for (sub, _sl, n_sub, ids_s, _slots, _n_vals, _leaf, t_s, w_s, b_s,
             beta_s, n4_s, lo_s, hi_s, cold_s, _n_cold) in half_pre:
            out.append({
                "n": int(n_sub),
                "beta": xp.ascontiguousarray(beta_s, dtype=xp.float64),
                "row_map": (xp.empty(0, dtype=xp.int32) if sub is None
                            else xp.ascontiguousarray(sub, dtype=xp.int32)),
                "n4": xp.ascontiguousarray(n4_s, dtype=xp.int32),
                "lo": xp.ascontiguousarray(lo_s, dtype=xp.int32),
                "hi": xp.ascontiguousarray(hi_s, dtype=xp.int32),
                "t": xp.ascontiguousarray(t_s, dtype=xp.int32),
                "w": xp.ascontiguousarray(w_s, dtype=xp.int32),
                "b": xp.ascontiguousarray(b_s, dtype=xp.int32),
                "cold": xp.ascontiguousarray(cold_s, dtype=xp.uint8),
                "ids": xp.ascontiguousarray(ids_s, dtype=xp.int32),
            })
        return out

    # TODO check: keep/remove/document -- fused in-model accept kernel only (every call guarded on a live kernel state); kernel off
    def _imk_rebuild_halves(self, acc, half_pre):
        """Re-cast the per-half index arrays after a vertical swap."""
        acc["idx"] = self._imk_halves(acc["xp"], half_pre)

    # TODO check: keep/remove/document -- called every in-model block but returns None at once unless GB_INMODEL_ACCEPT_KERNEL=1 (default 0, launchers 0)
    def _imk_block_setup(self, half_pre, curr, ll_ref, curr_prior,
                         ll_change_log, prop_counts, acc_counts, dg, trust_n):
        """Block-scope state for the fused kernels, or None to use python.

        Returns None (never raises) whenever the fused path is not available
        or not appropriate: the knob is off, the backend module predates the
        kernels, a per-repeat MH trace is armed, or one of the tracked state
        arrays has a layout the raw-pointer ABI cannot take. Every one of
        those degrades to the historical chain, which is always correct.
        """
        if not _inmodel_accept_kernel_on():
            return None
        # PER-WALKER CAPS: the fused gate takes ``dg_cap`` as a FLAT
        # per-cell array and tests ``counts >= cap[cell]`` inside the
        # kernel. A per-walker cap is (nwalkers, ncells) and would reach
        # the raw-pointer ABI flattened, so the kernel would read cell c
        # of walker 0 for every walker -- in range, never raising, and
        # wrong. Stand down to the python chain (which is always correct)
        # rather than teach the kernel a second layout for a path that is
        # default-OFF.
        if self._cap_per_walker:
            self._imk_warn_once(
                "GB_LEAF_CAP_PER_WALKER=1 gives the cap a walker axis that "
                "the fused gate's flat per-cell ABI cannot express; standing "
                "down to the python in-model chain.")
            return None
        # SAME STAND-DOWN, same reason, for the per-(walker, band) opt-SNR
        # floor: ``acc["apply"]`` takes it as a single float in the
        # raw-pointer ABI and would clamp every walker at walker 0's
        # boundary -- in range, never raising, and wrong.
        _lim_tab = getattr(self, "_snr_lim_table", None)
        if _lim_tab is not None and np.ndim(_lim_tab) == 2:
            self._imk_warn_once(
                "GB_SEARCH_STAGE_PER_WALKER=1 gives the opt-SNR floor a "
                "(walker, band) axis that the fused accept kernel's scalar "
                "float ABI cannot express; standing down to the python "
                "in-model chain.")
            return None
        # Trace knobs win over the accept knob, and are checked FIRST: a
        # traced run must be exact, whatever else is armed.
        if _inmodel_trace_knobs_active():
            self._imk_warn_once(
                "GB_INMODEL_TRACE / GB_JUMP_TRACE are armed; standing down so "
                "the per-repeat traces keep seeing pre-update coordinates.")
            return None
        try:
            gate_fn = getattr(self.backend, "gb_inmodel_gate_compact", None)
            apply_fn = getattr(self.backend, "gb_inmodel_accept_apply", None)
        except Exception:  # backend not resolvable -- never fatal here
            gate_fn = apply_fn = None
        if gate_fn is None or apply_fn is None:
            self._imk_warn_once(
                "the active backend exposes no gb_inmodel_* routing kernels "
                "(rebuild the lisatools backend module); running the python "
                "chain instead.")
            return None
        xp = self.xp
        bad = self._imk_layout_problem([
            ("curr", curr, xp.float64),
            ("ll_ref", ll_ref, xp.float64),
            ("curr_prior", curr_prior, xp.float64),
            ("ll_change_log", ll_change_log, xp.float64),
            ("prop_counts[1]", prop_counts[1], xp.int64),
            ("acc_counts[1]", acc_counts[1], xp.int64),
        ])
        if bad is not None:
            self._imk_warn_once(
                f"{bad} -- the fused kernel needs C-contiguous arrays of the "
                "documented dtypes; running the python chain instead.")
            return None
        if curr.ndim != 2 or ll_change_log.ndim != 3:
            self._imk_warn_once(
                "unexpected coords/ledger rank; running the python chain.")
            return None
        # The accept kernel derives BOTH the per-cell ledger index and the
        # cap-occupancy index from one ``nwalkers``. They are the same number
        # by construction (``ll_change_log`` is allocated as
        # ``(ntemps, nwalkers, num_bands)`` and ``_cap_flat_index`` reads
        # ``self.nwalkers``) -- this asserts it rather than assuming it,
        # because a mismatch would silently corrupt the cap census.
        _nw_self = int(getattr(self, "nwalkers", 0) or 0)
        if _nw_self and _nw_self != int(ll_change_log.shape[1]):
            self._imk_warn_once(
                f"self.nwalkers ({_nw_self}) disagrees with the ledger's "
                f"walker axis ({int(ll_change_log.shape[1])}); running the "
                "python chain instead.")
            return None

        empty = {
            "f64": xp.empty(0, dtype=xp.float64),
            "i64": xp.empty(0, dtype=xp.int64),
            "i32": xp.empty(0, dtype=xp.int32),
            "u8": xp.empty(0, dtype=xp.uint8),
        }
        dg_on = dg is not None
        # CUDA MIRROR for GB_CAP_DEST_BAND (item C). The fused gate kernel
        # reproduces ``_cap_cell_index`` from ``cap_band_lo`` /
        # ``cap_band_step`` / ``cap_divisor`` and is handed NO band-edge
        # array, so it cannot resolve a destination band from a candidate
        # frequency the way the host now does -- it would keep computing
        # the source-attributed cell and silently disagree with the python
        # gate. Rather than ship a divergent kernel, degrade to the python
        # chain, which is always correct. Costs nothing in production: the
        # kernel is default-OFF (GB_INMODEL_ACCEPT_KERNEL=0) and v7 does
        # not arm it. Lifting this needs a backend CUDA change (pass the
        # band edges + num_bands and searchsorted in-kernel), which cannot
        # be built or validated off-cluster.
        if dg_on and _cap_dest_band():
            self._imk_warn_once(
                "GB_CAP_DEST_BAND=1 resolves the cap gate's destination "
                "band from f0, which the fused kernel cannot do; running "
                "the python in-model chain for this block."
            )
            return None
        overlap_on = (
            dg_on
            and float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        )

        def _cap_arr(name):
            a = getattr(self, name, None)
            if a is None or not dg_on:
                return empty["f64"]
            # raw kernel pointers: the copy on the launching device
            return xp.ascontiguousarray(
                xp.asarray(self._cap_table(xp, name)), dtype=xp.float64)

        buffers = []
        for entry in half_pre:
            n = int(entry[2])
            buffers.append({
                "n": n,
                "keep_flag": xp.zeros(n, dtype=xp.uint8),
                "keep_idx": xp.zeros(n, dtype=xp.int64),
                "keep_pos": xp.full(n, -1, dtype=xp.int32),
                "n_keep": xp.zeros(1, dtype=xp.int64),
                "cur_cells": xp.zeros(3 * n, dtype=xp.int32),
                "new_cells": xp.zeros(3 * n, dtype=xp.int32),
                "new_ll": xp.full(n, -1e300, dtype=xp.float64),
                "delta": xp.zeros(n, dtype=xp.float64),
                "lnp": xp.zeros(n, dtype=xp.float64),
                "acc_pre": xp.zeros(n, dtype=xp.uint8),
                "acc": xp.zeros(n, dtype=xp.uint8),
            })

        return {
            "xp": xp, "empty": empty, "gate": gate_fn, "apply": apply_fn,
            "idx": self._imk_halves(xp, half_pre), "buf": buffers,
            "curr": curr, "ll_ref": ll_ref, "curr_prior": curr_prior,
            "ll_change_log": ll_change_log,
            "prop1": prop_counts[1], "acc1": acc_counts[1],
            "n_block": int(curr.shape[0]), "ndim": int(curr.shape[1]),
            "nwalkers_led": int(ll_change_log.shape[1]),
            "num_bands": int(ll_change_log.shape[2]),
            "f0_col": -1 if self._f0_col is None else int(self._f0_col),
            "df": float(self.df),
            "window_on": self._f0_col is not None,
            "dg_on": dg_on, "overlap_on": overlap_on,
            "dg_counts": dg[0] if dg_on else empty["i32"],
            # HEADROOM MIRROR (2026-08-29): the fused gate kernel tests
            # ``counts >= cap`` with no headroom term, so the host path's
            # GB_CAP_INMODEL_HEADROOM is folded into the cap it is handed
            # (armed cells only -- adding to a disarmed cap < 0 would arm
            # it). Keeps the kernel and _cap_new_entry_veto in agreement;
            # the kernel is default-OFF (GB_INMODEL_ACCEPT_KERNEL=0) but
            # must not silently diverge when it is next armed.
            "dg_cap": _cap_with_inmodel_headroom(dg[1]) if dg_on
            else empty["i32"],
            "cap_band_lo": _cap_arr("_cap_band_lo"),
            "cap_band_step": _cap_arr("_cap_band_step"),
            "cap_edges": _cap_arr("cap_edges") if overlap_on else empty["f64"],
            "cap_edge_ext": (_cap_arr("_cap_edge_ext") if overlap_on
                             else empty["f64"]),
            "cap_divisor": int(getattr(self, "cap_divisor", 1) or 1),
            "cap_stagger": int(bool(getattr(self, "cap_stagger", False))),
            "num_cap_cells": int(getattr(self, "num_cap_cells", 0) or 0),
            "cap_nwalkers": int(getattr(self, "nwalkers", 0)
                                or ll_change_log.shape[1]),
            "trust_n": trust_n,
            "warn": xp.zeros(1, dtype=xp.int64),
            "dg_n": xp.zeros(1, dtype=xp.int64),
            "kind_dev": {},
        }

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    def _imk_gate(self, acc, h_i, new, new_logp, curr, l_s,
                  anchor_phys, trust_dlna, trust_dphase, trust_Tobs):
        """Fused pre-score gate + compaction. Returns ``(keep, keep_idx, keep_any)``.

        ``keep`` is a bool VIEW of the kernel's uint8 flag buffer and
        ``keep_idx`` a length-``n_keep`` slice of the compacted index buffer,
        so both are free; ``keep_idx`` holds the same rows in the same
        ascending order ``xp.where(keep)[0]`` would.
        """
        xp = acc["xp"]
        E = acc["empty"]
        idx, buf = acc["idx"][h_i], acc["buf"][h_i]
        n_sub = buf["n"]
        self._imk_require([("new", new, xp.float64),
                           ("new_logp", new_logp, xp.float64)])

        pc, pc_ncol = E["f64"], 0
        if anchor_phys is not None:
            pc = xp.ascontiguousarray(
                self.transform_fn.both_transforms(
                    new, xp=cp,
                    leaf_inds=l_s if self._per_leaf_fill else None,
                ),
                dtype=xp.float64,
            )
            pc_ncol = int(pc.shape[1])
            self._imk_require([
                ("anchor |A|", anchor_phys[0], xp.float64),
                ("anchor f0", anchor_phys[1], xp.float64),
                ("anchor fdot", anchor_phys[2], xp.float64),
                ("trust_dlna", trust_dlna, xp.float64),
                ("trust_dphase", trust_dphase, xp.float64),
            ])
        trust_on = anchor_phys is not None

        acc["gate"](
            new_logp, buf["keep_flag"], buf["keep_idx"], buf["n_keep"],
            buf["cur_cells"], buf["new_cells"], buf["keep_pos"],
            acc["trust_n"] if (trust_on and acc["trust_n"] is not None)
            else E["i64"],
            acc["dg_n"] if acc["dg_on"] else E["i64"],
            new, curr, idx["row_map"],
            idx["n4"] if acc["window_on"] else E["i32"],
            idx["lo"] if acc["window_on"] else E["i32"],
            idx["hi"] if acc["window_on"] else E["i32"],
            acc["f0_col"], acc["ndim"], acc["df"], int(acc["window_on"]),
            pc, pc_ncol,
            anchor_phys[0] if trust_on else E["f64"],
            anchor_phys[1] if trust_on else E["f64"],
            anchor_phys[2] if trust_on else E["f64"],
            trust_dlna if trust_on else E["f64"],
            trust_dphase if trust_on else E["f64"],
            float(trust_Tobs),
            int(acc["dg_on"]), int(acc["overlap_on"]),
            idx["t"], idx["w"], idx["b"],
            acc["cap_band_lo"], acc["cap_band_step"],
            acc["cap_edges"], acc["cap_edge_ext"],
            acc["dg_counts"], acc["dg_cap"],
            acc["cap_divisor"], acc["cap_stagger"], acc["num_cap_cells"],
            acc["cap_nwalkers"], n_sub, acc["n_block"],
        )
        n_keep = int(buf["n_keep"][0])
        return (buf["keep_flag"].view(bool), buf["keep_idx"][:n_keep],
                n_keep > 0)

    # TODO check: keep/remove/document -- fused in-model accept kernel only; GB_INMODEL_ACCEPT_KERNEL=0 (default and launchers)
    def _imk_accept(self, acc, h_i, new, new_logp, factors, u, buffer_obj,
                    scored, keep_idx, keep_any, kind):
        """Fused post-score MH accept + every masked state write.

        Returns ``(delta_ll, lnpdiff, accept)``. ``accept`` is the FINAL mask
        (after the out-of-prior filter) as a bool view; the pre-filter mask
        the python traces read stays in ``acc["buf"][h_i]["acc_pre"]`` for
        anyone who needs it (the traces themselves keep the kernel path
        disarmed, see :func:`_inmodel_trace_knobs_active`).
        """
        xp = acc["xp"]
        E = acc["empty"]
        idx, buf = acc["idx"][h_i], acc["buf"][h_i]
        n_sub = buf["n"]
        self._imk_require([("new", new, xp.float64),
                           ("new_logp", new_logp, xp.float64),
                           ("factors", factors, xp.float64),
                           ("u", u, xp.float64)])
        n_keep = int(keep_idx.shape[0]) if keep_any else 0

        scored_a = E["f64"]
        if n_keep:
            _s = xp.asarray(scored)
            scored_a = xp.ascontiguousarray(_s.ravel().real, dtype=xp.float64)

        # d_h/h_h are the per-repeat get_add_ll outputs for the kept rows.
        # The python gates the whole SNR clamp on ``d_h_out is not None``
        # while reading ``h_h_out`` inside it, so both travel together.
        dh_a = hh_a = E["f64"]
        dh_st = hh_st = 1
        _dh_src = getattr(buffer_obj, "d_h_out", None)
        if _dh_src is not None and n_keep:
            dh_a, dh_st = self._imk_real_1d(xp, _dh_src)
            hh_a, hh_st = self._imk_real_1d(xp, buffer_obj.h_h_out)

        sdh = getattr(self, "_sorter_dh", None)
        shh = getattr(self, "_sorter_hh", None)
        if sdh is None or shh is None or _dh_src is None:
            sdh = shh = E["f64"]

        kind_a = E["i64"]
        if kind is not None:
            kind_a = acc["kind_dev"].get(kind)
            if kind_a is None:
                kind_a = acc["kind_dev"][kind] = xp.zeros(2, dtype=xp.int64)

        acc["apply"](
            buf["new_ll"], buf["delta"], buf["lnp"], buf["acc_pre"],
            buf["acc"], acc["curr"], acc["ll_ref"], acc["curr_prior"],
            scored_a, keep_idx if n_keep else E["i64"], buf["keep_pos"],
            n_keep, dh_a, hh_a, dh_st, hh_st,
            float(buffer_obj.opt_snr_rej_samp_limit),
            int(bool(getattr(buffer_obj, "snr_rej_detected", False))),
            new, new_logp, factors, idx["beta"],
            u, idx["row_map"], acc["ndim"],
            idx["t"], idx["w"], idx["b"], idx["cold"],
            acc["ll_change_log"], acc["prop1"], acc["acc1"],
            acc["nwalkers_led"], acc["num_bands"],
            acc["warn"], kind_a, sdh, shh, idx["ids"],
            int(acc["dg_on"]), int(acc["overlap_on"]), acc["dg_counts"],
            buf["cur_cells"], buf["new_cells"], acc["num_cap_cells"],
            n_sub, acc["n_block"],
        )
        return buf["delta"], buf["lnp"], buf["acc"].view(bool)

    def _converge_refill_loop(self, pool, state, polish, width, band_sorter,
                              xp):
        """Retire finished COLUMNS and refill their slots from ``pool``.

        USER RULING 2026-09-24: *"when a full band is done, we should swap
        it out for a new band, not wait for the other bands to converge."*

        The unit is the whole ``(walker, band)`` column, so every rung of a
        retiring band leaves together and every rung of an arriving one
        arrives together -- the vertical swaps keep their partners on both
        sides of the exchange. A generation ends when its block does (its
        gated rungs reached ``stop_frac``); retired columns drop out,
        unretired ones CARRY with their full state (gain, running best,
        ring buffer, clock), and new columns come off the queue to fill the
        freed width.

        ``polish(chunk)`` runs one in-model block; it is the caller's
        closure over the rebind so this loop stays testable without a
        buffer. Returns the number of blocks run.

        ⚠ COST. Each generation re-pays one block setup, measured at ~73
        in-model repeats (cholesky + sig-het reference + buffer refill; see
        the spec). This loop is therefore a throughput/occupancy trade, not
        a free win, and the ``[GB_IMCONV]`` line reports the generation
        count so the price stays visible. The optimization that would cut
        it is ``_cached_get_buffer(fill_slots=...)`` -- refill only the
        slots that actually changed -- but that argument gates the
        residual/PSD copy WITHOUT gating the source re-injection, so a
        carried slot would have its sources injected twice. Not attempted.
        ``{BRANCH}_INMODEL_CONVERGE_REFILL=0`` turns the whole loop off and
        keeps every column in its block for that block's life.

        Reached only from the DIRECT-batch schedule of :meth:`_run_band_unit`
        (``GB_RJ_DIRECT_BATCH=1``, the code default) with convergence armed
        and refill on. The 9mo / 12mo launchers run the grouped schedule
        (``GB_RJ_DIRECT_BATCH=0``), which does not port the refill, so
        their ``GB_INMODEL_CONVERGE_REFILL=1`` export has no effect there.

        Args:
            pool (dict): The pooled survivors (``ids``, ``specials``,
                ``temp_inds``, ... per row), ordered by column.
            state (_InModelConvergeState): The convergence state; its
                ``generations`` count and ``capped`` set are updated.
            polish (callable): Runs one in-model block on a pool chunk.
            width (int): Number of columns a block may hold.
            band_sorter (BandSorter): The propose's sorter (labels re-read
                before every generation).
            xp (module): numpy or cupy.

        Returns:
            int: Number of blocks run.
        """
        spans = _converge_column_spans(pool, self.num_bands)
        queue, active = list(spans), []
        n_blocks = 0
        # Every generation either retires a column naturally or caps one
        # below, so len(spans) + 1 is the true bound; the slack is only
        # there so the guard reports a bug rather than masking one.
        guard_max = len(spans) + 4
        for guard in itertools.count(1):
            if guard > guard_max:
                # Cannot happen while a generation either retires a column
                # or drains the queue; assert it rather than spin.
                logger.warning(
                    "[GB_IMCONV %s] refill loop hit its guard after %d "
                    "generation(s) with %d column(s) still active -- "
                    "finishing them in one block.",
                    self.name, state.generations, len(active))
                active = active + queue
                if active:
                    polish(_converge_take(pool, active, xp))
                    n_blocks += 1
                break
            active, queue = _converge_refill(active, queue, width)
            if not active:
                break
            # Cell labels move under the vertical swaps, so the pool's
            # cached ``specials`` / ``temp_inds`` go stale the moment one is
            # accepted. Re-read them from the sorter before every
            # generation: the rebind AND ``get_index`` both resolve through
            # those labels, and a stale one binds a row to another cell's
            # slab with no error anywhere.
            pool["specials"] = band_sorter.special_band_inds[pool["ids"]]
            pool["temp_inds"] = band_sorter.temp_inds[pool["ids"]]
            polish(_converge_take(pool, active, xp))
            n_blocks += 1
            state.generations += 1
            rows_of = {
                c: [int(i) for i in _to_numpy(pool["ids"][s:e]).tolist()]
                for c, s, e in active
            }
            keep = [sp for sp in active
                    if not state.column_retired(rows_of[sp[0]])]
            if len(keep) == len(active):
                # NO COLUMN RETIRED. Carrying the identical active set into
                # another generation would re-pay the setup for exactly the
                # same work and, with the width already full, would block
                # the queue forever -- so force these columns off the
                # working set at the ceiling instead. A block can land here
                # legitimately: it exits on ``stop_frac`` or on the repeat
                # ceiling, and with ``stop_frac < 1`` the frozen rows can be
                # spread across columns so that no single column completes.
                #
                # This is what makes the loop terminate in at most one
                # generation per column plus one: every generation either
                # retires a column naturally or caps one here.
                for sp in active:
                    for r in rows_of[sp[0]]:
                        if state._gated.get(r, True):
                            state.capped.add(r)
                            state._at.setdefault(r, state.clock(r))
                if queue:
                    logger.info(
                        "[GB_IMCONV %s] generation %d retired no column "
                        "(%d still short of the rule) -- capping them so "
                        "the %d queued column(s) get the slots.",
                        self.name, state.generations, len(active),
                        len(queue),
                    )
                keep = []
            active = keep
        return n_blocks

    def _converge_gate_rungs(self) -> int:
        """How many of the COLDEST rungs get a vote on stopping a block.

        ONE resolver, because there used to be two. The ``[GB_IMCONV]
        armed`` line recomputed ``ceil(ntemps * gate_frac)`` inline and
        never looked at the env var, so 6mo v9 job 654 reported "gate =
        coldest 12/24 rung(s)" while every block actually ran the 4/24
        the launcher asked for. The behaviour was right and the line that
        existed to verify it was wrong, which is worse than either alone:
        the operator reads the line.

        ABSOLUTE RUNG COUNT WINS over the fraction when given (user ruling
        2026-09-27: "it should only be the cold-chain that matters").
        ``..._GATE_RUNGS=1`` makes T0 the only rung with a vote. ``ceil``
        on the fraction path, so a fraction can never round to zero rungs
        and silently disarm the whole test.

        Reads ``{BRANCH}_INMODEL_CONVERGE_GATE_RUNGS``, falling back to
        ``GB_INMODEL_CONVERGE_GATE_RUNGS``, then to the
        ``inmodel_converge_gate_frac`` fraction of ``ntemps``. The 9mo /
        12mo launchers export ``GB_INMODEL_CONVERGE_GATE_RUNGS=4`` (gate
        fraction 0.5 unused). Called by :meth:`_converge_state_for`.

        Returns:
            int: Rung count, clipped to ``[1, ntemps]``.
        """
        _raw = os.environ.get(
            f"{(self.branch_name or 'GB').upper()}"
            "_INMODEL_CONVERGE_GATE_RUNGS",
            os.environ.get("GB_INMODEL_CONVERGE_GATE_RUNGS", ""),
        ).strip()
        if _raw:
            try:
                return max(1, min(int(self.ntemps), int(_raw)))
            except ValueError:
                logger.warning(
                    "[GB_IMCONV %s] %s_INMODEL_CONVERGE_GATE_RUNGS=%r is "
                    "not an integer; falling back to the fraction %.3f.",
                    self.name, str(self.branch_name).upper(), _raw,
                    float(self.inmodel_converge_gate_frac))
        return max(1, int(np.ceil(
            int(self.ntemps) * float(self.inmodel_converge_gate_frac))))

    def _converge_state_for(self, cls_name):
        """A FRESH convergence state for one provenance class, or ``None``.

        ``None`` means "keep the fixed budget", which is every case unless
        ``{BRANCH}_INMODEL_CONVERGE`` was set. The state is deliberately
        constructed here and referenced only by the caller's local, so it
        dies with the in-model phase: nothing is stashed on ``self``.
        That matters for three separate reasons --

        * a run resumes from the last stored row, so anything that
          survived a propose would come back stale after a restart;
        * band units partition the bands, so a column from unit *k* is not
          even a candidate in unit *k+1* -- carried state would be dead
          weight keyed by rows that cannot reappear;
        * move objects must survive ``deepcopy`` / ``pickle`` (the
          sprint-wide rule in CLAUDE.md), and a per-row dict of device-fed
          floats is exactly the kind of runtime state that must not be
          live at that moment.

        Also ``None`` for a class not in ``inmodel_converge_classes`` and in
        PE stages (the module-level search-stage name gate, warned once). The state's
        window is ``inmodel_converge_iters`` (newborn) or
        ``inmodel_converge_iters_survivor`` (other classes), threshold
        ``inmodel_converge_dll`` (scaled with the window only under
        ``{BRANCH}_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW=1``), ceiling
        ``inmodel_converge_max`` (``0`` means 4x the class's repeat budget,
        never below window + 1), gate rungs from
        :meth:`_converge_gate_rungs`, and post-gate minimum repeats from
        ``{BRANCH}_INMODEL_POST_GATE_NEWBORN`` (default 100) /
        ``{BRANCH}_INMODEL_POST_GATE_SURVIVOR`` (default 0). 9mo / 12mo
        values: ``GB_INMODEL_CONVERGE=on``, ``_ITERS`` 250 (``gb_search_2``
        100 via ``GB_SEARCH_2_INMODEL_CONVERGE_ITERS``), ``_ITERS_SURVIVOR``
        25, ``_DLL`` 4.0, ``_MAX`` 20000, ``_STOP_FRAC`` 0.5,
        ``_CLASSES`` newborn,mature. Called per provenance class by the
        grouped flush of :meth:`_run_band_unit` (and the direct-batch path);
        logs the ``[GB_IMCONV] armed`` line when the window changes.

        Args:
            cls_name (str): Provenance class (``"newborn"`` or a survivor
                class such as ``"mature"``).

        Returns:
            _InModelConvergeState or None: A fresh state, or ``None`` (keep
            the fixed budget).
        """
        mode = getattr(self, "inmodel_converge", "off")
        if mode == "off":
            return None
        if cls_name not in getattr(
                self, "inmodel_converge_classes", frozenset()):
            return None
        if not _converge_stage_allows(self):
            # Optional stopping on the chain's own likelihood trajectory is
            # a search tool; in PE it is a maximization the posterior never
            # asked for. Warn ONCE per move so an operator who exported the
            # knob run-wide can see which stages took it and which did not.
            if not getattr(self, "_converge_pe_warned", False):
                self._converge_pe_warned = True
                logger.warning(
                    "[GB_IMCONV %s] %s_INMODEL_CONVERGE is set but this is "
                    "a PE-stage move -- keeping the fixed in-model budget. "
                    "A convergence-plateau stop is optional stopping on the "
                    "chain's own lnL trajectory, which is a search-only "
                    "licence.", self.name, str(self.branch_name).upper(),
                )
            return None
        _budget = int(
            self.inmodel_repeats_newborn if cls_name == "newborn"
            else self.inmodel_repeats_survivor
        )
        # (gate resolution lives in _converge_gate_rungs, below)
        _ceiling = int(self.inmodel_converge_max) or 4 * _budget
        _ceiling = max(_ceiling, self.inmodel_converge_iters + 1)
        # Computed BEFORE the armed line, because the armed line reports it.
        # It used to recompute the fraction inline and so reported 12/24 on
        # 6mo v9 job 654 while the gate the block actually ran was 4/24 --
        # the env var was honoured, the log line just never read it. A
        # verification line that does its own arithmetic is not a
        # verification line.
        _n_gate = self._converge_gate_rungs()
        # Logged once per move -- and again whenever a stage profile moves
        # the window (``inmodel_budget``, 2026-10-16), so the log says which
        # window the blocks that follow ran under.
        _armed_key = (str(mode), int(self.inmodel_converge_iters),
                      int(getattr(self, "inmodel_converge_iters_survivor", 0) or 0))
        if (not getattr(self, "_converge_armed_logged", False)
                or getattr(self, "_converge_armed_key", _armed_key) != _armed_key):
            self._converge_armed_logged = True
            self._converge_armed_key = _armed_key
            logger.info(
                "[GB_IMCONV %s] armed (%s): window %d%s, dll %.2f "
                "(= %.3f lnL/repeat), ceiling %d, stop_frac %.2f, "
                "gate = coldest %d/%d rung(s), refill %s, classes %s.",
                self.name, mode, self.inmodel_converge_iters,
                (
                    ""
                    if not int(getattr(
                        self, "inmodel_converge_iters_survivor", 0) or 0)
                    or int(self.inmodel_converge_iters_survivor)
                    == int(self.inmodel_converge_iters)
                    # Survivors are ~96% of the converging work, so the
                    # window they actually run under belongs on this line.
                    else " (newborn) / %d (survivor, dll scaled to hold the "
                         "same rate)" % int(
                             self.inmodel_converge_iters_survivor)
                ),
                self.inmodel_converge_dll,
                self.inmodel_converge_dll
                / max(self.inmodel_converge_iters, 1),
                _ceiling, self.inmodel_converge_stop_frac,
                _n_gate,
                int(self.ntemps),
                "on" if self.inmodel_converge_refill else "off",
                ",".join(sorted(self.inmodel_converge_classes)),
            )
        # The gate line: how many of the COLDEST rungs get a vote on when
        # the block may stop. ceil, so a fraction can never round to zero
        # rungs and silently disarm the whole test.
        # ABSOLUTE RUNG COUNT WINS over the fraction when given (user
        # ruling 2026-09-27: "it should only be the cold-chain that
        # matters"). ``GB_INMODEL_CONVERGE_GATE_RUNGS=1`` makes T0 the
        # only rung with a vote on when a column may leave the block.
        #
        # Why not just set the fraction to 1/24: the EXACT ratio does
        # give one rung (24 * (1/24) is exactly 1.0), but a launcher
        # exports a typed decimal and the answer flips on the fourth
        # place -- ceil(24 * 0.04) is 1, ceil(24 * 0.0417) is 2. An
        # absolute count says what it means.
        #
        # ⚠ THIS IS A COST KNOB, NOT A STAGE-END KNOB. It governs LEVEL 2
        # (column retirement inside an in-model block). Levels 3-5 -- the
        # per-(walker, band) lnL valve, the static per-band valve and the
        # stage stopping function -- already read the COLD census only
        # (``band_counts[0]`` / ``occ_max``), so no hot rung has ever had
        # a vote there. Shortening blocks does feed the stage
        # INDIRECTLY: less refinement per iteration means a band's lnL
        # plateaus sooner, which is what the level-3 streak measures.
        # (already resolved above, via the ONE helper the armed line reads)
        # ---- PER-CLASS WINDOW (user ruling 2026-09-25, off job 628) ------
        # The window is a FLOOR on block length: a row cannot converge
        # before ``seen >= window``, so every block runs at least that many
        # repeats whatever the physics says. Measured on 628, survivors do
        # not need 250 and births do:
        #
        #   survivors  median 260, p90 320-375, MAX 420-480, ~50% at floor
        #   births     median 275-285, p90 435-500, max 1200-1865
        #
        # and survivors are 96.3% of all converging in-model work against
        # births' 0.9%, so the survivor floor IS the in-model bill -- their
        # mean of 276-306 against a floor of 255 means ~90% of that work is
        # the floor itself, not convergence.
        #
        # ⚠ (window, thresh) IS A RATE -- thresh/window lnL per repeat, as
        # the class docstring says. Shortening the window while holding
        # thresh does not let survivors stop sooner at the same bar, it
        # LOWERS the bar (250->100 at a fixed 4.0 is 2.5x looser). So the
        # survivor threshold scales with its window and the enforced rate
        # is IDENTICAL for both classes; only the earliest permitted exit
        # moves. Set {BRANCH}_INMODEL_CONVERGE_ITERS_SURVIVOR to override,
        # and its DLL is derived unless explicitly given.
        _win = int(self.inmodel_converge_iters)
        _thr = float(self.inmodel_converge_dll)
        if cls_name != "newborn":
            _win_s = int(getattr(self, "inmodel_converge_iters_survivor", 0)
                         or _win)
            if _win_s != _win:
                # ⚠ THE RESCALING IS OFF BY DEFAULT (user ruling
                # 2026-09-27: "keep this at 4"). Set
                # {BRANCH}_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW=1 to
                # restore the 2026-09-25 rate-preserving behaviour.
                #
                # WHY IT WENT. The rescaling (thresh *= win_s / win) held
                # thresh/window constant, which made the survivor bar 0.80
                # against the newborn's and the BAND valve's 4.0. Three
                # gates that all ask "has the running max stopped
                # improving by more than X" then used two different X, and
                # the band valve's X was five times the one the rows were
                # judged on -- so a band could hold nothing but converged
                # rows and still clear the band valve's tolerance every
                # iteration. Measured on 6mo v9 job 650: 17.5% of blocks
                # that passed the in-model test delivered a median row
                # gain above 4.0.
                #
                # D/2 = 4.0 is the physical unit -- the lnL a genuine new
                # D-parameter source must buy, and the same threshold the
                # leaf cap uses. Every gate now uses it, and only the
                # PATIENCE differs, matched to each gate's clock (50
                # repeats for a survivor row, 250 for a newborn, 3
                # iterations for the band valve).
                #
                # The consequence is deliberate and is a LOOSENING: at a
                # 50-repeat window the survivor bar goes 0.80 -> 4.0, so
                # far more rows retire at the floor. Survivors are ~96% of
                # converging in-model work, so this is also the largest
                # single cost lever in the move.
                if _scale_dll_with_window(self.branch_name):
                    _thr = _thr * (_win_s / max(_win, 1))
                _win = _win_s
        # POST-GATE BUDGET for the UNGATED rungs (user ruling 2026-09-27).
        # Once a column's coldest ``n_gate`` chains are all either unpicked
        # or converged, the rest of that column's rungs are held to a
        # MINIMUM ON THEIR OWN CUMULATIVE CLOCK -- not given a tail of
        # extra repeats. Births must have taken at least 100 steps since
        # they were born; if one already has, it is done immediately.
        # Survivors have a minimum of 0, i.e. they stop at the trigger.
        #
        # Why the asymmetry: a newborn on a hot rung has not yet been given
        # a fair chance to find its source, and cutting it at the moment
        # the cold half finishes would judge it on however many repeats it
        # happened to get. A survivor on a hot rung is refining a source
        # the cold chain has already settled, and its gain random-walks
        # rather than climbing, so further repeats there are not
        # refinement -- they are the thing that was making blocks long.
        _post = _env_int(f"{(self.branch_name or 'GB').upper()}"
                         "_INMODEL_POST_GATE_NEWBORN", 100)
        if cls_name != "newborn":
            _post = _env_int(f"{(self.branch_name or 'GB').upper()}"
                             "_INMODEL_POST_GATE_SURVIVOR", 0)
        return _InModelConvergeState(
            window=_win,
            thresh=_thr,
            max_repeats=_ceiling,
            stop_frac=self.inmodel_converge_stop_frac,
            observe=(mode == "observe"),
            n_gate=_n_gate,
            refill=bool(self.inmodel_converge_refill),
            cls_name=cls_name,
            post_gate_repeats=_post,
        )

    def _run_in_model_repeats(self, model, band_sorter, buffer_obj, band_temps,
                              picked, ll_change_log, prop_counts, acc_counts,
                              num_repeats=None, cell_ll_state=None,
                              scheduler=None, converge=None, cold_lnl=None):
        """``num_repeats`` in-model rounds on the picked live sources.

        The picked source is first taken OUT of its cell residual, so every
        repeat scores through a plain ``get_add_ll`` against the
        source-free residual (the buffer is not touched between repeats --
        only the tracked coordinates and counters move). After the repeats,
        the final coordinates are written back into the residual and into
        the BandSorter.

        ``num_repeats`` (None = ``self.num_repeat_proposals``) is the FIXED
        repeat budget for this block -- the RJ round machinery passes the
        per-provenance-class budgets here (newborn vs mature, user ruling
        2026-08-15) while pure in-model moves keep the plain knob.

        De-synced accept chain (perf, 2026-08-15): on CuPy every
        ``bool(...)`` / ``int(...)`` on a device scalar and every
        boolean-mask getitem is a forced device sync, and this loop paid
        ~14-16 of them PER REPEAT. The loop now keeps the accept masks and
        per-kind counters ON DEVICE across repeats -- ONE data-dependent
        sync per repeat remains (the ``xp.where(keep)`` compression that
        sizes the scoring kernel's row set) and the counter host-pulls
        aggregate once per block (``imr_accept_flush``). Accept/reject
        DECISIONS are bit-identical to the straight-line form: the RNG
        draw count/order/shape and the MH-ratio arithmetic are untouched;
        gated host branches became unconditional masked device ops with
        identical results.

        THE in-model block of every GB / VGB move. One call is one block; a
        pool larger than ``GB_INMODEL_SETUP_BATCH`` (code default 0 = off;
        the 9mo / 12mo launchers export 2048) is split into sequential
        sub-blocks (whole (walker, band) columns when vertical swaps or
        convergence are on), each run by a recursive call, with
        :meth:`_free_inmodel_batch_pools` before each one.

        Block open: order the pool by column, take the picked sources out of
        their cell slabs, build the per-source likelihood setup (the sig-het
        reference), the proposal factors (:meth:`_proposal_cholesky`, after
        :meth:`_ensure_proposal_tables` on the propose's first block), the
        reference add-delta and prior, the observable rho snapshot and eigen
        table, and the sig-het trust gate; with vertical swaps on, also the
        source-free slab base, the table of the ladders' cells and the
        deferred cell-label window.

        Each repeat, per parity half (two walker-parity halves for VGB's
        sequential red-blue repeats, else one): :meth:`in_model_proposal`,
        the pre-score gate chain (f0 window, trust gate, cap drift-gate
        veto), ONE scoring call, the opt-SNR prior clamp, the MH test at the
        row's ``beta`` and masked accept writes. Then the sig-het reference
        refresh every ``sighet_refresh_every`` repeats, the vertical sweep, a
        full pass down every ladder (:meth:`_vertical_swap_sweep`; under
        ``GB_TEMPER_VERTICAL_AT_REFIT`` with sig-het active only on refresh
        repeats, plus one sweep at block open), and, with ``converge``, the
        per-row freeze and early-exit poll.

        Block close: flush the label window, fold the per-kind accept
        counts into ``_im_kind_counts``, re-base the buffer and scheduler
        slot labels after accepted swaps, bank the vertical census for the
        once-per-propose ladder adaptation (plus an optional local ladder
        step every few blocks), log the [GB_VERT] and [GB_TRUST] lines and
        the sig-het drift / accuracy audits (``sighet_drift_check``), clear
        the in-model likelihood, write the final coordinates back to the
        sorter and the residual, re-key the ``GB_CHOL_CACHE`` entries, and
        fold the cold rows' band gain (:meth:`_observed_band_gain`) into the
        block's cold-lnL peak.

        Called by :meth:`_run_band_unit` (all schedules; the grouped flush
        once per provenance class). Other knobs reach it through helpers:
        ``GB_TEMPER_VERTICAL`` / ``GB_TEMPER_ALL_RUNGS`` (via
        ``temper_vertical`` and :func:`_vert_all_rungs_on`),
        ``GB_VERT_EXACT_PRICE``, ``GB_INMODEL_ACCEPT_KERNEL``
        (:meth:`_imk_block_setup`), ``GB_CAP_DEST_BAND``. 9mo / 12mo:
        all-rungs vertical swaps at the refit cadence, sig-het references
        refreshed every 25 repeats, fused kernel off, leaf caps off.

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            band_sorter (BandSorter): The propose's sorter; final
                coordinates and cell labels are written to it.
            buffer_obj (SubBandBuffer): The bound buffer (cell residuals).
            band_temps (xp.ndarray): Inverse temperatures ``[band, temp]``;
                the local ladder step may adapt it in place.
            picked (dict): The pooled rows (``ids``, ``slot_index``,
                ``N_vals``, ``temp_inds``, ``walker_inds``, ``band_inds``,
                ...); dead rows are skipped.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``,
                updated in place.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``;
                row 1 (in-model) updated in place.
            acc_counts (xp.ndarray): Same shape; row 1 updated in place.
            num_repeats (int, optional): Repeat budget; ``None`` uses
                ``num_repeat_proposals``.
            cell_ll_state (dict, optional): The unit's cell-ll bracket state.
            scheduler (BandScheduler, optional): Slot labels re-based after
                accepted vertical swaps.
            converge (_InModelConvergeState, optional): Convergence-driven
                polish; ``None`` runs the fixed budget.
            cold_lnl (np.ndarray, optional): Block-local ``(B, num_bands)``
                cold-lnL peak to fold into; ``None`` uses the move's own
                block-local peak array, allocated per propose (by the rank
                when its session opens, by the head in its propose paths;
                no caller passes it, and the sub-block recursion does not
                forward it).

        Returns:
            None: Everything is written in place.
        """
        xp = self.xp
        # VERTICAL-LADDER STAGING (user requirement 2026-09-10): when the
        # in-model vertical rung swaps are on, every rung of one (walker,
        # band) column must be in the SAME repeat block -- a vertical pair
        # is (t, w, b) / (t+1, w, b) and the sweep can only pair rows of
        # the block it runs in. Order the pool by (band, walker, temp),
        # temperature LAST, so a column is one contiguous run of rows, and
        # never cut a sub-block inside a column. Row order is otherwise
        # immaterial to the block (every per-row array is gathered by row).
        # COLUMN-ATOMIC STAGING is also what the convergence mode needs, and
        # for its own reason: a column split across two sub-blocks would run
        # two independent freeze/exit decisions over halves of the same
        # ladder, so rungs that must travel together would stop at different
        # repeats. ``temper_vertical`` is OFF in some configurations that
        # would still arm the mode, hence the explicit ``or``.
        _vert_stage = (
            (bool(getattr(self, "temper_vertical", False))
             or converge is not None)
            and self.ntemps > 1
        )
        if _vert_stage and int(picked["ids"].shape[0]) > 1:
            picked = _order_pool_by_column(picked, xp, self.num_bands)
        # STAGING BATCH CAP (GB_INMODEL_SETUP_BATCH, 2026-08-21): bound the
        # sig-het reference-stash residency by splitting the picked pool
        # into sequential sub-blocks HERE, so every call site shares the one
        # bound -- the RJ direct path pre-chunks at GB_RJ_INMODEL_CHUNK, but
        # the grouped polish flush and the per-round interleave hand over
        # the full-width pool. Exact (per-slot slabs + serial-within-band);
        # see _picked_batches for the memory law and the RNG caveat.
        # 0 (default) = off: the unbatched path is byte-for-byte untouched.
        # (The 9mo / 12mo launchers export GB_INMODEL_SETUP_BATCH=2048.)
        _batch_cap = int(os.environ.get("GB_INMODEL_SETUP_BATCH", "0") or 0)
        if _batch_cap > 0 and int(picked["ids"].shape[0]) > _batch_cap:
            _n_picked = int(picked["ids"].shape[0])
            if _vert_stage:
                # A column is at most ntemps rows: a cap that is a multiple
                # of ntemps always fits whole columns (job 465 ran 1024-row
                # sub-blocks over a count-ordered pool and the cold rung had
                # no partner in its block).
                _batch_cap = max(
                    int(self.ntemps),
                    (_batch_cap // int(self.ntemps)) * int(self.ntemps),
                )
            logger.info(
                "%s: [GB_INMODEL_BATCH] staging %d picked sources in %d "
                "sub-blocks of <= %d (GB_INMODEL_SETUP_BATCH%s).",
                self.name, _n_picked,
                -(-_n_picked // _batch_cap), _batch_cap,
                ", column-atomic" if _vert_stage else "",
            )
            # Cached-pool sweep before the FIRST sub-block and between the
            # sub-blocks: this staging path exists to bound sig-het
            # residency, but the setup it drives allocates through RAW
            # cudaMalloc, which cannot reuse CuPy's cached blocks -- see
            # _free_inmodel_batch_pools for the OOM this prevents.
            self._free_inmodel_batch_pools(model, "staging entry")
            _subs = (
                _column_chunks(picked, _batch_cap, self.num_bands)
                if _vert_stage else _picked_batches(picked, _batch_cap)
            )
            for _i_sub, _sub in enumerate(_subs):
                if _i_sub:
                    self._free_inmodel_batch_pools(
                        model, f"before sub-block {_i_sub}")
                self._run_in_model_repeats(
                    model, band_sorter, buffer_obj, band_temps, _sub,
                    ll_change_log, prop_counts, acc_counts,
                    num_repeats=num_repeats, cell_ll_state=cell_ll_state,
                    scheduler=scheduler, converge=converge,
                )
            return
        n_rep = (
            int(num_repeats) if num_repeats is not None
            else int(self.num_repeat_proposals)
        )
        self._block_repeats = n_rep
        # Cold-chain proposal tables (friends + info-matrix Cholesky) are
        # built HERE, on the first in-model block of the proposal: that point
        # is after this iteration's first RJ step, so the tables describe the
        # post-RJ cold chain, and they are shared with the other GB moves of
        # the cycle. A no-op on every later block.
        self._ensure_proposal_tables(model, band_sorter)
        # Read ``inds`` from the MAIN sorter AFTER the RJ step: _run_rj_step
        # flips band_sorter.inds on accepted births/deaths, so this mask
        # includes freshly-born sources (they get the repeat block) and drops
        # freshly-killed ones (their template is already out of the residual).
        # Nested spans under the top-level ``inmodel_repeats`` span (see the
        # default ``top`` tuple of _ProposeTimer.report -- ``inmodel_*`` are
        # reported but excluded from the tracked/untracked accounting, so
        # they don't double-count).
        # This is the breakdown the sig-het GPU work needs: per-block setup
        # (cholesky / sighet_setup) vs the per-repeat scoring kernel
        # (inmodel_get_add_ll) vs host-side MH overhead (inmodel_accept).
        tm = getattr(self, "_prop_timer", None)
        alive = band_sorter.inds[picked["ids"]]
        if not bool(alive.any()):
            return

        ids = picked["ids"][alive]
        slots = picked["slot_index"][alive]
        N_vals = picked["N_vals"][alive]
        t_i = picked["temp_inds"][alive]
        w_i = picked["walker_inds"][alive]
        b_i = picked["band_inds"][alive]
        # STALE POOL TEMPERATURES (2026-10-04). ``temp_inds`` is a PICK-TIME
        # copy; a vertical swap in an earlier block on this residency can
        # have moved the row's cell to another rung since (the grouped
        # flush's per-row class split did exactly that -- see
        # _grouped_flush_classes). The SORTER is authoritative for the label
        # and the slot is physical (cells keep their slots; the block-end
        # re-base moved the slot's label with the model), so the block runs
        # on the sorter's rung. A stale row would otherwise be scored at the
        # wrong beta, credited to the wrong cell, and name one slot twice in
        # the all-rung table. One gather + one sync per block. (A harness
        # sorter stub without ``temp_inds`` has no labels to compare; the
        # real BandSorter always carries them.)
        _ts_all = getattr(band_sorter, "temp_inds", None)
        _t_now = _ts_all[ids] if _ts_all is not None else t_i
        _stale = _t_now != t_i
        if _ts_all is not None and bool(_stale.any()):
            _n_st = int(_stale.sum())
            _hits = getattr(self, "_stale_pool_hits", 0) + 1
            self._stale_pool_hits = _hits
            if _hits == 1 or _hits % 1000 == 0:
                logger.warning(
                    "[GB_STALE_POOL %s] %d of %d pooled row(s) reached their "
                    "in-model block with a pick-time rung the sorter no "
                    "longer gives them (a vertical swap in an earlier block "
                    "moved their cell); running them on the sorter's rung. "
                    "[block hit %d] Expected NEVER after 2026-10-04: some "
                    "path still splits a column across blocks.",
                    self.name, _n_st, int(t_i.shape[0]), _hits)
            t_i = _t_now.astype(t_i.dtype)
        # Original eryn leaf index of each picked source: threads per-leaf
        # transform fills (Eryn per-leaf fill_dict) through every buffer
        # likelihood/fill call below. Scalar-fill containers ignore it.
        l_i = band_sorter.leaf_inds[ids]
        beta = band_temps[b_i, t_i]

        curr = band_sorter.coords[ids].copy()
        curr[:] = self.periodic.wrap({self.branch_name: curr[:, None, :]}, xp=xp)[self.branch_name][:, 0]

        # Debug 3x3 sequence figures (channels x template/data/residual) at
        # the four buffer moments of this repeat block, for the chosen
        # (walker, band) cell only, once per sampler step.
        seq = self._debug_seq_select(
            buffer_obj, band_sorter, ids, t_i, w_i, b_i, slots, curr)
        if seq is not None:
            seq["snaps"]["before_removal"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            # Cell TOTAL DATA (constant across the block): residual +
            # sum of ALL modeled templates of the cell. The figures show
            # total template = data_const - residual, so removing the one
            # picked source appears as +1 signal in the residual and a
            # small dent in the total template.
            _t_tot = self._debug_cell_total_template(
                buffer_obj, band_sorter, seq)
            seq["t_tot"] = _t_tot
            # Combine only when the total template matches the (per-band)
            # residual slab shape; a geometry mismatch degrades to no
            # reconstructed data_const rather than crashing the sampler
            # (debug-only invariant, and _true below often supersedes it).
            _br = seq["snaps"]["before_removal"]
            seq["data_const"] = (
                _br + _t_tot
                if (
                    _t_tot is not None
                    and _br is not None
                    and getattr(_t_tot, "shape", None) == getattr(_br, "shape", None)
                )
                else None
            )
            # TRUE data guard: prefer the injection-data slab (minus
            # non-GB models) over the residual+templates reconstruction --
            # the two coincide unless GB sources are modeled OUTSIDE the
            # traced band (the reconstruction cannot undo those
            # subtractions; the snapshot slice can).
            _true = self._debug_walker_true_data(
                model.analysis_container_arr, seq["walker"])
            if _true is not None:
                seq["data_const"] = _true

        # Take the source out of the cell residual for the whole repeat block.
        with _tspan(tm, "inmodel_removal"):
            buffer_obj.remove_sources_from_band_buffer(curr, slots, N_vals, leaf_inds=l_i)

        if seq is not None:
            seq["snaps"]["after_removal"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])

        # Per-source likelihood setup for the repeat block (same stage as
        # the proposal cholesky / friend table). Chunked-het / FD engines
        # no-op; a sig-het computation builds its heterodyne reference
        # against the source-free residual HERE and holds it CONSTANT for
        # the whole repeat block, so ll_ref below and every repeat's
        # get_add_ll score through the same likelihood.
        #
        # ORDER (2026-08-09): this MUST precede the proposal Cholesky below.
        # ``GBSignalHetComputations.information_matrix`` only takes its fast
        # ``SIGHET_INFOMAT`` route -- second differences of the likelihood
        # through ``get_ll_wdm``, i.e. at sig-het (v5) speed against the
        # reference this call builds -- while ``_in_model`` is live. Built
        # the other way round it silently fell through to the chunked
        # delegate at ~46 ms/source instead of ~2.4 ms, which is why
        # ``inmodel_cholesky`` was 84% of the overnight_v5 iteration and why
        # that run measured NO v5 gain: v5 accelerates sig-het scoring, and
        # the dominant cost never reached sig-het. The reference is built
        # against the SOURCE-FREE residual, which is exactly the right one
        # for that source's own curvature.
        with _tspan(tm, "inmodel_sighet_setup"):
            sighet_active = bool(
                buffer_obj.setup_in_model_likelihood(curr, slots, N_vals, leaf_inds=l_i)
            )
        # Pure-stretch moves (use_info_mat_proposal=False, e.g. a VGB move
        # under VGB_INMODEL_PROPOSAL=stretch; the default observable / eigen
        # VGB kinds do build it) never build the info-matrix Cholesky.
        with _tspan(tm, "inmodel_cholesky"):
            chol = (
                self._proposal_cholesky(model, band_sorter, ids, slots=slots,
                                        buffer_obj=buffer_obj)
                if self.use_info_mat_proposal
                else None
            )
        # Drift-refresh anchor: the sampling-basis coords each source's
        # sig-het reference was built at (see the refresh block below).
        ref_track = curr.copy() if sighet_active else None
        # Trust-region gate cache: anchor-side (|A|, f0, fdot) in the
        # physical basis, so each repeat only transforms the candidates.
        anchor_phys = (
            self._sighet_anchor_phys(ref_track, l_i)
            if sighet_active and self.sighet_trust_dlna > 0.0
            else None
        )
        # Tobs only exists on time-frequency bases (WDM/STFT) — and is only
        # consumed by the trust-region gate math, which is active exactly
        # when ``anchor_phys`` is (dev regression: the unconditional read
        # broke every FD-domain GB flow).
        trust_Tobs = (
            float(self._basis_settings.Tobs) if anchor_phys is not None else 0.0
        )
        with _tspan(tm, "inmodel_ll_ref"):
            ll_ref = buffer_obj.get_add_ll(curr, slots, slots, N_vals, leaf_inds=l_i)
            curr_prior = cp.asarray(self.gpu_priors[self.branch_name].logpdf(curr))

        # Cold-chain <d|h>, <h|h> capture on the sorter's flat source storage
        # (leaf labels are only final after the repack in _write_back_state):
        # seeded from the block-reference get_add_ll (which just filled
        # buffer_obj.d_h_out/h_h_out for ``curr``), updated at each accepted
        # move below. Zero extra likelihood evaluations. MUST run before the
        # sig-het anchor check below — its exact-path re-evaluation
        # overwrites d_h_out/h_h_out.
        if getattr(buffer_obj, "d_h_out", None) is not None:
            if getattr(self, "_sorter_dh", None) is None:
                n_src = band_sorter.inds.shape[0]
                self._sorter_dh = cp.full(n_src, np.nan)
                self._sorter_hh = cp.full(n_src, np.nan)
            self._sorter_dh[ids] = cp.asarray(buffer_obj.d_h_out).real
            self._sorter_hh[ids] = cp.asarray(buffer_obj.h_h_out).real

        # Observable-basis step scales go as 1/rho. Snapshot rho HERE --
        # at the block anchor, before the repeat loop, off the same
        # get_add_ll that just filled h_h_out for ``curr`` -- and never
        # again. Inside the loop h_h_out holds the CANDIDATE's power, so
        # re-reading it would make the step size depend on the current
        # point: the proposal stops being symmetric, ``factors = Jacobian
        # only`` quietly stops being true, and the acceptance rate goes on
        # looking perfectly healthy. Zero extra likelihood evaluations.
        if self._observable_basis_ready():
            self._observable_rho_snapshot(
                buffer_obj, ids, int(band_sorter.inds.shape[0]))
            # OBSERVABLE + EIGENBASIS: build the block-frozen eigen table
            # HERE -- after the rho snapshot (the whitening scales need it)
            # and never inside the repeat loop (the freeze is what keeps
            # the draw symmetric and factors = Jacobian only).
            if self._obs_eigen_mode() != "off":
                self._observable_eigen_prepare(
                    chol, ids, int(band_sorter.inds.shape[0]))

        # Per-source SNR-scaled amplitude gate (see the ctor comment):
        # snr_ref = sqrt(h_h) at the anchor, stashed by the ll_ref
        # evaluation just above. Vectorized once per block; the repeat
        # loop compares candidates against ``trust_dlna[sl]``.
        trust_dlna = trust_dphase = None
        _gate_random = getattr(self, "sighet_gate_center", "start") == "random"
        if anchor_phys is not None and _gate_random:
            anchor_phys = self._sighet_gate_around(anchor_phys, trust_Tobs)
            trust_dlna = cp.full(len(ids), self.sighet_trust_dlna)
            trust_dphase = cp.full(len(ids), self.sighet_trust_dphase_max)
        elif anchor_phys is not None:
            trust_dlna = self._sighet_trust_dlna_vec(buffer_obj, len(ids))
            trust_dphase = self._sighet_trust_dphase_vec(buffer_obj, len(ids))
        # Trust-gate census. The gate writes -inf into ``new_logp``, which is
        # indistinguishable downstream from an ordinary prior rejection -- so
        # a run whose in-model moves are being throttled by the gate looks
        # EXACTLY like a run whose proposal is bad. Accumulate the counts
        # ON DEVICE across the repeats (the repeat loop is deliberately
        # sync-free apart from one ``keep_idx`` compress) and emit once per
        # block. Kept unconditional and knob-free: three device adds per
        # repeat against ~1e2 kernel launches.
        _trust_n = cp.zeros(3, dtype=cp.int64) if anchor_phys is not None else None
        _trust_seen = 0
        # Anchor check (debug knob; see ctor comment): sig-het vs exact at
        # the block anchor itself, where the ratio is exactly 1. Rebuilds
        # the reference afterwards (fresh == patched is bit-exact).
        _anchor_err = None
        if sighet_active and self.sighet_anchor_check:
            with _tspan(tm, "inmodel_anchor_check"):
                buffer_obj.clear_in_model_likelihood()
                _ll_ex0 = buffer_obj.get_add_ll(
                    curr, slots, slots, N_vals, leaf_inds=l_i)
                buffer_obj.setup_in_model_likelihood(
                    curr, slots, N_vals, leaf_inds=l_i)
            # SIGNED, and stashed: the absolute error at the anchor is the
            # pure reference-point offset (displacement is zero here), and
            # that offset CANCELS in every acceptance ratio because
            # ``delta_ll = new_ll - ll_ref`` differences two sig-het values
            # against the same reference. What the sampler feels is
            # ``eps(cand) - eps(anchor)``, so the AUDIT below subtracts this
            # to report that instead of another absolute number.
            _anchor_err = ll_ref - _ll_ex0
            _e0 = cp.abs(_anchor_err)
            _i0 = int(cp.argmax(_e0))
            _f0_0 = float(_to_numpy(self.transform_fn.both_transforms(
                curr[_i0:_i0 + 1], xp=cp,
                leaf_inds=(l_i[_i0:_i0 + 1]
                           if self._per_leaf_fill else None),
            )[0, 1]))
            logger.info(
                f"{self.name}: sig-het ANCHOR check ({len(ids)} sources): "
                f"|dll@anchor| max={float(_e0.max()):.3e} "
                f"median={float(cp.median(_e0)):.3e}; worst: "
                f"temp={int(t_i[_i0])} walker={int(w_i[_i0])} "
                f"band={int(b_i[_i0])} f0={_f0_0:.6e} Hz "
                f"ll_het={float(ll_ref[_i0]):.3e} "
                f"ll_exact={float(_ll_ex0[_i0]):.3e}"
            )
        # Displacement-resolved accuracy scan (opt-in, GB_SIGHET_TIER_SCAN).
        # Runs here -- after ll_ref exists and before the chain moves -- so
        # every tier is measured from the SAME anchor the trust gate is
        # defined against.
        if sighet_active:
            self._sighet_tier_scan(buffer_obj, curr, slots, N_vals, l_i,
                                   ll_ref, beta, tm, t_i=t_i, w_i=w_i)

        if tm is not None:
            # Per-block scale, so a wall time can be read as a per-source /
            # per-repeat cost without cross-referencing the run config.
            tm.count("inmodel_sources", len(ids))
            tm.count("inmodel_blocks")

        n4 = (N_vals / 4).astype(int)
        lo_bin = (buffer_obj.frequency_lims[0][slots] / self.df).astype(int)
        hi_bin = (buffer_obj.frequency_lims[1][slots] / self.df).astype(int)

        # Sequential red-blue repeats (VGB): each repeat runs as TWO
        # half-sweeps split by walker parity, with the sorter coords synced
        # to ``curr`` before each half so the stretch complement (read from
        # ``band_sorter.coords`` inside ``in_model_proposal``) is always the
        # CURRENT opposite half -- blue updates red, then blue moves against
        # the UPDATED red, exactly eryn's ``RedBlueMove`` split structure.
        # Each half-sweep is then an invariant kernel and the repeat count
        # is a cost knob, not a bias knob. The default single full-batch
        # sweep stays for the GB moves, whose group-stretch friend table /
        # info-matrix Cholesky complements are block-start structures by
        # design (repeats DO matter there).
        if self.sequential_parity_repeats:
            halves = [xp.where(w_i % 2 == p)[0] for p in (0, 1)]
            halves = [h for h in halves if h.size > 0]
        else:
            halves = [None]

        # Per-half repeat-INVARIANT gathers, hoisted out of the repeat loop
        # (they were re-gathered every repeat). Integer/slice indexing only
        # -- no data-dependent host syncs -- and each ``_n_cold`` is the
        # block's ONLY host pull for the proposed-cold counter (it was an
        # ``int((t_i[sl] == 0).sum())`` device pull per repeat).
        # NOTE(vertical-swap staleness): these gathers are COPIES, so an
        # accepted vertical swap -- which rewrites ``t_i`` and ``beta`` --
        # invalidates every ``_t_s`` / ``beta_s`` / ``cold_s`` below. The
        # build is therefore a closure the sweep can re-run; left stale, the
        # next repeat would score at the wrong temperature SILENTLY.
        # FREEZE mask (convergence mode only; None = every row proposes,
        # which is the historical behavior byte for byte). A row that has
        # converged is dropped from the per-half row sets here, so it costs
        # nothing at all for the rest of the block -- no proposal, no prior,
        # no ``get_add_ll``, no accept. This IS the user's "you can turn
        # them off after they converged": the row stays resident (its
        # column keeps every rung co-located for the vertical swaps, and
        # the sweep still pairs it) but stops being sampled.
        _cv_active = None

        def _build_half_pre():
            """Per-half row gathers (ids, slots, labels, beta, bins, cold mask)."""
            out = []
            for _sub in halves:
                if _cv_active is not None:
                    _sub = (xp.where(_cv_active)[0] if _sub is None
                            else _sub[_cv_active[_sub]])
                    if int(_sub.size) == 0:
                        continue
                _sl = slice(None) if _sub is None else _sub
                _t_s = t_i[_sl]
                _cold_s = _t_s == 0
                out.append((
                    _sub, _sl,
                    len(ids) if _sub is None else int(_sub.size),
                    ids[_sl], slots[_sl], N_vals[_sl], l_i[_sl],
                    _t_s, w_i[_sl], b_i[_sl], beta[_sl],
                    n4[_sl], lo_bin[_sl], hi_bin[_sl],
                    _cold_s, int(_cold_s.sum()),
                ))
            return out

        _half_pre = _build_half_pre()

        # Per-repeat VERTICAL band-temperature swaps (GB_TEMPER_VERTICAL).
        # Free: same walker => identical data slab => the swapped lls are
        # the current ones exchanged, so the ratio is closed form and no
        # buffer is touched. OFF by default (the 9mo / 12mo launchers set
        # GB_TEMPER_VERTICAL=1). The ladder is NOT adapted per repeat: the
        # block banks its counts at block close (_vertical_ladder_bank) for
        # the propose body's once-per-propose step (_vertical_adapt_ladder
        # -> _adapt_band_temps; run_tempering is the other caller), and may
        # take an optional LOCAL step at block close (see there).
        _vert_on = bool(getattr(self, "temper_vertical", False)) and self.ntemps > 1
        _vert_at_refit = _vert_at_refit_on()
        # Sweeps ACTUALLY run this block. Printed on [GB_VERT] because
        # under the at-refit gate it is no longer "one per repeat", and a
        # cadence you cannot see in the log is a cadence you cannot
        # confirm took.
        _vert_sweeps = 0
        _vert_acc = 0
        _vert_census = self._vertical_census_new(self.ntemps) if _vert_on else None
        # VERTICAL SWAP BASE (2026-09-10): the per-row SOURCE-FREE slab
        # likelihood L_free = -<r|r>/2, measured once per block AFTER the
        # picked sources were taken out of their slabs (the removal above)
        # and BEFORE any repeat. The slab is not touched again until the
        # write-back, so this is a block constant; the sweep adds the live
        # ``ll_ref`` to it to form each cell's whole-model likelihood
        # L_with = L_free + <r|h> - <h|h>/2 = -<r-h|r-h>/2, the quantity a
        # rung swap has to compare (see _vertical_swap_sweep). Per-slot
        # subset call: only the block's slots are reduced.
        _vert_base = None
        if _vert_on:
            with _tspan(tm, "inmodel_vertical_base"):
                _vert_base = xp.asarray(
                    buffer_obj.band_likelihoods(source_only=True, slots=slots)
                ).astype(xp.float64)
                if int(_vert_base.shape[0]) != int(slots.shape[0]):
                    raise RuntimeError(
                        f"{self.name}: band_likelihoods(slots=...) returned "
                        f"{int(_vert_base.shape[0])} values for "
                        f"{int(slots.shape[0])} block slots."
                    )
        # The table of cells the sweeps work on, in the same BLOCK scope, and the
        # sources on every rung: births and deaths happen between the blocks.
        _ar_state = _places = None
        if _vert_on:
            with _tspan(tm, "inmodel_vertical_allrung_setup"):
                _alive = self._alive_per_cell(band_sorter)
                _ar_state = self._vertical_block_table(
                    band_sorter, buffer_obj, scheduler, slots, t_i, w_i, b_i, alive=_alive)
                _places = self._free_places(band_sorter, _alive, _ar_state[0])
                self._vertical_note_wanted(_vert_census, _ar_state[2])
        # NOTE(vertical ll audit): the ratio reads ``ll_ref`` -- the cell
        # ll WITH its picked source in. Do NOT audit that against
        # ``band_likelihoods`` mid-block: that measures the slab with the
        # picked source REMOVED, so the two are taken at different points of
        # the cell lifecycle and their difference is dominated by the
        # source's own contribution, not by sampling error (measured: an
        # apparent 1.9e7 'error' against a 9.5e6 signal, entirely spurious).
        # The correct instrument already exists and runs per cell at close:
        # ``_cell_ll_finalize``'s sampled-vs-realized reconciliation,
        # reported as [GB_CELL_LL] against a temperature-scaled allowance.
        if _vert_on and getattr(self, "_temper_rng", None) is None:
            self._temper_rng = self._make_temper_rng(self)

        # EXACT SWAP PRICING (GB_VERT_EXACT_PRICE; see _vert_exact_price_on).
        # The swap ratio's ``L_free + ll_ref`` mixes an exact slab term with
        # the sig-het RUNNING add-delta, whose anchor-level error does not
        # cancel between two cells. With the knob on, the price is the
        # exact add-delta at the rows' CURRENT coordinates, scored through
        # the chunked engine with the sig-het references left built
        # (SubBandBuffer.get_add_ll_exact). Only the price changes: ``ll_ref``
        # keeps feeding every in-rung MH ratio. Inactive when sig-het is
        # not the engine (then ``ll_ref`` already IS exact).
        _vert_exact = bool(_vert_on and sighet_active and _vert_exact_price_on())
        if _vert_exact and tm is not None:
            tm.count("inmodel_vertical_exact_blocks")

        def _vert_price(rows=None):
            """Per-row add-delta the swap prices a cell with (len = block rows).

            ``ll_ref`` itself when exact pricing is off; otherwise a copy of
            it with the exact value at ``rows`` (every row when ``None``).
            Late-bound on ``curr`` / ``ll_ref``, so it always prices the
            coordinates the block holds at the moment of the call.
            """
            if not _vert_exact:
                return ll_ref
            out = ll_ref.copy()
            sel = slice(None) if rows is None else rows
            if rows is not None and int(rows.shape[0]) == 0:
                return out
            with _tspan(tm, "inmodel_vertical_exact_price"):
                out[sel] = buffer_obj.get_add_ll_exact(
                    curr[sel], slots[sel], slots[sel], N_vals[sel],
                    leaf_inds=l_i[sel])
            return out

        def _vert_sweep():
            """One vertical pass at the rows' current state; accepted swaps."""
            price = _vert_price()
            with _tspan(tm, "inmodel_vertical_swap"):
                return self._vertical_swap_sweep(
                    band_sorter, band_temps, t_i, w_i, b_i, slots, beta,
                    price, ll_change_log, prop_counts, acc_counts,
                    cell_ll_state, _ar_state, census=_vert_census,
                    swap_census=_swap_cens, cell_ll_base=_vert_base, places=_places)

        # Device-resident accept-chain state (flushed ONCE per block in
        # ``imr_accept_flush`` below): per-proposal-kind counters
        # [proposed, accepted(dev), cold-proposed, cold-accepted(dev)] and
        # the out-of-prior bad-accept census (warning deferred to block
        # end; it was a bool() sync PAIR per repeat).
        _kind_acc = {}
        _warn_dev = xp.zeros((), dtype=xp.int64)
        # IN-MODEL CAP DRIFT GATE state (see the ctor comment): block-start
        # occupancy census + live cap snapshot, updated ON ACCEPT of every
        # cell-crossing move so later repeats/sources see it. None = off.
        _dg = self._cap_drift_gate_setup(band_sorter)
        _dg_n = xp.zeros((), dtype=xp.int64)
        # TEMPERING CAP GATE census -- built ONCE HERE, per block, and
        # carried by _cap_swap_apply. It walks ~5.5 M sorter rows, so
        # rebuilding it inside the per-repeat vertical sweep was an OOM
        # (GPU0 78.5 -> 95.3 GB). Same lifetime rule as _dg above.
        _swap_cens = (
            self._cap_swap_census(band_sorter)
            if self._temper_cap_gate_on() else None)
        # ---- ONE CENSUS, THREE WRITERS (2026-08-30) --------------------
        # The drift gate and the swap gate used to keep SEPARATE occupancy
        # arrays, each updated only by its own accepts, so either could
        # read a count that was low by one and admit a swap it should have
        # vetoed. The concrete sneak: a source drifts across its band's
        # midpoint into cell c (drift gate allows it, cell c was empty, and
        # updates ITS census); a vertical swap for the neighbouring band
        # then reads the SWAP census, still says cell c is empty, and
        # accepts -- cell c ends with two, one from each adjacent band.
        # That is what the 53 surviving cross-seam doubles look like.
        #
        # They now share ONE ``counts`` array: the drift gate writes it via
        # _cap_covering_transition_scatter, the swap gates via
        # _cap_swap_apply, and the lower/upper split via
        # _cap_lohi_transition below. Sharing the ARRAY (not a copy) is the
        # whole mechanism -- do not reintroduce a second allocation here.
        if _dg is not None and _swap_cens is not None:
            _dg = (_swap_cens[0], _dg[1])
        # FUSED GATE/ACCEPT KERNELS (GB_INMODEL_ACCEPT_KERNEL, default OFF).
        # Block-scope scratch + the casted per-half index arrays, or None to
        # run the historical python chain. Every device counter the kernel
        # touches is folded back into the python accumulators just before the
        # block flush below, so the census/logging is unchanged either way.
        _acc = self._imk_block_setup(
            _half_pre, curr, ll_ref, curr_prior, ll_change_log,
            prop_counts, acc_counts, _dg, _trust_n,
        )

        # ---- DEFERRED CELL RELABELS (orchestration audit 2026-08-27,
        # candidate 2; GB_CELL_LABEL_DEFERRED, default ON since the
        # 2026-08-28 ruling -- see gbbands._cell_label_deferred) ----
        # The window spans the WHOLE repeat block, collapsing one
        # full-table relabel per repeat step (one vertical sweep each) into
        # one per block. Legal because nothing between the sweeps reads the
        # sorter's label arrays:
        #   * the sweep itself works off block-local t_i/w_i/b_i and packs
        #     its cells with get_special_band_index, a pure function;
        #   * in_model_proposal reaches the sorter only through row ids
        #     (coords, draw_friends) -- see _inmodel_labels_deferrable for
        #     the VGB override that does NOT, and opts out;
        #   * the friend/info-matrix tables (_ensure_proposal_tables) and
        #     the cap census (_cap_drift_gate_setup) are built ABOVE this
        #     line, and the cap census is a documented block-start snapshot
        #     that a vertical swap already does not update.
        # Every cell a sweep can name is a rung of one of the block's
        # columns, so these are the exact universe.
        _cell_window = False
        if _vert_on and self._inmodel_labels_deferrable:
            # EVERY rung, not only those of the picked rows: naming a cell
            # outside the window is a programming error raised at the
            # flush, and a sweep over all rungs relabels cells that hold no
            # picked row.
            _w_of = (_ar_state[0] // int(self.num_bands)).astype(xp.int64)
            _b_of = (_ar_state[0] % int(self.num_bands)).astype(xp.int64)
            _win_spec = pack_special_index(
                xp.arange(int(self.ntemps), dtype=xp.int64)[None, :],
                _w_of[:, None], _b_of[:, None], int(self.nwalkers),
            ).reshape(-1)
            _cell_window = band_sorter.begin_cell_label_window(_win_spec)

        # ---- CONVERGENCE-DRIVEN polish state (None = mode off) ----------
        # Per-ROW: running gain, running best of that gain, the
        # best-W-repeats-ago ring, the repeat clock, and the frozen latch.
        # Seeded from the state object, which is keyed by SORTER ROW ID --
        # stable under the vertical swap's relabel, and the key a later
        # block of the same phase re-gathers by.
        _cv_rows = _cv_best = _cv_ring = _cv_seen = None
        _cv_gain = _cv_done = _cv_idx = _cv_at = None
        _cv_colidx = _cv_ncols = None
        _cv_observe = False
        _cv_n_frozen = 0
        if converge is not None:
            _cv_observe = bool(getattr(converge, "observe", False))
            _cv_rows = [int(v) for v in np.asarray(_to_numpy(ids)).ravel()]
            _b0, _r0, _s0, _g0, _d0, _a0 = converge.gather(_cv_rows)
            _cv_best = xp.asarray(_b0)
            _cv_ring = xp.asarray(_r0)
            _cv_seen = xp.asarray(_s0)
            _cv_gain = xp.asarray(_g0)
            _cv_done = xp.asarray(_d0)
            _cv_at = xp.asarray(_a0)
            _cv_idx = xp.arange(len(_cv_rows))
            # Host-side (walker, band) column index for the exit test.
            # Built ONCE: ``w_i`` / ``b_i`` are invariant for the block (a
            # vertical swap moves only ``t_i``), so the column partition is
            # fixed even though rung membership is not.
            _cv_ck = np.asarray(_to_numpy(
                _pool_column_key({"walker_inds": w_i, "band_inds": b_i},
                                 self.num_bands)))
            _cv_uni, _cv_colidx = np.unique(_cv_ck, return_inverse=True)
            _cv_ncols = int(_cv_uni.shape[0])
            if not _cv_observe and bool(_cv_done.any()):
                # Rows already frozen by an earlier block of this phase
                # never propose again -- gated rows only, so a hot rung
                # that converged in an earlier block still transports here.
                _cv_active = ~(
                    _cv_done & _converge_gate_mask(t_i, converge.n_gate, xp)
                )
                # Rows that arrive already converged are priced from the
                # cache from the first repeat, not from arrays nothing
                # will move again.
                if _ar_state is not None:
                    _fz_rows = xp.where(~_cv_active)[0]
                    _fz_n = _ar_freeze_rows(
                        _ar_state, _fz_rows, t_i, w_i, b_i,
                        _vert_base, _vert_price(_fz_rows),
                        int(self.num_bands), xp, name=self.name)
                    if _fz_n and _vert_census is not None:
                        _vert_census["frozen_cached"] = (
                            _vert_census.get("frozen_cached", 0) + _fz_n)
                _half_pre = _build_half_pre()
                if _acc is not None:
                    self._imk_rebuild_halves(_acc, _half_pre)

        # OPENING SWEEP, at-refit mode only (finding B, 2026-09-28).
        #
        # ⚠ WITHOUT THIS, THE PURE IN-MODEL MOVES NEVER SWAP AT ALL. The
        # refit tick is ``(move_i + 1) % every == 0 and move_i + 1 <
        # n_rep``. ``in_model`` / ``in_model_fstat`` run blocks of
        # exactly n_rep = GB_NUM_REPEAT_PROPOSALS = 25 and every = 25, so
        # the only candidate tick is the final repeat, which ``< n_rep``
        # excludes -- no tick, no refit, and under the knob no sweep.
        # Measured on 6mo v9 job 659: all 320 in_model census blocks
        # printed "(0 sweep(s))" with 0 proposed, and those two moves are
        # ~2,800 s of the iteration. The RJ moves were unaffected (their
        # n_rep is the 20000 ceiling with an early break, so ticks fire).
        #
        # Block open is the natural "swap at the fit": ll_ref has just
        # been built against references anchored HERE, so this is the
        # one moment in the block when every row's reference is exact.
        # Cost is one sweep. Preferred over letting the tick fire on the
        # final repeat, which would also buy a refit nothing then uses.
        #
        # A SWEEP IS A FULL PASS, every pair from the hottest down to
        # (0, 1). Until 2026-12-30 it took every second pair, and this one
        # always the same: a block of 25 repeats never tried the others, and
        # rungs 2 and up could not reach the cold chain.
        if _vert_on and _vert_at_refit and sighet_active and _half_pre:
            _vert_sweeps += 1
            _n0 = _vert_sweep()
            if _n0:
                _vert_acc += _n0
                _half_pre = _build_half_pre()
                if _acc is not None:
                    self._imk_rebuild_halves(_acc, _half_pre)

        # Repeats actually EXECUTED. Equal to ``n_rep`` unless the
        # convergence mode ends the block early; every log line below
        # reports this rather than the budget.
        _n_done = 0
        for move_i in range(n_rep if _half_pre else 0):
          # Did this repeat re-anchor the sig-het references? Under
          # GB_TEMPER_VERTICAL_AT_REFIT the vertical sweep runs only on
          # repeats where it did (user ruling 2026-09-28: "I just want
          # the swap and refit to happen the same iteration"). The order
          # WITHIN the repeat is unchanged and is what the user asked
          # for: sample -> refit -> swap.
          _refit_this_repeat = False
          for _h_i, (sub, sl, n_sub, ids_s, slots_s, N_s, l_s, t_s, w_s, b_s,
               beta_s, n4_s, lo_s, hi_s, cold_s, n_cold_s) in enumerate(_half_pre):
            if self.sequential_parity_repeats:
                # Complement <- current state (including the other half's
                # accepted moves) for this half's proposal.
                #
                # Gated on the KNOB, not on ``sub is not None`` (equivalent
                # until 2026-09-24): the convergence mode's freeze makes
                # ``sub`` an index array on the single-sweep path too, and
                # syncing the sorter mid-block there would change what the
                # group-stretch friend table reads -- a silent change to the
                # proposal, not to the bookkeeping.
                band_sorter.coords[ids] = curr

            with _tspan(tm, "inmodel_proposal"):
                new, factors = self.in_model_proposal(
                    curr[sl], None if chol is None else chol[sl],
                    band_sorter, ids[sl], model)
                new[:] = self.periodic.wrap({self.branch_name: new[:, None, :]}, xp=xp)[self.branch_name][:, 0]

            with _tspan(tm, "inmodel_prior"):
                new_logp = cp.asarray(self.gpu_priors[self.branch_name].logpdf(new))
                # ---- PRE-SCORE GATE CHAIN ------------------------------
                # Two implementations of ONE chain. ``_acc is None`` (the
                # default) runs the historical python/CuPy version below;
                # armed, the f0 window, the sig-het trust region, the
                # cap-drift-gate veto and the keep compaction are ONE
                # backend call whose ``n_keep`` read is the loop's single
                # remaining data-dependent host sync -- exactly the one the
                # ``xp.where(keep)`` compress already paid.
                # A/B mark for GB_INMODEL_ACCEPT_KERNEL: brackets BOTH
                # implementations of this one chain so the knob's effect
                # reads off a single number instead of hiding inside
                # inmodel_repeats. Default (unsynced) timer => host time,
                # which is what collapsing ~160 launches/repeat-step to 3
                # is supposed to move.
                # Cap-drift membership stash, consumed by the accept-side
                # occupancy transition. Left None on the fused-kernel path
                # (which runs its own gate and its own scatter), so the
                # accept block below can tell "gate did not run" from
                # "gate ran and produced memberships".
                _dg_cur_memb = _dg_new_memb = None
                _gate_t0 = _tmark_start(tm)
                if _acc is not None:
                    keep, keep_idx, keep_any = self._imk_gate(
                        _acc, _h_i, new, new_logp, curr, l_s,
                        anchor_phys, trust_dlna, trust_dphase, trust_Tobs,
                    )
                else:
                    # In-model steps stay within +- N/4 bins of the current source
                    # and inside the band window (widened by N/4). Skipped when f0 is
                    # a per-leaf fill (not sampled): the proposal cannot move it.
                    if self._f0_col is not None:
                        _fc = self._f0_col
                        new_bin = cp.abs(new[:, _fc] / 1e3 / self.df).astype(int)
                        new_logp[
                            (cp.abs(new[:, _fc] / 1e3 - curr[sl][:, _fc] / 1e3) / self.df).astype(int) > n4_s
                        ] = -np.inf
                        new_logp[new_bin < lo_s - n4_s] = -np.inf
                        new_logp[new_bin > hi_s + n4_s] = -np.inf

                    # Sig-het TRUST REGION: reject candidates outside the
                    # expansion's validity region around the block anchor
                    # (physical |dlnA| / carrier-phase gates; see the ctor
                    # comment for thresholds + MH-validity). Gated rows drop
                    # out of ``keep`` below, so they also skip the ll kernel.
                    if anchor_phys is not None:
                        # NOTE(trust-gate hoisting): the anchor side of this
                        # gate is already hoisted to block scope (anchor_phys /
                        # trust_dlna above); the candidates change EVERY repeat
                        # so their transform is inherently per-repeat.
                        _pc = self.transform_fn.both_transforms(
                            new, xp=cp,
                            leaf_inds=l_s if self._per_leaf_fill else None,
                        )
                        _damp_n = cp.abs(cp.log(
                            cp.abs(_pc[:, 0]) / anchor_phys[0][sl]))
                        _drift_n = (
                            2.0 * np.pi * cp.abs(_pc[:, 1] - anchor_phys[1][sl])
                            * trust_Tobs
                            + np.pi * cp.abs(_pc[:, 2] - anchor_phys[2][sl])
                            * trust_Tobs**2
                        )
                        _rej_a = _damp_n > trust_dlna[sl]
                        _rej_p = _drift_n > trust_dphase[sl]
                        new_logp[_rej_a | _rej_p] = -np.inf
                        _trust_n[0] += _rej_a.sum()
                        _trust_n[1] += _rej_p.sum()
                        _trust_n[2] += (_rej_a | _rej_p).sum()
                        _trust_seen += int(_damp_n.shape[0])

                    # CAP DRIFT GATE veto: a proposal whose f0 lands in a
                    # FOREIGN at-cap cell is rejected here, BEFORE the ll
                    # kernel (vetoed rows drop out of ``keep`` like any prior
                    # rejection). Within-cell moves and moves out of over-full
                    # cells always pass; disarmed cells (cap < 0) never veto.
                    # Device-only per repeat; census flushed once per block.
                    #
                    # ROUTED THROUGH THE SHARED OPERATOR (2026-08-29). This
                    # block used to carry its own inline copy of
                    # _cap_new_entry_veto WITHOUT the headroom term, so
                    # GB_CAP_INMODEL_HEADROOM (default 2) -- read only inside
                    # that operator -- never reached the in-model path and the
                    # effective in-model headroom was 0. The operator's
                    # docstring already claimed both callers used it; now they
                    # do. At headroom 0 this is the previous behavior exactly:
                    # with overlap off _cap_cell_members returns
                    # (primary, None, None), for which the operator's
                    # ``_foreign`` reduces to the old ``_dg_cross``.
                    #
                    # USER RULE (2026-08-29): sources may cross a band/cell
                    # edge toward higher likelihood up to cap + 2, i.e. the
                    # move is allowed while post-move occupancy <= cap + 2.
                    # RJ BIRTH gates stay strict -- they read the at-cap
                    # masks, not this veto -- so the headroom only ever
                    # relocates existing leaves, never creates them.
                    if _dg is not None:
                        _dg_counts, _dg_cap = _dg
                        _fc_dg = self._f0_col
                        _f_cur = curr[sl][:, _fc_dg] / 1e3
                        _f_new = new[:, _fc_dg] / 1e3
                        # ⚠ BAND ASSIGNMENT IS FROZEN FOR THE PROPOSE, AND
                        # THAT IS DELIBERATE AND RESIDUAL-CRITICAL.
                        # User ruling 2026-08-29, verbatim: "A source
                        # (dead or alive) has to stay assigned to its band
                        # determined at initial buffer fill within
                        # propose(). If it goes across a band edge, do not
                        # change its assignment. Its assignment will change
                        # automatically the next time around."
                        #
                        # WHY: a source's buffer cell, its residual
                        # add/remove bookkeeping and its fill index map are
                        # all keyed to the band it was assigned at the
                        # INITIAL BUFFER FILL. Re-homing a leaf that
                        # drifted across an edge would add and subtract its
                        # contribution in DIFFERENT cells and silently
                        # corrupt the parent residual -- a wrong likelihood
                        # with no exception to point at. The rule covers
                        # DEAD rows too, not just alive ones that drift.
                        # The next propose rebuilds the sorter and
                        # re-derives every row's band from its current f0
                        # (gbbands ``band_inds = searchsorted(...)``), so
                        # drift IS honoured -- one propose later.
                        #
                        # So these two tuples keep construction-time
                        # filing, and they are what the accept-side census
                        # transition below reads. DO NOT "fix" the
                        # stale-looking occupancy here.
                        _dg_cur_memb = self._cap_cell_members(b_s, _f_cur)
                        _dg_new_memb = self._cap_cell_members(b_s, _f_new)
                        # VETO DESTINATION (item C, GB_CAP_DEST_BAND). The
                        # gate asks "which band would this candidate land
                        # in", which is a question about the CANDIDATE
                        # FREQUENCY, not about how the row is filed -- so
                        # it resolves the cell from f0. Nothing is
                        # relabelled: this index is used for the veto test
                        # only and never reaches the census, the buffer or
                        # the residual. Off, this is ``_dg_new_memb`` and
                        # the veto is exactly today's tautology.
                        _dg_dest_memb = (
                            self._cap_cell_members(
                                b_s, _f_new, resolve_band=True)
                            if _cap_dest_band() else _dg_new_memb
                        )
                        _dg_veto = self._cap_new_entry_veto(
                            _dg_counts, _dg_cap, t_s, w_s,
                            _dg_cur_memb, _dg_dest_memb,
                        )
                        new_logp[_dg_veto] = -np.inf
                        _dg_n = _dg_n + _dg_veto.sum()

                    keep = ~cp.isinf(new_logp)
                    # THE one data-dependent host sync this repeat needs on
                    # CuPy: compress ``keep`` ONCE and integer-gather through
                    # it everywhere below. Each boolean-mask getitem it
                    # replaces (5-6 per repeat) re-ran nonzero + a D2H size
                    # pull; ``keep_idx`` yields the same rows in the same
                    # (ascending) order, so every downstream value is
                    # bit-identical.
                    keep_idx = xp.where(keep)[0]
                    keep_any = int(keep_idx.size) > 0
            _tmark_end(tm, "inmodel_gate", _gate_t0)
            # Under the fused accept kernel the per-repeat ``new_ll`` buffer
            # is block-scope scratch (the kernel writes the -1e300 floor into
            # the non-kept lanes itself), so the allocate-and-fill is skipped.
            new_ll = (
                cp.full(n_sub, -1e300) if _acc is None
                else _acc["buf"][_h_i]["new_ll"]
            )
            _scored = None
            # THE per-repeat scoring call: the sig-het fused in-kernel
            # likelihood when a reference is active, the chunked-het/FD
            # engine otherwise. This span is the headline number for the
            # in-model GB/GB speedup work.
            with _tspan(tm, "inmodel_get_add_ll"):
                if keep_any:
                    _scored = buffer_obj.get_add_ll(
                        new[keep_idx], slots_s[keep_idx], slots_s[keep_idx],
                        N_s[keep_idx],
                        phase_maximize=self.phase_maximize,
                        leaf_inds=l_s[keep_idx],
                    )
                    if _acc is None:
                        new_ll[keep_idx] = _scored
                    if self.phase_maximize and buffer_obj.phase_angle is not None:
                        new[keep_idx, self._phi0_col] = (
                            new[keep_idx, self._phi0_col]
                            - buffer_obj.phase_angle
                        )
                        new[keep_idx] = self.periodic.wrap(
                            {self.branch_name: new[keep_idx][:, None, :]},
                            xp=xp,
                        )[self.branch_name][:, 0]
            if tm is not None:
                tm.count("inmodel_repeat_calls")

            # ---- POST-SCORE CHAIN --------------------------------------
            # Two implementations of ONE chain. ``_acc is None`` (the
            # default, GB_INMODEL_ACCEPT_KERNEL=0) runs the historical
            # python/CuPy version below, untouched. Armed, the whole chain --
            # ll scatter, SNR clamp, MH ratio, accept, and every masked state
            # write / scatter-add -- is ONE backend call. The RNG draw is
            # made HERE either way, with the identical shape and consumption
            # order, so the two paths take the same stream.
            if _acc is not None:
                with _tspan(tm, "inmodel_accept"):
                    _u = cp.random.rand(n_sub)
                    delta_ll, lnpdiff, accept = self._imk_accept(
                        _acc, _h_i, new, new_logp, factors, _u, buffer_obj,
                        _scored, keep_idx, keep_any,
                        getattr(self, "_last_im_kind", None),
                    )
                    # Host-side halves of the per-kind census (the device
                    # halves are folded once per block, in the flush).
                    _kind = getattr(self, "_last_im_kind", None)
                    if _kind is not None:
                        rec = _kind_acc.setdefault(_kind, [0, 0, 0, 0])
                        rec[0] += n_sub
                        rec[2] += n_cold_s
                    if anchor_phys is not None:
                        _trust_seen += n_sub
            else:
                delta_ll = new_ll - ll_ref[sl]

                # SNR prior-boundary clamp on IN-MODEL updates (user policy
                # 2026-08-02: ONE limit, optimal sqrt(h_h) AND detected
                # d_h/sqrt(h_h), enforced on ALL GB moves as effective prior
                # support). Applies to the NEW point only, so a source already
                # below the limit can still move OUT of the violating region;
                # it can never move further in or laterally within it.
                # d_h_out/h_h_out are the per-repeat get_add_ll outputs for the
                # ``keep`` subset (the same arrays the sorter stash consumes).
                # ``keep_any`` is REQUIRED here, not just defensive: get_add_ll
                # above runs only under that same condition, so a repeat whose
                # candidates are all prior/trust-rejected leaves d_h_out/h_h_out
                # holding the PREVIOUS call's rows. Without this guard the clamp
                # would scatter a stale-length mask through ``keep_idx``.
                if getattr(buffer_obj, "d_h_out", None) is not None and keep_any:
                    _hh_im = cp.asarray(buffer_obj.h_h_out).real
                    _opt_im = cp.sqrt(cp.maximum(_hh_im, 0.0))
                    # Per-(walker, band) floor on the KEPT subset's own rows
                    # (``keep_idx`` indexes the repeat's n_sub rows, which
                    # is what t_s/w_s/b_s are indexed by). Scalar floor ->
                    # bit-identical to the historical expression.
                    _lim_im = self._snr_lim_for_rows(
                        buffer_obj.opt_snr_rej_samp_limit,
                        w_s[keep_idx], b_s[keep_idx])
                    _viol_im = _opt_im < _lim_im
                    if getattr(buffer_obj, "snr_rej_detected", False):
                        _dh_im = cp.asarray(buffer_obj.d_h_out).real
                        _det_im = _dh_im / cp.maximum(_opt_im, 1e-300)
                        _viol_im = _viol_im | (_det_im < _lim_im)
                    # Unconditional masked write (was a bool(any) host gate +
                    # a boolean-index scatter): the violating rows are exactly
                    # ``keep_idx[_viol_im]``; non-violating rows are rewritten
                    # with their own value, and the delta recompute repeats the
                    # identical subtraction -- bit-identical either way.
                    new_ll[keep_idx] = cp.where(_viol_im, -1e300, new_ll[keep_idx])
                    delta_ll = new_ll - ll_ref[sl]

                # Device-resident MH bookkeeping (2026-08-15). This span used to
                # be the launch-overhead signal because every ``bool(...any())``
                # / ``int(...)`` in it was a device sync; the whole chain now
                # stays on device -- unconditional masked ops with results
                # identical to the gated branches they replace -- and the
                # counters flush once per block (``imr_accept_flush``).
                with _tspan(tm, "inmodel_accept"):
                    lnpdiff = beta_s * delta_ll + (new_logp - curr_prior[sl]) + factors
                    accept = lnpdiff >= cp.log(cp.random.rand(*lnpdiff.shape))

                    # GB_JUMP_TRACE: the ONE site where the proposed coordinates,
                    # the current ones, the accept mask and the per-row rung all
                    # coexist. Device-only; no-op unless the knob is set.
                    self._jump_trace_accum(
                        new, curr[sl], accept, t_i[sl], keep_idx,
                        getattr(buffer_obj, "h_h_out", None))
                    self._inmodel_trace(
                        move_i, getattr(self, "_last_im_kind", "?"), curr[sl],
                        new, None if chol is None else chol[sl], factors, beta_s,
                        ll_ref[sl], new_ll, delta_ll, curr_prior[sl], new_logp,
                        lnpdiff, accept, t_i[sl], w_i[sl], b_i[sl], keep_idx,
                        buffer_obj)

                    bad_mask = (new_ll <= -1e299) | (new_logp <= -1e229)
                    # ``accept[bad_accepts] = False`` == ``accept & ~bad_mask``;
                    # the out-of-prior warning census accumulates on device and
                    # logs ONCE at block end instead of per repeat.
                    _warn_dev = _warn_dev + (
                        (accept & bad_mask) & (beta_s != 0.0)
                    ).sum()
                    accept = accept & ~bad_mask

                    prop_counts[1][t_s, w_s, b_s] += 1
                    # Per-proposal-type acceptance (stretch vs info-matrix):
                    # the pooled counter cannot say WHICH proposal is timid.
                    # Proposed tallies are host ints (shapes hoisted above);
                    # accepted tallies stay 0-d device scalars until the flush.
                    _kind = getattr(self, "_last_im_kind", None)
                    if _kind is not None:
                        rec = _kind_acc.setdefault(_kind, [0, 0, 0, 0])
                        rec[0] += n_sub
                        rec[2] += n_cold_s
                        rec[1] = rec[1] + accept.sum()
                        rec[3] = rec[3] + (accept & cold_s).sum()
                    # Per-AXIS tally for the eigen-axis path. A pooled 67%
                    # acceptance is exactly what hid the problem this move
                    # exists to fix, so each axis reports separately. Guarded
                    # on length: if the gate compacted rows, ``pick`` no
                    # longer aligns with ``accept`` and the tally is skipped
                    # rather than silently attributed to the wrong axis.
                    # Observable path: no axes to split by (the step is a
                    # single joint draw), so the motion itself is the
                    # diagnostic. See _obs_motion_accum.
                    if _kind == "obs_basis":
                        self._obs_motion_accum(curr[sl], new, accept)
                    if _kind == "eigen_axis":
                        _pk = getattr(self, "_last_axis_pick", None)
                        if _pk is not None and _pk.shape[0] == accept.shape[0]:
                            _na = int(getattr(self, "_eigen_axis_min_dim", 9))
                            _ax = self._axis_acc
                            _ax[0] = _ax[0] + cp.bincount(
                                _pk, minlength=_na)[:_na]
                            _ax[1] = _ax[1] + cp.bincount(
                                _pk, weights=accept.astype(cp.float64),
                                minlength=_na)[:_na]

                    # Unconditional masked accept application: ``cp.where``
                    # copies the accepted values verbatim (rejected rows keep
                    # their own), so the tracked state is bit-identical to the
                    # boolean-scatter form it replaces.
                    _tgt = slice(None) if sub is None else sub
                    curr[_tgt] = cp.where(accept[:, None], new, curr[_tgt])
                    ll_ref[_tgt] = cp.where(accept, new_ll, ll_ref[_tgt])
                    curr_prior[_tgt] = cp.where(accept, new_logp, curr_prior[_tgt])
                    # CAP DRIFT GATE occupancy update: accepted cell crossings
                    # move their count old->new so later repeats and later
                    # sources in the block see the true occupancy. Sync-free
                    # (weights are 0 for rejected/non-crossing rows) and
                    # duplicate-safe (scatter-add; staggered seam cells can be
                    # targeted from both adjacent bands in one batch).
                    if _dg is not None and _dg_new_memb is not None:
                        # ONE accounting for both overlap modes. The
                        # covering-set transition is +1 into every cell the
                        # accepted move newly covers and -1 out of every
                        # cell it no longer covers; with single membership
                        # (overlap 0, neighbour None) that reduces EXACTLY
                        # to the partition rule -- +1 destination, -1
                        # source, on crossing rows only -- which is what
                        # the deleted ``_dg_cross`` branch computed.
                        #
                        # REGRESSION FIXED (e79dbd7c): that branch read
                        # ``_dg_cross`` / ``_dg_flat_n`` / ``_dg_cell_c``,
                        # and the overlap branch read ``_c_p`` / ``_n_p``
                        # ..., but e79dbd7c replaced the inline veto that
                        # DEFINED them with ``_cap_new_entry_veto`` and did
                        # not update these readers. Both branches then
                        # referenced locals that are never assigned, so any
                        # in-model block with the drift gate armed --
                        # exactly the v7 configuration
                        # (GB_CAP_DRIFT_GATE=1 + GB_CAP_DRIFT_GATE_EDGE_LEAK=1)
                        # -- raised UnboundLocalError here. Routing both
                        # modes through the shared helper with the stashed
                        # membership tuples removes the dead names.
                        #
                        # Filing stays construction-time (see the gate
                        # comment above): these tuples are the
                        # source-attributed ones, NOT the resolved veto
                        # destination, so the census keeps charging a
                        # drifted leaf to the band it was filled into.
                        self._cap_covering_transition_scatter(
                            _dg[0], t_s, w_s,
                            _dg_cur_memb, _dg_new_memb, accept,
                        )
                        # Shared-census third writer: counts is handled
                        # above, but the swap gate also reads the per-band
                        # lower/upper split, and a drift across the band's
                        # midpoint moves a source between those buckets.
                        if _swap_cens is not None:
                            try:
                                self._cap_lohi_transition(
                                    _swap_cens[1], _swap_cens[2],
                                    t_s, w_s, b_s,
                                    _dg_cur_memb[0], _dg_new_memb[0],
                                    accept,
                                )
                            except Exception as _e:
                                logger.warning(
                                    "[GB_CAP_TEMPER %s] lo/hi transition "
                                    "skipped: %r", self.name, _e)
                    # One pooled survivor per cell (serial-within-band), so the
                    # fancy-index += is elementwise; rejected rows add an exact
                    # 0.0 / False.
                    ll_change_log[t_s, w_s, b_s] += cp.where(accept, delta_ll, 0.0)
                    acc_counts[1][t_s, w_s, b_s] += accept
                    if (
                        getattr(self, "_sorter_dh", None) is not None
                        and getattr(buffer_obj, "d_h_out", None) is not None
                        and keep_any
                    ):
                        # d_h_out/h_h_out hold the per-repeat get_add_ll
                        # outputs for the ``keep_idx`` rows; scatter them to
                        # full width, then masked-write the accepted rows.
                        # ``accept`` implies keep (bad_mask filtering above),
                        # so the uninitialized non-keep lanes are never
                        # selected.
                        _dh_full = cp.empty(n_sub)
                        _hh_full = cp.empty(n_sub)
                        _dh_full[keep_idx] = cp.asarray(buffer_obj.d_h_out).real
                        _hh_full[keep_idx] = cp.asarray(buffer_obj.h_h_out).real
                        self._sorter_dh[ids_s] = cp.where(
                            accept, _dh_full, self._sorter_dh[ids_s]
                        )
                        self._sorter_hh[ids_s] = cp.where(
                            accept, _hh_full, self._sorter_hh[ids_s]
                        )

            # Per-ROW lnL gain, the convergence rule's statistic: the SAME
            # ``where(accept, delta_ll, 0)`` product ``ll_change_log``
            # accumulates per CELL, kept per ROW because a vertical swap
            # exchanges the per-cell ledgers while rows keep their own
            # coordinates. One masked add per half per repeat, and nothing
            # is read back to the host until the poll.
            if _cv_gain is not None:
                _cv_gain[sl] = _cv_gain[sl] + cp.where(accept, delta_ll, 0.0)

            # Guard at the CALL SITE (perf, 2026-08): the callee also checks
            # ``self.debug``, but its arguments — three ``asnumpy`` device
            # pulls — were evaluated unconditionally on EVERY in-model
            # repeat, each a D2H sync even with debug off.
            if self.debug:
                self._debug_verify_in_model(
                    buffer_obj, curr[sl], new, slots_s, N_s, delta_ll, keep,
                    (asnumpy(t_s), asnumpy(w_s), asnumpy(b_s)), move_i,
                )

            # Sig-het drift refresh: every ``sighet_refresh_every``
            # repeats, re-anchor the references of the sources that
            # walked too far from their expansion point. The test is
            # pure parameter arithmetic (no kernel call): accumulated
            # carrier-phase drift 2*pi*|df0|*Tobs + pi*|dfdot|*Tobs^2
            # plus an amplitude-ratio guard. Refreshed sources get their
            # reference PATCHED in place (only those coefficient blocks
            # rebuild) and their ll_ref re-based against the new
            # reference so the MH deltas never mix references.
            if (
                sighet_active
                # once per REPEAT: only after the last parity half-sweep
                # (there is one half on the full-batch path, so this is
                # always true there). Compared by POSITION, not by
                # ``sub is halves[-1]`` (equivalent until 2026-09-24): the
                # convergence mode's freeze rebuilds ``_half_pre`` with
                # masked index arrays, so the identity test would silently
                # never fire and the reference would stop being refreshed.
                and _h_i == len(_half_pre) - 1
                and self.sighet_refresh_every > 0
                and (move_i + 1) % self.sighet_refresh_every == 0
                and move_i + 1 < n_rep
            ):
                # Set BEFORE the `far.any()` test below: "this repeat is a
                # refit tick" is what pairs the swap with the refit, and a
                # tick on which no row happened to have drifted far enough
                # is still a tick. Gating the swap on far.any() instead
                # would make the swap cadence depend on drift, which is
                # not a cadence anyone chose.
                _refit_this_repeat = True
                drift, damp = self._sighet_drift_metrics(curr, ref_track, l_i)
                far = (drift > self.sighet_refresh_dphase) | (damp > np.log(2.0))
                # Hot cells keep their stale reference: the ll error is
                # beta-suppressed and each refresh is a full setup.
                far = far & (beta >= self.sighet_refresh_min_beta)
                # NOT masked by the all-rungs `frozen` table on purpose. A
                # frozen row is an inactive row: nothing proposes into it,
                # so `curr` stops changing and `drift` stops growing. Each
                # frozen row can therefore be flagged at most once more (the
                # refresh sets ref_track = curr, zeroing the drift), and its
                # swap price is the cached constant either way. Masking here
                # would buy ~one setup per frozen row while adding a second
                # place where `frozen` has to stay in sync with the carrier.
                if bool(far.any()):
                    with _tspan(tm, "inmodel_sighet_refresh"):
                        buffer_obj.setup_in_model_likelihood(
                            curr[far], slots[far], N_vals[far], leaf_inds=l_i[far]
                        )
                        ll_ref[far] = buffer_obj.get_add_ll(
                            curr[far], slots[far], slots[far], N_vals[far],
                            leaf_inds=l_i[far],
                        )
                    ref_track[far] = curr[far]
                    # Re-anchor the trust-region cache with the refreshed
                    # references (refresh is rare; full recompute is cheap).
                    # The re-basing get_add_ll above stashed h_h for the
                    # refreshed subset, so the SNR-scaled gate re-anchors
                    # from the same call.
                    if anchor_phys is not None and not _gate_random:
                        anchor_phys = self._sighet_anchor_phys(ref_track, l_i)
                        trust_dlna[far] = self._sighet_trust_dlna_vec(
                            buffer_obj, int(far.sum()))
                    if tm is not None:
                        tm.count("inmodel_refreshed_sources", int(far.sum()))
                    logger.debug(
                        f"{self.name}: sig-het reference refresh for "
                        f"{int(far.sum())}/{len(ids)} sources at repeat "
                        f"{move_i + 1}."
                    )
                # A new region for every source, not only for those that got a
                # new reference: which ones do depends on where they are.
                if anchor_phys is not None and _gate_random:
                    anchor_phys = self._sighet_gate_around(
                        self._sighet_anchor_phys(curr, l_i), trust_Tobs)

          # ---- VERTICAL band-temperature swaps, once per repeat ----
          # ORDER MATTERS, and more so since v4 armed the refresh on ALL
          # rungs: the sig-het reference refresh above re-bases ``ll_ref``
          # for the drifted subset, so the sweep must run AFTER it to read
          # re-based values. Placed here it does. A pair whose two rows were
          # refreshed against DIFFERENT expansion points is still fine --
          # ll_ref estimates the same physical cell ll either way, so the
          # difference carries the ordinary sig-het approximation error the
          # MH acceptance already carries, not a systematic offset.
          # Runs at REPEAT scope (after every parity half has moved), so
          # each row has an up-to-date ``ll_ref``. The ratio compares the
          # WHOLE-cell likelihood ``L_with = _vert_base + ll_ref`` (the
          # block-constant source-free slab term plus the picked source's
          # add-delta -- see the sweep docstring for the algebra); ll_ref
          # alone is an add-delta against a residual that differs between
          # the two cells. One sweep is a full pass over all pairs, from
          # the hottest down to (0, 1).
          # AT-REFIT GATE. Only skips when sig-het is the active engine:
          # an exact-reference engine never refreshes, so applying it
          # there would silently stop vertical swapping altogether.
          _vert_now = _vert_on and not (
              _vert_at_refit and sighet_active and not _refit_this_repeat)
          if _vert_now:
              _vert_sweeps += 1
              _n = _vert_sweep()
              if _n:
                  _vert_acc += _n
                  # t_i / beta changed -> the hoisted per-half gathers are
                  # stale. Rebuild rather than patch: cheap, and a missed
                  # field here scores the next repeat at the wrong beta.
                  _half_pre = _build_half_pre()
                  # ... and so are the kernel path's int32 casts of those
                  # same gathers (t_s above all: an accepted swap rewrites
                  # the rung a row scores at).
                  if _acc is not None:
                      self._imk_rebuild_halves(_acc, _half_pre)

          # ---- CONVERGENCE rule + freeze/exit poll, once per repeat ----
          # AFTER the vertical sweep -- and here that ORDER IS LOAD-BEARING,
          # unlike the statistic itself (the sweep is a pure relabel and
          # leaves every row's accumulated gain alone). The LADDER GATE
          # below reads ``t_i``, which the sweep rewrites, so the gate has
          # to be evaluated on the post-swap rung assignment: whichever
          # rows are sitting in the cold half RIGHT NOW are the ones whose
          # convergence the block waits on.
          _n_done = move_i + 1
          if _cv_gain is not None:
              _cv_best, _cv_done, _cv_at = _InModelConvergeState.step(
                  xp, _cv_gain, _cv_best, _cv_ring, _cv_seen, _cv_idx,
                  converge.window, converge.thresh, _cv_done, _cv_at,
              )
              # The ONE host sync this mode adds, amortized over
              # ``_CONVERGE_POLL_EVERY`` repeats. Detection is exact per
              # repeat (the latch above is device-side); only ACTING on it
              # -- rebuilding the row sets, deciding to stop -- is polled.
              if (not _cv_observe
                      and ((move_i + 1) % _CONVERGE_POLL_EVERY == 0
                           or move_i + 1 == n_rep)):
                  _cv_gated = _converge_gate_mask(
                      t_i, converge.n_gate, xp)
                  _frozen = _to_numpy(
                      (_cv_done | (_cv_seen >= converge.max_repeats))
                      & _cv_gated
                  )
                  _gated_h = _to_numpy(_cv_gated)
                  _n_fr = int(np.count_nonzero(_frozen))
                  # STOP on finished COLUMNS, not on a count of finished
                  # rows (user's unit: "when a full BAND is done"). Two
                  # reasons it has to be columns:
                  #   * the refill swaps whole columns, so a row-count
                  #     threshold can be met with the frozen rows spread
                  #     thinly and NO band actually complete -- the
                  #     refill's progress rule would then cap columns that
                  #     only needed more time;
                  #   * a column is what occupies buffer slots, so it is
                  #     what freeing capacity is measured in.
                  # A column counts as finished when every GATED rung of it
                  # is frozen; one holding no gated rung at all (no cold
                  # rung survived RJ there) has nothing to wait on.
                  _g_cnt = np.bincount(
                      _cv_colidx, weights=_gated_h.astype(np.float64),
                      minlength=_cv_ncols)
                  _f_cnt = np.bincount(
                      _cv_colidx, weights=_frozen.astype(np.float64),
                      minlength=_cv_ncols)
                  _cols_done = int(np.count_nonzero(_f_cnt >= _g_cnt))

                  # ---- PHASE B, per COLUMN (user ruling 2026-09-27) ----
                  # "up until then everything should be running until
                  # convergence based on its row"; then, once a column's
                  # coldest n_gate chains are ALL either unpicked or
                  # converged, "the other rungs have births run minimum
                  # 100 steps and survivors run none".
                  #
                  # PER COLUMN, not block-wide: the column is the unit the
                  # buffer stages and retires, and it is the unit the
                  # ruling names ("pull the whole group off the block when
                  # its cold chain converges"). A column that is still
                  # working does not drag the finished ones along, and a
                  # finished one does not cut the workers short.
                  #
                  # ``_g_cnt > 0`` matters: a column with no gated rung at
                  # all satisfies ``_f_cnt >= _g_cnt`` trivially (0 >= 0),
                  # and letting that trigger the tail would cut its hot
                  # rows before anything had converged anywhere.
                  _owed = False
                  if converge.post_gate_repeats is not None:
                      _colB = (_g_cnt > 0) & (_f_cnt >= _g_cnt)
                      if _colB.any():
                          _inB = _colB[_cv_colidx]
                          _unq = ~_gated_h
                          # A MINIMUM ON THE ROW'S OWN CLOCK, NOT A TAIL
                          # ADDED AT THE TRIGGER (user correction
                          # 2026-09-27: "assurance of going over the
                          # minimum is what we want. Did a birth already
                          # take at least 100 steps? If yes then it is
                          # done.").
                          #
                          # ``_cv_seen`` is the row's CUMULATIVE clock --
                          # it persists across blocks and generations via
                          # ``_InModelConvergeState._seen`` -- so for a
                          # newborn it counts steps since the source was
                          # born. A birth that already has its 100 is done
                          # the moment its column's cold four finish; one
                          # that does not keeps going until it does. No
                          # extra repeats are ever ADDED to a row that has
                          # already had enough.
                          _met_min = _to_numpy(_cv_seen) >= int(
                              converge.post_gate_repeats)
                          # survivors: post_gate_repeats == 0, so this is
                          # all True and they stop at the trigger.
                          _frozen = _frozen | (_inB & _unq & _met_min)
                          _owed = bool((_inB & _unq & ~_met_min).any())
                          _n_fr = int(np.count_nonzero(_frozen))
                  # ⚠ MINIMUM WALK BEFORE THE BLOCK MAY STOP (user ruling
                  # 2026-09-26: "make sure they walk at least 250 steps on
                  # the hot rung before shutting them down").
                  #
                  # A row cannot converge before ``seen >= window``, so a
                  # break earlier than that is NEVER based on an actual
                  # convergence -- and one was firing constantly. A column
                  # holding no GATED rung satisfies ``_f_cnt >= _g_cnt``
                  # trivially (0 >= 0, "nothing to wait on"), and
                  # warm-start births land 79.4% on HOT rungs, so a large
                  # share of newborn columns have no cold rung at all and
                  # count as done for free. With stop_frac 0.5 that met the
                  # threshold at the FIRST poll -- _CONVERGE_POLL_EVERY = 5
                  # -- and job 638 shows the result: newborn blocks running
                  # exactly 5 repeats at 0.05x a 100-repeat budget, with
                  # 79.4% of their rows released unjudged.
                  #
                  # The floor is the WINDOW itself, so it is 250 for
                  # newborns and 100 for survivors automatically and cannot
                  # drift from them. It bounds only the EARLY exit; the
                  # max_repeats ceiling and the per-row freeze are
                  # unchanged, and a frozen row still stops proposing, so
                  # the extra repeats are spent on the rows still moving.
                  # ``not _owed``: a phase-B column whose births have not
                  # yet reached their 100-step floor still holds the block,
                  # or the tail the ruling asks for would not be run.
                  if ((move_i + 1) >= int(converge.window)
                          and not _owed
                          and _cols_done >= converge.stop_frac * _cv_ncols):
                      # Enough bands are done -- the hot rungs come along
                      # rather than holding the block open, and the refill
                      # loop hands their slots to the queue.
                      _cv_n_frozen = _n_fr
                      break
                  if _n_fr != _cv_n_frozen:
                      # Newly converged COLD rows stop proposing. Hot rows
                      # keep sampling: they are the transport that feeds the
                      # cold rungs still working.
                      _cv_n_frozen = _n_fr
                      # EXACTLY the mask that feeds _cv_active -- the
                      # union of the rule/ceiling freeze and the phase-B
                      # tail -- so a phase-B hot row is cached too, not
                      # just the rule half.
                      if _ar_state is not None:
                          _fz_rows = xp.where(xp.asarray(_frozen))[0]
                          _fz_n = _ar_freeze_rows(
                              _ar_state, _fz_rows,
                              t_i, w_i, b_i, _vert_base,
                              _vert_price(_fz_rows),
                              int(self.num_bands), xp, name=self.name)
                          if _fz_n and _vert_census is not None:
                              _vert_census["frozen_cached"] = (
                                  _vert_census.get("frozen_cached", 0)
                                  + _fz_n)
                      _cv_active = xp.asarray(~_frozen)
                      _half_pre = _build_half_pre()
                      if _acc is not None:
                          self._imk_rebuild_halves(_acc, _half_pre)
                      if not _half_pre:
                          break

        # Fold the convergence state back into the phase-scoped object
        # (block-local otherwise: nothing here outlives ``_run_band_unit``).
        if _cv_gain is not None:
            converge.absorb(
                _cv_rows, _cv_best, _cv_ring, _cv_seen, _cv_gain, _cv_done,
                _cv_at,
                # The gate as it stood when the block ended: rung
                # membership moves under the swaps, so this is a block-end
                # fact. Ungated rows are recorded RELEASED, not converged.
                _converge_gate_mask(t_i, converge.n_gate, xp),
            )

        # Fold the fused kernel's device-side censuses back into the python
        # accumulators BEFORE the flush reads them, so the block-end logging
        # is byte-identical whichever path ran.
        if _acc is not None:
            _warn_dev = _warn_dev + _acc["warn"][0]
            if _dg is not None:
                _dg_n = _dg_n + _acc["dg_n"][0]
            for _k, _dev in _acc["kind_dev"].items():
                _r = _kind_acc.setdefault(_k, [0, 0, 0, 0])
                _r[1] = _r[1] + _dev[0]
                _r[3] = _r[3] + _dev[1]

        # BLOCK-BOUNDARY FLUSH + CLOSE (GB_CELL_LABEL_DEFERRED): one
        # full-table relabel for the whole block instead of one per repeat
        # step. Must land before ANY label consumer downstream -- the
        # block-boundary ``special_index_check`` barrier below, the next
        # block's ``_pick_sources`` / scheduler, and ultimately
        # ``_write_back_state`` -- so it is the first thing after the loop.
        if _cell_window:
            band_sorter.flush_cell_labels(close=True)

        # ONE host pull per BLOCK for the accept-chain bookkeeping the loop
        # kept on device: fold the per-kind device tallies into the
        # per-propose ``_im_kind_counts`` dict and emit the deferred
        # out-of-prior warning (per-repeat before 2026-08-15; the block
        # total replaces up to ``n_rep`` identical lines).
        with _tspan(tm, "imr_accept_flush"):
            if _kind_acc:
                kc = getattr(self, "_im_kind_counts", None)
                if kc is None:
                    kc = self._im_kind_counts = {}
                for _k, _r in _kind_acc.items():
                    rec = kc.setdefault(_k, [0, 0, 0, 0])  # p, a, p0, a0
                    rec[0] += int(_r[0])
                    rec[1] += int(_r[1])
                    rec[2] += int(_r[2])
                    rec[3] += int(_r[3])
            _n_warn = int(_warn_dev)
            if _n_warn > 0:
                logger.warning(
                    f"{self.name}: accepted {_n_warn} out-of-prior in-model "
                    "coordinate(s) at beta > 0 in this repeat block."
                )
            if _dg is not None:
                _n_dg = int(_dg_n)
                if _n_dg > 0:
                    logger.info(
                        f"[GB_CAPGATE {self.name}] vetoed {_n_dg} "
                        f"cross-cell in-model proposal(s) into at-cap "
                        f"cells this repeat block ({len(ids)} sources x "
                        f"{_n_done} repeats)."
                    )

        # ---- BLOCK BOUNDARY BARRIER (user ruling 2026-08-18) ----
        # Every vertical swap must be fully settled before the NEXT set of
        # in-model repeats begins: no pending, deferred or half-applied swap
        # state may cross a block boundary. The sweep applies each accepted
        # swap eagerly (sorter labels, per-cell ledgers, cell-ll slot state
        # and the block's own t_i/beta all move together), so nothing is
        # outstanding here -- this asserts that rather than assuming it.
        # ``special_index_check`` recomputes the packed (t, w, b) key from
        # the components and compares: a half-applied relabel cannot survive
        # it. Silent in production otherwise, surfacing much later as ledger
        # drift in an unrelated band.
        if _vert_on:
            if _vert_acc and not bool(band_sorter.special_index_check):
                raise AssertionError(
                    f"{self.name}: vertical swap left band_sorter "
                    f"inconsistent -- special_band_inds disagrees with "
                    f"(temp_inds, walker_inds, band_inds) after "
                    f"{_vert_acc} accepted swap(s) in this repeat block."
                )
            if _vert_acc:
                # SLOT-MAP RE-BASE (2026-09-10). Rows kept their slots but
                # their cells traded temperature labels, and the BUFFER's
                # special -> slot map (``get_index``) still names the
                # pre-swap labels -- so would a later ``_pick_sources`` on
                # this residency, which resolves each pick's slot through
                # that map and would then take a source out of the OTHER
                # cell's slab. The RJ direct path rebinds a fresh buffer per
                # chunk and never re-picks, but the scheduler paths do. Re-
                # base the map from the rows' FINAL labels: one setter call
                # per block, slot metadata unchanged (walker and band of
                # every slot are the same, only the temperature moved).
                # Resident cells WITHOUT a picked row swap too, and their
                # slots must follow the model as well -- see
                # _ar_rebase_slot_labels (2026-10-04). The scheduler's
                # relabel is a permutation and needs ALL cells of a pass in
                # one call.
                _rb_slots, _rb_specs = _ar_rebase_slot_labels(
                    _ar_state, slots,
                    band_sorter.get_special_band_index(t_i, w_i, b_i),
                    band_sorter.get_special_band_index,
                    int(self.num_bands), xp)
                if hasattr(buffer_obj, "update_special_indices"):
                    buffer_obj.update_special_indices(_rb_specs, inds_fill=_rb_slots)
                if scheduler is not None and hasattr(scheduler, "relabel_slots"):
                    scheduler.relabel_slots(_rb_slots, _rb_specs)
                _assert_active_slot_labels_unique(scheduler, self.name, xp)
                if _places is not None and self._births_follow():
                    self._even_out_the_places(band_sorter, _places.n - _places.n_at_start)
            _cn = _vert_census
            self._vertical_census_flush(_cn)
            # Bank this block's per-(band, rung) counts. The banked total is
            # what the HEAD pools across walkers and adapts from once per
            # propose -- that pooled step stays the AUTHORITATIVE one and is
            # what persists into band_info.
            self._vertical_ladder_bank(_cn)
            # ...and additionally take a LOCAL step every N blocks (user
            # ruling 2026-09-25: "leave it at every 25 iterations" -- one
            # block IS 25 in-model sweeps).
            #
            # ⚠ WHAT THIS IS AND IS NOT. It is a within-propose refinement:
            # this rank's own walker keeps swapping against a ladder that
            # improves as the block proceeds, instead of against the
            # propose-start ladder for the whole move. It is NOT the
            # authoritative ladder -- it cannot be, because a rank holds ONE
            # walker and ``band_temps`` has no walker axis, so four ranks
            # stepping their own copies diverge by construction. The head
            # overwrites all four from the POOLED counts at the end of the
            # propose, which is the "across the 4 walkers" requirement.
            #
            # ⚠ SPARSITY IS THE REASON THIS IS NOT PER REPEAT. Measured on
            # job 621: ~10k swaps proposed per block against
            # 1232 bands x 23 rung-pairs = 28,336 ladder cells, i.e. 0.35
            # proposals per cell per BLOCK and 0.014 per REPEAT. At
            # per-repeat cadence ~99% of the ladder would step on zero
            # observations every time, and an all-zero ratio column drags
            # rungs together for an absence of data rather than a
            # measurement. GB_TEMPER_VERT_ADAPT_EVERY (blocks; 0 disables
            # the local step entirely and leaves only the pooled one).
            _adapt_every = int(os.environ.get(
                "GB_TEMPER_VERT_ADAPT_EVERY", "1") or 0)
            if _adapt_every > 0 and band_temps is not None:
                self._vert_block_i = getattr(self, "_vert_block_i", 0) + 1
                if self._vert_block_i % _adapt_every == 0:
                    _bp = _cn.get("prop_by_bandrung_dev")
                    _ba = _cn.get("acc_by_bandrung_dev")
                    # ⚠ ``_temperature_control``, not the public property:
                    # eryn's property dereferences the private attribute
                    # unguarded, so on any object whose ``Move.__init__``
                    # did not run -- every fake-based test harness -- the
                    # public read RAISES AttributeError instead of
                    # answering None. Same class of trap as the ctor one
                    # that a green fake suite cannot see.
                    _tc = getattr(self, "_temperature_control", None)
                    if (_bp is not None and _ba is not None
                            and _tc is not None
                            and self.ntemps > 1 and int(_bp.sum()) > 0):
                        self._adapt_band_temps(band_temps, _ba, _bp)
            _avail = _cn["paired"] / max(_cn["rows"], 1)
            _rate = _cn["accepted"] / max(_cn["proposed"], 1)
            # PAIR AVAILABILITY is the headline: a vertical swap needs both
            # cells co-resident, which is what GB_TEMPER_CELL_ORDER buys.
            # Low availability here means the ordering is not delivering and
            # the acceptance rate below is measured on a tiny sample.
            # EVERY pair is printed, 0/0 too: a pair left out of this line is
            # left out of every plot made from it.
            _rungs = "; ".join(
                f"T{i}-T{i+1}: {int(a)}/{int(p)}"
                for i, (a, p) in enumerate(
                    zip(_cn["acc_by_rung"], _cn["prop_by_rung"]))
            )
            logger.info(
                f"[GB_VERT {self.name}] order={getattr(self, 'temper_cell_order', '?')} "
                f"pair AVAILABILITY {100.0 * _avail:.1f}% "
                f"({_cn['paired']}/{_cn['rows']} rows had a partner over "
                f"{_cn['sweeps']} sweeps) | proposed {_cn['proposed']} "
                f"accepted {_cn['accepted']} ({100.0 * _rate:.1f}%) over "
                f"{_n_done} repeats x {len(ids)} sources "
                f"({_vert_sweeps} sweep(s)) | "
                f"cap-vetoed {int(_cn.get('cap_vetoed', 0))}"
                f"{'' if _swap_cens is not None else ' (gate off)'} | "
                + (
                    f"ALL-RUNGS on, {int(_cn.get('unscorable', 0))} pair(s) "
                    f"dropped as unpriceable, "
                    f"{int(_cn.get('empty_pairs', 0))} of two empty cells "
                    f"(nothing to swap, not counted as proposed), "
                    f"{int(_cn.get('frozen_cached', 0))} frozen rung(s) "
                    f"priced from cache | "
                    if _vert_all_rungs_on() else ""
                )
                + f"per rung pair -- {_rungs}"
            )


        # Trust-gate census for the block (see the accumulator above). ONE
        # host sync, after every repeat has run. Unconditional because the
        # alternative is a silent throttle: these rejections are written as
        # -inf priors, so without this line a gate-limited run and a broken
        # proposal are indistinguishable in the log.
        if _trust_n is not None and _trust_seen:
            _tn = _to_numpy(_trust_n)
            logger.info(
                f"{self.name}: [GB_TRUST] {int(_tn[2])}/{_trust_seen} "
                f"({100.0 * int(_tn[2]) / _trust_seen:.1f}%) in-model "
                f"candidates rejected by the sig-het trust gate over "
                f"{_n_done} repeats x {len(ids)} sources "
                f"(dlnA {int(_tn[0])}, dphase {int(_tn[1])}; "
                f"dphase gate=[{float(trust_dphase.min()):.3g}.."
                f"{float(trust_dphase.max()):.3g}] rad, "
                + ("random centre)" if _gate_random
                   else f"C_phase={self.sighet_trust_phase_c:g})")
            )

        # End-of-block drift AUDIT (sighet_drift_check / GB_SIGHET_DRIFT_CHECK):
        # with the fixed-reference policy (sighet_refresh_every=0) this logs
        # how far each source walked from its heterodyne expansion point over
        # the block -- same parameter-space metric the legacy refresh gated
        # on -- WITHOUT changing the sampling. Pure arithmetic, no kernel.
        _audit = sighet_active and self.sighet_drift_check
        if _audit:
            drift, damp = self._sighet_drift_metrics(curr, ref_track, l_i)
            n_over = int((drift > self.sighet_refresh_dphase).sum())
            _gate = (
                f" gate=[{float(trust_dlna.min()):.2f}..{float(trust_dlna.max()):.2f}]"
                if trust_dlna is not None else ""
            )
            logger.info(
                f"{self.name}: sig-het end-of-block drift ({len(ids)} sources, "
                f"{_n_done} repeats): phase max="
                f"{float(drift.max()):.3e} median={float(cp.median(drift)):.3e} rad, "
                f"{n_over} over dphase={self.sighet_refresh_dphase}; "
                f"|dlnA| max={float(damp.max()):.3e}.{_gate}"
            )
            # The sig-het delta the CHAIN actually used at the final coords
            # (tracked ll_ref), captured before the engine reverts.
            _ll_het_final = ll_ref.copy()

        # Repeat block over: deactivate the per-source likelihood setup so
        # everything outside the block (RJ, removal, fills) scores through
        # the standard engine path again.
        buffer_obj.clear_in_model_likelihood()

        # End-of-block LIKELIHOOD accuracy AUDIT (same knob as the drift
        # audit): re-score the block's FINAL coordinates through the EXACT
        # engine -- after clear_in_model the buffer routes to the chunked
        # delegate natively -- and compare against the sig-het value the MH
        # chain used. This is the accuracy tracker for the fixed-reference
        # policy at the chain's actual operating points: |dll| is directly
        # comparable to the het budget (dlnL ~ SNR^2 * mm), reported for all
        # temps and for the COLD chain separately (hot walkers legitimately
        # roam where the linearization is worst and beta suppresses the
        # error's effect there). Costs ONE exact batched call per block.
        if _audit:
            with _tspan(tm, "inmodel_accuracy_check"):
                _ll_exact = buffer_obj.get_add_ll(
                    curr, slots, slots, N_vals,
                    phase_maximize=self.phase_maximize, leaf_inds=l_i)
            _err = cp.abs(_ll_het_final - _ll_exact)
            _cold = beta > 0.999
            _n_c = int(_cold.sum())
            _cmax = float(_err[_cold].max()) if _n_c else float("nan")
            _cmed = float(cp.median(_err[_cold])) if _n_c else float("nan")
            logger.info(
                f"{self.name}: sig-het end-of-block ll AUDIT vs exact "
                f"({len(ids)} sources): |dll| max={float(_err.max()):.3e} "
                f"median={float(cp.median(_err)):.3e}; COLD ({_n_c}): "
                f"max={_cmax:.3e} median={_cmed:.3e}."
            )
            # THE SAMPLING-RELEVANT NUMBER. The line above is an ABSOLUTE
            # error, and the acceptance ratio never sees one: ``delta_ll =
            # new_ll - ll_ref`` differences two sig-het values against the
            # same reference, so any error constant over the neighbourhood
            # cancels exactly (and again in ``ll_change_log += delta_ll``,
            # a sum of differences). Subtracting the anchor error leaves
            # ``eps(final) - eps(anchor)``, which is what actually biases
            # the chain. Needs the anchor check armed as well; when it is
            # not, the absolute line above is all that can be said -- and it
            # is an UPPER bound on the harm, not a measurement of it.
            if _anchor_err is not None:
                _epsd = cp.abs((_ll_het_final - _ll_exact) - _anchor_err)
                logger.info(
                    f"{self.name}: sig-het DELTA-vs-DELTA error "
                    f"(eps_final - eps_anchor -- the term the MH ratio "
                    f"actually sees): all max={float(_epsd.max()):.3e} "
                    f"median={float(cp.median(_epsd)):.3e}; COLD ({_n_c}): "
                    f"max={float(_epsd[_cold].max()) if _n_c else float('nan'):.3e} "
                    f"median={float(cp.median(_epsd[_cold])) if _n_c else float('nan'):.3e}."
                )
            # Name the worst COLD offender when it exceeds O(1) in lnL:
            # which source/walker still breaks the fixed-reference
            # expansion, and how far it walked from its anchor. ``drift``
            # / ``damp`` are the drift-audit metrics computed above.
            if _n_c and _cmax > 1.0:
                _ci = cp.where(_cold)[0]
                _ic = int(_ci[int(cp.argmax(_err[_cold]))])
                _f0 = float(_to_numpy(self.transform_fn.both_transforms(
                    curr[_ic:_ic + 1], xp=cp,
                    leaf_inds=(l_i[_ic:_ic + 1]
                               if self._per_leaf_fill else None),
                )[0, 1]))
                # eps_delta = the term the MH ratio ACTUALLY sees for THIS
                # offender (absolute |dll| is an upper bound; a large
                # absolute error with a small eps_delta is the harmless
                # displacement-law regime, a large eps_delta is real bias
                # -- 2026-08-27 forensics for the growing audit tail).
                _eps_ic = (
                    float(cp.abs((_ll_het_final - _ll_exact)
                                 - _anchor_err)[_ic])
                    if _anchor_err is not None else float("nan")
                )
                logger.warning(
                    f"{self.name}: ll AUDIT worst cold offender: "
                    f"temp={int(t_i[_ic])} walker={int(w_i[_ic])} "
                    f"band={int(b_i[_ic])} f0={_f0:.6e} Hz "
                    f"|dll|={float(_err[_ic]):.3e} "
                    f"eps_delta={_eps_ic:.3e} "
                    f"dlnA={float(damp[_ic]):.3e} "
                    f"dphase={float(drift[_ic]):.3e} rad "
                    f"ll_exact={float(_ll_exact[_ic]):.3e}"
                )

        # Final coordinates back into the residual and the sorter.
        band_sorter.coords[ids] = curr
        if self.use_info_mat_proposal:
            # GB_CHOL_CACHE: the repeats moved the sources; key their cache
            # entries at these final coordinates for the next block.
            cache = self._chol_cache()
            if cache is not None:
                cache.retrack(ids, curr)
        if seq is not None:
            seq["snaps"]["before_addback"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            # Final get_ll value for the traced source (post-repeats), for
            # the addback delta-ll cross-check in the sequence figures.
            seq["ll_ref_final"] = float(_to_numpy(ll_ref)[seq["idx"]])
        with _tspan(tm, "inmodel_addback"):
            buffer_obj.add_sources_to_band_buffer(curr, slots, N_vals, leaf_inds=l_i)

        # ---- COLD-CHAIN BAND lnL, from the buffer, now that it is whole -
        # USER RULING 2026-09-27: "track it at the end of every in-model
        # repeat group. It adds back to the residual to form the whole
        # cold chain. Calculate that with the sub-band buffer specifically
        # for the cold chains ... that does represent that full buffer at
        # that time."
        #
        # THE POSITION IS THE POINT. One line earlier the picked source is
        # still OUT of the slab, so the reading would be low by that
        # source's entire contribution. Here the slab is the complete
        # cold-chain residual for these sub-bands.
        #
        # THE GAIN, NOT -1/2 <r|r> (user ruling 2026-10-10): what is folded
        # is ``1/2 <d|d> - 1/2 <r|r>`` over each cell's own BAND window
        # (``_observed_band_gain``), the statistic the judge reads from
        # ``_cap_stats_local`` -- one unit on every rank and on the head.
        # Exact (no sig-het anywhere in it), restricted to the cold slots:
        # a per-row reduction over a few dozen resident slots plus the data
        # term, computed once per propose.
        #
        # ``t_i`` is read AFTER the repeats on purpose: a vertical swap
        # rewrites it, so this asks which rows are cold NOW, not which
        # were cold when the block opened.
        # BLOCK-LOCAL, always. ``w_i`` is an index into THIS block's
        # walkers, so it may only address a (B, nbands) array; the head
        # folds the blocks into the global peak at their w0 offsets.
        _cold_peak = (cold_lnl if cold_lnl is not None
                      else getattr(self, "_cold_lnl_block_peak", None))
        if _cold_peak is not None:
            with _tspan(tm, "inmodel_cold_band_ll"):
                try:
                    _cold = _to_numpy(t_i) == 0
                    if bool(np.any(_cold)):
                        _cs = slots[_cold]
                        _wl = _to_numpy(w_i)[_cold].astype(np.int64)
                        _bl = _to_numpy(b_i)[_cold].astype(np.int64)
                        _vl = self._observed_band_gain(
                            model, buffer_obj, _cs, _wl, _bl)
                        _ok = (np.isfinite(_vl)
                               & (_wl >= 0) & (_wl < _cold_peak.shape[0])
                               & (_bl >= 0) & (_bl < _cold_peak.shape[1]))
                        if bool(_ok.any()):
                            np.maximum.at(_cold_peak,
                                          (_wl[_ok], _bl[_ok]), _vl[_ok])
                except Exception as _e:   # never break a propose on telemetry
                    if not getattr(self, "_cold_lnl_warned", False):
                        self._cold_lnl_warned = True
                        logger.warning(
                            "[GB_STAGE %s] cold-chain band lnL tracking is "
                            "inert (%r); the shutoff gate will fall back to "
                            "its single per-iteration sample.",
                            self.name, _e)
        if seq is not None:
            seq["snaps"]["after_addback"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            _idx_sl = slice(seq["idx"], seq["idx"] + 1)
            seq["f0_new"] = float(_to_numpy(
                self.transform_fn.both_transforms(
                    curr[_idx_sl], xp=cp,
                    leaf_inds=l_i[_idx_sl] if self._per_leaf_fill else None,
                )[0, 1]))
            self._debug_plot_band_sequence(buffer_obj, seq)
