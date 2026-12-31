"""What is on the GPU, and which frequency bands are worked on together.
"""

from __future__ import annotations

import hashlib
import os
import logging
import numpy as np
from ....utils.utility import get_array_module

from ..common import _env_flag

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def _assert_labels_flushed(band_sorter, where: str) -> None:
    """Guard a direct label reader against a pending deferred relabel.

    Duck-typed on purpose: ``band_sorter`` is a plain parameter here and
    several test fixtures pass a ``SimpleNamespace`` stub, which carries no
    deferral state and therefore nothing to check. Real
    :class:`~lisatools.globalfit.moves.gbbands.BandSorter` instances always
    have the method. Host-side only -- no device sync. Called by
    ``_pick_sources`` and ``_write_back_state`` (``GB_CELL_LABEL_DEFERRED=1`` in
    production).

    Args:
        band_sorter (BandSorter): The sorter whose cell labels are about to be read.
        where: Caller name, quoted in the assertion message.

    Raises:
        AssertionError: From ``BandSorter._assert_cell_labels_flushed`` when
            deferred relabels are still pending.
    """
    fn = getattr(band_sorter, "_assert_cell_labels_flushed", None)
    if fn is not None:
        fn(where)


def _resolve_band_unit_stride(branch_name, ctor_value):
    """Resolve the band-unit stride ``band_units`` (env > ctor > default 2).

    A move built with an explicit ``band_units`` kwarg keeps it unless the
    env knob ``{BRANCH}_BAND_UNIT_STRIDE`` is set, which wins (the same
    env-wins convention as ``{BRANCH}_JUMP_FACTOR``). Stride ``k``
    partitions the bands into ``k`` units by ``band_index % k``; unit
    members are scheduled CONCURRENTLY, so same-unit bands always have
    ``k - 1`` closed bands between them. ``2`` (the default) is the
    legacy odd/even parity scheduling, bit-identical to the historical
    behavior. Values ``< 1`` are rejected. The v9 launchers export
    ``GB_BAND_UNIT_STRIDE=9``.

    Args:
        branch_name (str): Move branch; names the env knob.
        ctor_value (int): The ``band_units`` constructor kwarg (default ``2``).

    Returns:
        int: The stride, ``>= 1``.

    Raises:
        ValueError: When the resolved stride is ``< 1``.
    """
    env_val = os.environ.get(
        f"{str(branch_name).upper()}_BAND_UNIT_STRIDE", None
    )
    value = int(env_val) if env_val is not None else int(ctor_value)
    if value < 1:
        raise ValueError(f"band-unit stride must be >= 1, got {value}.")
    return value


def _resolve_band_unit_start_per_walker(branch_name, ctor_value) -> bool:
    """Per-walker START index for the band-class sweep (env > ctor > OFF).

    The unit sweep in :meth:`GBSpecialBase.run_proposal` visits the
    ``band_units`` residue classes (``band_index % units``) IN ORDER from
    a start class drawn once per propose. Historically that start was ONE
    GLOBAL draw shared by every walker; ``{BRANCH}_BAND_UNIT_START_PER_WALKER``
    promotes it to a per-walker vector, so walker ``w`` begins its
    rotation at its own ``start_w``.

    Stride and MEMBERSHIP are untouched: band ``b`` is in class
    ``b % units`` for every walker, ``band_edges`` stays one global 1-D
    array, and band ``b`` means the same Hz for everyone. ONLY the phase
    of the rotation becomes per-walker. Default OFF = today's single
    global start, bit-identical. The v9 launchers export
    ``GB_BAND_UNIT_START_PER_WALKER=1``.

    Args:
        branch_name (str): Move branch; names the env knob.
        ctor_value (bool): The constructor kwarg, used when the knob is unset.

    Returns:
        bool: Whether each walker draws its own start class.
    """
    env_val = _env_flag(
        f"{str(branch_name).upper()}_BAND_UNIT_START_PER_WALKER"
    )
    if env_val is not None:
        return env_val
    return bool(ctor_value)


def _resolve_band_unit_dir_per_walker(branch_name, ctor_value) -> bool:
    """Per-walker DIRECTION of the band-class rotation (env > ctor > OFF).

    With ``{BRANCH}_BAND_UNIT_DIR_PER_WALKER`` armed, walker ``w`` walks
    its classes ``start_w, start_w + d_w, start_w + 2 d_w, ...`` with
    ``d_w`` drawn uniformly from ``{+1, -1}``. The classes are still
    visited IN ORDER -- this is the direction of a cyclic rotation, never
    a scrambled permutation -- and ``gcd(1, units) == 1`` keeps the
    partition property in both directions: every walker still visits
    every class exactly once per sweep.

    Meaningless at ``units <= 2`` (the two directions trace the same
    cycle), where the draw is skipped. Default OFF = direction ``+1``
    for every walker, bit-identical. The v9 launchers export
    ``GB_BAND_UNIT_DIR_PER_WALKER=1``.

    Args:
        branch_name (str): Move branch; names the env knob.
        ctor_value (bool): The constructor kwarg, used when the knob is unset.

    Returns:
        bool: Whether each walker draws its own rotation direction.
    """
    env_val = _env_flag(f"{str(branch_name).upper()}_BAND_UNIT_DIR_PER_WALKER")
    if env_val is not None:
        return env_val
    return bool(ctor_value)


def _draw_unit_scan_schedule(
    random_state, nwalkers, units, per_walker_start, per_walker_dir
):
    """Draw ``(starts, directions)`` for one propose's band-class sweep.

    ⚠⚠ DETAILED BALANCE LIVES HERE. ⚠⚠
    A random-rotation sweep over blocks preserves stationarity ONLY
    because the order is drawn UNIFORMLY and INDEPENDENTLY OF THE CURRENT
    CHAIN STATE: for a fixed rotation the composed per-block kernel
    preserves the target (each block move is MH-reversible), and a
    mixture over rotations preserves it too PROVIDED the mixture weights
    do not depend on the state. Per-walker rotations are just ``nwalkers``
    independent draws of the same object, so the argument is unchanged
    from today's single global draw.

    THEREFORE THIS FUNCTION TAKES NO STATE, BY DESIGN. It sees only the
    RNG and the shape of the sweep -- no ``model``, no ``state``, no
    ``band_sorter``, no likelihoods, no occupancy. Choosing a start or a
    direction by ANY heuristic ("which walker looks stuck", by logL, by
    band occupancy) would silently convert this DB-safe change into a
    DB-BREAKING one. Do not add a state argument; the test
    ``UniformStateIndependentDrawTest`` pins the signature and the body.

    ``random_state`` is eryn's ``model.random`` so the schedule stays
    seed-reproducible. With both flags off the draw consumes EXACTLY the
    one legacy ``randint(units)``, keeping the RNG stream -- and hence
    the whole propose -- bit-identical.

    Called by the multi-rank orchestrator on the head (the full N-walker
    schedule, shipped to the ranks as ``scan_schedule``) and by
    :meth:`GBSpecialBase.run_proposal` when no schedule was shipped.

    Args:
        random_state (numpy.random.RandomState): ``model.random``.
        nwalkers (int): Walkers in the schedule.
        units (int): Number of band classes (the band-unit stride).
        per_walker_start (bool): Draw one start per walker (else one shared start).
        per_walker_dir (bool): Draw a ``+1`` / ``-1`` direction per walker (else all ``+1``).

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(starts, directions)``, both ``(nwalkers,)``
        int arrays.
    """
    units = int(units)
    nwalkers = int(nwalkers)
    if per_walker_start:
        starts = np.asarray(
            random_state.randint(units, size=nwalkers), dtype=int
        )
    else:
        starts = np.full(nwalkers, int(random_state.randint(units)), dtype=int)
    if per_walker_dir:
        directions = np.where(
            np.asarray(random_state.randint(2, size=nwalkers)) == 0, -1, 1
        ).astype(int)
    else:
        directions = np.ones(nwalkers, dtype=int)
    return starts, directions


def _assert_unit_scan_partition(starts, directions, units):
    """Fail LOUDLY unless every walker visits every class exactly once.

    The partition property is what makes the sweep a legitimate blocked
    scan: each source is opened exactly once, and combined with the
    uniform state-independent draw that is the whole detailed-balance
    argument. The schedule now runs in PE as well as search, so a silent
    scheduling bug would corrupt the POSTERIOR, not merely slow mixing --
    cheap to verify (``units x nwalkers`` ints per propose), so verify it
    rather than trust it. Called by every :meth:`GBSpecialBase.run_proposal`.

    Args:
        starts (np.ndarray): ``(nwalkers,)`` start classes.
        directions (np.ndarray): ``(nwalkers,)`` directions (``+1`` / ``-1``).
        units (int): Number of band classes.

    Returns:
        np.ndarray: ``(units, nwalkers)`` int schedule; row ``i`` is the class each
        walker has open at sweep position ``i``.

    Raises:
        RuntimeError: When some walker does not visit every class exactly once.
    """
    units = int(units)
    schedule = np.stack(
        [
            _unit_pass_remainder(starts, directions, unit_i, units)
            for unit_i in range(units)
        ]
    )
    expect = np.arange(units)[:, None]
    if not bool((np.sort(schedule, axis=0) == expect).all()):
        bad = int(
            np.argmax(~(np.sort(schedule, axis=0) == expect).all(axis=0))
        )
        raise RuntimeError(
            "band-class scan schedule is not a per-walker permutation of "
            f"the {units} residue classes (walker {bad} visits "
            f"{schedule[:, bad].tolist()}). Detailed balance rests on every "
            "walker opening every class exactly once per sweep from a "
            "uniform, state-independent draw -- refusing to sample on a "
            "schedule that violates it."
        )
    return schedule


def _unit_pass_remainder(starts, directions, unit_i, units):
    """Residue class each walker has OPEN at sweep position ``unit_i``.

    ``(start_w + unit_i * d_w) % units`` -- the classes in order, from a
    per-walker start, in a per-walker direction.

    Args:
        starts (array-like of int): ``(nwalkers,)`` start classes.
        directions (array-like of int): ``(nwalkers,)`` directions.
        unit_i (int): Sweep position, ``0 <= unit_i < units``.
        units (int): Number of band classes.

    Returns:
        np.ndarray: ``(nwalkers,)`` int open class per walker.
    """
    return (
        np.asarray(starts, dtype=int)
        + int(unit_i) * np.asarray(directions, dtype=int)
    ) % int(units)


def _unit_residue_mask(band_inds, walker_inds, units, remainder):
    """Per-source mask selecting each row's OPEN residue class.

    Scalar ``remainder`` reproduces the global rule
    ``band_inds % units == remainder``; an array of shape ``(nwalkers,)``
    applies the PER-WALKER rule ``band_inds % units ==
    remainder[walker_inds]``. Vectorized -- no python loop over walkers --
    and array-module agnostic (numpy or cupy, following ``band_inds``).

    Args:
        band_inds (xp.ndarray): Per-source band index (numpy or cupy).
        walker_inds (xp.ndarray): Per-source walker index, same shape.
        units (int): Number of band classes.
        remainder (int or np.ndarray): Open class, scalar or ``(nwalkers,)``.

    Returns:
        xp.ndarray: Boolean mask, shape of ``band_inds``.
    """
    xp = get_array_module(band_inds)
    rem = np.asarray(remainder)
    if rem.ndim == 0:
        return band_inds % int(units) == int(rem)
    rem_dev = xp.asarray(rem.astype(np.int64))
    return band_inds % int(units) == rem_dev[walker_inds]


def _unit_class_label(remainder) -> str:
    """Single-line label for the class(es) a sweep pass has open.

    Args:
        remainder (int or np.ndarray): Open class, scalar or ``(nwalkers,)``.

    Returns:
        str: The class number when every walker has the same class open, else
        ``"per-walker[...]"`` with the per-walker classes.
    """
    rem = np.asarray(remainder)
    if rem.ndim == 0:
        return str(int(rem))
    uniq = np.unique(rem)
    if uniq.size == 1:
        return str(int(uniq[0]))
    return "per-walker" + np.array2string(
        rem, threshold=12, max_line_width=10**6, separator=","
    )


def _format_unit_scan_schedule(starts, directions, units, name=""):
    """The once-per-propose ``[GB_UNIT_SCAN]`` line.

    Names the whole sweep schedule on ONE greppable line: the per-walker
    ``start`` and rotation ``direction`` (``3+`` = start 3 going up,
    ``3-`` = start 3 going down) and the stride, plus an 8-hex md5 digest of
    the schedule. More than 32 walkers print only the first four pairs, so
    the line never wraps.

    Args:
        starts (array-like of int): ``(nwalkers,)`` start classes.
        directions (array-like of int): ``(nwalkers,)`` directions.
        units (int): Number of band classes.
        name (str): Move name added to the tag. Default ``""``.

    Returns:
        str: The log line (``[GB_UNIT_SCAN <name>] band-class sweep: mode=...``).
    """
    starts = np.asarray(starts, dtype=int).ravel()
    directions = np.asarray(directions, dtype=int).ravel()
    pairs = [
        f"{int(s)}{'+' if int(d) >= 0 else '-'}"
        for s, d in zip(starts, directions)
    ]
    per_walker = bool(
        starts.size > 1
        and ((starts != starts[0]).any() or (directions != directions[0]).any())
    )
    digest = hashlib.md5(
        np.ascontiguousarray(
            np.stack([starts, directions]).astype(np.int64)
        ).tobytes()
    ).hexdigest()[:8]
    if not per_walker:
        body = f"{pairs[0] if pairs else '-'} (all walkers)"
    elif len(pairs) <= 32:
        body = ",".join(pairs)
    else:
        body = ",".join(pairs[:4]) + ",..."
    tag = f"[GB_UNIT_SCAN{(' ' + str(name)) if name else ''}]"
    return (
        f"{tag} band-class sweep: mode={'per-walker' if per_walker else 'global'}"
        f" units={units} nwalkers={starts.size}"
        f" digest={digest} start/dir={body}"
    )


def _buffer_fixed_capacity_active(sorter, kwargs) -> bool:
    """Whether ``_cached_get_buffer`` should use a fixed-capacity buffer.

    Fixed-capacity staging (user ruling 2026-08-14) applies to RJ sorters
    (``sorter.rj_prop is not None`` — rj_fstat_search / rj_prior_removal /
    rj_replace / rj_*_pe). Template-twin (tempering) buffers were
    originally EXCLUDED because a preload-sized capacity doubled by the
    twin would be a pure memory regression — but the right twin capacity
    is the TEMPER CHUNK budget (``GB_TEMPER_PRELOAD_CELLS``), identical
    steady-state memory to the max chunk buffer that existed anyway, and
    it removes the ~12 unit-tail/head drop+rebuilds per iteration
    (tempering audit F3, 2026-08-27; ``_cached_get_buffer`` picks the
    capacity per signature). ``GB_BUFFER_FIXED_CAPACITY_TWIN=0`` restores
    the twin exclusion alone; ``GB_BUFFER_FIXED_CAPACITY=0`` restores the
    drop+rebuild-on-size-change behavior for everything. The v9 launchers
    export ``GB_BUFFER_FIXED_CAPACITY=1`` and leave the twin knob unset (on).

    Args:
        sorter (BandSorter): The sorter the buffer is built for.
        kwargs (dict): The buffer-build kwargs (``use_template_arr`` is read).

    Returns:
        bool: Whether to use a fixed-capacity buffer.
    """
    if os.environ.get("GB_BUFFER_FIXED_CAPACITY", "1") != "1":
        return False
    if getattr(sorter, "rj_prop", None) is None:
        return False
    if (kwargs.get("use_template_arr", False)
            and os.environ.get("GB_BUFFER_FIXED_CAPACITY_TWIN", "1") != "1"):
        return False
    return True


class WorkspaceMixin:
    """The buffers of a galactic-binary move."""

    @property
    def _buffer_cache_scope(self):
        """int: Shared-buffer cache key, the ``id`` of the WDM comp (else the FD comp)."""
        comp = (self.gb_wdm_comp if getattr(self, "gb_wdm_comp", None)
                is not None else getattr(self, "gb_fd_comp", None))
        return id(comp)

    @property
    def num_band_preload_total(self) -> int:
        """Total staged-buffer slots: ``GB_N_SUBBANDS`` is PER RUN DEVICE.

        User ruling 2026-08-14. The buffer is band-sharded across the
        run devices, so the knob states each GPU's residency/memory
        budget and total residency scales with the allocation. With vertical
        swaps on the total is floored to a multiple of ``ntemps`` (never below
        one column). v9: ``GB_N_SUBBANDS=4096``, ``GB_NTEMPS=24`` -> 4080 per GPU.

        Returns:
            int: ``num_band_preload`` x number of run GPUs (1 on CPU), floored as above.
        """
        gpus = (getattr(self.gb, "gpus", None)
                if self.backend.uses_cupy else None)
        total = int(self.num_band_preload) * (len(gpus) if gpus else 1)
        # VERTICAL LADDER CAPACITY (user requirement 2026-09-10): with the
        # in-model vertical rung swaps on, the staged capacity is the
        # largest multiple of ntemps that fits GB_N_SUBBANDS, so a full
        # (walker, band) column -- one cell per rung -- never straddles a
        # capacity boundary. Never below one column.
        nt = int(getattr(self, "ntemps", 1) or 1)
        if bool(getattr(self, "temper_vertical", False)) and nt > 1:
            total = max(nt, (total // nt) * nt)
        return total

    def _cached_get_buffer(self, sorter, acs, specials, fill_slots=None,
                           measure_bare=False, **kwargs):
        """SubBandBuffer reuse: ONE live buffer per construction signature.

        A call whose slot count matches the cached buffer performs a FULL
        rebind (the existing ``inds_fill``/``buffer_obj`` path —
        construction minus allocation). On a size mismatch there are two
        regimes:

        * **Fixed-capacity RJ buffers** (``GB_BUFFER_FIXED_CAPACITY=1``,
          default; user ruling 2026-08-14): proposal-phase buffers of RJ
          sorters (``sorter.rj_prop is not None``, no template twin) are
          built ONCE with ``alloc_capacity = num_band_preload_total`` slots
          and any later unit with ``k <= capacity`` cells is RESIZE-REBOUND
          into the front of that allocation
          (``SubBandBuffer.resize_to`` + full rebind) — never dropped. The
          RJ unit sizes are alive-cells-only and drift every iteration
          (13,043 / 11,363 / ... never repeating), so the old
          size-keyed drop+rebuild rebuilt a ~12 GB buffer on EVERY unit
          (~120 s/propose measured). Only a ``k > capacity`` request (never
          produced by the scheduler, which caps ``n_slots`` at the preload)
          drops and rebuilds.
        * **Everything else** (non-RJ sorters; RJ tempering buffers with the
          template twin, whose ~1200-cell chunks are far below the preload
          capacity): today's behavior verbatim — a size change drops the
          cached buffer and rebuilds at the new size, so at most one buffer
          per kwargs signature is ever resident.

        The template twin rides in the signature: proposal-phase buffers
        never carry it (its guarded fill paths are tempering-only). Under
        ``GB_BUFFER_PERSIST=1`` the cache survives across proposals (see
        ``_buffer_cache_teardown``); ``GB_BUFFER_CACHE_PER_SIZE=1`` restores
        per-size caching; ``GB_BUFFER_FIXED_CAPACITY=0`` restores the
        drop+rebuild-on-any-size-change behavior for RJ buffers too.

        ``fill_slots`` (optional) forwards a slot SUBSET to
        :meth:`BandSorter.get_buffer`: only those slots receive the residual
        / PSD copy and the template-twin reset. It is deliberately NOT part
        of the cache signature -- neither the allocation nor the binding
        depends on it, only the per-slot slab traffic does. The same holds for
        ``measure_bare``.

        Knobs: ``GB_BUFFER_FIXED_CAPACITY`` (v9: 1), ``GB_TEMPER_PRELOAD_CELLS``
        (twin capacity, default 1200; v9: 4800), ``GB_BUFFER_CACHE_PER_SIZE``
        (default 0) and ``GB_BUFFER_CACHE_MAX`` (default 8, per-size mode only).
        Called for every band unit and every tempering chunk.

        Args:
            sorter (BandSorter): Builds / rebinds the buffer.
            acs (AnalysisContainerArray): The parent ACA (residual / PSD source).
            specials (xp.ndarray): Packed cell labels to bind, ``(k,)``.
            fill_slots (xp.ndarray, optional): Slot subset to fill.
            measure_bare (bool, optional): Forwarded to
                :meth:`BandSorter.get_buffer`. Default ``False``.
            **kwargs: Buffer-construction kwargs forwarded to
                ``BandSorter.get_buffer`` (part of the cache signature).

        Returns:
            SubBandBuffer: The bound buffer (its ``_prop_timer`` set to this
            propose's timer).
        """
        cache = getattr(self, "_prop_buffer_cache", None)
        if cache is None:
            cache = self._prop_buffer_cache = {}
        bare = {"measure_bare": True} if measure_bare else {}
        k = int(specials.shape[0])
        fixed_cap = _buffer_fixed_capacity_active(sorter, kwargs)
        build_kwargs = dict(kwargs)
        if fixed_cap:
            # Capacity = the staged-slot budget, clamped by the move's STATIC
            # maximum cell count (every (temp, walker, band) cell) so small
            # runs (lite gates, CPU tests) never allocate a preload-sized
            # buffer for a handful of cells. Every scheduler binding has
            # k <= min(preload_total, n_cells) <= this capacity, so a
            # resize-rebind always fits and the clamp never reintroduces the
            # drop+rebuild path. Both terms are run constants -> the cache
            # signature is stable across units.
            _max_cells = (
                int(self.ntemps) * int(self.nwalkers)
                * (len(self.band_edges) - 1)
            )
            if kwargs.get("use_template_arr", False):
                # Twin (tempering) buffers: capacity = the TEMPER CHUNK
                # budget — the exact slot count run_tempering binds per
                # chunk (rows = budget // ntemps, slots = rows * ntemps).
                # Identical steady-state memory to the max chunk buffer
                # that existed anyway; the unit-tail/head size alternation
                # now resize-rebinds instead of dropping ~1200 per-cell
                # containers and reallocating (tempering audit F3).
                _cell_budget = int(
                    os.environ.get("GB_TEMPER_PRELOAD_CELLS", "1200"))
                _twin_cap = max(1, _cell_budget // int(self.ntemps)) * int(
                    self.ntemps)
                build_kwargs["alloc_capacity"] = min(_twin_cap, _max_cells)
            else:
                build_kwargs["alloc_capacity"] = min(
                    int(self.num_band_preload_total), _max_cells
                )
        # rj-vs-inmodel buffers differ in edge windows (N/4 widening on RJ
        # sorters), so the sorter's rj flag is part of the entry key even
        # though the cache itself is shared across moves.
        sig = ((bool(getattr(sorter, "rj_prop", False)),)
               + tuple(sorted(build_kwargs.items())))
        # ONE live buffer per construction signature (user design
        # 2026-08-13): the allocation follows the current unit's slot count,
        # so a size change drops the old buffer (the pool reuses its blocks)
        # and rebuilds -- total buffer memory is bounded by one buffer per
        # signature. Keying on size instead let one buffer per DISTINCT unit
        # size accumulate for the life of the run (three 10000-slot buffers
        # were resident when the 40 GB device OOM'd, 2026-08-13 3-mo run).
        # GB_BUFFER_CACHE_PER_SIZE=1 restores per-size keys (no rebuild on
        # size change) LRU-capped at GB_BUFFER_CACHE_MAX, if the rebuild
        # churn of alternating unit sizes ever costs more than it saves.
        # Never combined with fixed capacity: per-size keys would hold one
        # CAPACITY-sized allocation per distinct unit size — the exact
        # accumulation the one-live-buffer policy exists to prevent (and
        # resize-rebind already removes the churn per_size was for).
        per_size = (
            os.environ.get("GB_BUFFER_CACHE_PER_SIZE", "0") == "1"
            and not fixed_cap
        )
        key = (k, sig) if per_size else sig
        buf = cache.get(key)
        if buf is not None and int(buf.num_bands_now) != k:
            _cap = getattr(buf, "alloc_capacity", None)
            if fixed_cap and _cap is not None and int(_cap) >= k:
                # Fixed-capacity hit at a different size: keep the buffer —
                # the rebind below resize-rebinds it (allow_resize=True).
                pass
            else:
                # Capacity insufficient (or capacity mode off): drop and
                # rebuild at the new size — today's behavior.
                del cache[key]
                buf = None
        if buf is None:
            buf = sorter.get_buffer(
                acs, specials,
                timer=getattr(self, "_prop_timer", None),
                fill_slots=fill_slots,
                **bare,
                **build_kwargs,
            )
            cache[key] = buf
            self._prop_buffer_builds = getattr(self, "_prop_buffer_builds", 0) + 1
            if per_size:
                max_sigs = int(os.environ.get("GB_BUFFER_CACHE_MAX", "8"))
                while len(cache) > max_sigs:
                    cache.pop(next(iter(cache)))
            if self.backend.uses_cupy:
                _cap = getattr(buf, "alloc_capacity", None)
                logger.info(
                    "%s: buffer build (%s%s); GPU pool used "
                    "%.2f / total %.2f GB; %s", self.name,
                    (f"{int(_cap)}-slot alloc, {k} bound" if _cap is not None
                     else f"{k} slots"),
                    ", " + repr(sig) if sig else "",
                    self.mempool.used_bytes() / 1e9,
                    self.mempool.total_bytes() / 1e9,
                    self._device_mem_summary())
        else:
            # Re-insert on hit so dict order stays LRU (per-size mode).
            cache.pop(key)
            cache[key] = buf
            sorter.get_buffer(
                acs, specials,
                inds_fill=self.xp.arange(k),
                buffer_obj=buf,
                allow_resize=fixed_cap,
                timer=getattr(self, "_prop_timer", None),
                fill_slots=fill_slots,
                **bare,
            )
        # Speed-diagnosis plumbing (user directive 2026-08-15): the buffer
        # carries the CURRENT propose's timer so its hot methods (get_ll /
        # fills) and the shard router can attribute their internals
        # (gll_* / route_* / fill_* spans). Refreshed every bind — a
        # persistent cached buffer must never hold a previous propose's
        # timer.
        buf._prop_timer = getattr(self, "_prop_timer", None)
        return buf

    def _device_mem_summary(self) -> str:
        """Per-device ``used/total GB`` from ``memGetInfo`` (all devices).

        Device-wide truth, unlike the cupy pool stats: includes the other
        devices' pools, raw C++/CUDA allocations (sig-het stashes, kernel
        scratch), and other processes on the card.

        Returns:
            str: ``"device used/total GB: dev0 a/b, ..."``, or ``"cpu"`` without cupy.
        """
        if not self.backend.uses_cupy:
            return "cpu"
        rt = self.xp.cuda.runtime
        parts = []
        main_dev = rt.getDevice()
        try:
            for d in range(rt.getDeviceCount()):
                with self.xp.cuda.Device(d):
                    free, tot = rt.memGetInfo()
                parts.append(f"dev{d} {(tot - free) / 1e9:.1f}/{tot / 1e9:.1f}")
        finally:
            rt.setDevice(main_dev)
        return "device used/total GB: " + ", ".join(parts)

    def _buffer_cache_teardown(self):
        """Proposal-exit buffer bookkeeping: sweep pools, maybe drop the cache.

        Under ``GB_BUFFER_PERSIST=1`` (default) the cached buffer ACAs
        SURVIVE the proposal: the next proposal's same-signature
        ``_cached_get_buffer`` call takes the full-rebind path (refill in
        place -- no reconstruction of thousands of per-cell containers),
        which is where the ~16 s/propose ``buffer_build``/``temper_buffer``
        cost went. The device pools are still synced and swept (only
        pool-cached FREE blocks are released; live buffer allocations are
        held by the cached arrays).

        ``GB_BUFFER_PERSIST=0`` restores the strict proposal-scoped
        contract (memory-lifecycle rule): buffers dropped and pools swept
        at every proposal exit so the memory is available to the other
        modules' moves between GB proposals. Engine bindings and shard
        views cache on the buffers themselves and follow the cache's
        lifetime in both modes. The v9 launchers leave ``GB_BUFFER_PERSIST``
        unset (persist). Called at every propose exit.
        """
        persist = os.environ.get("GB_BUFFER_PERSIST", "1") == "1"
        cache = getattr(self, "_prop_buffer_cache", None)
        n_builds = getattr(self, "_prop_buffer_builds", 0)
        devices = set()
        for buf in (cache or {}).values():
            for dev in (getattr(buf, "gpus", None) or []):
                devices.add(int(dev))
        if not persist:
            self._prop_buffer_cache = None
        self._prop_buffer_builds = 0
        if not self.backend.uses_cupy:
            return
        used = self.mempool.used_bytes() / 1e9
        total = self.mempool.total_bytes() / 1e9
        logger.info(
            "%s: buffer lifecycle -- %d allocation(s) this propose "
            "(%d cached signature(s)); GPU pool used %.2f / total %.2f GB; "
            "%s.", self.name, n_builds, len(cache or {}), used, total,
            self._device_mem_summary(),
        )
        self.xp.cuda.runtime.deviceSynchronize()
        if not devices:
            # gpus=None CUDA mode: everything lives on the current device.
            self.mempool.free_all_blocks()
            return
        main_dev = self.xp.cuda.runtime.getDevice()
        try:
            for dev in sorted(devices):
                with self.xp.cuda.Device(dev):
                    self.xp.cuda.runtime.deviceSynchronize()
                    self.xp.get_default_memory_pool().free_all_blocks()
        finally:
            self.xp.cuda.runtime.setDevice(main_dev)
