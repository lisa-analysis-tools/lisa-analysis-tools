"""The timer of one proposal of a galactic-binary move (``[GB_TIMING]``).
"""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext


class _ProposeTimer:
    """Accumulating wall-clock stage timer for one GB ``propose()`` call.

    Localizes where a proposal spends its time (GPU-efficiency diagnosis):
    stages are accumulated with :meth:`span` and reported as a single
    sorted INFO line at the end of the propose. Overhead is a pair of
    ``perf_counter`` calls per span, so it stays on by default.

    On a CuPy backend the numbers are HOST wall time per stage. Because
    kernel launches are asynchronous, device work is attributed to the
    stage that *forces* the sync (the next ``_to_numpy`` / ``.item()`` /
    explicit synchronize). Set ``GB_PROP_TIMING_SYNC=1`` to synchronize the
    device at every span boundary instead — slightly slower overall, but
    each stage then carries exactly its own kernel time. ``=all`` does the
    same across EVERY run device, which is what a multi-GPU box needs
    (``deviceSynchronize`` drains only the current device, so with the
    F-stat NM lanes fanned across both GPUs ``=1`` still leaves a queue
    outstanding). See :func:`_prop_timer_sync_fn`. Either view is
    diagnostic: if host time dominates in stages with tiny kernels
    (``inmodel_repeats`` with few cells), the run is launch-overhead-bound
    (too few sub-bands/cells per launch to keep the GPU busy).

    Built once per propose by the orchestrator, the legacy propose and the
    per-rank session; also used by :mod:`~lisatools.globalfit.moves.gbbands` and
    :mod:`~lisatools.globalfit.moves.psdmove`.

    Args:
        sync_fn (callable, optional): Called with no arguments at every span
            boundary (from :func:`_prop_timer_sync_fn`). Default ``None`` = no
            device sync (production).

    Attributes:
        stages (dict): ``{stage name: accumulated seconds}``.
        counts (dict): ``{counter name: accumulated int}``.
    """

    __slots__ = ("stages", "counts", "_sync")

    def __init__(self, sync_fn=None):
        self.stages: dict = {}
        self.counts: dict = {}
        self._sync = sync_fn

    @contextmanager
    def span(self, name: str):
        """Context manager that adds the wall time of its body to ``stages[name]``.

        Calls the sync function (if any) on entry and on exit.

        Args:
            name: Stage name; repeated spans of one name accumulate.
        """
        if self._sync is not None:
            self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._sync is not None:
                self._sync()
            self.stages[name] = self.stages.get(name, 0.0) + (
                time.perf_counter() - t0
            )

    def count(self, name: str, n: int = 1) -> None:
        """Add ``n`` (as an int) to the counter ``name`` (e.g. ``"cells"``)."""
        self.counts[name] = self.counts.get(name, 0) + int(n)

    def add(self, name: str, dt: float) -> None:
        """Add ``dt`` seconds to ``stages[name]``.

        Checkpoint-style accumulation for span-free callers, e.g. the ``_mark``
        boundaries inside ``_run_rj_step`` and :func:`_tmark_end`.
        """
        self.stages[name] = self.stages.get(name, 0.0) + float(dt)

    def snapshot(self) -> dict:
        """Plain-dict copy of the accumulated stages/counts.

        What a compute rank ships back in a fan-out reply (the head merges
        the per-rank stage dicts into the one ``[GB_TIMING]`` line); pickles
        cleanly and cannot alias the live timer.
        """
        return {"stages": dict(self.stages), "counts": dict(self.counts)}

    def report(self, total: float, top=None) -> str:
        """Format the ``[GB_TIMING]`` line body.

        Every stage is printed (sorted by descending time), but only the stages
        named in ``top`` count toward ``tracked``; ``untracked`` is
        ``total`` minus ``tracked``, clipped at 0. Counters follow after a ``|``.

        Args:
            total: Wall time of the whole propose (s).
            top (tuple[str, ...], optional): Top-level stage names. Default
                ``None`` uses the built-in tuple below (nested spans such as the
                F-stat centre sub-stages are excluded so they are not counted twice).

        Returns:
            str: ``"total=..s tracked=..s untracked=..s | stage=..s ... | counter=n ..."``.
        """
        # Top-level stages only: nested spans (buffer_build inside
        # run_proposal, ...) are reported but excluded from the
        # tracked/untracked accounting via the default ``top`` tuple.
        top = top or (
            "sorter_build", "friend_index", "resid_open_close", "ll_checks",
            "run_proposal", "run_tempering", "write_back", "sorter_rebuild",
            "band_info", "ll_inject_final", "ll_inject_drift", "mempool_free",
            # Once-per-epoch F-stat grid refit: real propose time that runs
            # OUTSIDE run_proposal (_run_fstat_fit). Untracked before
            # 2026-08-28, where it read as a 651-700 s / 37% accounting hole
            # on the two proposes that refit -- see
            # tests/test_fstat_grid_fit_timing.py.
            "fstat_grid_fit",
            # NOTE: the rj_fstat_centers decomposition (_FSTAT_CTR_SUBSTAGES)
            # is deliberately ABSENT here. Those stages are NESTED inside
            # run_proposal / inside the rj_fstat_centers window itself;
            # tracking them would double-count seconds run_proposal already
            # carries. They still PRINT -- ``items`` below is every stage,
            # not just the tracked ones -- which is all the visibility a
            # nested stage needs. (fstat_grid_fit is in this list for the
            # opposite reason: it is real propose time OUTSIDE every other
            # top-level span.)
        )
        items = sorted(self.stages.items(), key=lambda kv: -kv[1])
        tracked = sum(v for k, v in self.stages.items() if k in top)
        parts = [f"{k}={v:.3f}s" for k, v in items]
        cparts = [f"{k}={v}" for k, v in sorted(self.counts.items())]
        return (
            f"total={total:.3f}s tracked={tracked:.3f}s "
            f"untracked={max(total - tracked, 0.0):.3f}s | "
            + " ".join(parts)
            + (" | " + " ".join(cparts) if cparts else "")
        )


def _tspan(tm, name: str):
    """Return the timer's span for ``name``, or a ``nullcontext`` when ``tm`` is None.

    Args:
        tm (_ProposeTimer or None): The propose-level timer.
        name: Stage name.

    Returns:
        contextlib.AbstractContextManager: The span (or a no-op context).
    """
    return tm.span(name) if tm is not None else nullcontext()


def _tmark_start(tm):
    """Open a checkpoint-style timing mark (``span`` without a with-block).

    For stages whose body is too large to re-indent into a ``with``, or
    that straddle an if/else. Mirrors :meth:`_ProposeTimer.span` exactly,
    including its sync discipline (a no-op unless ``GB_PROP_TIMING_SYNC`` is
    ``1`` or ``all``, so by default the mark carries HOST time -- the quantity a
    launch-overhead change is meant to move). Pair with :func:`_tmark_end`.

    Args:
        tm (_ProposeTimer or None): The propose-level timer.

    Returns:
        float or None: The ``time.perf_counter`` reading at the mark, ``None`` when ``tm``
        is None.
    """
    if tm is None:
        return None
    if tm._sync is not None:
        tm._sync()
    return time.perf_counter()


def _tmark_end(tm, name: str, t0):
    """Close a :func:`_tmark_start` mark, accumulating into ``name``.

    No-op when ``tm`` or ``t0`` is None.

    Args:
        tm (_ProposeTimer or None): The propose-level timer.
        name: Stage name to accumulate into.
        t0 (float or None): The value :func:`_tmark_start` returned.
    """
    if tm is None or t0 is None:
        return
    if tm._sync is not None:
        tm._sync()
    tm.add(name, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# rj_fstat_centers INTERIOR decomposition (2026-08-29)
# ---------------------------------------------------------------------------
# (Measured on the v7 configuration. The centre precompute belongs to the
# F-stat distance-birth chain, which is OFF in the v9 production runs:
# GB_RJ_FSTAT_DIST_BIRTH defaults off and the launchers export 0.)
#
# THE BUCKET IS REAL, AND IT IS ALREADY ACCOUNTED FOR. Record the
# arithmetic here, because it has been mis-read once already:
#
#   ``[FSTAT_CTR <move>] unit precompute: ... in 149.75s`` is emitted ONCE
#   PER BAND UNIT, and the move runs NINE units per propose. Reading a
#   single one of those lines as the whole precompute produces a phantom
#   ~1,185 s "unattributed" hole. There is no hole. On the v7 snapshot the
#   NINE census lines sum to ~1,339 s against a reported
#   ``rj_fstat_centers=1334.874s`` -- the bucket closes to 0.2%.
#
#   Confirmed two further ways: (a) subtracting the other ``_run_rj_step``
#   marks bounds the per-round centre chain at <= 3.077 s, so the per-round
#   ``_mark("rj_fstat_centers")`` contribution is negligible; (b) the nine
#   unit row counts sum to exactly ``picked_sources`` = 4,546,846.
#
#   So ~99.8% of the stage is ONE call path:
#     _precompute_fstat_centers -> _fstat_ctr_compute
#   at 4.55 M rows per propose, ~0.293 ms/row, with ~97% of those rows
#   dead birth slots and ``0 at-cap excluded``.
#
# WHY THE SUB-STAGES EXIST ANYWAY: that 0.293 ms/row is the single largest
# lever in the move and NOBODY KNOWS WHAT IT IS MADE OF. The stages below
# split the ~1,331 s interior into the basis-filter/scorer call
# (``fstat_nm_lanes`` / ``fstat_nm_routed``, plus its host staging
# ``fstat_nm_h2d`` / ``fstat_nm_lane_score``), the coordinate transform
# (``fstat_nm_transform``), the Jaranowski-Krol inversion
# (``fstat_nm_invert``) and the centre mapping (``fstat_ctr_map``). Which
# of those dominates decides the attack: a cheaper kernel, or fewer rows.
# The remaining stages cost the phases AROUND the solve so that the split
# can be read without arithmetic (selection, census, audit, pack) and so
# that the small per-round chain stays separable from the unit-open one.
#
# READING THE NUMBERS -- every sub-stage means something DIFFERENT under
# the two sync modes. This is a general property of the timer, NOT a claim
# about this bucket (whose total is independently confirmed above):
#
#   GB_PROP_TIMING_SYNC=0 (production default, free): HOST wall between
#     boundaries. A sub-stage that contains a sync point (a ``bool()`` /
#     ``int()`` / ``float()`` on a device array, a boolean fancy index, an
#     ``asnumpy``) absorbs the drain of everything queued before it, so its
#     number is an upper bound on that phase's own cost. The precedent is
#     ``fill_indmap_data``: 598 s measured, 45 s real.
#   GB_PROP_TIMING_SYNC=1 (current device) / =all (every run device): the
#     device is drained at every boundary, so each sub-stage carries
#     exactly its own kernel time.
#
# Since the INTERIOR split is the whole point here, and the interior is
# where the async attribution actually bites, the first read of these
# numbers should be a GB_PROP_TIMING_SYNC=all propose -- not to look for a
# missing bucket, but so the shares within the 1,331 s are trustworthy.
#
# All of these are NESTED inside ``run_proposal`` (or, for the per-round
# marks, inside the ``rj_fstat_centers`` window itself), so they are
# deliberately kept OUT of ``_ProposeTimer.report``'s default ``top`` tuple --
# adding them there would double-count seconds ``run_proposal`` already
# carries and drive ``untracked`` negative-then-clamped. ``report`` prints
# every stage it holds regardless of ``top``, so they are visible in
# ``[GB_TIMING]`` without being tracked.
_FSTAT_CTR_SUBSTAGES = (
    # -- unit-open precompute (_precompute_fstat_centers) ------------------
    # countable-row mask + coordinate gather. FIRST sync in the span.
    "fstat_ctr_select",
    # the per-row F-stat centre solve (_fstat_ctr_compute); the ONLY phase
    # the [FSTAT_CTR] census line has ever reported.
    "fstat_ctr_solve",
    # the census log line itself (int(subset.inds.sum()) is a sync).
    "fstat_ctr_census",
    # GB_FSTAT_CTR_AUDIT (armed in v7): table-vs-per-row diagnostic. Runs
    # AFTER the census line, so its cost was inside the span but outside
    # the census number.
    "fstat_ctr_audit",
    # cache-dict assembly. Pure host: the decomposition's noise floor.
    "fstat_ctr_pack",
    # -- shared per-row scorer, whichever caller reaches it ----------------
    "fstat_nm_transform",       # sampling -> physical basis
    "fstat_nm_lanes",           # multi-device (N, M) fan-out (call_NM)
    "fstat_nm_routed",          # pinned/shard-routed (N, M) (route_fstat_ll)
    "fstat_nm_invert",          # Jaranowski-Krol 4x4 inversion
    "fstat_ctr_map",            # (A, F) -> (ln_center, sigma, ln_snr)
    "fstat_nm_lane_build",      # per-unit lane adapter construction
    # emitted from gbbands.make_fstat_nm_lanes' call_NM (nested inside
    # fstat_nm_lanes): the forced D2H of the candidate rows, and the
    # threaded per-device scoring + merge.
    "fstat_nm_h2d",
    "fstat_nm_lane_score",
    "fstat_ctr_miss_fallback",  # live-cap reserve rows solved per round
    # -- per-pick-round centre chain (_run_rj_step) ------------------------
    # keep-gate + birth_k/death_k formation: three boolean fancy indexes
    # and a bool(); the first syncs after rj_prior_gate.
    "rj_ctr_keep_gate",
    "rj_ctr_birth_lookup",      # table / unit cache / direct per-row
    "rj_ctr_birth_draw",        # truncation, draw, extrinsics, density
    "rj_ctr_death_lookup",
    "rj_ctr_death_dens",
)


def _prop_timer_sync_fn(xp, gpus, mode):
    """Resolve ``GB_PROP_TIMING_SYNC`` into a span-boundary sync callable.

    * ``"0"`` (default, PRODUCTION) -> ``None``. A span costs two
      ``perf_counter`` calls and nothing else: no device sync is added
      anywhere on the default path, so instrumentation is free and the
      run's behaviour is unchanged.
    * ``"1"`` -> ``xp.cuda.runtime.deviceSynchronize``: drain the CURRENT
      device at every boundary, so each stage carries its own kernel time.
    * ``"all"`` -> drain EVERY run device in ``gpus``. ``deviceSynchronize``
      is current-device-only, and with the multi-device F-stat NM lanes
      armed (``GB_FSTAT_NM_MULTIDEV=1``, the v7 default) the sibling GPU's
      queue survives a ``"1"`` sync -- so even the sync-on decomposition
      would push that lane's work into a later phase. Falls back to the
      current-device sync when no device list is available.

    Kept as a module-level function (not a lambda in ``propose``) so the
    three modes are unit-testable without a GPU. Called at every timer build
    (orchestrated propose, legacy propose, rank session) with the value of
    ``GB_PROP_TIMING_SYNC`` (default ``"0"``); the launchers leave it unset.

    Args:
        xp (module): Array module; ``xp.cuda.runtime.deviceSynchronize`` is used
            for modes ``"1"`` / ``"all"`` (so those need cupy).
        gpus (list[int] or None): Run devices (``model.analysis_container_arr.gpus``).
        mode (str): The knob value; ``""``, ``"0"``, ``"off"``, ``"false"`` mean off.

    Returns:
        callable or None: The sync callable, or ``None`` when off.
    """
    mode = str(mode).strip().lower()
    if mode in ("", "0", "off", "false"):
        return None
    _cur = xp.cuda.runtime.deviceSynchronize
    if mode != "all":
        return _cur
    devs = [int(g) for g in (gpus or [])]
    if not devs:
        return _cur

    def _sync_all_devices():
        """Drain every device in ``devs`` (``GB_PROP_TIMING_SYNC=all``)."""
        for _d in devs:
            with xp.cuda.Device(_d):
                _cur()

    return _sync_all_devices
