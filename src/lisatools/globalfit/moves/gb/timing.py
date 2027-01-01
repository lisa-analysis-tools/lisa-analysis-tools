"""The timer of one proposal of a galactic-binary move (``[GB_TIMING]``).
"""

from __future__ import annotations

from contextlib import nullcontext
from ....utils.stagetimer import StageTimer


class _ProposeTimer(StageTimer):
    """The times of one GB or noise proposal, for its ``[GB_TIMING]`` line.

    Localizes where a proposal spends its time. It always measures: a stage costs two clock
    readings. Its stages are also part of the table of the process when the stage timer is on
    (``general.stage_timing``, :mod:`lisatools.utils.stagetimer`).

    On a GPU the numbers are HOST wall time per stage. Kernel launches are asynchronous, so that
    device work is attributed to the stage that *forces* the sync (the next ``_to_numpy`` /
    ``.item()`` / explicit synchronize). With the stage timer on ``"exact"`` (earlier
    ``GB_PROP_TIMING_SYNC=all``) every stage waits for EVERY run device at its boundaries: slower
    overall, but each stage then carries exactly its own kernel time. Either view is
    diagnostic: if host time dominates in stages with tiny kernels (``inmodel_repeats`` with
    few cells), the run is launch-overhead-bound (too few sub-bands/cells per launch to keep
    the GPU busy).

    Built once per propose by the orchestrator, the legacy propose and the per-rank session;
    also used by :mod:`~lisatools.globalfit.moves.gbbands` and
    :mod:`~lisatools.globalfit.moves.psdmove`.
    """

    __slots__ = ()

    #: The stages that are in no other one; only they count for ``tracked``. Nested ones
    #: (buffer_build inside run_proposal, the _FSTAT_CTR_SUBSTAGES, ...) are printed as well,
    #: but would be counted twice. ``fstat_grid_fit``, the refit of the F-stat grid once per
    #: epoch, runs OUTSIDE run_proposal (_run_fstat_fit); see tests/test_fstat_grid_fit_timing.py.
    top = (
        "sorter_build", "friend_index", "resid_open_close", "ll_checks",
        "run_proposal", "run_tempering", "write_back", "sorter_rebuild",
        "band_info", "ll_inject_final", "ll_inject_drift", "mempool_free",
        "fstat_grid_fit",
    )

    #: The name of :meth:`stage` in the moves.
    span = StageTimer.stage

    def report(self, total: float, top=None) -> str:
        """The ``[GB_TIMING]`` line without its tag; ``top`` replaces :attr:`top`."""
        return self.line(total, top or self.top)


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
    that straddle an if/else. Waits for the devices when a span would. Pair
    with :func:`_tmark_end`.

    Args:
        tm (_ProposeTimer or None): The propose-level timer.

    Returns:
        float or None: The ``time.perf_counter`` reading at the mark, ``None`` when ``tm``
        is None.
    """
    return None if tm is None else tm.start()


def _tmark_end(tm, name: str, t0):
    """Close a :func:`_tmark_start` mark, accumulating into ``name``.

    No-op when ``tm`` or ``t0`` is None.

    Args:
        tm (_ProposeTimer or None): The propose-level timer.
        name: Stage name to accumulate into.
        t0 (float or None): The value :func:`_tmark_start` returned.
    """
    if tm is not None and t0 is not None:
        tm.stop(name, t0)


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
# the modes of the stage timer (GF_STAGE_TIMING). This is a general property
# of the timer, NOT a claim about this bucket (whose total is independently
# confirmed above):
#
#   off (default) or on: HOST wall between boundaries. A sub-stage that
#     contains a sync point (a ``bool()`` / ``int()`` / ``float()`` on a
#     device array, a boolean fancy index, an ``asnumpy``) absorbs the drain of everything queued before it, so its
#     number is an upper bound on that phase's own cost. The precedent is
#     ``fill_indmap_data``: 598 s measured, 45 s real.
#   exact: every run device is drained at every boundary, so each sub-stage
#     carries exactly its own kernel time.
#
# Since the INTERIOR split is the whole point here, and the interior is
# where the async attribution actually bites, the first read of these
# numbers should be a GF_STAGE_TIMING=exact propose -- not to look for a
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
