"""GB fan-out end to end on the debug-preset gb_no_fg synthetic fit (fake communicator).

Gated by ``RUN_GF_GB_SMOKE=1`` (heavier than the noise/blank smokes). Three scenarios:
two compute ranks driving the three-command orchestrator, the seeded PARITY of the
orchestrator at ONE compute rank (``GB_PROPOSE_ORCHESTRATE=1``, a direct-call
``WalkerFanout``) against ``_propose_legacy`` -- today's body -- and (its own extra
gate, ``RUN_GF_FSTAT_SMOKE=1``) the PARALLEL F-STAT EPOCH FIT at two compute ranks
against the serial one.

THE PARALLEL F-STAT EPOCH ARM (2026-09-17)
-----------------------------------------
``test_parallel_fstat_epoch_fit_matches_the_one_rank_fit``. Everything else that
exercises the three F-stat ops (``tests/test_fstat_parallel_fit.py``, the 1-vs-2-rank
acceptance gate included) scores an ANALYTIC fixture through a stand-in move -- no
real ``BandSorter``, no real sig-het scorer, no real ``_gb_free_residual`` window, no
real ``setup()``. This fixture has all four for free: gb_no_fg's default recipe
carries ``rj_fstat_pe``, which is a ``GBSpecialRJFStatGridMove``
(``gb.fstat_fit_in_move`` defaults ON), so the FIRST propose runs a real epoch-0 grid
fit inside ``setup()`` -- comb scan, peak selection, stage B, centre table -- against
the live synthetic residual. The arm asserts:

1. the head's epoch line names the GLOBAL reference walker, the rank that owns it and
   ``n_compute=2``;
2. the worker served all three ops -- ``gb_fstat_ref_row``, ``gb_fstat_stage_b``,
   ``gb_fstat_release`` -- counted off a spy on ``ComputeService.handle`` (the head
   never goes through it: ``WalkerFanout.run`` calls its local body directly, so the
   census IS the worker's);
3. ``[FSTAT_STAGEB]``'s box counts are ALL non-zero -- both in the head's map
   (``group 1/1 over 2 rank(s): boxes [2, 1]``) and in what each rank's own served
   body reported sweeping (``g0 r0 boxes [0, 2) (2)`` / ``g0 r1 boxes [2, 3) (1)``).
   Without this the arm degrades silently: at ONE peak box ``split_box_range(0, 1, 2)``
   hands the worker an empty range, it writes a zero-row partial and the assembly still
   succeeds -- a green arm that never scored a single node on the worker;
4. ``DONE.json`` carries the global ``walker_ref`` and ``n_compute=2``;
5. the assembled ``*_peaks_stacked.npz`` is BIT-IDENTICAL, on every key, to the one
   the serial (``n_compute == 1``, no ``sweep_runner``) fit writes;
6. the release really landed: every grid move on the worker ends with
   ``_fstat_ref_holder``/``_fstat_ref_call`` ``None`` AND its ``gb_wdm_comp``'s sig-het
   reference stash cleared (``_fstat_clear_comp_references`` -- the expensive half,
   which dropping the closure alone does NOT free), while the HEAD's scorer was still
   live when ``_install_ctr_table`` ran (spec decision 6: the grids and the centre
   table must score the same row) and gone once ``setup()``'s ``finally`` returned.

Both arms are CHILD interpreters (``--kind fstat``), for the same one-fit-per-process
reason the parity scenario has, and the parent compares the two npz files it finds in
their stores.

GRID SHRINKS (``FSTAT_SMOKE_ENV``), and why each one is a grid and not a code path:

* ``FSTAT_N_ALPHA`` / ``FSTAT_N_SINDELTA`` 8 -> 4. Stage-B node counts only; the two
  sky axes are the whole 4x cost reduction (12x3x8x8 -> 12x3x4x4 = 576 evals/box).
* ``FSTAT_PEAK_MIN_SNR`` 8 -> 2 with ``FSTAT_PEAKS_PER_BAND`` 200 -> 3. Raising the
  box count is the OPPOSITE of a shrink and it is deliberate: at the stock SNR-8 floor
  this fixture's comb finds exactly ONE peak (the injection at 7.5 mHz, F = 685; every
  other candidate in the single interior sub-band is below F = 4.5), and one box over
  two ranks is the degenerate split of claim 3. The floor admits the next local maxima
  and the per-band cap pins the count at 3 -> ``split_box_range`` = [2, 1] boxes.
  Measured from a default-knob run's own ``fstat_grid_comb.npz``, not guessed.
* One ITERATION (:data:`FSTAT_ITERATIONS`) instead of two. Not a shortcut: the epoch
  fit runs inside ``setup()`` of the FIRST propose and the births that make
  ``alive > 0`` happen in iteration 1, so iteration 2 adds wall and a second peak-RSS
  window without touching anything this arm asserts.

MEASURED COST (2026-09-17, this laptop, CPU, quiet machine, through the runner
below): the whole test 136 s -- the 1-rank child 48 s and 2.51 GB peak, the 2-rank
child 57 s and 3.96 GB peak (two fits in one process, one per rank thread; that is
the number to watch against ``RSS_BUDGET_GB``), plus ~10 s of interpreter start per
child. The epoch fit itself is only ~8-10 s of each arm (stage A ~4 s, stage B
2.1-4.0 s per rank, ``imbalance 47%`` at three boxes over two ranks) -- the world
around it is the bill. The parent builds no fit. That is why the arm carries its OWN
gate on top of ``RUN_GF_GB_SMOKE``: it adds ~2.5 minutes to a suite that already runs
two in-process worlds and three parity children, and nothing it asserts overlaps them.
On a laptop already carrying ~4 GB of other processes the 2-rank child swaps and the
run takes 4x longer (measured); run it when nothing else heavy is running.

BOTH SCENARIOS NOW CARRY A LIVE SOURCE
--------------------------------------
Both inject one in-band GB source (``general.gb_injection_params``), so the RJ
search really births leaves and the whole alive-source path -- birth, in-model
repeats, write-back, the head's block merge -- runs under real code. The parity
gate asserts the legacy arm ended with alive leaves, so a green gate provably
covers accepted RJ steps and not just the neutral/early-return branches.

ONE FIT PER PROCESS (the parity scenario), 2026-09-16
-----------------------------------------------------
The two-rank scenario runs in THIS process (its ranks are threads). The parity
scenario does not: each of its arms (legacy, control, orchestrator) runs in a
FRESH child interpreter via ``_run_arm_subprocess`` -> ``python -m
tests.test_multirank_gb_smoke --arm ...``, and the parent only loads the npz the
child writes. That is not a memory trick, it is what makes the fixture
comparable at all:

* 2026-09-16, round 2 (both arms in ONE process, injected): the PAIRED NEGATIVE
  CONTROL (legacy vs legacy, same seed, same process) diverged in ``log_like``
  on all 4 walkers, O(100) nats. Bisected to the STARTING state: ``start_inds``
  0/800 differ (the model starts empty), ``start_coords`` 3200/7200 differ =
  800 leaves x exactly 4 of the 9 GB columns -- ``phi0``, ``cos_iota``, ``psi``,
  ``fdot_astro_ratio``, the ones eryn's ``UniformDistribution`` draws from the
  MODULE-level ``np.random`` stream. The SECOND ``fit.build()`` in a process
  consumes a different NUMBER of draws from that stream than the first
  (per-process registries/caches skip work the second time), so re-seeding
  ``np.random`` before each arm -- which the fixture does -- cannot align them.
  The dead-leaf fill is harmless on its own, but the same stream feeds the birth
  containers' extrinsic columns during sampling, which is how it reaches
  ``log_like`` once leaves are alive.
* The same round measured that every arm is exactly reproducible ACROSS
  processes (run 1's legacy arm equals run 2's legacy arm to the last digit, and
  run 1's orchestrator arm equals run 2's control arm), i.e. no OS entropy is
  left anywhere in this path -- only the "first vs second build in one process"
  difference. One fit per process therefore gives every arm the identical stream
  position, and the gate can carry the injection.
* The other entropy sources were closed earlier the same day: the GB prior
  objects (``F0McGMMSampling`` via ``from_heatmap()``, the 3-D galaxy
  sky/distance prior) take per-rank sub-seeds derived from ``random_seed``
  (``communication/ranks.py::rank_build_seed`` -> ``GBSettings.build_seed`` ->
  ``GBSetup._build_sub_seeds``), and the RJ birth container is seeded per rank
  and per F-stat epoch (``build_gb_birth_distribution(seed=...)``, unit-tested in
  ``tests/test_fstat_birth_seed.py``).

WHAT THE PARITY GATE COMPARES
-----------------------------
``log_like``, the FULL ``coords`` array (dead-leaf fill included), ``inds``,
``band_temps`` and ``band_num_binaries``, bit for bit. ``_run_world`` exposes no
separate ``d_h``/``h_h`` probe; ``log_like`` is the likelihood-side check.
``GB_SMOKE_PARITY_CONTROL`` is ON by default and asserts the same arrays for a
legacy-vs-LEGACY pair FIRST -- an invariance claim without a paired negative
control proves nothing, and a red control means "this fixture does not
reproduce", never "the orchestrator diverges". ``GB_SMOKE_PARITY_CONTROL=0``
skips it (one child fewer). The control is asserted with a PLAIN loop, not
``subTest``: a red control must short-circuit, or the orchestrator arm still
runs and its meaningless comparison is reported beside it.

Every arm also ASSERTS that the ``lisatools`` it imported lives under this
worktree's ``src`` (and so does the parent, in ``setUpClass``, before anything
is spawned) -- printing the path was not enough, see
:func:`_worktree_import_problem`.

WHAT THIS GATE DOES **NOT** COVER: THE TEMPERING DRAWS (2026-09-16, round 5)
---------------------------------------------------------------------------
``GBSpecialBase._temper_rng`` -- the Generator whose single-rank derivation
fix round 5 unified between ``_propose_legacy`` and the orchestrator
(``gf_temper_seed_base``) -- has exactly one consumer: the per-repeat VERTICAL
band-temperature swap, off by default and armed with ``GB_TEMPER_VERTICAL=1``.
Arming it here was measured and rejected: one legacy arm went 59.8 s -> 63-67 s
(~10%), the census ran over 5 in-model blocks, and **0 of 1600 rows ever had a
vertical partner** -- at 4 walkers, 2 temperatures and ~11 alive leaves no
(walker, band) cell is ever co-resident at two adjacent rungs, so no swap is
proposed, ``_temper_rng.random`` is never called and the compared arrays carry
no draw from it. So the knob is NOT in ``SMOKE_ENV``; the stream is covered by
the unit tests (``tests/test_gb_rank_session.py::MakeTemperRngTest``) and, at
production scale, by the cluster gate in ``docs/multirank-cluster-gates.md``.
Each arm still reports what the sweep did (``_VertCounter`` -> the
``vert_*`` npz keys and the child's ``[gbsmoke-arm]`` line), so the number
above is re-measurable by setting ``GB_TEMPER_VERTICAL=1`` in the shell.

WHAT THIS GATE CAUGHT, AND THE FIX (2026-09-16)
-----------------------------------------------
The first run of this harness was RED with a GREEN control, and the numbers are
worth keeping because they are what named the defect:

* CONTROL (legacy vs legacy, two fresh interpreters, injected, 11 alive
  leaves): bit-identical on all five arrays, ``coords`` included. The fixture
  reproduces itself perfectly once each arm is its own process -- which retired
  the old "self-promotion" branch (the gate compares full ``coords`` outright).
* GATE (legacy vs orchestrator): ``inds``, ``band_temps`` and
  ``band_num_binaries`` bit-identical; ``coords`` differed in 390 of 400
  cold-chain leaves (389 DEAD slots plus one alive leaf) and ``log_like`` on
  1 of 4 cold walkers by 1.99e-13. On the EMPTY model: every physics array
  bit-identical and ALL 400 cold-chain (dead) leaves different.

The first reading -- that the two bodies consume the module-level ``np.random``
stream differently -- was WRONG, and RNG-state probes at nine matched
checkpoints in both bodies refuted it: the MT19937 position and key hash agree
exactly at every one of them (entry, after ``setup()``, after the sorter build,
after ``run_proposal``, after ``run_tempering``, after the write-back, at exit),
and so does eryn's ``model.random``. The real defect was a MERGE gap:

    a ``keep_all_inds`` ``BandSorter`` takes
    ``xp.asarray(gb_branch.coords.reshape(-1, ndim))`` as its coords, which on
    a CPU-resolved run is a VIEW of the branch array, so the rejected-birth
    fill it writes into the dead slots lands in the state ``_propose_legacy``
    returns. ``gb_finish`` exported only the ALIVE leaves, so the head's dead
    slots kept their pre-propose values.

Fixed by having ``gb_finish`` ship the block's whole branch
(``block_coords``/``block_inds``) and the head write ``work.coords[:, w0:w1]``
/ ``work.inds[:, w0:w1]`` per block (a neutral block ships ``None`` and keeps
what the head sliced). All five arrays -- full ``coords`` included -- are now
bit-identical on the empty model and with the live source.

Memory: an 8 GB laptop is the budget. The parity arms cost the PARENT nothing
now (it builds no fit there; each child peaks ~3 GB and exits before the next
starts), so ``tearDown``'s ceiling is driven by the in-process two-rank
scenario. The fit is the ``gb_no_fg`` debug preset (3-day Tobs, tiny chunked-het
grids) with ``GB_DEBUG=0`` so the preset's *sizes* apply without arming the debug
instrumentation (round-trip verification + band plots), which is neither wanted
nor cheap here.
"""

import argparse
import collections
import contextlib
import gc
import json
import logging
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

RUN = os.environ.get("RUN_GF_GB_SMOKE", "") not in ("", "0")

#: the parallel F-stat epoch arm's OWN gate, on top of ``RUN``. Two more child
#: interpreters at ~95 s and ~150 s; see the module docstring's cost note.
RUN_FSTAT = os.environ.get("RUN_GF_FSTAT_SMOKE", "") not in ("", "0")

#: The paired negative control arm (legacy vs legacy, fresh interpreter each).
#: ON by default: now that every arm is its own child process it costs one more
#: sequential ~2 min child and no parent memory at all, which is cheap against
#: what it buys -- it is the only thing that separates "the orchestrator
#: diverges" from "this fixture does not reproduce". ``=0`` skips it.
CONTROL = os.environ.get("GB_SMOKE_PARITY_CONTROL", "1") not in ("", "0")

#: peak-RSS ceiling asserted in ``tearDown`` on THIS process. The parity arms
#: are child interpreters, so they no longer enter this number (the children's
#: own peak is read via ``RUSAGE_CHILDREN`` and printed per arm); what is left
#: here is the in-process two-rank world on an 8 GB laptop.
RSS_BUDGET_GB = 5.0

#: arrays the orchestrator must reproduce bit for bit at one compute rank, and
#: the exact set each arm's child writes into its npz
PARITY_KEYS = ("log_like", "coords", "inds", "band_temps", "band_num_binaries")

#: also written to the npz, NOT compared: the vertical-swap coverage counters
#: (see :class:`_VertCounter`). They exist to prove the fixture reaches the
#: ``_temper_rng`` draws at all, not to be part of the parity claim.
COVERAGE_KEYS = ("vert_proposed", "vert_blocks")

#: what an ``--kind fstat`` child writes and the parent asserts on. Scalars and
#: strings only: the GRID itself stays on disk (``grid_path``) and the parent
#: loads it from the child's store, so a 500 KiB npz never round-trips through
#: another npz.
FSTAT_ARM_KEYS = (
    # the head's own log lines, verbatim, plus every rank's stage-B line
    "epoch_line", "stageb_line", "stageb_rank_lines",
    # the epoch's manifest, verbatim
    "done_json", "grid_path", "epoch_dir",
    # the WORKER's served-op census (0 at one rank: there is no ComputeService)
    "served_ref_row", "served_stage_b", "served_release", "served_total",
    # the release, both sides of the wire
    "worker_moves", "worker_released", "worker_comp_cleared",
    "head_ctr_live", "head_setups", "head_released", "head_comp_cleared",
    # fixture health
    "alive",
)

#: F-stat grid shrinks, applied by the ``--kind fstat`` child with
#: ``setdefault`` (an explicit value in the shell still wins). See the module
#: docstring for why the peak floor goes DOWN -- one peak box is the degenerate
#: split, and this fixture's comb finds exactly one at the stock SNR-8 floor.
#:
#: MUST NOT OVERLAP :data:`SMOKE_ENV`. The child INHERITS the parent's
#: environment, into which ``setUp`` has already written every ``SMOKE_ENV``
#: key, so a name in both maps is decided by the parent and this map's value is
#: silently a no-op -- measured, on a ``DATA_BAND_LAYERS`` shrink that never
#: took effect under unittest and did take effect when the child was launched
#: by hand. Ordering the two ``setdefault`` loops does not fix it.
FSTAT_SMOKE_ENV = {
    "FSTAT_N_ALPHA": "4",
    "FSTAT_N_SINDELTA": "4",
    "FSTAT_PEAK_MIN_SNR": "2",
    "FSTAT_PEAKS_PER_BAND": "3",
}

#: iterations for the F-stat arm. ONE is enough and is not a shortcut: the
#: epoch fit runs inside ``setup()`` of the FIRST propose, so iteration 2 adds
#: wall and a second peak-RSS window without touching a single thing this arm
#: asserts. The births that make ``alive > 0`` happen in iteration 1 too.
FSTAT_ITERATIONS = 1

#: repo root: the child is started as ``python -m tests.test_multirank_gb_smoke``
#: with this as its cwd, so ``tests`` imports from the worktree under test
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: the ``lisatools`` package THIS module's worktree owns. Derived from the test
#: file's own location, never from an env var, because it is exactly the env
#: that can be wrong (see :func:`_worktree_import_problem`).
SRC_ROOT = os.path.join(REPO_ROOT, "src")

#: prefix the child prints its identity/measurement lines with; the parent
#: echoes exactly those lines into the test log (the child's full log lives in
#: the tmpdir and is dumped only when the arm fails)
MARKER = "[gbsmoke-arm]"

#: two compute ranks -> a 2-walker block each. ``NWALKERS = 1`` instead puts
#: the layout in ONE-WALKER REPLICA mode (``build_layout``: every compute rank
#: owns block (0, 1) and the GB move disperses the BANDS across the replicas),
#: which is what ``test_one_walker_two_replicas`` exercises.
NWALKERS = 4
ITERATIONS = 2
#: FakeWorld watchdog, and the per-arm subprocess timeout. Generous, but far
#: below the "walk away" hour: a deadlocked fan-out must fail the run, not hold
#: the laptop all night.
TIMEOUT_S = 1800.0
#: ``general.random_seed`` (eryn reseeds ``np.random`` from it in every
#: ``Move.__init__``) AND the seed this fixture sets before each world -- the run
#: draws its STARTING state (prior draws) in ``load_info``, which happens BEFORE
#: any move is constructed.
SEED = 4242

#: ONE in-band GB injection, GBGPU basis
#: ``[A, f0, fdot, fddot, phi0, iota, psi, lam, beta]``
#: (``injections.GB_INJECTION_PARAMS``' column order). ``f0 = 7.5 mHz`` sits
#: inside gb_no_fg's GB band [7.36, 7.78] mHz and ``A = 1e-21`` is loud enough at
#: the 3-day debug Tobs that the RJ search births leaves within the two
#: iterations -- the alive-source path was otherwise untested by real code
#: (whole-plan review, I2).
INJECTION = [[1e-21, 7.5e-3, 1e-16, 0.0, 1.2, 0.9, 1.0, 4.0, -0.6]]

#: seeded through ``os.environ.setdefault`` (an explicit value in the caller's
#: environment still wins, so the knobs stay tunable from a shell). The child
#: interpreters inherit the parent's copy AND re-apply this map, so a child
#: launched by hand behaves the same way.
SMOKE_ENV = {
    "USE_GPU": "0",
    "MAKE_DIAGNOSTIC_PLOTS": "0",
    # FakeWorld ranks are threads and the macOS GUI backend cannot draw off the
    # main thread. Best effort only: if matplotlib is already imported by the
    # time setUp runs, the setup heatmap still warns and skips -- harmless, and
    # the same warning appears in the noise smoke.
    "MPLBACKEND": "Agg",
    # MEMORY KNOB (the reason this test fits an 8 GB laptop). gb_no_fg's DATA
    # band is [6, 25] mHz while its GB band is [7.36, 7.78] mHz, so without the
    # clip every per-walker ACA slab carries ~45x the frequency range the GB
    # moves ever touch. 8 layers is comfortably above the 5 the chunked-het
    # gating needs. It is NOT the dominant term (one ``fit.build()`` costs
    # ~2.1 GB on its own), but it is the one knob this test owns.
    "DATA_BAND_LAYERS": "8",
    # the debug *preset* is armed by the ``debug=True`` kwarg below; this keeps
    # the debug INSTRUMENTATION (residual round-trip checks, band plots under
    # GB_DEBUG_DIR) off -- it is expensive and writes to the cwd
    "GB_DEBUG": "0",
    # NOT set here: ``GB_TEMPER_VERTICAL``. See the coverage note in the
    # module docstring -- arming it costs ~10% wall and still fires no swap
    # at this fixture size, so it buys the gate nothing. It stays tunable
    # from a shell (this map is applied with ``setdefault``) and the arms
    # report what the sweep did either way (``_VertCounter``).
}


class _VertCounter(logging.Handler):
    """Count vertical-swap proposals off the block-end ``[GB_VERT]`` census.

    The census is an INFO record on the ``lisatools`` logger, whose level
    ``globalfit.loginfo.init_logger`` sets to DEBUG during ``fit.build()``
    while leaving its managed console handler at WARNING -- so attaching this
    handler reads the line and adds no output. Counting records beats reading
    the run's log file: no path guessing, and it works whatever the run's
    verbosity knob does.
    """

    _PAT = re.compile(
        r"\[GB_VERT[^\]]*\].*\((\d+)/(\d+) rows had a partner.*"
        r"proposed (\d+) accepted (\d+)")

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.blocks = 0
        self.rows = 0
        self.paired = 0
        self.proposed = 0
        self.accepted = 0

    def emit(self, record):  # pragma: no cover - exercised only in the arms
        try:
            match = self._PAT.search(record.getMessage())
        except Exception:
            return
        if match is None:
            return
        self.blocks += 1
        self.paired += int(match.group(1))
        self.rows += int(match.group(2))
        self.proposed += int(match.group(3))
        self.accepted += int(match.group(4))


class _LogCapture(logging.Handler):
    """Every ``lisatools`` record's formatted message, for the test to grep.

    The one-walker arm's whole cross-replica claim is a LOG line -- the head's
    ``[GB_REPLICA <move>] residual hashes disagree after sync: ...`` warning
    (``gbspecialstretch.GBSpecialBase._replica_apply_sync``) -- so the arm has
    to read the records rather than the run's log FILE (no path guessing, and
    it works whatever the run's verbosity knob does; same trick as
    :class:`_VertCounter`). ``globalfit.loginfo.init_logger`` puts the
    ``lisatools`` logger at DEBUG during ``fit.build()`` and leaves its managed
    console handler at WARNING, so attaching this adds no output.

    ``logging.Handler.handle`` takes the handler's lock around ``emit``, which
    is what makes this safe with FakeWorld's one thread per rank.
    """

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines = []

    def emit(self, record):  # pragma: no cover - exercised only under RUN
        try:
            self.lines.append(record.getMessage())
        except Exception:
            pass

    def text(self):
        return "\n".join(self.lines)


class _FStatSpies:
    """What the F-stat arm observes that no array and no log line carries.

    Three spies, all of them SPIES and not stubs -- the real body still runs
    and what is recorded is taken around it:

    * ``ops`` -- ``ComputeService.handle``'s op census. Only a COMPUTE rank
      runs a ``ComputeService``; the head's own share of every fan-out command
      is a direct ``local_body`` call inside ``WalkerFanout.run``, so this
      counter is the worker's served-op count and nothing else. (``served``
      in the per-rank probe is the same loop's TOTAL; this is the breakdown.)
    * ``ctr_live`` -- was the head's holder-scored ``call_fstat`` still alive
      when ``_install_ctr_table`` ran? Spec decision 6 says the grids and the
      centre table must score the SAME replicated row, and that window is
      inside ``setup()``, between ``_run_fstat_fit`` and the ``finally`` --
      invisible to anything that looks at the move before or after.
    * ``after_setup`` -- and was it gone once ``setup()`` returned? Same
      reason, the other end of the window.

    ``epoch_dirs`` is bookkeeping: the grid the parent compares lives under
    the move's own ``_epoch_dir(0)``, which is the only place that path is
    spelled without re-deriving the stock variant's fit-dir defaults here.
    """

    def __init__(self):
        self.ops = collections.Counter()
        self.ctr_live = []       # (move name, scorer live?, holder live?)
        self.after_setup = []    # (move name, holder None?, call None?, comp clear?)
        self.epoch_dirs = []

    def released_after_setup(self):
        return all(h and c for _n, h, c, _x in self.after_setup)

    def comp_cleared_after_setup(self):
        return all(x for _n, _h, _c, x in self.after_setup)


@contextlib.contextmanager
def _fstat_spies():
    """Install :class:`_FStatSpies` for the duration of one world."""
    from lisatools.globalfit.communication.fanout import ComputeService
    from lisatools.globalfit.moves.gbspecialstretch import (
        GBSpecialRJFStatGridMove,
    )

    spies = _FStatSpies()
    real_handle = ComputeService.handle
    real_ctr = GBSpecialRJFStatGridMove._install_ctr_table
    real_setup = GBSpecialRJFStatGridMove.setup

    def handle(svc, cmd):
        try:
            spies.ops[str((cmd or {}).get("op"))] += 1
        except Exception:  # pragma: no cover - a census must never fail a run
            pass
        return real_handle(svc, cmd)

    def install_ctr(move, *args, **kwargs):
        spies.ctr_live.append((
            move.name,
            getattr(move, "_fstat_ref_call", None) is not None,
            getattr(move, "_fstat_ref_holder", None) is not None,
        ))
        return real_ctr(move, *args, **kwargs)

    def setup(move, *args, **kwargs):
        try:
            return real_setup(move, *args, **kwargs)
        finally:
            comp = getattr(move, "gb_wdm_comp", None)
            spies.after_setup.append((
                move.name,
                getattr(move, "_fstat_ref_holder", None) is None,
                getattr(move, "_fstat_ref_call", None) is None,
                getattr(comp, "_fstat", None) is None,
            ))
            spies.epoch_dirs.append(move._epoch_dir(0))

    ComputeService.handle = handle
    GBSpecialRJFStatGridMove._install_ctr_table = install_ctr
    GBSpecialRJFStatGridMove.setup = setup
    try:
        yield spies
    finally:
        ComputeService.handle = real_handle
        GBSpecialRJFStatGridMove._install_ctr_table = real_ctr
        GBSpecialRJFStatGridMove.setup = real_setup


def _worktree_import_problem():
    """``None`` when ``lisatools`` came from THIS worktree, else the message.

    The three parity arms compare an orchestrator against a legacy body, and
    that only means anything if both are the ones in the tree under test.
    Printing the path was not enough: this repo has a documented mechanism
    that silently defeats it -- the deving env installs lisaanalysistools
    editable through scikit-build-core, whose redirecting finder hard-maps
    every ``lisatools.*`` module to the MAIN working tree, and a meta-path
    finder beats ``sys.path``, so ``PYTHONPATH`` alone cannot shadow it. Run
    without ``.wtenv/wt_run.sh`` (which exports ``LAT_WORKTREE_SRC`` and the
    ``sitecustomize.py`` that undoes the redirect) and both the parent and
    every child import the main checkout, compare it against itself and
    report GREEN for a tree that need not contain the change at all.
    """
    import lisatools

    got = os.path.realpath(lisatools.__file__)
    root = os.path.realpath(SRC_ROOT)
    if got.startswith(root + os.sep):
        return None
    return (f"imported {got}, expected under {root} -- run this module through "
            "`.wtenv/wt_run.sh $PWD/src <log> python -m unittest ...` so the "
            "worktree's lisatools wins over the editable install's redirecting "
            "finder; the arms would otherwise compare the MAIN checkout "
            "against itself")


def _rss_gb(who=resource.RUSAGE_SELF):
    ru = resource.getrusage(who).ru_maxrss
    return ru / (1024.0 ** 3) if ru > 1e7 else ru / (1024.0 ** 2)  # macOS bytes / linux KB


def _reclaim():
    """Drop one finished fit's resident footprint before building the next.

    A production process builds ONE fit, so nothing evicts
    ``GBSpecialBase._shared_buffer_caches`` -- a CLASS-level staged-buffer cache
    keyed by ``id(computation object)``. The two-rank scenario builds one fit per
    rank thread in THIS process, and without this the dead fits' buffers stay
    resident and the run is SIGKILLed on an 8 GB laptop -- measured. (The parity
    arms each build their one fit in a child interpreter that then exits, which
    is the only complete way to give the memory back.)
    """
    try:
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        GBSpecialBase._shared_buffer_caches.clear()
        GBSpecialBase._branch_propose_counts.clear()
    except Exception:  # pragma: no cover - never let cleanup fail a test
        pass
    gc.collect()


def _fstat_release_state(moves):
    """``{move name: (holder gone?, scorer gone?, comp stash cleared?)}``.

    ``gb_fstat_release`` has to free all THREE. The comp stash is the one that
    matters and the one a naive check misses: ``build_sighet_call_fstat``
    allocates the bucketed reference blocks onto ``gb_wdm_comp._fstat`` and
    only then takes a second reference on the closure, so dropping
    ``_fstat_ref_call`` alone returns one of two references and frees nothing
    (whole-branch review I-1, fixed by ``_fstat_clear_comp_references``).

    De-duplicated by ``id``: ``ComputeService.registry`` keys every move under
    BOTH ``(stage, name)`` and its bare name.
    """
    from lisatools.globalfit.moves.gbspecialstretch import (
        GBSpecialRJFStatGridMove,
    )

    out, seen = {}, set()
    for move in moves:
        if not isinstance(move, GBSpecialRJFStatGridMove) or id(move) in seen:
            continue
        seen.add(id(move))
        comp = getattr(move, "gb_wdm_comp", None)
        out[move.name] = (
            getattr(move, "_fstat_ref_holder", None) is None,
            getattr(move, "_fstat_ref_call", None) is None,
            getattr(comp, "_fstat", None) is None,
        )
    return out


def _build_fit(store_dir, inject, nwalkers=NWALKERS, iterations=ITERATIONS):
    """The ONE build recipe both the in-process and the child path use."""
    from lisatools.globalfit.stock import erebor

    fit = erebor.gb_no_fg(
        debug=True,  # 3-day Tobs, tiny chunked-het grids (sizes only)
        nwalkers=nwalkers, ntemps=2, data_mode="synthetic",
        file_store_dir=store_dir, make_diagnostic_plots=False,
    )
    fit.general.num_iterations = iterations
    fit.general.random_seed = SEED
    if inject:
        fit.general.gb_injection_params = INJECTION
    return fit


def _world_probe(size, store_dir, inject, nwalkers=NWALKERS,
                 iterations=ITERATIONS):
    """Run ``size`` ranks over the fake world; return ``{rank: probe dict}``.

    Module level on purpose: the unittest path and the ``--arm`` child path must
    run byte-identical code (same seed, same build, same iteration count), so
    there is exactly one copy of it.

    ``nwalkers=1`` with ``size >= 2`` is ONE-WALKER REPLICA mode (the layout
    gives every compute rank block ``(0, 1)``); the probe is otherwise the same.
    """
    from lisatools.globalfit.communication.fakecomm import FakeWorld
    from lisatools.globalfit.communication.ranks import RankRole, prepare_rank
    from lisatools.globalfit.run import GlobalFit

    def fn(rank, comm):
        fit = _build_fit(store_dir, inject, nwalkers, iterations)
        layout = prepare_rank(fit, comm)
        fit.build()
        gf = GlobalFit(fit, comm)
        gf.run_global_fit()
        role = layout.role_of(rank)
        if role is RankRole.SAVER:
            # a dedicated saver (size >= 3) never builds an ACA: it opens the
            # HDF backend and parks in the async save loop
            return {"role": role.value}
        out = {"role": role.value, "acs_rows": int(gf.acs.acs_total_entries)}
        if hasattr(gf, "compute_service"):
            out["served"] = gf.compute_service_served
            # ADDITIVE, and read on THIS rank at the end of its serve loop:
            # the F-stat release state of every grid move the rank owns. It
            # cannot be probed from the head (FakeWorld ranks are threads, but
            # under MPI these objects live in another process) and it cannot be
            # probed later (the ranks' fits are dropped with the world), so the
            # per-rank probe is the only place it exists. Nothing else reads
            # these keys, so the other scenarios are untouched.
            out["fstat_released"] = _fstat_release_state(
                getattr(gf.compute_service, "registry", {}).values())
            return out
        # ``run_global_fit`` throws away ``run_mcmc``'s return value, so
        # ``gf.state`` is still the STARTING state -- probing it would make every
        # assertion below vacuous. eryn keeps the last state for its
        # ``initial_state=None`` resume path; that in-memory object is exactly
        # what the moves produced (``get_last_sample()`` would round-trip it
        # through the HDF store instead).
        final = getattr(gf.sampler, "_previous_state", None)
        if final is None:  # pragma: no cover - eryn API fallback
            final = gf.sampler.get_last_sample()
        sub = final.sub_states["gb"]
        # the state OBJECT as well as the array copies: FakeWorld ranks are
        # threads, so nothing is pickled and the replica arm can assert on
        # ``sub_states``/``branches`` directly (the brief's contract)
        out["state"] = final
        out["log_like"] = np.array(final.log_like[0], copy=True)
        out["coords"] = np.array(final.branches["gb"].coords, copy=True)
        out["inds"] = np.array(final.branches["gb"].inds, copy=True)
        out["band_temps"] = np.array(sub.band_info["band_temps"], copy=True)
        out["band_num_binaries"] = np.array(sub.band_info["band_num_binaries"], copy=True)
        return out

    # one shared global stream per world (FakeWorld ranks are threads)
    np.random.seed(SEED)
    return FakeWorld(size, timeout=TIMEOUT_S).run(fn)


def _parity_signature(actual, desired, alive):
    """One line per compared array: how much differs, and WHERE.

    A bare ``assert_array_equal`` on ``coords`` says "3510 of 7200 elements"
    and nothing else; the split that matters is alive leaves (real model
    content) vs dead slots (rejected-birth fill eryn ignores), because the two
    have completely different meanings for a port defect.
    """
    lines = []
    for key in PARITY_KEYS:
        x, y = np.asarray(actual[key]), np.asarray(desired[key])
        bad = int((x != y).sum())
        note = ""
        if bad and key == "coords" and x.shape[:-1] == alive.shape:
            leaf = (x != y).any(axis=-1)
            note = (f" -> {int((leaf & alive).sum())} of {int(alive.sum())} ALIVE leaves, "
                    f"{int((leaf & ~alive).sum())} of {int((~alive).sum())} dead")
        if bad and x.dtype.kind == "f":
            note += f" max|delta|={np.abs(x - y).max():.3e}"
        lines.append(f"      {key}: {bad}/{x.size} elements differ{note}")
    return "\n".join(lines)


def _arm_main(args):
    """``python -m tests.test_multirank_gb_smoke --arm ...``: ONE arm, ONE fit.

    Writes ``PARITY_KEYS`` to ``--out`` and prints its interpreter identity and
    peak RSS on ``MARKER`` lines the parent echoes.
    """
    for key, value in SMOKE_ENV.items():
        os.environ.setdefault(key, value)
    os.environ["GB_PROPOSE_ORCHESTRATE"] = args.orchestrate

    import lisatools

    problem = _worktree_import_problem()
    if problem is not None:
        # the parent fails the arm on any non-zero return code and dumps this
        # child's log tail, so the reason lands in the test output
        raise SystemExit(f"{MARKER} child {args.arm}: {problem}")
    print(f"{MARKER} child {args.arm}: lisatools={lisatools.__file__} "
          f"orchestrate={args.orchestrate} inject={args.inject}", flush=True)
    counter = _VertCounter()
    logging.getLogger("lisatools").addHandler(counter)
    started = time.time()
    probe = _world_probe(1, os.path.join(args.store, args.arm), args.inject == "1")[0]
    probe["vert_proposed"] = np.int64(counter.proposed)
    probe["vert_blocks"] = np.int64(counter.blocks)
    np.savez(args.out, **{key: probe[key] for key in PARITY_KEYS + COVERAGE_KEYS})
    print(f"{MARKER} child {args.arm}: alive leaves={int(np.asarray(probe['inds']).sum())} "
          f"vert_swaps proposed={counter.proposed} accepted={counter.accepted} "
          f"(pairs {counter.paired}/{counter.rows} rows over {counter.blocks} block(s)) "
          f"wall={time.time() - started:.1f}s peak_rss={_rss_gb():.2f}GB", flush=True)


def _log_lines(text, needle):
    """Every ``lisatools`` record containing ``needle``, in order."""
    return [line for line in text.splitlines() if needle in line]


def _first_log_line(text, needle):
    """The first ``lisatools`` record containing ``needle`` (``""`` if none)."""
    hits = _log_lines(text, needle)
    return hits[0] if hits else ""


def _fstat_arm_main(args):
    """``--kind fstat``: ONE world of ``--size`` ranks, ONE fit per rank.

    Writes :data:`FSTAT_ARM_KEYS` to ``--out`` and leaves the epoch's real
    ``*_peaks_stacked.npz`` where the fit wrote it -- under ``--store``, which
    is the parent's tmpdir, so the parent loads both arms' grids from disk and
    compares them without either one passing through this npz.
    """
    for key, value in SMOKE_ENV.items():
        os.environ.setdefault(key, value)
    # disjoint from SMOKE_ENV by construction -- see the map's own note
    for key, value in FSTAT_SMOKE_ENV.items():
        os.environ.setdefault(key, value)
    os.environ["GB_PROPOSE_ORCHESTRATE"] = args.orchestrate

    import lisatools

    problem = _worktree_import_problem()
    if problem is not None:
        raise SystemExit(f"{MARKER} child {args.arm}: {problem}")
    size = int(args.size)
    print(f"{MARKER} child {args.arm}: lisatools={lisatools.__file__} "
          f"size={size} orchestrate={args.orchestrate} inject={args.inject} "
          f"iterations={FSTAT_ITERATIONS} "
          + " ".join(f"{k}={os.environ[k]}" for k in sorted(FSTAT_SMOKE_ENV)),
          flush=True)
    capture = _LogCapture()
    logging.getLogger("lisatools").addHandler(capture)
    started = time.time()
    with _fstat_spies() as spies:
        world = _world_probe(size, os.path.join(args.store, args.arm),
                             args.inject == "1",
                             iterations=FSTAT_ITERATIONS)
    log = capture.text()
    epoch_dir = spies.epoch_dirs[0] if spies.epoch_dirs else ""
    try:
        with open(os.path.join(epoch_dir, "DONE.json")) as handle:
            done = handle.read()
    except OSError:
        done = ""
    grid_path = ""
    if epoch_dir:
        from lisatools.sampling.fstat_gridfit import stacked_grid_path

        grid_path = stacked_grid_path(epoch_dir)
    # every COMPUTE rank's release state, folded to two counts (the npz holds
    # no dicts); the per-move detail is printed on the MARKER line below
    worker = {}
    for rank, probe in world.items():
        worker.update(probe.get("fstat_released", {}))
    obs = dict(
        epoch_line=_first_log_line(log, "F-stat grid fit epoch"),
        # TWO different [FSTAT_STAGEB] lines, and the needles must tell them
        # apart: ``group N/M over R rank(s): boxes [...]`` is the HEAD's
        # aggregate map, ``gG rR boxes [a, b) (n)`` is what ONE served body
        # actually swept. The first hit in this capture is a RANK line, so a
        # bare "[FSTAT_STAGEB]" needle silently reads the wrong one.
        stageb_line=_first_log_line(log, "[FSTAT_STAGEB] group "),
        # every rank's own line (the head's aggregate one comes along for the
        # ride -- ``_STAGEB_RANK_RE`` is what discriminates). Readable here
        # only because FakeWorld ranks are THREADS of this process and share
        # the logger; under MPI each of these lives in its own rank's log,
        # which is why the head's aggregate line exists at all.
        stageb_rank_lines="\n".join(_log_lines(log, "[FSTAT_STAGEB] g")),
        done_json=done,
        grid_path=grid_path,
        epoch_dir=epoch_dir,
        served_ref_row=np.int64(spies.ops["gb_fstat_ref_row"]),
        served_stage_b=np.int64(spies.ops["gb_fstat_stage_b"]),
        served_release=np.int64(spies.ops["gb_fstat_release"]),
        served_total=np.int64(sum(spies.ops.values())),
        worker_moves=np.int64(len(worker)),
        worker_released=np.int64(sum(1 for h, c, _x in worker.values() if h and c)),
        worker_comp_cleared=np.int64(sum(1 for _h, _c, x in worker.values() if x)),
        head_ctr_live=np.int64(sum(1 for _n, live, _h in spies.ctr_live if live)),
        head_setups=np.int64(len(spies.after_setup)),
        head_released=np.int64(spies.released_after_setup()),
        head_comp_cleared=np.int64(spies.comp_cleared_after_setup()),
        alive=np.int64(np.asarray(world[0]["inds"]).sum()),
    )
    np.savez(args.out, **obs)
    print(f"{MARKER} child {args.arm}: ops={dict(spies.ops)} "
          f"worker_released={worker} ctr_live={spies.ctr_live} "
          f"after_setup={spies.after_setup}", flush=True)
    print(f"{MARKER} child {args.arm}: epoch_line={obs['epoch_line']!r}",
          flush=True)
    print(f"{MARKER} child {args.arm}: stageb_line={obs['stageb_line']!r}",
          flush=True)
    print(f"{MARKER} child {args.arm}: DONE.json={done!r} alive={int(obs['alive'])} "
          f"wall={time.time() - started:.1f}s peak_rss={_rss_gb():.2f}GB",
          flush=True)


@unittest.skipUnless(RUN, "set RUN_GF_GB_SMOKE=1 to run the multi-rank GB smoke")
class MultiRankGBSmokeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # BEFORE anything is built or spawned: a run that is importing the
        # wrong tree must fail here, not produce a green comparison of the
        # main checkout against itself (the children inherit this env)
        problem = _worktree_import_problem()
        if problem is not None:
            raise AssertionError(f"tests.test_multirank_gb_smoke parent {problem}")

    def setUp(self):
        self._env0 = dict(os.environ)
        for key, value in SMOKE_ENV.items():
            os.environ.setdefault(key, value)
        self.tmpdir = tempfile.mkdtemp(prefix="gf_multirank_gb_")
        # the per-branch setup logs ignore file_store_dir and land in the
        # process's cwd; remember whether those directories were already there
        # so tearDown only removes ones THIS test created. Keyed on REPO_ROOT,
        # not ``os.getcwd()``: the arm children are spawned with
        # ``cwd=REPO_ROOT``, so that is where their strays land however the
        # parent was launched.
        self._strays = []
        for name in ("gf_output_gb_no_fg", "gf_output"):
            path = os.path.join(REPO_ROOT, name)
            self._strays.append((path, os.path.isdir(path)))

    def tearDown(self):
        _reclaim()
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        for path, existed in self._strays:
            if not existed:
                shutil.rmtree(path, ignore_errors=True)
        # the stock variants seed env knobs with setdefault at construction
        # (the GB_DEBUG preset); do not leak them into the next test
        os.environ.clear()
        os.environ.update(self._env0)
        self.assertLess(_rss_gb(), RSS_BUDGET_GB,
                        f"GB smoke exceeded the {RSS_BUDGET_GB} GB budget")

    def _run_world(self, size, env=None, subdir=None, inject=False, nwalkers=NWALKERS):
        """In-process world. ``{rank: probe dict}`` plus two string keys.

        ``out["log"]`` is every ``lisatools`` log message the world emitted and
        ``out["state"]`` is the head's final eryn state object (``None`` if the
        head produced none). Integer keys are the per-rank probes, exactly as
        before -- the string keys are additive, so the 4-walker scenarios are
        untouched.
        """
        store = subdir if subdir is not None else f"n{size}w{nwalkers}"
        # set OUTSIDE the rank threads: FakeWorld ranks are threads of one
        # process and share os.environ, so a per-rank write would race
        saved = {k: os.environ.get(k) for k in (env or {})}
        os.environ.update(env or {})
        capture = _LogCapture()
        logging.getLogger("lisatools").addHandler(capture)
        started = time.time()
        try:
            out = _world_probe(size, os.path.join(self.tmpdir, store), inject, nwalkers)
        finally:
            logging.getLogger("lisatools").removeHandler(capture)
            _reclaim()
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        print(f"{MARKER} world size={size} nwalkers={nwalkers} inject={inject}: "
              f"wall={time.time() - started:.1f}s peak_rss={_rss_gb():.2f}GB "
              f"(budget {RSS_BUDGET_GB} GB / {TIMEOUT_S:.0f} s)", flush=True)
        out["log"] = capture.text()
        out["state"] = out.get(0, {}).get("state")
        return out

    def _run_arm_subprocess(self, subdir, orchestrate, inject, size=1,
                            kind="parity", keys=None):
        """One arm in a FRESH interpreter; returns the keys it wrote.

        The parent builds NO fit here -- each arm's ~3 GB lives and dies in its
        own child, and (the point of the exercise) every arm is the FIRST
        ``fit.build()`` of its process, so they share the module-level
        ``np.random`` stream position (module docstring).

        ``size``/``kind`` select the child body: the default is the
        single-rank ``--kind parity`` probe, ``size=2, kind="fstat"`` is the
        parallel F-stat epoch arm.
        """
        out_npz = os.path.join(self.tmpdir, f"{subdir}.npz")
        log_path = os.path.join(self.tmpdir, f"{subdir}.log")
        flag = "1" if orchestrate else "0"
        env = os.environ.copy()
        env["GB_PROPOSE_ORCHESTRATE"] = flag
        cmd = [
            sys.executable, "-m", "tests.test_multirank_gb_smoke",
            "--arm", subdir, "--orchestrate", flag, "--inject", "1" if inject else "0",
            "--kind", kind, "--size", str(int(size)),
            "--out", out_npz, "--store", self.tmpdir,
        ]
        started = time.time()
        timed_out = False
        with open(log_path, "w") as handle:
            try:
                proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                      env=env, cwd=REPO_ROOT, check=False,
                                      timeout=TIMEOUT_S)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, -1
        with open(log_path) as handle:
            log = handle.read()
        for line in log.splitlines():
            if MARKER in line:
                print(line, flush=True)
        # ``ru_maxrss`` over RUSAGE_CHILDREN is the max over ALL reaped
        # children, so it never decreases: this is the running high-water mark
        # of the arms so far, NOT this arm's own peak. The per-arm truth is the
        # child's own ``peak_rss=`` line, echoed just above.
        print(f"{MARKER} parent {subdir}: rc={returncode} wall={time.time() - started:.1f}s "
              f"children_peak_rss_max={_rss_gb(resource.RUSAGE_CHILDREN):.2f}GB", flush=True)
        if timed_out or returncode != 0:
            # the child ran with stderr merged into this log, so the tail
            # carries its traceback / SystemExit message verbatim
            tail = "\n".join(log.splitlines()[-40:])
            self.fail(f"{kind} arm {subdir!r} "
                      + ("TIMED OUT" if timed_out else f"failed (rc={returncode})")
                      + f"; child log tail (stdout+stderr):\n{tail}")
        with np.load(out_npz) as data:
            want = PARITY_KEYS + COVERAGE_KEYS if keys is None else keys
            return {key: data[key] for key in want}

    def test_two_compute_ranks_run_the_gb_moves(self):
        out = self._run_world(2, inject=True)
        self.assertEqual((out[0]["role"], out[1]["role"]), ("head", "compute"))
        self.assertEqual((out[0]["acs_rows"], out[1]["acs_rows"]), (2, 2))
        # FLOOR, not the exact count: ping + the three commands of one GB
        # propose. A GB move can still take the whole-ensemble early return
        # (``rj_replace`` on a zero-leaf model) before issuing any command, so
        # the per-iteration command count is configuration-dependent.
        self.assertGreaterEqual(out[1]["served"], 1 + 3)
        self.assertTrue(np.all(np.isfinite(out[0]["log_like"])))
        self.assertEqual(out[0]["log_like"].shape, (NWALKERS,))
        # (num_bands, ntemps) ladder: betas non-increasing with temperature
        self.assertTrue(np.all(np.diff(out[0]["band_temps"], axis=-1) <= 0))
        # the injected source is found: the ALIVE-source path ran for real
        # (an empty model exercises only the neutral/early-return branches)
        inds = out[0]["inds"]
        self.assertGreater(int(inds.sum()), 0, "no GB leaf survived the run")
        # and BOTH walker blocks carry leaves on the cold chain -- the merge
        # writes each rank's block back into the head's full state, so a
        # block-shaped merge bug shows here and nowhere else
        half = NWALKERS // 2
        self.assertTrue(inds[0, :half].any(), "head block has no cold leaf")
        self.assertTrue(inds[0, half:].any(), "worker block has no cold leaf")

    def test_one_walker_two_replicas(self):
        """1 walker on 2 compute ranks (replica mode): runs, replicas agree.

        The first end-to-end exercise of the one-walker replica path: the
        layout hands BOTH compute ranks block (0, 1), the GB move disperses
        the bands between the two replicas, reconciles the per-unit residual
        deltas, merges by physical source and rebuilds every replica's
        residual from the merged branch in the fourth command (``gb_sync``).

        The claims, in order of what a defect would break first:

        * the world does not RAISE -- ``merge_owned_sources`` throws a
          ``RuntimeError`` naming the cell/rank when two replicas claim one
          source or a rank's block overflows ``nleaves_max``, and the
          orchestrator would surface it here;
        * ``gb_sync`` REALLY RAN, and its residual hashes AGREE. Both halves
          are needed: the fourth command is SKIPPED whenever either block is
          neutral, so "no disagreement was logged" alone is equally
          consistent with "the command never fired". The spy below counts the
          head's ``_replica_apply_sync`` calls and inspects the hash map it
          returns; the log grep the brief asks for is kept beside it as the
          check on the warning TEXT itself (a warning, not an exception, so
          nothing else would surface it);
        * the band ladder is finite (a NaN band temperature is how a
          half-updated ``band_info`` shows up);
        * the injected source SURVIVES -- without an alive leaf the run
          exercises only the neutral/early-return branches and the merge
          never runs at all.
        """
        if not RUN:
            self.skipTest("set RUN_GF_GB_SMOKE=1")
        from unittest import mock

        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        # Spy, not a stub: the real method still runs and its return value
        # (the ``{rank: residual_hash}`` map) is what is recorded. Only the
        # HEAD thread ever calls it, and ``list.append`` is atomic anyway.
        synced = []
        _real_apply_sync = GBSpecialBase._replica_apply_sync

        def _spy(move_self, replies_s, layout, log_like_final, band_counts):
            hashes = _real_apply_sync(
                move_self, replies_s, layout, log_like_final, band_counts)
            synced.append((move_self.name, hashes))
            return hashes

        # size 2, nwalkers 1: resolve_roles aliases the saver onto the head
        # below size 3, so both ranks compute -> n_compute=2 -> 2 replicas,
        # and only TWO fits are built in this process (a third would not fit
        # the 5 GB budget).
        with mock.patch.object(GBSpecialBase, "_replica_apply_sync", _spy):
            out = self._run_world(2, inject=True, nwalkers=1)
        self.assertEqual((out[0]["role"], out[1]["role"]), ("head", "compute"))
        for line in out["log"].splitlines():
            if "[GB_REPLICA" in line:
                print(f"{MARKER} {line}", flush=True)
        print(f"{MARKER} gb_sync rounds={len(synced)} "
              f"served_by_rank1={out[1].get('served')}", flush=True)
        self.assertTrue(
            synced,
            "gb_sync never ran: every propose had a neutral block, so this arm "
            "covers neither the fourth command nor the residual-hash agreement "
            "(the other assertions below would pass vacuously)")
        for name, hashes in synced:
            # BOTH replicas answered (a one-entry map would compare a hash
            # with itself and agree by construction)
            self.assertEqual(
                sorted(hashes), [0, 1],
                f"{name}: gb_sync was answered by {sorted(hashes)}, not both "
                "compute ranks")
            self.assertEqual(
                len(set(hashes.values())), 1,
                f"{name}: replicas rebuilt DIFFERENT residuals from the merged "
                f"branch: {hashes}")
        self.assertNotIn("residual hashes disagree", out["log"])
        state = out["state"]
        self.assertIsNotNone(state, "the head returned no final state")
        self.assertTrue(
            np.all(np.isfinite(state.sub_states["gb"].band_info["band_temps"])))
        # the injection survives
        self.assertGreaterEqual(int(state.branches["gb"].inds[0].sum()), 1)

    #: ``rj_fstat_pe: F-stat grid fit epoch 0 starting (walker_ref=0 GLOBAL on
    #: rank 0 row 0, lnL=..., cold-walker lnL spread=..., n_compute=2, cache
    #: ...)`` -- ``_fstat_epoch_line``'s audit line.
    _EPOCH_RE = re.compile(
        r"F-stat grid fit epoch (?P<epoch>\d+) starting "
        r"\(walker_ref=(?P<walker>\d+) GLOBAL on rank (?P<owner>\d+) "
        r"row (?P<row>\d+),.*?n_compute=(?P<ncomp>\d+)")
    #: ``[FSTAT_STAGEB] group 1/1 over 2 rank(s): boxes [2, 1] | wall ...`` --
    #: the HEAD's aggregate map, written after the partials are assembled.
    _STAGEB_RE = re.compile(
        r"\[FSTAT_STAGEB\] group (?P<gi>\d+)/(?P<ng>\d+) over "
        r"(?P<nranks>\d+) rank\(s\): boxes \[(?P<boxes>[^\]]*)\]")
    #: ``[FSTAT_STAGEB] g0 r1 boxes [2, 3) (1) in 2.3s`` -- what ONE served
    #: body sweeps, logged inside ``_gb_serve_fstat_stage_b`` on every rank
    #: (the head runs the same body locally for its own share).
    _STAGEB_RANK_RE = re.compile(
        r"\[FSTAT_STAGEB\] g(?P<gi>\d+) r(?P<ri>\d+) boxes "
        r"\[(?P<a>\d+), (?P<b>\d+)\) \((?P<rows>\d+)\)")

    @unittest.skipUnless(
        RUN_FSTAT,
        "set RUN_GF_FSTAT_SMOKE=1 BESIDE RUN_GF_GB_SMOKE=1; it adds two more "
        "child interpreters (~4 min) and nothing it asserts overlaps the other "
        "scenarios")
    def test_parallel_fstat_epoch_fit_matches_the_one_rank_fit(self):
        """The REAL epoch fit at two compute ranks == the serial one.

        The one thing every other F-stat arm stands in for: a real
        ``BandSorter``, a real sig-het scorer, a real ``_gb_free_residual``
        window and a real ``setup()``, driven by the stock ``rj_fstat_pe``
        move of the gb_no_fg debug preset. See the module docstring for the
        six claims and for why the grid is shrunk the way it is.
        """
        one = self._run_arm_subprocess("fstat1", orchestrate=False, inject=True,
                                       size=1, kind="fstat",
                                       keys=FSTAT_ARM_KEYS)
        two = self._run_arm_subprocess("fstat2", orchestrate=False, inject=True,
                                       size=2, kind="fstat",
                                       keys=FSTAT_ARM_KEYS)

        def _s(arm, key):
            return str(arm[key])

        # -- 0. both arms really fitted, and the fixture is not vacuous ------
        for name, arm, n_compute in (("1-rank", one, 1), ("2-rank", two, 2)):
            match = self._EPOCH_RE.search(_s(arm, "epoch_line"))
            self.assertIsNotNone(
                match,
                f"{name} arm: no F-stat epoch line in the head's log -- the fit "
                f"never ran, so nothing below means anything. Line was "
                f"{_s(arm, 'epoch_line')!r}")
            self.assertEqual(
                int(match.group("ncomp")), n_compute,
                f"{name} arm: the epoch line reports n_compute="
                f"{match.group('ncomp')}")
            done = json.loads(_s(arm, "done_json"))
            self.assertTrue(done["fitted_here"],
                            f"{name} arm: DONE.json says the grid was loaded, "
                            "not fitted, by this process")
            # claim 1 / claim 4: the manifest and the log line name the SAME
            # global reference walker. A manifest agreeing with a locally
            # derived argmax would be equally green at one rank, which is why
            # the 2-rank arm's owner rank is asserted separately below.
            self.assertEqual(done["walker_ref"], int(match.group("walker")),
                             f"{name} arm: DONE.json walker_ref disagrees with "
                             "the epoch line")
            self.assertEqual(int(done["n_compute"]), n_compute,
                             f"{name} arm: DONE.json n_compute")
            self.assertGreaterEqual(
                int(done["n_peaks"]), 2,
                f"{name} arm: the fit found {done['n_peaks']} peak(s). At one "
                "box split_box_range hands the second rank an EMPTY range and "
                "the arm proves nothing about the worker; lower "
                "FSTAT_PEAK_MIN_SNR or widen the band until stage B has boxes "
                "to share.")
            self.assertGreater(int(arm["alive"]), 0,
                               f"{name} arm: no GB leaf survived the run")

        # -- 1. the GLOBAL reference, and who owns it ------------------------
        match2 = self._EPOCH_RE.search(_s(two, "epoch_line"))
        # Asserted as the BLOCK ARITHMETIC, not as "the head": ``owner_of`` is
        # ``compute_ranks[w // block]`` and the global walker index is not a
        # row index on any rank but its owner -- which is the whole reason the
        # row is replicated. At 4 walkers over 2 ranks the blocks are 2 wide.
        block = NWALKERS // 2
        w_global = int(match2.group("walker"))
        self.assertEqual(
            (int(match2.group("owner")), int(match2.group("row"))),
            (w_global // block, w_global % block),
            f"2-rank arm: the epoch line places walker {w_global} on rank "
            f"{match2.group('owner')} row {match2.group('row')}, which is not "
            f"where a {block}-walker block layout puts it")

        # -- 2. the worker served all three ops ------------------------------
        self.assertEqual(
            (int(two["served_ref_row"]), int(two["served_release"])), (1, 1),
            "2-rank arm: the worker served "
            f"{int(two['served_ref_row'])} gb_fstat_ref_row and "
            f"{int(two['served_release'])} gb_fstat_release command(s), "
            "expected exactly one of each for a single-epoch fit")
        self.assertGreaterEqual(
            int(two["served_stage_b"]), 1,
            "2-rank arm: the worker served no gb_fstat_stage_b -- stage B did "
            "not fan out")
        # and the one-rank arm issued NONE of them: n_compute == 1 is the
        # byte-identity path, where there is no ComputeService at all.
        self.assertEqual(int(one["served_total"]), 0,
                         "1-rank arm: a command was served over the wire; the "
                         "serial path must issue none")

        # -- 3. both ranks actually swept boxes ------------------------------
        stageb = self._STAGEB_RE.search(_s(two, "stageb_line"))
        self.assertIsNotNone(
            stageb,
            "2-rank arm: no [FSTAT_STAGEB] line -- the parallel stage-B branch "
            f"was never taken. Line was {_s(two, 'stageb_line')!r}")
        self.assertEqual(int(stageb.group("nranks")), 2)
        boxes = [int(b) for b in stageb.group("boxes").split(",") if b.strip()]
        self.assertEqual(len(boxes), 2, f"stage-B box map {boxes}")
        self.assertTrue(
            all(boxes),
            f"2-rank arm: stage-B box map {boxes} gives a rank NOTHING to "
            "sweep; that rank's scorer is then never exercised and the "
            "bit-identity below would hold for a worker that scores garbage")
        # and what each rank's OWN served body reported it swept -- the map
        # above is what the head ASKED for; these are the answers. Both are
        # needed: a rank that returned a correctly shaped zero-row partial for
        # a non-empty range is caught here and nowhere else.
        swept = {}
        for line in _s(two, "stageb_rank_lines").splitlines():
            hit = self._STAGEB_RANK_RE.search(line)
            if hit is not None:
                swept[int(hit.group("ri"))] = int(hit.group("rows"))
        self.assertEqual(
            sorted(swept), [0, 1],
            f"2-rank arm: stage-B was answered by rank indices {sorted(swept)}, "
            "not both compute ranks")
        self.assertTrue(
            all(n >= 1 for n in swept.values()),
            f"2-rank arm: per-rank box rows {swept} -- a rank swept nothing")
        self.assertEqual(sum(swept.values()), sum(boxes),
                         f"2-rank arm: the ranks swept {swept} box rows but the "
                         f"head's map asked for {boxes}")
        # the serial arm writes no [FSTAT_STAGEB] line at all (the runner
        # REFUSES to be built at one compute rank) -- assert that, or a
        # regression that installed a sweep_runner there would go unseen
        self.assertEqual((_s(one, "stageb_line"), _s(one, "stageb_rank_lines")),
                         ("", ""),
                         "1-rank arm: a parallel stage-B runner was installed "
                         "at n_compute == 1, which renames the checkpoint and "
                         "round-trips the golden-gated serial sweep via disk")

        # -- 4. THE BIT-IDENTITY ---------------------------------------------
        with np.load(_s(one, "grid_path"), allow_pickle=False) as a, \
                np.load(_s(two, "grid_path"), allow_pickle=False) as b:
            self.assertEqual(
                sorted(a.files), sorted(b.files),
                "the 1-rank and 2-rank stage-B npz files carry different keys")
            for key in sorted(a.files):
                with self.subTest(key=key):
                    np.testing.assert_array_equal(
                        b[key], a[key],
                        err_msg=f"the assembled stage-B grid differs in {key!r} "
                                "between the 2-rank and the 1-rank fit")

        # -- 5. the release, both sides of the wire --------------------------
        self.assertGreaterEqual(
            int(two["worker_moves"]), 1,
            "2-rank arm: the worker holds no GBSpecialRJFStatGridMove, so the "
            "release assertions below would pass over an empty set")
        self.assertEqual(int(two["worker_released"]), int(two["worker_moves"]),
                         "2-rank arm: a worker kept its reference row / scorer "
                         "after gb_fstat_release")
        self.assertEqual(
            int(two["worker_comp_cleared"]), int(two["worker_moves"]),
            "2-rank arm: a worker's gb_wdm_comp still holds the sig-het F-stat "
            "reference blocks -- dropping _fstat_ref_call returns one of TWO "
            "strong references and frees nothing (whole-branch review I-1)")
        for name, arm in (("1-rank", one), ("2-rank", two)):
            self.assertGreaterEqual(
                int(arm["head_ctr_live"]), 1,
                f"{name} arm: _install_ctr_table never ran with a live "
                "holder-scored scorer, so the centre table did not score the "
                "grids' own replicated row (spec decision 6)")
            self.assertTrue(int(arm["head_released"]),
                            f"{name} arm: the head's reference row survived "
                            "setup()'s finally")
            self.assertTrue(int(arm["head_comp_cleared"]),
                            f"{name} arm: the head's sig-het F-stat reference "
                            "blocks survived setup()'s finally")

    def test_orchestrator_at_one_rank_matches_the_legacy_body(self):
        # WITH the injection: every arm is a fresh interpreter, so all three see
        # the identical module-level ``np.random`` stream position and the
        # fixture reproduces itself with alive leaves (module docstring).
        legacy = self._run_arm_subprocess("legacy", orchestrate=False, inject=True)
        if CONTROL:
            # paired negative control FIRST: a second legacy run, same seed,
            # fresh interpreter. Without it an invariance claim proves nothing --
            # it is what separates "the orchestrator diverges" from "this fit
            # does not reproduce", so it is asserted BEFORE the orchestrator
            # comparison rather than after it.
            ctl = self._run_arm_subprocess("control", orchestrate=False, inject=True)
            signature = _parity_signature(ctl, legacy, legacy["inds"])
            # a PLAIN loop, not subTest: a red control must SHORT-CIRCUIT, or
            # the ~60 s orchestrator arm still runs and its (meaningless)
            # comparison is reported beside the control's failure as if the two
            # were independent findings
            for key in PARITY_KEYS:
                if not np.array_equal(ctl[key], legacy[key]):
                    self.fail(
                        f"CONTROL legacy-vs-legacy differs in {key}: the fixture is "
                        "non-reproducible here, so the orchestrator comparison would "
                        f"prove nothing (not run).\n    signature:\n{signature}")
        orch = self._run_arm_subprocess("orch", orchestrate=True, inject=True)
        # the gate only means something if the run really birthed sources: an
        # empty model never reaches the block merge or the write-back
        self.assertGreater(int(legacy["inds"].sum()), 0,
                           "no GB leaf survived the legacy arm: the parity gate would cover "
                           "only the neutral/early-return branches")
        # NOT asserted: a fired vertical swap. ``_temper_rng``'s draws stay
        # outside this gate at laptop scale -- see the coverage note in the
        # module docstring; the arms print what the sweep did.
        # every key is compared (subTest) rather than stopping at the first:
        # which arrays survive is the whole diagnosis -- identical ``inds`` +
        # ``band_num_binaries`` with differing ``coords`` means "same decisions,
        # different draws", and the reverse would mean a real merge defect.
        signature = _parity_signature(orch, legacy, legacy["inds"])
        for key in PARITY_KEYS:
            with self.subTest(arm="orch", key=key):
                np.testing.assert_array_equal(
                    orch[key], legacy[key],
                    err_msg=f"orchestrator vs legacy differs in {key}\n"
                            f"    signature:\n{signature}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ONE single-rank parity arm in this interpreter and save its probe.")
    parser.add_argument("--arm", default=None,
                        help="arm name; doubles as the file_store_dir subdirectory")
    parser.add_argument("--orchestrate", default="0", choices=("0", "1"))
    parser.add_argument("--inject", default="1", choices=("0", "1"))
    parser.add_argument("--kind", default="parity", choices=("parity", "fstat"),
                        help="parity: the single-rank propose probe; "
                             "fstat: the parallel F-stat epoch arm")
    parser.add_argument("--size", default="1",
                        help="world size (fstat arm: 1 = serial, 2 = split)")
    parser.add_argument("--out", default=None, help="npz path to write")
    parser.add_argument("--store", default=None, help="parent tmpdir holding the arm stores")
    _args, _rest = parser.parse_known_args()
    if _args.arm is not None:
        if _args.out is None or _args.store is None:
            parser.error("--arm requires --out and --store")
        (_fstat_arm_main if _args.kind == "fstat" else _arm_main)(_args)
    else:
        unittest.main()
