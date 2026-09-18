#!/usr/bin/env python
"""Plan and preflight a walker scale-up of a RUNNING global-fit store.

The motivation is efficiency, not wall time. GB scales sublinearly in
walkers (measured ``rows^0.65``), SOBBH is FLAT in rows (its kernel is one
block per binary, so 8 rows use ~6% of an H100), and psd/galfor are
walker-batched -- so 6x the walkers buys ~1.76x the posterior samples per
GPU-hour on the same four GPUs. Two correctness wins come along for free
at a block width of 2 or more, both of which are structurally unavailable
today at one walker per rank:

* the GB cross-walker tempering swap, which at ``B == 1`` is
  ``permutation(arange(1))`` -- the identity, doing literally nothing;
* the psd/galfor inner proposal, which flips from the failing eigen-axis
  path to ``stretch`` once a block holds three or more walkers.

**This script never mutates a run and never launches anything.** It reads
a store, checks that a proposed scale-up is safe, prints the arithmetic it
used, and emits the exact command sequence to run by hand. The clone
itself is done by ``rescale_store_walkers.py``, which already exists and
is tested; this is the planner that wraps it.

Usage::

    python scale_up.py check   <run_dir> --to 12
    python scale_up.py plan    <run_dir> <dst_dir> --to 24
    python scale_up.py compare <run_dir> --to 12 --to 24

The single most important thing it computes is the GB buffer saturation
(see :func:`gb_active_slots`): because the sub-band buffer is allocated at
``min(GB_N_SUBBANDS * n_gpus, ntemps * nwalkers * nbands)`` and the cap
ALREADY binds at one walker per rank, **GB-side memory is flat above a
block width of about 2.5**. That makes 12 walkers a free, exact probe of
24 walkers' worst-case memory at half the wall time, which is why
:func:`recommend_route` prefers two steps over one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import sys

# Measured per-branch wall-time scaling in the rank BLOCK width B. These are
# empirical, from the 6-month campaign, not theory:
#   gb/vgb  -- sublinear, exponent 0.65 (4w vs 10w arm; flat 3-month wall
#              across 77% leaf growth)
#   mbh/emri-- LINEAR: rows are evaluated one at a time around a
#              single-source generator (addremovemove.py "_call_one")
#   sobbh   -- FLAT in rows (one CUDA block per binary; 8 rows ~ 6% of an
#              H100, so more walkers per rank are free up to ~16)
#   noise   -- sublinear, walker-batched; small enough that the exponent
#              barely matters at an 11 s baseline
BRANCH_EXPONENT = {
    "gb": 0.65,
    "vgb": 0.65,
    "mbh_emri": 1.0,
    "sobbh": 0.0,
    "noise": 0.35,
}

# Baseline seconds per gb_search iteration at B == 1, from the submit
# script's own NWALKERS ruling.
BASELINE_SECONDS = {
    "gb": 260.0,
    "vgb": 30.0,
    "mbh_emri": 62.0,
    "sobbh": 0.0,
    "noise": 11.0,
}

# The block width at and above which PSDMove._resolve_inner_kind stops
# falling back to the eigen-axis proposal (psdmove.py: "eigen" if
# nwalkers_block < 3 else "stretch").
STRETCH_MIN_BLOCK = 3


class ScaleUpError(ValueError):
    """A refusal: the proposed scale-up is not safe as specified."""


# --------------------------------------------------------------------------
# rank layout
# --------------------------------------------------------------------------
def n_compute(ngpus: int, ranks_per_gpu: int = 1, gpus_per_rank: int = 1) -> int:
    """Compute-rank count for a GPU pool. Mirrors ``ranks.build_layout``.

    At most one of ``ranks_per_gpu`` / ``gpus_per_rank`` may exceed 1 --
    a rank owning several devices AND sharing each with other ranks is not
    a layout the engine builds.
    """
    if ranks_per_gpu > 1 and gpus_per_rank > 1:
        raise ScaleUpError(
            "ranks_per_gpu and gpus_per_rank cannot both exceed 1 "
            f"(got {ranks_per_gpu} and {gpus_per_rank})"
        )
    if ngpus < 1 or ranks_per_gpu < 1 or gpus_per_rank < 1:
        raise ScaleUpError("ngpus, ranks_per_gpu and gpus_per_rank must all be >= 1")
    total = ngpus * ranks_per_gpu
    if total % gpus_per_rank:
        raise ScaleUpError(
            f"{ngpus} GPUs x {ranks_per_gpu} ranks/GPU = {total} is not divisible "
            f"by gpus_per_rank={gpus_per_rank}"
        )
    return total // gpus_per_rank


def block_width(nwalkers: int, ncomp: int) -> int:
    """Walkers per rank. ``nwalkers % n_compute == 0`` is a HARD error.

    The layout assigns rank ``r`` the contiguous walkers
    ``[r*B, (r+1)*B)``; an uneven split has no defined meaning and the
    engine refuses it rather than silently dropping walkers.
    """
    if nwalkers % ncomp:
        usable = [n for n in range(ncomp, 4 * ncomp + 1) if n % ncomp == 0]
        raise ScaleUpError(
            f"nwalkers={nwalkers} is not divisible by n_compute={ncomp}. "
            f"Nearby usable walker counts: {usable}"
        )
    return nwalkers // ncomp


# --------------------------------------------------------------------------
# tile layout: which source walker each new walker copies
# --------------------------------------------------------------------------
@dataclasses.dataclass
class TileLayout:
    """Per-rank source-walker assignment under ``rescale_store_walkers --mode tile``."""

    nwalkers_old: int
    factor: int
    ncomp: int
    block: int
    per_rank: list          # per_rank[r] = list of SOURCE walker ids on rank r
    duplicate_pairs: int    # total duplicated source ids across all ranks

    @property
    def nwalkers_new(self) -> int:
        return self.nwalkers_old * self.factor

    @property
    def duplicate_free(self) -> bool:
        """Every rank holds ``block`` DISTINCT source states."""
        return self.duplicate_pairs == 0


def tile_layout(nwalkers_old: int, factor: int, ncomp: int) -> TileLayout:
    """Where each cloned walker lands, and whether ranks get duplicates.

    ``--mode tile`` maps new walker ``w -> w % nwalkers_old``, and ranks own
    contiguous blocks, so whether a rank ends up holding two copies of the
    same state is pure arithmetic between ``factor``, ``nwalkers_old`` and
    the block width.

    Duplicates are not a correctness problem -- a stretch draw against your
    own twin proposes ``X_j + z(X - X_j) == X``, a valid MH step that simply
    does not move, and the per-walker GB band start/direction knobs break
    the degeneracy on the first iteration anyway. But a duplicate-free
    split is strictly better, and going 4 -> 12 -> 24 achieves it where
    4 -> 24 in one step does not.
    """
    new = nwalkers_old * factor
    b = block_width(new, ncomp)
    per_rank, dups = [], 0
    for r in range(ncomp):
        rows = [w % nwalkers_old for w in range(r * b, (r + 1) * b)]
        per_rank.append(rows)
        dups += len(rows) - len(set(rows))
    return TileLayout(nwalkers_old, factor, ncomp, b, per_rank, dups)


# --------------------------------------------------------------------------
# GB buffer saturation -- the load-bearing memory result
# --------------------------------------------------------------------------
def gb_alloc_capacity(n_subbands: int, gpus_per_rank: int,
                      ntemps: int, block: int, nbands: int) -> int:
    """Allocated buffer slots: ``min(GB_N_SUBBANDS * n_gpus, ntemps*B*nbands)``.

    ``GB_N_SUBBANDS`` is documented as PER RUN DEVICE, so the preload total
    is multiplied by the rank's device count.
    """
    return min(n_subbands * gpus_per_rank, ntemps * block * nbands)


def gb_active_slots(n_subbands: int, gpus_per_rank: int,
                    ntemps: int, block: int, bands_per_unit: int) -> int:
    """Active slots per scheduling unit: ``min(n_subbands, ntemps*B*bands_per_unit)``."""
    return min(n_subbands * gpus_per_rank, ntemps * block * bands_per_unit)


def saturating_block(n_subbands: int, gpus_per_rank: int,
                     ntemps: int, bands_per_unit: int) -> float:
    """Smallest block width at which the slot cap binds (may be fractional)."""
    per_block = ntemps * bands_per_unit
    if per_block <= 0:
        raise ScaleUpError("ntemps * bands_per_unit must be positive")
    return (n_subbands * gpus_per_rank) / per_block


def gb_memory_is_flat(n_subbands: int, gpus_per_rank: int, ntemps: int,
                      bands_per_unit: int, block_a: int, block_b: int) -> bool:
    """True when both block widths sit at the cap, so GB memory is identical.

    This is what makes a 12-walker leg a free probe of 24 walkers: if both
    saturate, the only remaining growth is the linear ACA/PSD_BATCH term.
    """
    sat = saturating_block(n_subbands, gpus_per_rank, ntemps, bands_per_unit)
    return min(block_a, block_b) >= sat


def linear_memory_growth_mb(block_old: int, block_new: int,
                            aca_mb_per_walker: float = 72.0,
                            psd_batch_mb_per_walker: float = 132.0) -> float:
    """The part of GPU memory that really is linear in B, in MB.

    Defaults are the measured 6-month numbers: the per-walker ACA residual
    plus inverse-covariance is ~72 MB, and the ``[PSD_BATCH]`` transient
    logs ~132 MB per walker per device. Everything else on the GB side sits
    behind a cap (see :func:`gb_memory_is_flat`).
    """
    return (block_new - block_old) * (aca_mb_per_walker + psd_batch_mb_per_walker)


# --------------------------------------------------------------------------
# throughput projection
# --------------------------------------------------------------------------
def project_iteration_seconds(block: int, baseline=None, exponents=None) -> dict:
    """Per-branch and total seconds per iteration at block width ``block``."""
    baseline = BASELINE_SECONDS if baseline is None else baseline
    exponents = BRANCH_EXPONENT if exponents is None else exponents
    out = {k: v * (block ** exponents[k]) for k, v in baseline.items()}
    out["total"] = sum(out.values())
    return out


def samples_per_gpu_hour(nwalkers: int, seconds_per_iteration: float) -> float:
    """Cold-chain samples per hour (the GPU count is fixed, so this is the ratio)."""
    if seconds_per_iteration <= 0:
        raise ScaleUpError("seconds_per_iteration must be positive")
    return nwalkers * 3600.0 / seconds_per_iteration


# --------------------------------------------------------------------------
# store inspection
# --------------------------------------------------------------------------
def live_store(run_dir: str, base_name: str = None) -> str:
    """Newest ``*_testing*.h5`` in ``run_dir``, excluding backups and stubs.

    A run directory can hold more than one h5: a tar refresh cannot DELETE
    files, so an older format's store survives alongside the live one, and
    there may be an 800-byte stub. Pick by mtime and report what was picked
    -- never by name sort.
    """
    if not os.path.isdir(run_dir):
        raise ScaleUpError(f"not a directory: {run_dir}")
    cands = []
    for fn in os.listdir(run_dir):
        if not fn.endswith(".h5"):
            continue
        if "backup" in fn or "midit" in fn:
            continue
        if base_name and not fn.startswith(base_name):
            continue
        p = os.path.join(run_dir, fn)
        if os.path.getsize(p) < 10_000:      # 800-byte stub
            continue
        cands.append((os.path.getmtime(p), p))
    if not cands:
        raise ScaleUpError(f"no live store found in {run_dir}")
    cands.sort()
    return cands[-1][1]


def read_store_facts(path: str) -> dict:
    """``nwalkers``, ``iteration``, per-branch ntemps and the noise identity."""
    import h5py

    facts = {"path": path}
    with h5py.File(path, "r") as f:
        facts["iteration"] = int(f.attrs.get("iteration", -1))
        for key in ("nwalkers", "nsamplers"):
            if key in f.attrs:
                facts[key] = int(f.attrs[key])
        ident = f.attrs.get("noise_model_identity")
        if ident is not None:
            try:
                facts["noise_model_identity"] = json.loads(ident)
            except (TypeError, ValueError):
                facts["noise_model_identity"] = str(ident)
        ntemps = {}
        sub = f.get("sub_backend")
        if sub is not None:
            for branch in sub:
                betas = sub[branch].get("betas")
                if betas is not None and betas.ndim >= 2:
                    ntemps[branch] = int(betas.shape[-1])
                bt = sub[branch].get("band_temps")
                if bt is not None:
                    facts["band_temps_shape"] = tuple(int(x) for x in bt.shape)
        if ntemps:
            facts["ntemps"] = ntemps
        if "nwalkers" not in facts:
            ch = f.get("chain")
            if ch is not None:
                for branch in ch:
                    facts["nwalkers"] = int(ch[branch].shape[-4])
                    break
    return facts


def estimate_clone_bytes(run_dir: str, factor: int) -> int:
    """Lower bound on the clone's size. Measured inflation on a sparse
    extract was ~8x the naive estimate, so treat this as a FLOOR and
    require several times the headroom before applying."""
    total = 0
    for root, _dirs, files in os.walk(run_dir):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total * factor


# --------------------------------------------------------------------------
# the route recommendation
# --------------------------------------------------------------------------
def recommend_route(nwalkers_old: int, nwalkers_target: int, ncomp: int,
                    n_subbands: int, gpus_per_rank: int, ntemps: int,
                    bands_per_unit: int) -> dict:
    """One step or two? Prefer two when an intermediate probes the same memory.

    A midpoint earns its place when (a) it saturates the same GB slot cap as
    the target, so it measures the worst case for free, and (b) it leaves
    every rank duplicate-free on the second leg where a single step would
    not.
    """
    if nwalkers_target % nwalkers_old:
        raise ScaleUpError(
            f"target {nwalkers_target} is not an integer multiple of {nwalkers_old}"
        )
    factor = nwalkers_target // nwalkers_old
    b_target = block_width(nwalkers_target, ncomp)
    direct = tile_layout(nwalkers_old, factor, ncomp)

    best = None
    for mid_f in range(2, factor):
        if factor % mid_f:
            continue
        mid_walkers = nwalkers_old * mid_f
        if mid_walkers % ncomp:
            continue
        b_mid = block_width(mid_walkers, ncomp)
        if not gb_memory_is_flat(n_subbands, gpus_per_rank, ntemps,
                                 bands_per_unit, b_mid, b_target):
            continue
        leg2 = tile_layout(mid_walkers, factor // mid_f, ncomp)
        score = (leg2.duplicate_free, -b_mid)
        if best is None or score > best[0]:
            best = (score, mid_walkers, mid_f, b_mid, leg2)

    out = {
        "factor": factor,
        "block_target": b_target,
        "direct": direct,
        "two_step": None,
    }
    if best is not None:
        _score, mid_walkers, mid_f, b_mid, leg2 = best
        out["two_step"] = {
            "mid_walkers": mid_walkers,
            "leg1_factor": mid_f,
            "leg2_factor": factor // mid_f,
            "block_mid": b_mid,
            "leg2_layout": leg2,
            "memory_flat": True,
            "fixes_duplicates": leg2.duplicate_free and not direct.duplicate_free,
        }
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def _report(args, facts, ncomp):
    old = int(facts.get("nwalkers", args.nwalkers_old or 0))
    if old <= 0:
        raise ScaleUpError(
            "could not read nwalkers from the store; pass --nwalkers-old"
        )
    target = args.to
    b_old = block_width(old, ncomp)
    b_new = block_width(target, ncomp)

    print(f"\n=== store ===")
    print(f"  file            : {facts.get('path', '(none)')}")
    print(f"  iteration       : {facts.get('iteration', '?')}")
    print(f"  nwalkers        : {old}")
    if "ntemps" in facts:
        print(f"  ntemps/branch   : {facts['ntemps']}")
    ident = facts.get("noise_model_identity")
    if isinstance(ident, dict):
        keys = ("galfor_log_sampling", "psd_log_sampling", "wdm_psd_method")
        shown = {k: ident[k] for k in keys if k in ident}
        print(f"  noise identity  : {shown}")
        print("  NOTE: the clone does not touch these, so the resume basis is")
        print("        unchanged. Relaunch with the SAME sampling-basis knobs.")

    print(f"\n=== layout: {old} -> {target} walkers on {ncomp} compute ranks ===")
    print(f"  block width     : {b_old} -> {b_new}")
    print(f"  stretch inner   : "
          f"{'eigen' if b_old < STRETCH_MIN_BLOCK else 'stretch'} -> "
          f"{'eigen' if b_new < STRETCH_MIN_BLOCK else 'stretch'}"
          + ("   <-- eigen fallback GONE" if b_old < STRETCH_MIN_BLOCK
             <= b_new else ""))
    print(f"  GB cross-walker tempering swap: "
          f"{'INERT (identity)' if b_old < 2 else 'active'} -> "
          f"{'INERT (identity)' if b_new < 2 else 'active'}"
          + ("   <-- now does real work" if b_old < 2 <= b_new else ""))

    sat = saturating_block(args.n_subbands, args.gpus_per_rank,
                           args.gb_ntemps, args.bands_per_unit)
    flat = gb_memory_is_flat(args.n_subbands, args.gpus_per_rank,
                             args.gb_ntemps, args.bands_per_unit, b_old, b_new)
    lin = linear_memory_growth_mb(b_old, b_new)
    print(f"\n=== GPU memory ===")
    print(f"  GB slot cap binds at block width >= {sat:.2f}")
    print(f"  active slots    : "
          f"{gb_active_slots(args.n_subbands, args.gpus_per_rank, args.gb_ntemps, b_old, args.bands_per_unit)}"
          f" -> {gb_active_slots(args.n_subbands, args.gpus_per_rank, args.gb_ntemps, b_new, args.bands_per_unit)}")
    print(f"  GB memory flat across this change: {flat}")
    print(f"  linear growth (ACA + PSD_BATCH)  : +{lin:.0f} MB per GPU")
    if not flat:
        print("  WARNING: the GB slot count still grows here, so this step does")
        print("           NOT bound the target's memory. Measure gpu_util_*.csv.")

    p_old = project_iteration_seconds(b_old)
    p_new = project_iteration_seconds(b_new)
    s_old = samples_per_gpu_hour(old, p_old["total"])
    s_new = samples_per_gpu_hour(target, p_new["total"])
    print(f"\n=== projected throughput (same GPU count) ===")
    print(f"  iteration       : {p_old['total']:.0f} s -> {p_new['total']:.0f} s "
          f"({p_new['total']/p_old['total']:.2f}x)")
    for k in ("gb", "vgb", "mbh_emri", "noise"):
        print(f"    {k:<9}     : {p_old[k]:6.0f} -> {p_new[k]:6.0f} s")
    print(f"  cold samples/hr : {s_old:.1f} -> {s_new:.1f} "
          f"({s_new/s_old:.2f}x)")
    print("  NOTE: mbh/emri is the only strictly LINEAR term (python loop over")
    print("        rows around a single-source generator) and is what caps the")
    print("        gain. SOBBH is flat in rows and costs nothing here.")
    return old, target, b_new


def cmd_check(args):
    ncomp = n_compute(args.ngpus, args.ranks_per_gpu, args.gpus_per_rank)
    facts = {}
    try:
        facts = read_store_facts(live_store(args.run_dir, args.base_name))
    except (ScaleUpError, OSError) as exc:
        print(f"[warn] could not read a store ({exc}); using --nwalkers-old")
    old, target, _b = _report(args, facts, ncomp)

    lay = tile_layout(old, target // old, ncomp)
    print(f"\n=== tile layout (--mode tile, w -> w % {old}) ===")
    for r, rows in enumerate(lay.per_rank):
        dup = "" if len(rows) == len(set(rows)) else "   <-- DUPLICATES"
        print(f"  rank {r}: source walkers {rows}{dup}")
    if not lay.duplicate_free:
        print(f"  {lay.duplicate_pairs} duplicated state(s). Not a correctness")
        print("  problem (a self-stretch is a valid no-move MH step, and the")
        print("  per-walker GB band start/direction break it on iteration 1),")
        print("  but a two-step route avoids it -- see `compare`.")

    if os.path.isdir(args.run_dir):
        need = estimate_clone_bytes(args.run_dir, target // old)
        free = shutil.disk_usage(args.run_dir).free
        print(f"\n=== disk ===")
        print(f"  clone lower bound : {_fmt_bytes(need)}  (a FLOOR; measured "
              f"inflation up to ~8x on sparse extracts)")
        print(f"  free on target fs : {_fmt_bytes(free)}")
        if free < 3 * need:
            print("  WARNING: less than 3x the lower bound free. Check before --apply.")
    return 0


def cmd_compare(args):
    ncomp = n_compute(args.ngpus, args.ranks_per_gpu, args.gpus_per_rank)
    facts = {}
    try:
        facts = read_store_facts(live_store(args.run_dir, args.base_name))
    except (ScaleUpError, OSError):
        pass
    old = int(facts.get("nwalkers", args.nwalkers_old or 0))
    if old <= 0:
        raise ScaleUpError("could not read nwalkers; pass --nwalkers-old")

    print(f"\n=== {old} walkers on {ncomp} ranks -> candidates ===")
    b0 = block_width(old, ncomp)
    base = project_iteration_seconds(b0)
    s0 = samples_per_gpu_hour(old, base["total"])
    print(f"  {'walkers':>8} {'block':>6} {'inner':>8} {'iter s':>9} "
          f"{'samp/hr':>9} {'vs now':>7} {'GB mem':>8}")
    for target in sorted(set(args.to)):
        try:
            b = block_width(target, ncomp)
        except ScaleUpError:
            print(f"  {target:>8}  REFUSED: not divisible by n_compute={ncomp}")
            continue
        p = project_iteration_seconds(b)
        s = samples_per_gpu_hour(target, p["total"])
        flat = gb_memory_is_flat(args.n_subbands, args.gpus_per_rank,
                                 args.gb_ntemps, args.bands_per_unit, b, b)
        print(f"  {target:>8} {b:>6} "
              f"{'stretch' if b >= STRETCH_MIN_BLOCK else 'eigen':>8} "
              f"{p['total']:>9.0f} {s:>9.1f} {s/s0:>6.2f}x "
              f"{'CAPPED' if flat else 'growing':>8}")

    if len(args.to) == 1:
        route = recommend_route(old, args.to[0], ncomp, args.n_subbands,
                                args.gpus_per_rank, args.gb_ntemps,
                                args.bands_per_unit)
        ts = route["two_step"]
        print(f"\n=== route ===")
        if ts is None:
            print(f"  Single step, --factor {route['factor']}. No intermediate")
            print("  both saturates the GB cap and improves the tile layout.")
        else:
            print(f"  RECOMMENDED: two steps via {ts['mid_walkers']} walkers")
            print(f"    leg 1: --factor {ts['leg1_factor']}  "
                  f"(block {ts['block_mid']})")
            print(f"    leg 2: --factor {ts['leg2_factor']}  "
                  f"(block {route['block_target']})")
            if ts["memory_flat"]:
                print(f"  Why: block {ts['block_mid']} already saturates the GB slot")
                print(f"       cap, so leg 1 measures the SAME worst-case GB memory")
                print(f"       as the target at roughly half the wall time.")
            if ts["fixes_duplicates"]:
                print("       It also yields a duplicate-free tile on leg 2, which")
                print("       the single step cannot.")
    return 0


def cmd_plan(args):
    ncomp = n_compute(args.ngpus, args.ranks_per_gpu, args.gpus_per_rank)
    facts = {}
    try:
        facts = read_store_facts(live_store(args.run_dir, args.base_name))
    except (ScaleUpError, OSError):
        pass
    old = int(facts.get("nwalkers", args.nwalkers_old or 0))
    if old <= 0:
        raise ScaleUpError("could not read nwalkers; pass --nwalkers-old")
    factor = args.to // old
    block_width(args.to, ncomp)          # refuse an indivisible target early

    here = os.path.dirname(os.path.abspath(__file__))
    rescale = os.path.normpath(
        os.path.join(here, "..", "fstat_proposal", "rescale_store_walkers.py")
    )
    print(f"""
=== RUNBOOK: {old} -> {args.to} walkers (factor {factor}, block {args.to // ncomp}) ===

Nothing below is executed by this script. Run each step by hand and READ
the output of step 2 before doing step 3.

  # 1. Stop the job. h5py BLOCKS rather than erroring on an open writer,
  #    and the clone script refuses while the PID is alive.
  scancel <jobid>

  # 2. DRY RUN -- nothing is written without --apply.
  python {rescale} \\
      {args.run_dir} \\
      {args.dst_dir} \\
      --factor {factor} --mode tile

  #    Confirm in its output:
  #      - "walkers : {old} -> {args.to} (mode=tile)"
  #      - the walker-scaled dataset count, and ZERO refusals
  #        (a refusal is a hard stop, not a warning)
  #      - the disk lower bound against free space
  #      - fstat / gb_fstat_fit / warmstart -> "CARRIED OVER (no walker axis)"
  #      - backup / midit -> "NOT copied"   (both encode the old walker count)

  # 3. APPLY.
  python {rescale} \\
      {args.run_dir} \\
      {args.dst_dir} \\
      --factor {factor} --mode tile --apply

  # 4. RELAUNCH from the clone.
  STORE_DIR={args.dst_dir} \\
  NGPUS={args.ngpus} NWALKERS={args.to} \\
      ./scripts/fstat_proposal/{args.submit}

=== first-iteration checklist ===
  grep "walker-block layout"           -> block={args.to // ncomp}, n_compute={ncomp}
  grep "resolved PSD inner proposal"   -> {'stretch' if args.to // ncomp >= STRETCH_MIN_BLOCK else 'eigen'}
  grep "PSD_BATCH.*batched build for"  -> "for {args.to // ncomp} walkers"
  grep "GB_TEMPER"                     -> {'permuted swaps now doing real work' if args.to // ncomp >= 2 else 'still inert at one walker'}
  watch $STORE_DIR/gpu_util_*.csv      -> per-GPU peak vs the 63.9 GB baseline
  grep "GB_TIMING"                     -> per-branch spans vs the projection

=== if it does not fit ===
  The documented lever is GB_N_SUBBANDS ({args.n_subbands} -> {args.n_subbands // 2}),
  which restores the sig-het product to the calibrated-safe value at the
  cost of more sequential refill rounds.
  Do NOT reach for SIGHET_NT_LAYER -- it is not a mid-store knob and the
  two multiply.
""")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("run_dir")
        sp.add_argument("--base-name", default=None)
        sp.add_argument("--nwalkers-old", type=int, default=None,
                        help="override when the store cannot be read")
        sp.add_argument("--ngpus", type=int, default=4)
        sp.add_argument("--ranks-per-gpu", type=int, default=1)
        sp.add_argument("--gpus-per-rank", type=int, default=1)
        sp.add_argument("--gb-ntemps", type=int, default=24)
        sp.add_argument("--n-subbands", type=int, default=8192,
                        help="GB_N_SUBBANDS (per run device)")
        sp.add_argument("--bands-per-unit", type=int, default=137,
                        help="concurrent bands per scheduling unit; confirm "
                             "from [GB_UNIT_SCAN] in the run log")

    c = sub.add_parser("check", help="preflight one target walker count")
    common(c)
    c.add_argument("--to", type=int, required=True)
    c.set_defaults(func=cmd_check)

    m = sub.add_parser("compare", help="compare candidate walker counts")
    common(m)
    m.add_argument("--to", type=int, action="append", required=True)
    m.set_defaults(func=cmd_compare)

    l = sub.add_parser("plan", help="print the runbook for a scale-up")
    common(l)
    l.add_argument("dst_dir")
    l.add_argument("--to", type=int, required=True)
    l.add_argument("--submit", default="submit_gf_6mo_v8.sh")
    l.set_defaults(func=cmd_plan)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ScaleUpError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
