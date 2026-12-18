"""Direct EMRI STFT (EMRISparseSTFTWaveform) at the LIBRARY DEFAULTS on the Run 2 pilot rows.

Tracked, backend-selectable promotion of the as-run CPU driver
``scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8/emri_direct_defaults.py``
(same checks, same gate; ``--backend`` replaces the hard-wired ``"cpu"`` and the validation tree
is this script's own checkout). One catalogue source per process; ``run_emri.sh`` next to this
file drives it. See README.md here for the check classification.

Rows: the archived pilot rows of ``emri_run2_sweep.py`` (reference, random-0 at 1x and 10x) on the
source-local 36-day Run 2 grid, scored with the Run 2 window-convolved XYZ covariance against the
independent dense production pixels (``EMRITDIWaveform`` through pyResponseTDI) cached on the SAME
backend by ``emri_run2_sweep.py --phase dense --coverage pilot --backend B --cache <dir>/dense<i>.npz``.

The tracked drivers pin settings of their receipts (``emri_run2_sweep.prepare``: ``cubic_tol=-1``,
``fallback_via_polarizations=True``, ``linear_envelope=False`` unless flagged). Here the constructor
those factories call drops the three, so the waveform runs on the signature defaults (checked and
recorded). Records, in order:

* ``setup``: provenance (tree HEAD, backend, extension/projector/tracks/driver/waveform hashes, FEW
  version), settings used, signature defaults, grid, noise, the check policy. Projector
  (``lisatools.stft_tracks``) and tracks (``lisatools.sources.emri.sparse_tracks``) must equal the
  archived 04ea049f setup record, and on the ``cpu`` backend also the extension; else the run
  stops right after this record (exit 4).
* ``default`` per row: free FEW selection at the Run 2 runtime threshold, weighted error and
  mismatch vs dense, per-day errors, routes, timings, pixel hashes, mode list vs the archived
  pinned list (row 0's is the sparse reader's own selection), theta and dense pixels vs 04ea049f.
* ``batch``: reordered batch (2, 0, 1) vs the singletons, byte for byte (pixels, labels, routes).
* ``control`` per row (unless --no-control): the recorded production fill
  (``fallback_via_polarizations=True``) with the archived mode list: on ``cpu`` it must reproduce
  the archived 04ea049f signed-moment pixels bit for bit; also gives default-vs-recorded-fill.
* ``complete``: ``failures`` (the enforced checks), ``reported`` (the CPU-archive checks that a
  non-CPU backend records without enforcing) and ``budget_ok``. Any failure exits 4 after this
  record.

Check policy (README.md): theta, the projector and tracks sources and the reordered batch are
backend-independent and always enforced. The extension binary, the dense pixel hashes and the
control pixels are compared bitwise with the 04ea049f CPU archive: enforced on ``cpu``, reported
only on a CUDA backend.

With ``--n-side`` (E1) the process is a separate band run on its own receipt: ``setup``, then per
row a ``band_reference`` (the default waveform again: pixel hash, error, theta and dense checks)
and a ``band`` record per --n-side value, then ``complete``; no npy, batch or control.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import resource
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # the validation tree: this script's checkout
KEYS = ("n_side", "cubic_tol", "max_half_width", "sparse_dt", "stop_taper",
        "fallback_via_polarizations", "linear_envelope")
PINNED_BY_SWEEP = ("cubic_tol", "fallback_via_polarizations", "linear_envelope")
BUDGET = 0.1
BACKENDS = ("cpu", "cuda12x", "cuda13x")  # the backends of emri_run2_sweep.py
#: bitwise comparisons with the 04ea049f CPU archive: enforced on cpu, reported elsewhere
CPU_ARCHIVE_CHECKS = ("extension_sha256", "dense_pixels", "control_pixels")
#: always enforced
BACKEND_INDEPENDENT_CHECKS = ("projector_sha256", "tracks_sha256", "theta", "batch_bitwise")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def peak_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def archived_moment(tree, index):
    """Setup record and singletons (theta, dense/pixel hashes, error) of the 04ea049f signed-moment
    run (scale order 0, 1, 10)."""
    variant, setup, out = None, None, []
    for r in jsonl(tree / f"scripts/validation/emri_signed_amplitude_results/head-04ea049f/case-{index}.jsonl"):
        if r["kind"] == "setup":
            variant = r["variant"]
            if variant == "moment":
                setup = r
        elif r["kind"] == "single" and variant == "moment":
            out.append(dict(scale=r["scale"], err=r["full_grid"]["err"], theta=r["theta"],
                            dense_sha256=r["dense_sha256"], pixels_sha256=r["pixels_sha256"]))
    if setup is None or [r["scale"] for r in out] != [0, 1, 10]:
        raise ValueError("Unexpected archived signed-moment records")
    return setup, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True, choices=BACKENDS,
                   help="lisatools backend of the waveform; the dense cache must be from the same one")
    p.add_argument("--index", type=int, required=True, choices=range(8))
    p.add_argument("--cache", type=Path, required=True, help="dense<i>.npz of the sweep's dense phase")
    p.add_argument("--out", type=Path, required=True, help="fresh JSONL")
    p.add_argument("--direct-dir", type=Path, help="write direct<i>-reference.npy (for emri_run2_brick.py)")
    p.add_argument("--n-side", type=int, nargs="*", default=[],
                   help="band-only run (E1) at these band widths, on its own receipt")
    p.add_argument("--no-control", action="store_true", help="skip the recorded-fill control")
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    args = p.parse_args()
    if not args.mojito:
        p.error("Pass --mojito or set MOJITO_DATA_PATH")
    if args.out.exists():
        p.error(f"{args.out} exists; choose a fresh path")
    band_only = bool(args.n_side)
    if band_only and args.direct_dir is not None:
        p.error("--n-side is a band-only run: no --direct-dir")
    args.tree = ROOT
    on_cpu = args.backend == "cpu"
    sys.path.insert(0, str(args.tree / "scripts" / "validation"))
    import emri_run2_sweep as sweep
    import heterodyned_templates as h
    from emri_direct_control import direct_control
    from mbh_knot_sweep import norm
    import lisatools
    from lisatools import stft_tracks
    from lisatools.sources.emri import sparse_tracks
    from lisatools.sources.emri import waveform as emri_waveform

    if Path(lisatools.__file__).resolve().parents[2] != args.tree.resolve():
        raise RuntimeError(f"lisatools imported from {lisatools.__file__}, not the validation tree")
    factory = emri_waveform.EMRISparseSTFTWaveform
    signature = inspect.signature(factory.__init__).parameters
    defaults = {k: signature[k].default for k in KEYS}

    def library_defaults(*a, **k):
        for key in PINNED_BY_SWEEP:
            k.pop(key, None)
        return factory(*a, **k)

    args.phase, args.coverage = "compare", "pilot"
    tic = perf_counter()
    with patch.object(emri_waveform, "EMRISparseSTFTWaveform", library_defaults):
        src, wf, grid, rows, kw, sync, meta = sweep.prepare(args)
    if [r[1] for r in rows] != [0, 1, 10]:
        raise ValueError(f"Pilot rows {[r[1] for r in rows]} do not line up with the archived 0, 1, 10")
    settings = {k: getattr(wf, k) for k in KEYS}
    if settings != defaults:
        raise RuntimeError(f"Waveform settings {settings} differ from the signature defaults {defaults}")
    with np.load(args.cache, allow_pickle=False) as cache:
        if json.loads(cache["setup"].item()) != json.loads(json.dumps(meta)):
            raise ValueError("Dense cache and this source's configuration differ")
        dense = [np.array(cache[f"row{i}"]) for i in range(len(rows))]
    preset = sweep.load_stft_preset("run2")
    # the covariance is built on the host, from CPU orbits (as emri_run2_sweep's compare phase)
    noise_orbit = wf.orbits if on_cpu else sweep.ms.orbits(
        args.mojito, src.orbit_span(), force_backend="cpu", **preset.orbit_kwargs())
    weights, noise = preset.noise_weights(grid, noise_orbit, input_dt=src.dt)
    inner = h.make_inner(weights)
    setup_s = perf_counter() - tic

    def per_day(a, b):
        errors = []
        for j in range(len(grid.start)):
            w = weights[:, :, j : j + 1] if weights.ndim == 4 and weights.shape[2] > 1 else weights
            errors.append(norm(h.make_inner(w), a[:, j : j + 1] - b[:, j : j + 1]))
        return errors

    archived_setup, moment = archived_moment(args.tree, args.index)
    archived_modes = [r["modes"] for r in jsonl(args.tree / f"scripts/validation/emri_run2_results/compare{args.index}.jsonl")
                      if r["kind"] == "baseline"]
    if len(archived_modes) != len(rows):
        raise ValueError("Archived pilot mode lists do not match the rows")
    root = args.tree.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    extension_module = f"lisatools_backend_{args.backend}.pycppdetector"
    spec = find_spec(extension_module)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Cannot identify the binary of {extension_module}")
    so = Path(spec.origin)
    hashes = dict(
        extension_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
        projector_sha256=hashlib.sha256(Path(stft_tracks.__file__).read_bytes()).hexdigest(),
        tracks_sha256=hashlib.sha256(Path(sparse_tracks.__file__).read_bytes()).hexdigest(),
    )
    hashes_equal = {k: v == archived_setup[k] for k, v in hashes.items()}
    response, accumulator = wf._sparse_setup()
    if bool(accumulator.linear_envelope) != bool(defaults["linear_envelope"]):
        raise RuntimeError(f"accumulator.linear_envelope={accumulator.linear_envelope} is not the "
                           f"library default {defaults['linear_envelope']}")
    observed = []
    original_holder = response.few_holder

    def holder(*a, **k):
        H = original_holder(*a, **k)
        observed.append(sorted(tuple(int(v) for v in m) for m in zip(H.ls, H.ms, H.ks, H.ns)))
        return H

    def call(theta, **options):
        observed.clear()
        with patch.object(response, "few_holder", holder):
            out, seconds = sweep.evaluate(wf, theta, grid, sync, **options)
        return out, seconds, np.asarray(wf.last_segment_mode).copy(), list(observed)

    failures, reported, pixels_default = [], [], {}
    policy = {name: "enforced" if on_cpu else "reported" for name in CPU_ARCHIVE_CHECKS}
    policy.update((name, "enforced") for name in BACKEND_INDEPENDENT_CHECKS)

    def check(name, ok, message):
        """A failed check is a failure if enforced on this backend, else only reported."""
        if not ok:
            (failures if policy[name] == "enforced" else reported).append(message)

    def archive_checks(i, theta):
        """theta and dense pixels of row i vs the archived 04ea049f singleton."""
        theta_ok = bool(np.array_equal(np.asarray(theta, dtype=float),
                                       np.asarray(moment[i]["theta"], dtype=float)))
        dense_ok = digest(dense[i]) == moment[i]["dense_sha256"]
        check("theta", theta_ok, f"row {i}: theta differs from the archived 04ea049f singleton")
        check("dense_pixels", dense_ok, f"row {i}: dense pixels differ from the archived 04ea049f hash")
        return dict(theta_equals_archived=theta_ok, dense_sha256=digest(dense[i]),
                    dense_equals_archived=dense_ok)

    with args.out.open("x") as stream:

        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        emit(dict(
            kind="setup", git_head=head, setup_s=setup_s, band_only=band_only,
            backend=args.backend, extension_module=extension_module, check_policy=policy,
            package_path=lisatools.__file__, **hashes,
            archived_hashes_equal=hashes_equal, archived_setup_revision=archived_setup["revision"],
            driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            waveform_sha256=hashlib.sha256(Path(emri_waveform.__file__).read_bytes()).hexdigest(),
            few_version=importlib.metadata.version("fastemriwaveforms"),
            settings=settings, signature_defaults=defaults, runtime_kwargs=kw,
            accumulator_linear_envelope=bool(accumulator.linear_envelope),
            fresnel_implementation=getattr(accumulator, "implementation", None),
            budget=BUDGET, noise=noise, **meta,
        ))
        for k, ok in hashes_equal.items():
            check(k, ok, f"{k} differs from the archived 04ea049f setup")
        within = []
        if failures:
            pass  # enforced provenance differs from 04ea049f: no template call, stop at "complete"
        elif band_only:
            for i, (direction, scale, theta) in enumerate(rows):
                out, seconds, mode, _ = call(theta, **kw)
                px = pixels_default[i] = out[0][0]
                emit(dict(kind="band_reference", row=i, scale=scale, call_s=seconds,
                          routes=sweep.counts(mode), vs_dense=direct_control(inner, px, dense[i]),
                          pixels_sha256=digest(px), **archive_checks(i, theta)))
            for n_side in args.n_side:
                wf.n_side = n_side
                try:
                    for i, (direction, scale, theta) in enumerate(rows):
                        out, seconds, mode, _ = call(theta, **kw)
                        px = out[0][0]
                        metric = direct_control(inner, px, dense[i])
                        within.append(metric["err"] <= BUDGET)
                        emit(dict(kind="band", n_side=n_side, row=i, scale=scale, call_s=seconds,
                                  routes=sweep.counts(mode), vs_dense=metric,
                                  within_budget=metric["err"] <= BUDGET, day_err=per_day(px, dense[i]),
                                  vs_default=direct_control(inner, px, pixels_default[i])))
                finally:
                    wf.n_side = defaults["n_side"]
        else:
            singles = {}
            for i, (direction, scale, theta) in enumerate(rows):
                out, seconds, mode, modes = call(theta, **kw)
                px = out[0][0]
                singles[i], pixels_default[i] = (out, mode), px
                metric = direct_control(inner, px, dense[i])
                within.append(metric["err"] <= BUDGET)
                if i == 0 and args.direct_dir is not None:
                    args.direct_dir.mkdir(parents=True, exist_ok=True)
                    saved = args.direct_dir / f"direct{args.index}-reference.npy"
                    if saved.exists():  # a rerun after a crash: keep the file only if identical
                        if digest(np.load(saved, allow_pickle=False)) != digest(px):
                            raise RuntimeError(f"{saved} holds different pixels; move it aside")
                    else:
                        with saved.open("xb") as f:
                            np.save(f, px, allow_pickle=False)
                emit(dict(
                    kind="default", row=i, direction=direction, scale=scale, call_s=seconds,
                    includes_first_call=i == 0, selected_modes=len(modes[0]) if modes else None,
                    modes_equal_archived_pinned=bool(modes) and modes[0] == sorted(map(tuple, archived_modes[i])),
                    routes=sweep.counts(mode), exact_days=np.flatnonzero(mode[0] == 2).tolist(),
                    zero_days=np.flatnonzero(mode[0] == 0).tolist(), vs_dense=metric,
                    within_budget=metric["err"] <= BUDGET, day_err=per_day(px, dense[i]),
                    **archive_checks(i, theta),
                    archived_recorded_fill_err=moment[i]["err"], pixels_sha256=digest(px),
                    peak_rss_bytes=peak_rss(),
                ))
            order = [2, 0, 1]
            theta = np.asarray([rows[i][2] for i in order]).T
            batch, seconds, bmode, _ = call(theta, **kw)
            identical = [bool(sweep.equal_fields(batch, j, singles[i][0]) and
                              np.array_equal(bmode[j], singles[i][1][0])) for j, i in enumerate(order)]
            check("batch_bitwise", all(identical), f"batch {order} differs from the singletons: {identical}")
            emit(dict(kind="batch", order=order, call_s=seconds, bitwise=identical, all_bitwise=all(identical)))
            if not args.no_control:
                wf.fallback_via_polarizations = True
                try:
                    for i, (direction, scale, theta) in enumerate(rows):
                        out, seconds, mode, _ = call(theta, **dict(kw, mode_selection=archived_modes[i]))
                        px = out[0][0]
                        reproduces = digest(px) == moment[i]["pixels_sha256"]
                        check("control_pixels", reproduces,
                              f"control row {i}: pixels differ from the archived 04ea049f hash")
                        emit(dict(
                            kind="control", row=i, scale=scale, fill="production (recorded)", call_s=seconds,
                            routes=sweep.counts(mode), vs_dense=direct_control(inner, px, dense[i]),
                            reproduces_archived_pixels=reproduces,
                            default_vs_control=direct_control(inner, pixels_default[i], px),
                            default_vs_control_day_err=per_day(pixels_default[i], px),
                        ))
                finally:
                    wf.fallback_via_polarizations = defaults["fallback_via_polarizations"]
        emit(dict(kind="complete", elapsed_s=perf_counter() - tic, peak_rss_bytes=peak_rss(),
                  failures=failures, reported=reported, budget_ok=bool(within) and all(within)))
    if failures:
        print("hard checks failed:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(4)


if __name__ == "__main__":
    main()
