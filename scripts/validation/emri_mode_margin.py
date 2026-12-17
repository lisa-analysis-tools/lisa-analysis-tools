"""Margin on the FEW harmonic list of the EMRI heterodyned template's reference.

One catalogue EMRI per process, on the source-local 36-day Run 2 XYZ grid of
``emri_run2_sweep.py`` (its compare phase with ``--linear-envelope``: the same waveform, noise,
STFT grid, band and sample window). The proposals are rebuilt with the driver's own
construction and checked against the receipts in ``emri_run2_results/head-04ea049f/linear``;
per source: the reference, the 1x proposal with a changed free list and the largest recorded
``pin_vs_free``, the 1x unchanged-list proposal with the largest step and the 10x changed-list
proposal with the largest ``pin_vs_free``.

Every template is scored with the driver's weighted error norm against the control ``C``: the
all-exact fill (``cubic_tol=-1``) with free FEW selection at ``t_c = t_p / 1000``, ``t_p`` being
the sweep's runtime ``mode_selection_threshold``. Scored: the all-exact fill with free selection
at ``t_p``; the all-exact fill pinned to the reference's list selected at ``r``; and
``emri_heterodyned_template(wf, reference_threshold_factor=1)`` (so that ``r`` is not scaled
again by the margin default of 2026-12-17; factory defaults otherwise, pinned) whose reference is
set with
``mode_selection_threshold=r``; for ``r`` in ``t_p``, ``t_p / 10``, ``t_p / 100``. Singletons only.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import emri_run2_sweep as sweep
from emri_direct_control import direct_control
from mbh_stft_preset import load_stft_preset

RECEIPTS = sweep.ROOT / "scripts/validation/emri_run2_results/head-04ea049f/linear"
POLICY = "side60_tail64800"  # the factory's n_side and tail: the sweep's remaining coverage
KEY = "mode_selection_threshold"
LABELS = ("reference", "1x changed", "1x unchanged", "10x changed")
MARGINS = (("t_p", 1), ("t_p/10", 10), ("t_p/100", 100))
#: largest relative difference of a recomputed pin_vs_free from its receipt
REPRODUCE_RTOL = 1e-6


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def plain(value):
    """``value`` as its JSON round trip, to compare with a receipt."""
    return json.loads(json.dumps(value, allow_nan=False))


def receipts(index):
    """The receipts of source ``index``: both setups, and the baseline and heterodyne records of
    both coverages keyed ``(direction, scale)``."""
    setups, base, het = {}, {}, {}
    for coverage, name in (("pilot", f"compare{index}.jsonl"), ("remaining", f"compare_remaining{index}.jsonl")):
        records = read(RECEIPTS / name)
        setup = records[0]
        if (setup["kind"], setup["coverage"], setup["index"]) != ("setup", coverage, index):
            raise ValueError(f"Unexpected receipt setup in {name}")
        if records[-1]["kind"] != "complete":
            raise ValueError(f"Incomplete receipt {name}")
        setups[coverage] = setup
        for r in records:
            key = (r.get("direction"), r.get("scale"))
            if r["kind"] == "baseline":
                base.setdefault(key, r)
            elif r["kind"] == "heterodyne" and r["policy"] == POLICY:
                het.setdefault(key, r)
    return setups, base, het


def select(base):
    """``[(label, (direction, scale))]``: the reference, then the brief's three picks (each
    skipped when no proposal qualifies). Changed: the free list at the proposal differs from the
    reference's (``reference_modes_match`` false)."""
    proposals = [k for k in base if k[1] != 0]
    changed = {k: not base[k]["reference_modes_match"] for k in proposals}
    pin_vs_free = {k: base[k]["pin_vs_free"]["err"] for k in proposals}
    picks = [("reference", ("reference", 0))]
    for label, scale, want, score in (
        ("1x changed", 1, True, pin_vs_free),
        ("1x unchanged", 1, False, {k: base[k]["step_pin"] for k in proposals}),
        ("10x changed", 10, True, pin_vs_free),
    ):
        candidates = [k for k in proposals if k[1] == scale and changed[k] == want]
        if candidates:
            picks.append((label, max(candidates, key=score.__getitem__)))
    return picks


def check_setup(meta, setups, rows, pilot_rows):
    """The rebuilt configuration and every rebuilt proposal must be the receipts'."""
    for coverage, setup in setups.items():
        for key, value in meta.items():
            if key != "rows" and plain(value) != setup[key]:
                raise ValueError(f"{key} differs from the {coverage} receipt")
    for coverage, rebuilt in (("remaining", rows), ("pilot", pilot_rows)):
        recorded = [(r["direction"], r["scale"], r["theta"]) for r in setups[coverage]["rows"]]
        if [(d, s, plain(list(t))) for d, s, t in rebuilt] != recorded:
            raise ValueError(f"Rebuilt {coverage} proposals differ from their receipt")


def score(inner, pixels, control):
    return direct_control(inner, pixels[0][0], control[0][0])


def run(args, emit):
    from lisatools.sources.emri.reftemplate import _ReferenceModeTracks, emri_heterodyned_template

    tic0 = perf_counter()
    sweep_args = SimpleNamespace(
        phase="compare", coverage="remaining", index=args.index, backend="cpu",
        mojito=args.mojito, linear_envelope=True,
    )
    src, wf, grid, rows, kw, sync, meta = sweep.prepare(sweep_args)
    pilot_rows, _ = sweep.proposals(src, "pilot")
    setups, base, het_receipts = receipts(args.index)
    check_setup(meta, setups, rows, pilot_rows)
    if set(kw) != {KEY}:
        raise ValueError(f"Expected the runtime threshold only, got {kw}")
    t_p = float(kw[KEY])
    t_c = t_p / 1000
    thresholds = {name: t_p / div for name, div in MARGINS}
    rebuilt = {(d, s): t for d, s, t in (*rows, *pilot_rows)}
    picks = select(base)
    if args.only:
        picks = [p for p in picks if p[0] in args.only]
    if wf.cubic_tol != -1.0 or not wf.linear_envelope or not wf.fallback_via_polarizations:
        raise ValueError("Expected the sweep's all-exact compare waveform with the linear envelope")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sweep.ROOT, text=True).strip()
    import lisatools

    emit(dict(
        kind="setup",
        index=args.index,
        git_head=head,
        package_path=lisatools.__file__,
        few_version=importlib.metadata.version("fastemriwaveforms"),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(sweep.__file__).read_bytes()).hexdigest(),
        receipts=str(RECEIPTS.relative_to(sweep.ROOT)),
        receipt_git_head=setups["remaining"]["git_head"],
        runtime_kwargs=kw,
        t_p=t_p,
        t_c=t_c,
        t_convergence=t_c / 10,
        reference_thresholds=thresholds,
        waveform=dict(cubic_tol=wf.cubic_tol, linear_envelope=wf.linear_envelope,
                      fallback_via_polarizations=wf.fallback_via_polarizations, n_side=wf.n_side),
        heterodyne_factory=(
            "emri_heterodyned_template(wf, reference_threshold_factor=1), its other defaults"
        ),
        picks=[dict(label=label, direction=d, scale=s) for label, (d, s) in picks],
        convergence=list(args.convergence),
        setup_s=perf_counter() - tic0,
        peak_rss_bytes=sweep.peak_rss(),
    ))

    orbit = wf.orbits
    tic = perf_counter()
    p = load_stft_preset("run2")
    weights, noise = p.noise_weights(grid, orbit, input_dt=src.dt)
    inner = sweep.h.make_inner(weights)
    recorded_noise = next(r for r in read(RECEIPTS / f"compare_remaining{args.index}.jsonl") if r["kind"] == "noise")
    if plain(noise) != recorded_noise["noise"]:
        raise ValueError("Noise construction differs from the receipt")
    emit(dict(kind="noise", noise=noise, weight_bytes=weights.nbytes, setup_s=perf_counter() - tic))

    reader = _ReferenceModeTracks(wf)

    def exact(theta, **kwargs):
        out, elapsed = sweep.evaluate(wf, theta, grid, sync, **kwargs)
        if sweep.counts(wf.last_segment_mode)[1]:
            raise RuntimeError("An all-exact call used the track kernel")
        return out, elapsed

    def modes_at(theta, threshold):
        return [tuple(m) for m in reader._modes_of(theta, {**kw, KEY: threshold})]

    theta0 = rebuilt[("reference", 0)]
    hets = {}
    for name, r in thresholds.items():
        sync()
        tic = perf_counter()
        # factor 1: the reference's list is the one selected at r (the default would scale r)
        het = emri_heterodyned_template(wf, reference_threshold_factor=1)
        factory_s = perf_counter() - tic
        het.set_reference(*theta0, **{**kw, KEY: r})
        sync((het._reference, het.correction.tables))
        setup_s = perf_counter() - tic
        modes = [tuple(m) for m in het.tracks_of.modes]
        if name == "t_p" and plain(modes) != base[("reference", 0)]["modes"]:
            raise ValueError("The reference's list at t_p differs from its receipt")
        emit(dict(
            kind="reference",
            name=name,
            threshold=r,
            setup_s=setup_s,
            factory_s=factory_s,
            n_modes=len(modes),
            n_harmonics=len(het.tracks_of.mkn),
            modes=modes,
            **sweep.implementation(het, {"correction_backend": "auto"}),
            **sweep.table_metadata(het.correction, het, grid, 60, 64800),
        ))
        hets[name] = het

    for label, key in picks:
        theta = rebuilt[key]
        b = base[key]
        tic = perf_counter()
        control, control_s = exact(theta, **{**kw, KEY: t_c})
        free, free_s = exact(theta, **kw)
        free_modes = modes_at(theta, t_p)
        control_modes = modes_at(theta, t_c)
        if plain(free_modes) != b["modes"]:
            raise ValueError(f"{label} {key}: the free list at t_p differs from its receipt")
        pinned, pins = {}, {}
        for name, het in hets.items():
            out, elapsed = exact(theta, **kw, mode_selection=het.tracks_of.modes)
            ref_modes = set(map(tuple, het.tracks_of.modes))
            pinned[name] = out
            pins[name] = dict(
                score=score(inner, out, control),
                call_s=elapsed,
                n_modes=len(ref_modes),
                covers_free_t_p=set(free_modes) <= ref_modes,
                free_t_p_missing=len(set(free_modes) - ref_modes),
            )
        pin_vs_free = direct_control(inner, pinned["t_p"][0][0], free[0][0])
        recorded = b["pin_vs_free"]["err"]
        reproduce = abs(pin_vs_free["err"] - recorded)
        if reproduce > REPRODUCE_RTOL * max(recorded, 1e-300) and reproduce > 0:
            raise ValueError(f"{label} {key}: pin_vs_free {pin_vs_free['err']!r} vs receipt {recorded!r}")
        hetero, het_out = {}, {}
        for name, het in hets.items():
            out, elapsed = sweep.evaluate(het, theta, grid, sync, **kw)
            het_out[name] = out
            drift = float(het.last_drift[0])
            hetero[name] = dict(
                score=score(inner, out, control),
                vs_pinned=score(inner, out, pinned[name]),
                reason=str(het.last_reason[0]),
                accepted=bool(het.last_heterodyned[0]),
                drift=drift if np.isfinite(drift) else None,
                call_s=elapsed,
                exact_pinned_fields=sweep.equal_fields(out, 0, pinned[name]),
            )
        record = dict(
            kind="proposal",
            label=label,
            direction=key[0],
            scale=key[1],
            changed=not b["reference_modes_match"],
            receipt=dict(
                pin_vs_free=recorded,
                step_pin=b["step_pin"],
                heterodyne_pin=het_receipts[key]["pin"]["err"],
                heterodyne_free=het_receipts[key]["free"]["err"],
                heterodyne_reason=het_receipts[key]["reason"],
            ),
            pin_vs_free=pin_vs_free,
            pin_vs_free_abs_diff=reproduce,
            n_free_t_p=len(free_modes),
            n_free_t_c=len(control_modes),
            control_norm=float(np.sqrt(max(inner(control[0][0], control[0][0]), 0.0))),
            control_s=control_s,
            free=dict(score=score(inner, free, control), call_s=free_s),
            pinned=pins,
            heterodyne=hetero,
        )
        if label in args.convergence:
            finer, finer_s = exact(theta, **{**kw, KEY: t_c / 10})
            record["convergence"] = dict(
                threshold=t_c / 10,
                score=direct_control(inner, control[0][0], finer[0][0]),
                n_free=len(modes_at(theta, t_c / 10)),
                call_s=finer_s,
                # every candidate's error against the finer control instead
                free=score(inner, free, finer)["err"],
                pinned={name: score(inner, out, finer)["err"] for name, out in pinned.items()},
                heterodyne={name: score(inner, out, finer)["err"] for name, out in het_out.items()},
            )
        record.update(elapsed_s=perf_counter() - tic, peak_rss_bytes=sweep.peak_rss())
        emit(record)
    emit(dict(kind="complete", elapsed_s=perf_counter() - tic0, peak_rss_bytes=sweep.peak_rss()))


def summary(paths):
    """Markdown tables of completed receipts ``paths``: per proposal, then per margin ``r``."""
    from statistics import median

    props, refs = [], {}
    for path in paths:
        records = read(path)
        if records[-1]["kind"] != "complete":
            raise ValueError(f"Incomplete receipt {path}")
        index = records[0]["index"]
        refs[index] = {r["name"]: r for r in records if r["kind"] == "reference"}
        props += [dict(r, index=index) for r in records if r["kind"] == "proposal"]
    names = [name for name, _ in MARGINS]
    route = {"heterodyned": "H"}
    lines = [
        "| src | proposal | changed | E_free | " + " | ".join(f"E_pin({n})" for n in names)
        + " | " + " | ".join(f"E_het({n})" for n in names)
        + " | n_ref " + "/".join(names) + " | n_free t_p/t_c |",
        "|" + "---|" * (4 + 2 * len(names) + 2),
    ]
    for p in props:
        het = [p["heterodyne"][n] for n in names]
        lines.append(
            f"| {p['index']} | {p['label']} ({p['direction']}) | {'yes' if p['changed'] else 'no'} "
            f"| {p['free']['score']['err']:.3g} | "
            + " | ".join(f"{p['pinned'][n]['score']['err']:.3g}" for n in names) + " | "
            + " | ".join(f"{h['score']['err']:.3g} {route.get(h['reason'], 'F:' + h['reason'])}" for h in het)
            + " | " + "/".join(str(refs[p["index"]][n]["n_modes"]) for n in names)
            + f" | {p['n_free_t_p']}/{p['n_free_t_c']} |"
        )
    lines += ["", "| r | worst E_pin/E_free | median E_pin/E_free | E_pin > E_free | worst E_het | "
              "E_het > 0.1 | heterodyned | median het call / t_p | median n_ref / t_p | "
              "median setup / t_p |", "|" + "---|" * 10]
    for n in names:
        ratio = [p["pinned"][n]["score"]["err"] / p["free"]["score"]["err"] for p in props
                 if p["free"]["score"]["err"] > 0]
        worse = sum(p["pinned"][n]["score"]["err"] > p["free"]["score"]["err"] for p in props)
        het = [p["heterodyne"][n]["score"]["err"] for p in props]
        call = [p["heterodyne"][n]["call_s"] / p["heterodyne"]["t_p"]["call_s"] for p in props]
        size = [refs[i][n]["n_modes"] / refs[i]["t_p"]["n_modes"] for i in refs]
        setup = [refs[i][n]["setup_s"] / refs[i]["t_p"]["setup_s"] for i in refs]
        accepted = sum(p["heterodyne"][n]["accepted"] for p in props)
        lines.append(
            f"| {n} | {max(ratio):.3g} | {median(ratio):.3g} | {worse}/{len(props)} | {max(het):.3g} | "
            f"{sum(e > 0.1 for e in het)}/{len(props)} | {accepted}/{len(props)} | {median(call):.3g} "
            f"| {median(size):.3g} | {median(setup):.3g} |"
        )
    conv = [p for p in props if "convergence" in p]
    if conv:
        lines += [
            "", "| src | proposal | n_free t_c / t_c/10 | ‖C(t_c) - C(t_c/10)‖ | vs C(t_c/10): E_free | "
            + " | ".join(f"E_pin({n})" for n in names) + " | "
            + " | ".join(f"E_het({n})" for n in names) + " |",
            "|" + "---|" * (5 + 2 * len(names)),
        ]
        for p in conv:
            c = p["convergence"]
            lines.append(
                f"| {p['index']} | {p['label']} ({p['direction']}) | {p['n_free_t_c']}/{c['n_free']} "
                f"| {c['score']['err']:.3g} | {c['free']:.3g} | "
                + " | ".join(f"{c['pinned'][n]:.3g}" for n in names) + " | "
                + " | ".join(f"{c['heterodyne'][n]:.3g}" for n in names) + " |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(8))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--only", nargs="+", choices=LABELS, help="smoke runs: these picks only")
    parser.add_argument(
        "--convergence", nargs="+", default=(), choices=LABELS,
        help="picks whose control is also computed at t_c / 10",
    )
    parser.add_argument(
        "--summary", nargs="+", type=Path, help="print the tables of these completed receipts"
    )
    args = parser.parse_args()
    if args.summary:
        print(summary(args.summary))
        return
    if args.index is None or args.out is None:
        parser.error("--index and --out are required to measure")
    if not args.mojito:
        parser.error("Pass --mojito or set MOJITO_DATA_PATH")
    with args.out.open("x") as stream:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()
