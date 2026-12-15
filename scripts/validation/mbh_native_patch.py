"""CPU probe of a local native-spline correction against the Mojito on-the-fly fallback.

Run one source per process in the MBHB harness environment, for example

    python scripts/validation/mbh_native_patch.py --case S2_mbh13 --mojito PATH --out run.jsonl

The local path builds all native response knots but evaluates dense splines only in
selected complete STFT segments. Spans shorter than one day still select a whole
intersecting segment. The oracle replaces the same segments with full fallback pixels.
Timings are individual wall times and include no reuse between fast and native builds.
Step seeds come from the printed December tables, using the checked start for S2
MBHB 19 and the full-precision matched declination step for S2 MBHB 17. Other steps
have four significant figures. Each JSONL row archives its binary64 proposal and offset.
Seed 1 follows the harness, which draws fresh mixed directions at each scale.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import heterodyned_templates as h

CASES = {
    "S2_mbh5": ("t_merge", "random 2"),
    "S2_mbh13": ("random 2",),
    "S2_mbh17": ("dec", "random 0"),
    "S2_mbh19": ("m1", "random 2"),
    "S4_mbh18": ("dec", "random 0"),
    "S4_mbh19": ("t_merge", "random 2"),
}
TABLES = Path(__file__).parent / "heterodyned_out" / "mojito"


def trial_steps(case):
    path = TABLES / ("verified_start" if case == "S2_mbh19" else "") / f"{case}.txt"
    table = path.read_text().splitlines()
    line = next(s for s in table if s.startswith("(b) step"))
    pairs = (item.strip().split() for item in line.split("): ", 1)[1].split(","))
    sigma = {name: float(value) for name, value in pairs}
    if case == "S2_mbh17":
        sigma["dec"] = 0.00035202149648696444  # full-precision one-step matched probe
    return path, sigma


def trials(case, theta0, scales, sigma):
    ctx = SimpleNamespace(theta0=theta0, names=h.MBH_NAMES, scan=h.MBH_NAMES)
    # Advance the RNG through both scales even when only the 10x rows were requested.
    rows = h.make_trials(ctx, sigma, (1, 10), 3, np.random.default_rng(1))
    return [(label, s, theta) for label, s, theta in rows if label in CASES[case] and s in scales]


class NativeRow:
    """One binary's anchored splines and its own segment-snapped sampling lattice."""

    def __init__(self, wf, theta, grid):
        from lisatools.domains import td_grid_offset

        tracks = wf.build_tdi_tracks(*theta, evaluation_times=None, fill_splines=True)
        self.output = tracks.output
        knots = np.asarray(tracks.eval_times)
        if tracks.num_binaries != 1 or not np.all(knots == knots[0]):
            raise ValueError("This probe needs one binary with shared mode times")
        anchors = np.asarray(self.output.x)[:, [0, -1]]
        if not np.array_equal(anchors, knots[:, [0, -1]] + [-grid.dt, grid.dt]):
            raise ValueError("Missing native STFT zero-anchor times")
        self.start, self.end = map(float, anchors[0])
        self.knot_count = knots.shape[1]
        # Charge the lazy complex-envelope spline to construction, including its global fit.
        _ = self.output.tdi_envelope_spl
        lattice = np.asarray(wf.get_dense_times(knots[:1])[0])
        lo = lattice.searchsorted(self.start)
        hi = lattice.searchsorted(self.end, side="right")
        self.times = lattice[lo:hi]
        self.first = td_grid_offset(lattice[0], grid.t0, grid.dt) + lo
        delay = wf.detector_frame_delay(*theta[-3:])
        self.merger = float(wf.waveform_t0 + theta[-1] + np.asarray(delay).item())

    def samples(self, first, length):
        """XYZ at data indices [first, first+length), zero outside this row's dense grid."""
        xyz = np.zeros((3, length))
        lo = max(first, self.first)
        hi = min(first + length, self.first + self.times.size)
        if lo < hi:
            times = self.times[lo - self.first : hi - self.first]
            # Outside the native anchors the fallback is zero. Only actual spline
            # arguments enter eval_tdi, even for an almost empty boundary segment.
            modes = self.output.eval_tdi(times)
            xyz[:, lo - first : hi - first] = np.sum(modes, axis=0)
        return xyz


def patch_segments(grid, ref, prop, head, before, after):
    """Union of detector-time head/tail spans, clipped to complete data segments."""
    starts = grid.t0 + grid.start * grid.dt
    lasts = grid.t0 + (grid.start + grid.nperseg - 1) * grid.dt
    intervals = []
    if head > 0:
        intervals.append((min(ref.start, prop.start), max(ref.start, prop.start) + grid.dt + head))
    if before > 0 or after is None or after > 0:
        end = max(ref.end, prop.end) if after is None else max(ref.merger, prop.merger) + after
        intervals.append((min(ref.merger, prop.merger) - before, end))
        # If the user truncates the ringdown, still capture the moved terminal support.
        if after is not None and ref.end != prop.end:
            intervals.append((min(ref.end, prop.end) - grid.dt, max(ref.end, prop.end)))
    mask = np.zeros(starts.size, dtype=bool)
    for lo, hi in intervals:
        mask |= (starts <= hi) & (lasts >= lo)
    return np.flatnonzero(mask)


def splice(grid, segments, ref, prop, ref_cache, h0, old):
    composite = old.copy()
    ref_seconds = prop_seconds = 0.0
    for seg in segments:
        first = int(grid.start[seg])
        if seg not in ref_cache:
            tic = perf_counter()
            ref_cache[seg] = ref.samples(first, grid.nperseg)
            ref_seconds += perf_counter() - tic
        tic = perf_counter()
        local = prop.samples(first, grid.nperseg)
        prop_seconds += perf_counter() - tic
        composite[:, seg] = h0[:, seg] + grid.transform(local - ref_cache[seg])
    return composite, ref_seconds, prop_seconds


def run(args, emit):
    import mojito_sources as ms
    from lisatools.reftemplate import segment_grid
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    stage, index = args.case.split("_mbh")
    src = ms.load_source(args.mojito, "mbh", int(index))
    theta0 = list(map(float, src.theta))
    step_table, sigma = trial_steps(args.case)
    rows = trials(args.case, theta0, args.scales, sigma)
    options = dict(waveform_kwargs={**ms.MBH_PHENTAX, "coarse_graining_scale_factor": 12})
    freq = 2e-4 if stage == "S4" else None
    lead = args.lead_days * h.DAY if args.lead_days is not None else 3 * h.DAY
    if freq is None and args.lead_days is None:
        lead = ms.verified_mbh_lead(src, 5.0, **options)
    orbit = ms.orbits(args.mojito, src.orbit_span(freq, lead))
    wf = ms.mbh_waveform(src, orbit, start_freq=freq, lead=lead, sampling_dt=5.0, **options)
    grid = segment_grid(wf)
    noise = SimpleNamespace(noise="backend", galfor=None)
    weights, _ = h.noise_weights(noise, "mbh", grid, orbit)
    inner = h.make_inner(weights)

    def norm(x):
        return h.norm(inner, x)

    het = mbh_heterodyned_template(wf, method="sparse")
    het.set_reference(*theta0)
    h0 = het(*theta0)[0][0]
    tic = perf_counter()
    ref = NativeRow(wf, theta0, grid)
    emit(
        dict(
            case=args.case,
            names=h.MBH_NAMES,
            reference=theta0,
            native_ref_build_s=perf_counter() - tic,
            ref_anchor_s=[ref.start, ref.end],
            ref_merger_s=ref.merger,
            ref_knots=ref.knot_count,
            start_freq_hz=float(wf.start_freq),
            lead_days=lead / h.DAY if freq is None else None,
            head_s=args.head,
            pre_merger_s=args.before,
            post_merger_s=args.after,
            t0=grid.t0,
            dt=grid.dt,
            nperseg=grid.nperseg,
            segments=len(grid.start),
            noise=h.noise_description(noise),
            seed=1,
            sigma=sigma,
            step_table=str(step_table.relative_to(TABLES)),
            matched_step="dec" if args.case == "S2_mbh17" else None,
        )
    )
    ref_cache = {}
    for label, scale, theta in rows:
        row = dict(
            direction=label, scale=scale, theta=theta, offset=(np.asarray(theta) - theta0).tolist()
        )
        tic = perf_counter()
        old = het(*theta)[0][0]
        row.update(old_call_s=perf_counter() - tic, path=str(het.last_reason[0]))
        if not het.last_heterodyned[0]:
            emit(row)  # a fallback row supplies no fast template to patch
            continue
        tic = perf_counter()
        prop = NativeRow(wf, theta, grid)
        row.update(
            native_build_s=perf_counter() - tic,
            native_knots=prop.knot_count,
            anchor_s=[prop.start, prop.end],
            merger_s=prop.merger,
        )
        segments = patch_segments(grid, ref, prop, args.head, args.before, args.after)
        tic = perf_counter()
        composite, ref_s, prop_s = splice(grid, segments, ref, prop, ref_cache, h0, old)
        row.update(
            splice_total_s=perf_counter() - tic,
            ref_local_eval_s=ref_s,
            proposal_local_eval_s=prop_s,
            patched_segments=segments.tolist(),
        )

        tic = perf_counter()
        full = het.fallback(*theta)[0][0]
        row["full_fallback_s"] = perf_counter() - tic
        oracle = old.copy()
        oracle[:, segments] = full[:, segments]
        row.update(
            fallback_step_norm=norm(full - h0),
            old_err=norm(old - full),
            composite_err=norm(composite - full),
            oracle_err=norm(oracle - full),
            composite_vs_oracle=norm(composite - oracle),
        )
        row["composite_meets_0p1"] = bool(row["composite_err"] <= 0.1)
        emit(row)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--case", required=True, choices=CASES)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--out", required=True, type=Path, help="new JSONL file")
    p.add_argument("--scales", nargs="+", type=int, choices=(1, 10), default=[1, 10])
    p.add_argument("--lead-days", type=float, help="S2 input lead (3 reproduces the old onset)")
    p.add_argument(
        "--head", type=float, default=3600, help="seconds after latest onset, 0 disables"
    )
    p.add_argument("--before", type=float, default=3600, help="seconds before earliest merger")
    p.add_argument(
        "--after", type=float, help="seconds after latest merger, default through ringdown"
    )
    args = p.parse_args()
    spans = [v for v in (args.head, args.before, args.after, args.lead_days) if v is not None]
    if not all(np.isfinite(v) and v >= 0 for v in spans):
        p.error("spans must be finite and nonnegative")
    if args.case.startswith("S4") and args.lead_days is not None:
        p.error("S4 uses a fixed start frequency")
    if not args.mojito:
        p.error("supply --mojito or MOJITO_DATA_PATH")
    os.environ["JAX_PLATFORMS"] = "cpu"
    with args.out.open("x") as stream:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()
