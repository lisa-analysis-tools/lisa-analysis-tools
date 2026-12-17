"""Measure EMRI on-the-fly channels, exact pyResponse and direct Fresnel on the same Run 2 grid."""

import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

import emri_run2_sweep as sweep
from emri_direct_control import direct_control
from emri_direct_sensitivity import reference_case


def check_heterodyne(args, wf, grid, sync, kw, meta, weights, emit):
    """Run the pinned all-exact pyResponse fallback used in the original survey."""
    from lisatools.sources.emri.reftemplate import emri_heterodyned_template

    inner = sweep.h.make_inner(weights)
    wf.cubic_tol = -1.0
    wf.fallback_via_polarizations = True
    side, tail = sweep.POLICIES[0]
    het = emri_heterodyned_template(
        wf, n_side=side, tail=tail, pin_fallback_modes=True, correction_backend="array",
        reference_threshold_factor=1,  # its recorded results predate the 2026-12-17 margin
    )
    het.correction.max_elements = 2**20
    tic = perf_counter()
    het.set_reference(*meta["rows"][0]["theta"], **kw)
    emit(
        dict(
            kind="heterodyne_setup",
            via="windowed_pyresponse",
            policy="array",
            n_side=side,
            tail_s=tail,
            setup_s=perf_counter() - tic,
            segment_mode=het.correction.segment_mode.tolist(),
        )
    )
    singles = {}
    with np.load(args.cache, allow_pickle=False) as cache:
        for i, row in enumerate(meta["rows"]):
            theta = row["theta"]
            (out, _, _), elapsed = sweep.evaluate(het, theta, grid, sync, **kw)
            if i < 2:
                singles[i] = out[0].copy(), str(het.last_reason[0])
            (pinned, _, _), _ = sweep.evaluate(
                wf, theta, grid, sync, mode_selection=het.tracks_of.modes, **kw
            )
            day_err = []
            for day in (0, len(grid.start) - 1):
                w = (
                    weights[:, :, day : day + 1]
                    if weights.ndim == 4 and weights.shape[2] > 1
                    else weights
                )
                day_err.append(
                    direct_control(
                        sweep.h.make_inner(w), out[0, :, day : day + 1], pinned[0, :, day : day + 1]
                    )["err"]
                )
            emit(
                dict(
                    kind="heterodyne",
                    direction=row["direction"],
                    scale=row["scale"],
                    reason=str(het.last_reason[0]),
                    call_s=elapsed,
                    pinned_identity=bool(np.array_equal(out, pinned)),
                    edge_pin_errors=day_err,
                    pinned=direct_control(inner, out[0], pinned[0]),
                    dense=direct_control(inner, out[0], cache[f"row{i}"]),
                )
            )
    order = (1, 0)
    batch = np.asarray([meta["rows"][i]["theta"] for i in order]).T
    (out, _, _), elapsed = sweep.evaluate(het, batch, grid, sync, **kw)
    emit(
        dict(
            kind="heterodyne_batch",
            order=order,
            call_s=elapsed,
            pixel_identity=[np.array_equal(out[j], singles[i][0]) for j, i in enumerate(order)],
            route_identity=[str(het.last_reason[j]) == singles[i][1] for j, i in enumerate(order)],
        )
    )


def mixed(args, emit):
    """Public all-exact sparse response and the independent production cache, both free."""
    wf, grid, reference, kw, sync, meta, dense_ref, weights, noise = reference_case(args)
    if "mode_selection" in kw or kw.get("mode_selection_threshold") != 1e-4:
        raise ValueError("Expected the free Run 2 mode selection")
    inner = sweep.h.make_inner(weights)
    index = next(i for i, row in enumerate(meta["rows"]) if row["scale"] == args.mixed_scale)
    row = meta["rows"][index]
    theta = row["theta"]
    response, _ = wf._sparse_setup()
    # Check whether the extra trajectory padding for the response changes FEW's
    # free mode selection. Use the same FEW viewing angles and actual production T.
    selector = copy(response)
    selector.traj_pad = int((wf.domain_settings.t_end - wf.waveform_t0) / wf.dt) * wf.dt - (
        selector.t_hi - selector.t_start
    )
    m1, m2, a, p, e, x, dist, qk, phik, pp, pt, pr, ra, dec = theta
    qs, phis = wf.convert_sky_coords(ra, dec)
    pars = (m1, m2, a, p, e, x, dist, qs, phis, qk, phik, pp, pt, pr)

    def modes(resp):
        holder = resp.few_holder(pars, **kw)
        return [tuple(map(int, m)) for m in zip(holder.ls, holder.ms, holder.ks, holder.ns)]

    free, prod = modes(response), modes(selector)
    wf.fallback_via_polarizations = False
    wf.cubic_tol = -1.0
    ref_source = wf._track_source(*reference, **kw)[0]
    ref_samples = np.load(args.reference_td, mmap_mode="r", allow_pickle=False)
    if ref_samples.shape != (2, 3, len(grid.start), grid.nperseg):
        raise ValueError("Expected this source's full patched reference samples")
    indices = [0, 669, 670, 1870]
    t = grid.times(np.array([0]))[0, indices]
    if not np.array_equal(ref_source.td_channels(0, t), ref_samples[0, :, 0][:, indices]):
        raise ValueError("Reference archive and current on-the-fly response differ")
    raw_ref = grid.transform(ref_samples[0])
    emit(
        dict(
            kind="setup",
            index=args.index,
            label=args.label,
            config=meta,
            noise=noise,
            correction="none",
            cubic_tol=wf.cubic_tol,
            mode_selection_threshold=kw["mode_selection_threshold"],
            padded_selection=free,
            production_duration_selection=prod,
            mode_sets_equal=set(free) == set(prod),
        )
    )
    with np.load(args.cache, allow_pickle=False) as cache:
        oracle = cache[f"row{index}"]
    methods = [(False, "onfly", kw), (True, "windowed_pyresponse", kw)]
    if set(free) != set(prod):
        # Still freely selected for this proposal; isolate the generator-duration
        # effect by applying production's own list to the padded response holder.
        same_modes = dict(kw, mode_selection=prod)
        methods.extend(
            [
                (False, "onfly_production_free_modes", same_modes),
                (True, "windowed_production_free_modes", same_modes),
            ]
        )
    for via, method, selection in methods:
        wf.fallback_via_polarizations = via
        (pixels, freq, start), elapsed = sweep.evaluate(wf, theta, grid, sync, **selection)
        counts = sweep.counts(wf.last_segment_mode)
        if counts != [0, 0, len(grid.start)]:
            raise RuntimeError(f"Expected every day to use the selected exact response: {counts}")
        base = grid.transform(ref_samples[1]) if via else raw_ref
        emit(
            dict(
                kind="mixed",
                method=method,
                scale=args.mixed_scale,
                direction=row["direction"],
                offset=row["offset"],
                counts=counts,
                call_s=elapsed,
                start_freq=freq.tolist(),
                start_time=start.tolist(),
                vs_dense=direct_control(inner, pixels[0], oracle),
                delta_vs_dense_delta=direct_control(inner, pixels[0] - base, oracle - dense_ref),
            )
        )
    emit(dict(kind="complete"))


def interior_day(day, wf, grid, weights, item, saved, emit):
    """Keep the continuous source and output timestamps fixed; change discrete response sampling."""
    from lisatools.domains import TDSettings
    from lisatools.response.directresponse import pyResponseTDI

    times = grid.times(np.array([day]))[0]
    weights = weights[:, :, day : day + 1] if weights.ndim == 4 else weights
    inner = sweep.h.make_inner(weights)

    def pixels(series):
        return grid.transform(series)[:, None]

    raw, stock = [pixels(s[:, day]) for s in saved]
    for divisor, order in [(1, 25), (1, 35), (2, 25), (4, 25)]:
        dt = wf.dt / divisor
        probe = copy(wf)
        probe.domain_settings = TDSettings(
            wf.domain_settings.N * divisor, dt, t0=wf.data_t0, force_backend="cpu"
        )
        probe.response = pyResponseTDI(
            1 / dt,
            int(wf.response.num_pts),
            order=order,
            tdi="2nd generation",
            orbits=wf.orbits,
            tdi_chan="XYZ",
            force_backend="cpu",
        )
        n = int(item[0][0][-1] / dt) + 1
        result = pixels(probe._fallback_channels(item, times, n, n))
        emit(
            dict(
                kind="interior",
                day=day,
                polarization_and_link_dt=dt,
                output_dt=grid.dt,
                order=order,
                vs_onfly=direct_control(inner, result, raw),
                vs_stock=direct_control(inner, result, stock),
            )
        )


def right_edge(args, emit):
    """Vary only finite emission/output support at the final day; keep original orbit and weights."""
    from lisatools.sources.emri.sparse_tracks import _dense_on_grid, polarizations_from_item
    from lisatools.sources.windowed_response import response_margins

    wf, grid, theta, kw, _, meta, dense, weights, _ = reference_case(args)
    src = wf._track_source(*theta, **kw)[0]
    item = src.items[0]
    (knots, coeff, modes, real, imag), angles = item
    ns, nprod = wf._production_samples(*theta[:2], knots[0], knots[-1])
    times = grid.times(np.array([len(grid.start) - 1]))[0]
    saved = np.load(args.right_edge, mmap_mode="r", allow_pickle=False)
    if saved.shape != (2, 3, len(grid.start), grid.nperseg):
        raise ValueError("Expected this reference's full onfly and windowed pyResponse samples")
    raw, py = saved[:, :, -1]
    w = weights[:, :, -1:] if weights.ndim == 4 else weights
    inner = sweep.h.make_inner(w)
    _, _, forward = response_margins(wf)
    # Also include TDI/Lagrange support behind the emission edge for this diagnostic.
    n = min(len(times), 2 * forward + 10)
    t = times[-n:]
    probe = [-n, -n // 2, -1]
    fresh_raw = src.response.td_channels(
        item, times[probe], sum_subs=True, stop_taper=wf.stop_taper
    )
    if not np.array_equal(fresh_raw, raw[:, probe]):
        raise ValueError("Saved time series does not match this source's raw on-the-fly response")
    ext = min(int(knots[-1] / wf.dt) + 1, ns + 2 * forward + 10)
    if ext <= nprod:
        raise ValueError("Control needs holder emission past the production output")

    def pixels(series):
        return grid.transform(series)[:, None]

    def report(method, series):
        emit(
            dict(
                kind="edge",
                method=method,
                vs_production=direct_control(inner, pixels(series), dense[:, -1:]),
                vs_raw=direct_control(inner, pixels(series), pixels(raw)),
                vs_windowed=direct_control(inner, pixels(series), pixels(py)),
            )
        )

    emit(
        dict(
            kind="setup",
            index=args.index,
            meta=meta,
            n_signal=ns,
            n_prod=nprod,
            extended=ext,
            last_holder_s=knots[-1],
            rewritten_samples=n,
            forward_samples=forward,
        )
    )
    report("raw", raw)
    report("windowed", py)
    if args.interior_day is not None:
        interior_day(args.interior_day, wf, grid, weights, item, saved, emit)
    series = py.copy()
    series[:, -n:] = wf._fallback_channels(item, t, ext, ext)
    report("extended_windowed_pyresponse", series)
    # Linear one-factor diagnostic: the discrete response to ending the input,
    # added to the continuous on-the-fly response. This includes both pyResponse
    # computations and is an oracle control, never a production implementation.
    report("raw_plus_windowed_end_difference_oracle", raw + (py - series))
    shift = wf.data_t0 - wf.waveform_t0 - np.rint((wf.data_t0 - wf.waveform_t0) / wf.dt) * wf.dt
    output_end = wf.waveform_t0 + shift + (nprod - 1) * wf.dt
    if args.edge_tail:
        # A separate, explicitly hybrid control. Project only the samples absent
        # from production. The band's interior is still the measured onfly series.
        n_emission = 0

        def absent_emission(item, t_few, **kw):
            nonlocal n_emission
            late = t_few > (ns - 1) * wf.dt
            n_emission += int(np.count_nonzero(late))
            hp, hc = np.zeros_like(t_few), np.zeros_like(t_few)
            if np.any(late):
                hp[late], hc[late] = polarizations_from_item(item, t_few[late], **kw)
            return hp, hc

        series = raw.copy()
        series[:, -n:] -= wf._fallback_channels(item, t, ext, ext, mode_sum=absent_emission)
        series[:, times > output_end] = 0
        report("onfly_minus_discrete_absent_emission", series)
        emit(dict(kind="edge_cost", polarization_samples=n_emission, detector_samples=n))
    for label, frac in [("last", 0.0), ("half", 0.5)]:
        stop = (ns - 1 + frac) * wf.dt
        tk = np.append(knots[knots < stop], stop)
        sub = (
            (
                tk,
                _dense_on_grid(knots, coeff, tk),
                modes,
                real[:, : len(tk) - 1],
                imag[:, : len(tk) - 1],
            ),
            angles,
        )
        series = raw.copy()
        series[:, -n:] = src.response.td_channels(sub, t, sum_subs=True, stop_taper=0)
        series[:, times > output_end] = 0.0
        report("truncated_onfly_" + label, series)
    emit(dict(kind="complete"))


def run(args, emit):
    wf, grid, theta, kw, sync, meta, dense, weights, noise = reference_case(args)
    nt = len(grid.start)
    times = grid.times(np.arange(nt))
    source = wf._track_source(*theta, **kw)[0]
    item = source.items[0]
    wf.fallback_via_polarizations = False
    onfly = wf._track_source(*theta, **kw)[0]
    delta = wf.data_t0 - wf.waveform_t0
    shift = delta - np.rint(delta / wf.dt) * wf.dt
    start = wf.waveform_t0 + shift + int(wf.buffer_time / wf.response.dt) * wf.dt
    from lisatools.sources.emri import sparse_tracks

    emit(
        dict(
            kind="setup",
            index=args.index,
            freeze=args.label,
            response_source=sparse_tracks.__file__,
            waveform_sha256=hashlib.sha256(
                Path(sparse_tracks.__file__).with_name("waveform.py").read_bytes()
            ).hexdigest(),
            onset=start,
            shift_s=shift,
            skipped_data_samples=int((times < start).sum()),
            config=meta,
            noise=noise,
            components=len(item[0][2]),
        )
    )
    pred = np.zeros_like(dense)
    masked, exact = np.empty_like(pred), np.empty_like(pred)
    # Save the two genuinely computed time series for bounded, one-factor followups.
    td = np.empty((2, 3, nt, grid.nperseg), dtype="d")
    for day, t in enumerate(times):
        tic = perf_counter()
        td[0, :, day] = onfly.td_channels(0, t)
        td[1, :, day] = source.td_channels(0, t)
        x, y = td[:, :, day]
        pred[:, day] = grid.transform(x)
        exact[:, day] = grid.transform(y)
        masked[:, day] = grid.transform(np.where(t >= start, x, 0.0))
        w = weights[:, :, day : day + 1] if weights.ndim == 4 and weights.shape[2] > 1 else weights
        inner = sweep.h.make_inner(w)

        def err(pixels):
            return direct_control(inner, pixels[:, day : day + 1], dense[:, day : day + 1])["err"]

        emit(
            dict(
                kind="day",
                day=day,
                call_s=perf_counter() - tic,
                onfly=err(pred),
                detector_mask=err(masked),
                pyresponse=err(exact),
            )
        )
    if args.td:
        with args.td.open("xb") as f:
            np.save(f, td, allow_pickle=False)
    inner = sweep.h.make_inner(weights)

    def score(name, pixels, target):
        emit(dict(kind="score", method=name, **direct_control(inner, pixels, target)))

    score("onfly_vs_dense", pred, dense)
    score("detector_mask_vs_dense", masked, dense)
    score("pyresponse_vs_dense", exact, dense)
    score("onfly_vs_pyresponse", pred, exact)
    wf.cubic_tol = 0.03
    for via in [False, True]:
        wf.fallback_via_polarizations = via
        (fast, _, _), elapsed = sweep.evaluate(wf, theta, grid, sync, **kw)
        emit(
            dict(
                kind="direct",
                polarization_fallback=via,
                call_s=elapsed,
                counts=sweep.counts(wf.last_segment_mode),
                **direct_control(inner, fast[0], dense),
            )
        )
    if args.heterodyne:
        check_heterodyne(args, wf, grid, sync, kw, meta, weights, emit)
    emit(dict(kind="complete"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, choices=range(8), required=True)
    p.add_argument("--backend", default="cpu", choices=["cpu"])
    p.add_argument("--label", required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--td", type=Path)
    p.add_argument("--mixed-scale", type=int, choices=(1, 10))
    p.add_argument(
        "--interior-day",
        type=int,
        choices=range(1, 35),
        help="also vary pyResponse sampling on this interior day",
    )
    p.add_argument(
        "--edge-tail",
        action="store_true",
        help="also project the absent emission alone in the right-edge diagnostic",
    )
    p.add_argument(
        "--reference-td",
        type=Path,
        help="patched reference --td archive for the mixed-proposal difference",
    )
    p.add_argument(
        "--right-edge", type=Path, help="diagnose the last day using the corresponding --td archive"
    )
    p.add_argument(
        "--heterodyne",
        action="store_true",
        help="also score reference and the two cached mixed proposals",
    )
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    args = p.parse_args()
    if (args.mixed_scale is None) != (args.reference_td is None):
        p.error("--mixed-scale and --reference-td must be supplied together")
    if args.right_edge is not None and args.mixed_scale is not None:
        p.error("Select one comparison")
    if (args.edge_tail or args.interior_day is not None) and args.right_edge is None:
        p.error("--edge-tail and --interior-day require --right-edge")
    measure = run
    if args.mixed_scale is not None:
        measure = mixed
    elif args.right_edge is not None:
        measure = right_edge
    if measure is not run and (args.heterodyne or args.td is not None):
        p.error("--td and --heterodyne are reference-run options")
    with args.out.open("x") as stream:
        measure(args, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))


if __name__ == "__main__":
    main()
