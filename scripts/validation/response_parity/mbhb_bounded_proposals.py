"""Research-only local production-clock MBHB projection and paired proposal controls."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from phentax.waveform import mass_to_second
from scipy.signal import resample_poly

from mbhb_light_projection import (
    DataSection,
    MTSUN_SI,
    PhenomTHMTDIWaveform,
    RUN2_YAML,
    brick_pixels,
    comparison,
    incident_polarizations,
    prepare,
    read_yaml,
    select,
    spectra,
)
from mbh_native_hermite import archived_steps, selected_trials


def uniform_crop(wf, theta, bounds, runtime):
    """Select an ascending crop of the source's own Phentax uniform lattice."""
    unknown = set(runtime) - {"T", "start_freq", "ref_freq", "t_min"}
    if unknown:
        raise ValueError(f"Unverified clock options: {sorted(unknown)}")
    kw = wf.get_reference_quantities(theta[-1], runtime.get("start_freq"), runtime.get("ref_freq"))
    if "t_min" in runtime:
        kw["t_min"] = wf._to_jax(np.asarray(runtime["t_min"]))
    params, *_ = wf._uniform_clock.initial_processing(
        *(wf._to_jax(v) for v in theta[:8]), delta_t=wf.dt, T=wf.dt, **kw
    )
    end, step = jnp.atleast_1d(params.Mt_end), jnp.atleast_1d(params.Mdelta_t)
    max_lag = ceil(runtime.get("T", wf.waveform.T) / wf.dt) - 1
    last = min(max_lag, int(jnp.floor((end - params.Mt_min) / step).item()) + 1)
    if (end - last * step < params.Mt_min).item():
        last -= 1

    def labels(lags):
        times = end[:, None] - jnp.asarray(lags)[None, :] * step[:, None]
        return np.asarray(mass_to_second(times, params.total_mass))[0]

    first = labels([last]).item()
    # Extra points cover any rounding at a requested crop endpoint. An even
    # displacement from the actual first sample preserves nearest-even half ties.
    left = max(0, int(np.floor((bounds[0] - first) / wf.dt)) - 2)
    left -= left % 2
    right = min(last + 1, int(np.ceil((bounds[1] - first) / wf.dt)) + 3)
    if right - left < 2:
        raise ValueError("The merger crop has fewer than two physical strain labels")
    return labels(last - np.arange(left, right)), left, last + 1, first


@dataclass
class MergerProjection:
    indices: np.ndarray
    labels: np.ndarray
    xyz: np.ndarray
    distance_M: np.ndarray
    input_labels: np.ndarray
    input_offset: int
    full_count: int
    grid_shift: float

    def blend(self, base, replacement, inner_M):
        """Apply the replacement to summed XYZ, with an optional raised-cosine edge."""
        if not 0 <= inner_M <= 512:
            raise ValueError("Expected 0 <= inner_M <= 512")
        if inner_M == 512:
            return replacement.copy()
        fraction = np.clip((self.distance_M - inner_M) / (512 - inner_M), 0, 1)
        weight = 0.5 * (1 + np.cos(np.pi * fraction))
        return base + weight * (replacement - base)


def bounded_projection(wf, receiver, theta, modes, grid, runtime):
    """Compute ±512M XYZ from one coarse-mode tuple, its uniform clock and a short receiver.

    The caller supplies singleton CPU arrays in the public MBHB parameter order
    and a separate configured pyResponse receiver. The evaluator builds incident
    polarizations for the local crop only. It never requests dense generator pixels.
    """
    dt = grid.dt
    if (
        wf.xp is not np
        or wf.dt != dt
        or receiver.dt != dt
        or wf.buffer_time != receiver.buffer_time
    ):
        raise ValueError("This probe requires matching configured singleton CPU clocks and buffers")
    mass = (theta[0] + theta[1]).item() * MTSUN_SI
    tc = theta[-1].item()
    epoch = wf.waveform_t0 + tc
    delay = wf.detector_frame_delay(*theta[-3:]).item()
    peak = epoch + delay
    left = max(0, ceil((peak - 512 * mass - grid.t0) / dt))
    right = min(
        len(grid.start) * grid.nperseg, int(np.floor((peak + 512 * mass - grid.t0) / dt)) + 1
    )
    indices = np.arange(left, right)
    if indices.size == 0:
        raise ValueError("The merger projection is outside the observation")
    t = grid.t0 + indices * dt
    margin = receiver.buffer_time + wf.tdi_buffer_time + abs(delay)
    bounds = (t[0] - epoch - margin, t[-1] - epoch + margin)
    local, offset, full_count, first = uniform_crop(wf, theta, bounds, runtime)
    strain = incident_polarizations(wf, modes, theta, delay)(local)
    clock, xyz = receiver._apply_response(
        local[None].copy(), *strain, *theta[-3:], num_pad=np.array([0])
    )
    delta = grid.t0 - (first + tc + wf.waveform_t0)
    full_shift = delta - np.rint(delta / dt) * dt
    shift = receiver.response.t0_shift_arr.item()
    np.testing.assert_allclose(shift, full_shift, rtol=0, atol=1e-7)
    return MergerProjection(
        indices, t, select(clock, xyz, t), abs(t - peak) / mass, local, offset, full_count, shift
    )


def replace_samples(grid, pixels, projection, clock, xyz, new):
    """Retain the original window and retransform only the intersected segments."""
    result = pixels.copy()
    for day in np.unique(projection.indices // grid.nperseg):
        first = grid.start[day]
        t = grid.t0 + (first + np.arange(grid.nperseg)) * grid.dt
        samples = select(clock, xyz, t)
        keep = projection.indices // grid.nperseg == day
        samples[:, projection.indices[keep] - first] = new[:, keep]
        result[:, day] = grid.transform(samples)
    return result


def filtered_direct(wf, theta, modes, projection, dt, runtime):
    """Control on the same merger samples, with 8× finer XYZ and an anti-alias FIR."""
    factor, guard = 8, 30
    t = (
        projection.labels[0]
        - guard * dt
        + np.arange((len(projection.labels) - 1 + 2 * guard) * factor + 1) * dt / factor
    )
    with patch.object(wf, "get_amp_phase", return_value=modes):
        r = wf.build_tdi_tracks(*theta, evaluation_times=t, fill_splines=False, **runtime)
    out = r.output
    fine = np.where(
        r.inside[:, None], out.tdi_amp * np.cos(out.tdi_phase + out.phase_ref[:, None]), 0.0
    ).sum(axis=0)
    return resample_poly(fine, 1, factor, axis=-1, window=("kaiser", 10.0))[
        :, guard : guard + len(projection.labels)
    ]


def run(index, record, emit):
    src, oracle, wf, g, weights, runtime, setup, _ = prepare(record, index, production_buffer=True)
    receiver = PhenomTHMTDIWaveform(
        **setup["production"]["kwargs"],
        waveform_t0=src.ref_epoch,
        data_td_settings=oracle.domain_settings,
        sampling_frequency=1 / g.dt,
        orbits=oracle.orbits,
        force_backend="cpu",
    )
    table, steps = archived_steps(f"S2_mbh{index}")
    proposals = selected_trials(src.theta, steps, ["random 0"], [1, 10])
    if [row[1] for row in proposals] != [1, 10]:
        raise ValueError("Missing archived mixed proposals")
    emit(
        dict(
            setup,
            driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            step_table=table,
            directions="S2 random 0, scales 1 and 10, seed 1",
            outer_M=512,
            taper_inner_M=256,
            response_grid="packaged full native knots",
        )
    )
    injection = brick_pixels(
        src, g, DataSection.model_validate(read_yaml(RUN2_YAML)["data"]), 8, left_days=8
    )

    def score(kind, scale, name, reference, candidate):
        emit(
            dict(
                kind=kind,
                scale=scale,
                method=name,
                **comparison(
                    reference,
                    candidate,
                    weights,
                    reference_name="reference",
                    candidate_name="candidate",
                ),
            )
        )

    refs = {}
    for label, scale, values in [("reference", 0, src.theta), *proposals]:
        theta = tuple(np.array([v], dtype=np.float64) for v in values)
        modes = wf.get_amp_phase(*theta, **runtime)
        proj = bounded_projection(wf, receiver, theta, modes, g, runtime)
        with patch.object(wf, "get_amp_phase", return_value=modes):
            bt, bx = wf.compute_tdi_channels(*theta, **runtime)
        b = spectra(g, bt, bx)
        base = select(bt, bx, proj.labels)
        candidates = {"onfly": b}
        for name, inner in (("hard", 512), ("taper", 256)):
            new = proj.blend(base, proj.xyz, inner)
            candidates[name] = replace_samples(g, b, proj, bt, bx, new)
        if scale == 0:
            low = filtered_direct(wf, theta, modes, proj, g.dt, runtime)
            candidates["filtered_taper"] = replace_samples(
                g, b, proj, bt, bx, proj.blend(base, low, 256)
            )

        # Build the independent uniform Phentax oracle only after the candidates.
        ot, hp, hx, pad = oracle.wave_gen_batch(*theta, **runtime)
        selected = ot[0, proj.input_offset : proj.input_offset + len(proj.input_labels)]
        if ot.size != proj.full_count or pad.item():
            raise ValueError("Metadata clock disagrees with full singleton generator")
        np.testing.assert_allclose(selected, proj.input_labels, rtol=0, atol=1e-8)
        at, ax = oracle._apply_response(ot.copy(), hp, hx, *theta[-3:], num_pad=pad)
        a = spectra(g, at, ax)
        emit(
            dict(
                kind="geometry",
                scale=scale,
                label=label,
                params=dict(zip(src.names, values, strict=True)),
                index_span=proj.indices[[0, -1]].tolist(),
                local_input_samples=len(proj.input_labels),
                full_input_samples=proj.full_count,
                data_samples=len(proj.indices),
                interior_samples=int(np.sum(proj.distance_M <= 256)),
                input_shift_s=proj.grid_shift,
                max_input_clock_defect_s=float(abs(selected - proj.input_labels).max()),
            )
        )
        if scale == 0:
            score("injection", scale, "production", injection, a)
            # Same production exterior isolates how the two local treatments compare to the brick.
            score(
                "injection",
                scale,
                "production_plus_filtered_minus_finite",
                injection,
                a + (candidates["filtered_taper"] - candidates["taper"]),
            )
        for name, pixels in candidates.items():
            score("absolute", scale, name, a, pixels)
            if scale == 0:
                score("injection", scale, name, injection, pixels)
            else:
                score("change", scale, name, a - refs["production"], pixels - refs[name])
        if scale == 0:
            refs = {
                "production": a,
                **{k: v for k, v in candidates.items() if k != "filtered_taper"},
            }
    emit(dict(kind="complete", index=index))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=int, choices=(2, 3))
    p.add_argument("--direct-record", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with args.out.open("x") as stream:
        run(
            args.index,
            args.direct_record,
            lambda row: print(json.dumps(row, allow_nan=False), file=stream, flush=True),
        )
