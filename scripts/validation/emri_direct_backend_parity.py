"""Compare native and JAX standalone sparse EMRI waveforms on a real Run 2 grid."""

import argparse
import json
import os
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import emri_run2_sweep as sweep
from correction_backend_parity import compare


# Run 2 after detector-start masking (c6cc54fb): day zero crosses the
# production buffer boundary and requires exact evaluation on both sources.
REFERENCE_COUNTS = {0: [0, 35, 1], 5: [0, 31, 5]}  # zero, track, exact


def run(args, emit):
    import jax

    args.phase, args.coverage = "compare", "pilot"
    src, native, grid, rows, kw, sync, meta = sweep.prepare(args)
    if [(direction, scale) for direction, scale, _ in rows] != [
        ("reference", 0), ("random 0", 1), ("random 0", 10)
    ]:
        raise ValueError("Expected the reference and the two archived random 0 proposals")
    if jax.default_backend() != ("cpu" if native.xp is np else "gpu"):
        raise ValueError("The waveform and JAX must use the same device")
    native.cubic_tol = 0.03
    jax_wave = native.with_jax()
    preset = sweep.load_stft_preset("run2")
    orbit = (
        native.orbits
        if native.xp is np
        else sweep.ms.orbits(
            args.mojito, src.orbit_span(), force_backend="cpu", **preset.orbit_kwargs()
        )
    )
    weights, noise = preset.noise_weights(grid, orbit, input_dt=src.dt)
    inner = sweep.h.make_inner(weights)
    module = f"lisatools_backend_{args.backend}.pycppdetector"
    extension = find_spec(module)
    if extension is None or extension.origin is None:
        raise RuntimeError(f"Cannot identify the binary for {module}")
    reference_counts = REFERENCE_COUNTS.get(src.index)
    emit(
        dict(
            kind="setup",
            backend=args.backend,
            module=module,
            binary_sha256=sha256(Path(extension.origin).read_bytes()).hexdigest(),
            driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            device=str(jax.devices()[0]),
            index=src.index,
            expected_reference_counts=reference_counts,
            brick=meta["brick"],
            waveform_config=meta["waveform_config"],
            cubic_tol=native.cubic_tol,
            linear_envelope=native.linear_envelope,
            n_side=native.n_side,
            fallback_via_polarizations=native.fallback_via_polarizations,
            geometry=preset.metadata(grid),
            noise=noise,
            step_table=meta["step_table"],
        )
    )
    expected = {"native": [], "jax": []}
    for direction, scale, theta in rows:
        native_pixels, native_s = sweep.evaluate(native, theta, grid, sync, **kw)
        native_mode = sweep.host(native.last_segment_mode).copy()
        jax_pixels, jax_s = sweep.evaluate(jax_wave, theta, grid, sync, **kw)
        jax_mode = sweep.host(jax_wave.last_segment_mode).copy()
        counts = np.bincount(native_mode.ravel(), minlength=3).tolist()
        equal_modes = np.array_equal(jax_mode, native_mode)
        metrics = compare(inner, jax_pixels, native_pixels)
        limit = 1e-6 * metrics["dense_norm"]
        expected["native"].append((native_pixels, native_mode))
        expected["jax"].append((jax_pixels, jax_mode))
        emit(
            dict(
                kind="single",
                direction=direction,
                scale=scale,
                segment_counts=counts,
                same_classification=equal_modes,
                comparison=metrics,
                weighted_limit=limit,
                native_s=native_s,
                jax_s=jax_s,
            )
        )
        if direction == "reference" and reference_counts is not None and counts != reference_counts:
            raise ValueError(
                f"Source {src.index} reference routes {counts}, expected {reference_counts}"
            )
        if not equal_modes or counts[1] == 0 or metrics["err"] > limit:
            raise ValueError("Direct JAX and native waveforms disagree")
    checked = {}
    for name, waveform in (("native", native), ("jax", jax_wave)):
        checked[name] = 0
        for order in ([2, 0, 1], [1, 0, 2]):
            theta = np.array([rows[i][2] for i in order]).T
            pixels, _ = sweep.evaluate(waveform, theta, grid, sync, **kw)
            modes = sweep.host(waveform.last_segment_mode)
            fields_equal, modes_equal = [], []
            for position, row in enumerate(order):
                single, mode = expected[name][row]
                fields_equal.append(sweep.equal_fields(pixels, position, single))
                modes_equal.append(np.array_equal(modes[position], mode[0]))
            emit(dict(
                kind="batch",
                implementation=name,
                order=order,
                fields_equal=fields_equal,
                modes_equal=modes_equal,
            ))
            if not all(fields_equal) or not all(modes_equal):
                raise ValueError(f"Direct {name} changed with batch order {order}")
            checked[name] += len(order)
    emit(dict(kind="complete", reordered_batch_rows=sum(checked.values()), rows_by_backend=checked))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--index", type=int, default=0, choices=range(8))
    p.add_argument("--backend", choices=("cpu", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--linear-envelope", action="store_true",
                   help="compare the signed first Fresnel moment (the waveform default; without "
                   "the flag the recorded constant-amplitude transform, passed explicitly)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.mojito:
        p.error("Supply the local Mojito dataset root")
    with args.out.open("x") as stream:
        run(args, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
