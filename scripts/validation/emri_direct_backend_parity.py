"""Compare native and JAX standalone sparse EMRI waveforms on a real Run 2 grid."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import emri_run2_sweep as sweep
from correction_backend_parity import compare


def run(args, emit):
    import jax

    args.phase, args.coverage = "compare", "pilot"
    src, native, grid, rows, kw, sync, meta = sweep.prepare(args)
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
    emit(
        dict(
            kind="setup",
            backend=args.backend,
            device=str(jax.devices()[0]),
            index=src.index,
            geometry=preset.metadata(grid),
            noise=noise,
            step_table=meta["step_table"],
        )
    )
    expected = []
    for direction, scale, theta in rows:
        native_pixels, native_s = sweep.evaluate(native, theta, grid, sync, **kw)
        jax_pixels, jax_s = sweep.evaluate(jax_wave, theta, grid, sync, **kw)
        modes = sweep.host(jax_wave.last_segment_mode)
        counts = np.bincount(modes.ravel(), minlength=3).tolist()
        equal_modes = np.array_equal(modes, sweep.host(native.last_segment_mode))
        metrics = compare(inner, jax_pixels, native_pixels)
        limit = 1e-6 * metrics["dense_norm"]
        expected.append((jax_pixels, modes.copy()))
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
        if not equal_modes or counts[1] == 0 or metrics["err"] > limit:
            raise ValueError("Direct JAX and native waveforms disagree")
    for order in ([2, 0, 1], [1, 0, 2]):
        theta = np.array([rows[i][2] for i in order]).T
        pixels, _ = sweep.evaluate(jax_wave, theta, grid, sync, **kw)
        modes = sweep.host(jax_wave.last_segment_mode)
        for i, index in enumerate(order):
            single, mode = expected[index]
            for field, one in zip(pixels, single, strict=True):
                if field[i].tobytes() != one[0].tobytes():
                    raise ValueError(f"Direct JAX source at batch position {i} changed")
            np.testing.assert_array_equal(modes[i], mode[0])
    emit(dict(kind="complete", reordered_batch_rows=6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--index", type=int, default=0, choices=range(8))
    p.add_argument("--backend", choices=("cpu", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.mojito:
        p.error("Supply the local Mojito dataset root")
    with args.out.open("x") as stream:
        run(args, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
