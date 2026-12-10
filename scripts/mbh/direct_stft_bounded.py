"""Run one 47-day CPU direct MBHB comparison at the physical reference and archived 1x mixed proposal."""

import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from direct_stft_run2 import (
    DAY, RUN2_YAML, compare, generators, load_source, load_stft_preset,
    orbits, place, read_yaml, run2_noise_weights,
)
from lisatools.direct_stft import dense_stft, direct_stft
from lisatools.sources.bbh.direct_stft import MBHDirectSTFT
from lisatools.sources.bbh import merger_response

# S2 random-0 unit steps from the two integration catalogue records at e0371f04.
NAMES = ("m1", "m2", "s1z", "s2z", "dist", "phi", "inc", "psi", "ra", "dec", "t_merge")
MIXED = {
    3: (662445.04107524, 101530.87057465671, -0.4550793805976493, -0.82256870880935,
        13889.35579833246, 4.043708357026659, 1.745332616686802, 1.3321430561472274,
        3.18470493994644, 0.9975279703475547, 29102658.20871251),
    19: (21767447.61127911, 3056921.1092740507, -0.4224651196285785, 0.6906846863130653,
         4587.422200889419, 3.8443068583980837, 2.611206608056667, 1.1154244991467572,
         5.918545218198689, -0.229936821579309, 35065745.30883568),
}
# Independent integration production_merger reference and mixed residuals vs configured pyResponse.
BASELINES = {3: (0.006547636975838427, 0.005400678576406389),
             19: (0.5314828115313361, 0.5100572901592985)}


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def run(row, emit):
    root = Path(__file__).resolve().parents[2]
    import jax
    if (Path(merger_response.__file__).resolve().parents[4] != root
            or jax.default_backend() != "cpu" or not jax.config.x64_enabled):
        raise ValueError("This control requires this checkout's package and CPU JAX/x64")
    preset = load_stft_preset("run2")
    block = read_yaml(RUN2_YAML.parent / "blocks" / "mbh.yaml")
    data = read_yaml(RUN2_YAML)["data"]
    src = load_source(os.environ["MOJITO_DATA_PATH"], "mbh", row)
    if tuple(src.names) != NAMES or data["reference_time"] != src.ref_epoch:
        raise ValueError("Catalogue convention differs from the archived physical proposal")
    span = (min(src.t0, src.t_event - block["waveform"]["kwargs"]["Tobs"]) - DAY,
            max(src.t_end, src.t_event) + DAY)
    orbit = orbits(os.environ["MOJITO_DATA_PATH"], span, armlength=data["orbits"]["armlength"])
    production, original = generators(src, orbit, preset, block, "cpu", 12, "production")
    settings = original.kwargs
    settings["waveform_kwargs"]["coarse_graining_scale_factor"] = 12
    bounded = type(original)(**settings, merger_response="production")
    direct_wf = type(original)(**settings, merger_response="production")
    adapter = MBHDirectSTFT(direct_wf, tol=1e-4, max_depth=1)
    grid = preset.checked_grid(bounded)
    weights, noise = run2_noise_weights(grid, orbit, input_dt=src.dt)
    runtime = block["waveform"].get("runtime_kwargs") or {}
    binary = Path(find_spec("lisatools_backend_cpu.pycppdetector").origin)
    modules = ("direct_stft/stft.py", "direct_stft/tracks.py", "response/tdionfly.py",
               "sources/bbh/direct_stft.py", "sources/bbh/merger_response.py",
               "sources/bbh/waveform.py", "sources/waveformbase.py")
    emit(dict(kind="setup", row=row, commit=subprocess.check_output(
        ["git","rev-parse","HEAD"], cwd=root, text=True).strip(),
        source_sha256={m: sha256((root / "src/lisatools" / m).read_bytes()).hexdigest() for m in modules},
        driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        binary_sha256=sha256(binary.read_bytes()).hexdigest(), grid=preset.metadata(grid),
        noise=noise, direction="archived S2 random 0, scale 1", atol_weighted_exact=2e-6,
        response_buffer_s=bounded.buffer_time, coarse_scale=12, depth=1, tol=1e-4))

    values = (src.theta, MIXED[row])
    single_hashes, failed = [], []
    for scale, theta in enumerate(values):
        args = tuple(np.array([v]) for v in theta)
        oracle = place(bounded(*args, **runtime), grid, np)
        p = place(production(*args, **runtime), grid, np)
        tracks = adapter.tracks(*args, **runtime)
        first, patch = tracks.replacements.rows[0]
        touched = tracks.replacements.segments(grid)[1][0]
        baseline = compare(oracle, p, weights)
        full = compare(dense_stft(tracks, grid)[0], oracle, weights)
        results = {}
        for backend in ("array", "native"):
            h = direct_stft(tracks, grid, 1e-4, max_depth=1, family_backend=backend)[0]
            m = compare(h, oracle, weights)
            vs_production = compare(h, p, weights)
            results[backend] = dict(weighted=m["err_vs_ref"], mismatch=m["mismatch"],
                                    vs_pyresponse=vs_production["err_vs_ref"],
                                    max_segment_relative_l2=m["worst_segment_l2"],
                                    touched=float(np.linalg.norm(np.array(m["segment_weighted_error"])[touched])),
                                    empty_exact=m["empty_segments_exact"], sha256=digest(h))
            if backend == "array":
                public = adapter(*args, **runtime)
                placed = place(public, grid, np, whole_grid=True)
                cached_equal = digest(placed) == digest(h)
                single_hashes.append([digest(field[0]) for field in public])
                if scale == 0:
                    direct0, oracle0 = h.copy(), oracle.copy()
                else:
                    change = compare(h-direct0, oracle-oracle0, weights)
                del public, placed
        record = dict(kind="comparison", scale=scale, theta=dict(zip(NAMES, map(float, theta))),
                      replacement=[first, first + patch.shape[1]], segments=np.flatnonzero(touched).tolist(),
                      public_equals_cached=cached_equal, dense_vs_public=full["err_vs_ref"],
                      bounded_vs_pyresponse=baseline["err_vs_ref"], bounded_sha256=digest(oracle),
                      production_sha256=digest(p), direct=results)
        if scale:
            record.update(direct_change_residual=change["err_vs_ref"], bounded_step=change["ref_snr"])
        emit(record)
        if not (cached_equal and full["err_vs_ref"] < 2e-6
                and abs(baseline["err_vs_ref"] - BASELINES[row][scale]) < 2e-6
                and all(r["touched"] < 2e-6 and r["empty_exact"]
                        and r["max_segment_relative_l2"] <= 1e-4 for r in results.values())
                and (not scale or 0 < change["ref_snr"] and change["err_vs_ref"] < 0.1)):
            failed.append(f"comparison at scale {scale}")
    order = [1, 0, 1]
    batch = adapter(*(np.array([values[k][j] for k in order]) for j in range(len(NAMES))), **runtime)
    same = [[digest(field[i]) == single_hashes[k][j] for j, field in enumerate(batch)]
            for i, k in enumerate(order)]
    emit(dict(kind="batch", order=order, byte_equal_fields=same))
    if not np.all(same):
        failed.append("reordered batch")
    if failed:
        emit(dict(kind="failed", checks=failed))
        raise ValueError(f"Failed checks: {failed}")
    emit(dict(kind="complete", row=row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--row", type=int, required=True, choices=MIXED)
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    with opt.out.open("x") as f:
        run(opt.row, lambda x: print(json.dumps(x, allow_nan=False), file=f, flush=True))
