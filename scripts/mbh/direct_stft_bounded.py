"""Run one 47-day direct MBHB comparison at the physical reference and archived 1x mixed proposal."""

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
from lisatools import get_backend
from lisatools.utils.utility import asnumpy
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
# Half-open detector sample ranges at both archived points, measured by cb6b5b97.
SAMPLE_RANGES = {3: (590895, 591665), 19: (578903, 603553)}


def digest(a):
    return sha256(np.ascontiguousarray(asnumpy(a))).hexdigest()


def receiver_device(wf, implementation):
    """Check the six-link buffer of the actual call before any host-side scoring."""
    import jax

    receiver = wf._merger_receiver.response
    links = receiver.y_gw_flat
    if receiver.order != 20 or receiver.is_jax != (implementation == "jax"):
        raise ValueError("Unexpected bounded response route")
    if implementation == "jax":
        if not isinstance(links, jax.Array) or links.devices() != {wf._merger_device}:
            raise ValueError("JAX response did not produce links on the waveform device")
    elif (not isinstance(links, wf.xp.ndarray) or receiver.backend.name != wf.backend_name
          or (wf.xp is not np and links.device != wf.xp.cuda.Device())):
        raise ValueError("Compiled response did not produce links on the waveform device")
    if links.dtype != np.float64 or links.size == 0:
        raise ValueError("Expected occupied float64 bounded link samples")
    return dict(receiver=implementation, platform=wf._merger_device.platform,
                device=wf._merger_device.id, links=int(links.size))


def run(row, emit, *, backend="cpu", merger_backend="array", family_backend="native"):
    root = Path(__file__).resolve().parents[2]
    import jax
    xp = get_backend(backend).xp
    platform = "cpu" if backend == "cpu" else "gpu"
    device = merger_response.merger_device(xp)
    if (Path(merger_response.__file__).resolve().parents[4] != root
            or (xp is np) != (backend == "cpu") or device.platform != platform
            or jax.default_backend() != platform or not jax.config.x64_enabled):
        raise ValueError("The direct checkout, requested waveform owner and matching x64 JAX are required")
    if family_backend == "native":
        from lisatools.direct_stft._family import native_kernel
        if native_kernel(xp) is not getattr(get_backend(backend), "mbh_direct_family_track", None):
            raise ValueError("The selected backend must own the registered native family kernel")
    preset = load_stft_preset("run2")
    block = read_yaml(RUN2_YAML.parent / "blocks" / "mbh.yaml")
    data = read_yaml(RUN2_YAML)["data"]
    src = load_source(os.environ["MOJITO_DATA_PATH"], "mbh", row)
    if tuple(src.names) != NAMES or data["reference_time"] != src.ref_epoch:
        raise ValueError("Catalogue convention differs from the archived physical proposal")
    span = (min(src.t0, src.t_event - block["waveform"]["kwargs"]["Tobs"]) - DAY,
            max(src.t_end, src.t_event) + DAY)
    orbit_options = dict(armlength=data["orbits"]["armlength"])
    orbit = orbits(os.environ["MOJITO_DATA_PATH"], span, force_backend=backend, **orbit_options)
    production, original = generators(src, orbit, preset, block, backend, 12, "production")
    # The recorded bounded configuration: production merger, absolute response clock
    # (response_epoch=None).
    settings = {**original.kwargs, "merger_response": "production", "response_epoch": None}
    settings["waveform_kwargs"]["coarse_graining_scale_factor"] = 12
    bounded = type(original)(**settings)
    direct_wf = type(original)(**{**settings, "merger_backend": merger_backend})
    if any(wf.xp is not xp for wf in (bounded, production, direct_wf)):
        raise ValueError("Waveform selected a different array backend")
    adapter = MBHDirectSTFT(direct_wf, tol=1e-4, max_depth=1, family_backend=family_backend)
    grid = preset.checked_grid(bounded)
    cpu_orbit = orbit if xp is np else orbits(os.environ["MOJITO_DATA_PATH"], span, **orbit_options)
    weights, noise = run2_noise_weights(grid, cpu_orbit, input_dt=src.dt)
    del cpu_orbit
    runtime = block["waveform"].get("runtime_kwargs") or {}
    binary = Path(find_spec(f"lisatools_backend_{backend}.pycppdetector").origin)
    modules = ("direct_stft/stft.py", "direct_stft/tracks.py", "direct_stft/_family.py",
               "direct_stft/_jax.py", "jax/jaxbase.py", "jax/response/spline.py", "response/tdionfly.py",
               "sources/bbh/direct_stft.py", "sources/bbh/merger_response.py",
               "sources/bbh/waveform.py", "sources/waveformbase.py")
    emit(dict(kind="setup", row=row, commit=subprocess.check_output(
        ["git","rev-parse","HEAD"], cwd=root, text=True).strip(),
        source_sha256={m: sha256((root / "src/lisatools" / m).read_bytes()).hexdigest() for m in modules},
        driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        binary_sha256=sha256(binary.read_bytes()).hexdigest(), grid=preset.metadata(grid),
        backend=backend, merger_backend=merger_backend, family_backend=family_backend,
        device=str(device.device_kind), local_device_id=device.local_hardware_id, jax_version=jax.__version__, array_version=xp.__version__,
        cuda_runtime=None if xp is np else xp.cuda.runtime.runtimeGetVersion(),
        noise=noise, direction="archived S2 random 0, scale 1", atol_weighted_exact=2e-6,
        response_buffer_s=bounded.buffer_time, coarse_scale=12, depth=1, tol=1e-4))

    values = (src.theta, MIXED[row])
    single_hashes, failed = [], []
    for scale, theta in enumerate(values):
        args = tuple(xp.array([v]) for v in theta)
        oracle = place(bounded(*args, **runtime), grid, xp)
        p = place(production(*args, **runtime), grid, xp)
        tracks = adapter.tracks(*args, **runtime)
        if tracks.replacements is None or tracks.replacements.rows[0] is None:
            raise ValueError(f"No bounded detector samples produced for source {row}, scale {scale}")
        first, patch = tracks.replacements.rows[0]
        bounds = (first, first + patch.shape[1])
        dense_receiver = receiver_device(bounded, "array")
        direct_receiver = receiver_device(direct_wf, merger_backend)
        if tracks.xp is not xp or not isinstance(patch, xp.ndarray):
            raise ValueError("Direct track cache and bounded samples must remain on the waveform device")
        touched = tracks.replacements.segments(grid)[1][0]
        baseline = compare(oracle, p, weights)
        full = compare(asnumpy(dense_stft(tracks, grid)[0]), oracle, weights)
        results = {}
        for family in dict.fromkeys(("array", family_backend)):
            samples = direct_stft(tracks, grid, 1e-4, max_depth=1, family_backend=family)
            if not isinstance(samples, xp.ndarray):
                raise ValueError("Direct transform returned pixels on a different array backend")
            h = asnumpy(samples[0])
            if family == "array":
                array_pixels = h
            family_error = compare(h, array_pixels, weights)["err_vs_ref"] if family != "array" else 0.0
            m = compare(h, oracle, weights)
            vs_production = compare(h, p, weights)
            results[family] = dict(weighted=m["err_vs_ref"], mismatch=m["mismatch"],
                                    vs_pyresponse=vs_production["err_vs_ref"],
                                    max_segment_relative_l2=m["worst_segment_l2"],
                                    touched=float(np.linalg.norm(np.array(m["segment_weighted_error"])[touched])),
                                    empty_exact=m["empty_segments_exact"], vs_array=family_error, sha256=digest(h))
            if family == family_backend:
                public = adapter(*args, **runtime)
                placed = place(public, grid, xp, whole_grid=True)
                cached_equal = digest(placed) == digest(h)
                single_hashes.append([digest(field[0]) for field in public])
                if scale == 0:
                    direct0, oracle0 = h.copy(), oracle.copy()
                else:
                    change = compare(h-direct0, oracle-oracle0, weights)
                del public, placed
        record = dict(kind="comparison", scale=scale, theta=dict(zip(NAMES, map(float, theta))),
                      replacement=bounds, segments=np.flatnonzero(touched).tolist(),
                      public_equals_cached=cached_equal, receivers=[dense_receiver, direct_receiver], dense_vs_public=full["err_vs_ref"],
                      bounded_vs_pyresponse=baseline["err_vs_ref"], bounded_sha256=digest(oracle),
                      production_sha256=digest(p), direct=results)
        if scale:
            record.update(direct_change_residual=change["err_vs_ref"], bounded_step=change["ref_snr"])
        emit(record)
        if not (bounds == SAMPLE_RANGES[row] and cached_equal and full["err_vs_ref"] < 2e-6
                and abs(baseline["err_vs_ref"] - BASELINES[row][scale]) < 2e-6
                and all(r["touched"] < 2e-6 and r["vs_array"] < 2e-6 and r["empty_exact"]
                        and r["max_segment_relative_l2"] <= 1e-4 for r in results.values())
                and (not scale or 0 < change["ref_snr"] and change["err_vs_ref"] < 0.1)):
            failed.append(f"comparison at scale {scale}")
    order = [1, 0, 1]
    batch = adapter(*(xp.array([values[k][j] for k in order]) for j in range(len(NAMES))), **runtime)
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
    p.add_argument("--backend", choices=("cpu", "cuda11x", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--merger-backend", choices=("array", "jax"), default="array")
    p.add_argument("--family-backend", choices=("array", "native", "jax"), default="native")
    opt = p.parse_args()
    with opt.out.open("x") as f:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=f, flush=True)

        try:
            run(opt.row, emit, backend=opt.backend, merger_backend=opt.merger_backend,
                family_backend=opt.family_backend)
        except Exception as exc:
            emit(dict(kind="error", row=opt.row, backend=opt.backend,
                      merger_backend=opt.merger_backend, family_backend=opt.family_backend,
                      error=repr(exc)))
            raise
