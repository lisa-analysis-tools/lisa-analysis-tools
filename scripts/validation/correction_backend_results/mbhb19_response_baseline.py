"""Reproduce the direct branch's row 19 response baseline using integration waveforms.

From the integration root, set MOJITO_DATA_PATH and use an interpreter that
imports this checkout, the staged LAT CPU extension, Phentax, and BBHx.
Set WAVEFORM_LOCK_RUNNER to the shared serial_waveform.py on the acceptance host.

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python3 "$WAVEFORM_LOCK_RUNNER" python \
        scripts/validation/correction_backend_results/mbhb19_response_baseline.py \
        --direct-record /path/to/direct/docs/direct_stft/catalogue-fac6446c/row-19.jsonl \
        --out mbhb19-response.jsonl
"""

import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import jax
import numpy as np

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_sources import DAY, load_source, orbits
from lisatools.domains import TDSettings
from lisatools.globalfit.stock.l2d.io import read_yaml
from lisatools.sources.bbh import waveform as bbh


def template(wf, theta, runtime, grid, intrinsic_method):
    """Observe the two clocks while the public waveform builds and places one row."""
    data = {}
    intrinsic = getattr(wf, intrinsic_method)
    channels = wf.compute_tdi_channels

    def observe_intrinsic(*args, **kwargs):
        result = intrinsic(*args, **kwargs)
        t = result[0][0]
        data.update(intrinsic_samples=len(t), intrinsic_first_s_from_merger=float(t[0]),
                    intrinsic_last_s_from_merger=float(t[-1]), first_intrinsic_step_s=float(t[1] - t[0]))
        return result

    def observe_channels(*args, **kwargs):
        t, xyz = channels(*args, **kwargs)
        live = np.flatnonzero(np.any(xyz[0] != 0, axis=0))
        data.update(tdi_clock_start_s=float(t[0, 0]), first_nonzero_xyz_s=float(t[0, live[0]]),
                    last_nonzero_xyz_s=float(t[0, live[-1]]))
        return t, xyz

    with patch.object(wf, intrinsic_method, observe_intrinsic), patch.object(
        wf, "compute_tdi_channels", observe_channels
    ):
        pixels, freq, start = wf(*theta, **runtime)
    offset = (start - grid.t0) / grid.duration
    np.testing.assert_allclose(offset, np.rint(offset), atol=1e-8, rtol=0)
    np.testing.assert_allclose(freq * grid.duration, grid.bin_lo, atol=1e-8, rtol=0)
    data.update(local_start_segment=int(np.rint(offset).item()), local_segments=pixels.shape[2],
                start_freq_hz=float(wf.start_freq), coarse_grain=bool(wf.waveform.coarse_grain),
                phentax_delta_t_s=float(getattr(wf, "phentax_delta_t", wf.dt)))
    return grid.place(pixels, start)[0], data


def prepare(record, row, *, production_buffer=False):
    """Build the public models and verify their configuration against one archived source."""
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("This control requires CPU JAX with x64 enabled")
    if Path(bbh.__file__).resolve() != VALIDATION.parents[1] / "src/lisatools/sources/bbh/waveform.py":
        raise ValueError("Run with the integration checkout's waveform module")
    saved = [json.loads(line) for line in record.read_text().splitlines()]
    source = next(r for r in saved if r["kind"] == "source" and r["row"] == row)
    baseline = next(r["onfly_vs_pyresponse"] for r in saved if r["kind"] == "baseline" and r["row"] == row)
    preset = load_stft_preset("run2")
    src = load_source(os.environ["MOJITO_DATA_PATH"], "mbh", row)
    block = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")
    production = block["waveform"]
    params = dict(zip(src.names, map(float, src.theta), strict=True))
    if params != source["params"] or production != source["production"] or block["time_reference"] != "mojito":
        raise ValueError("Catalogue parameters or waveform configuration differ from the direct run")
    span = [min(src.t0, src.t_event - production["kwargs"]["Tobs"]) - DAY, max(src.t_end, src.t_event) + DAY]
    if span != source["orbit_span_s"] or src.ref_epoch != read_yaml(RUN2_YAML)["data"]["reference_time"]:
        raise ValueError("Orbit span or reference epoch differs")
    orbit = orbits(os.environ["MOJITO_DATA_PATH"], span, force_backend="cpu", **preset.orbit_kwargs())
    td = TDSettings(round(src.num * src.dt / preset.sampling_dt), preset.sampling_dt, t0=src.t0, force_backend="cpu")
    kwargs = dict(production["kwargs"], waveform_t0=src.ref_epoch, data_td_settings=td,
                  sampling_frequency=1 / td.dt, orbits=orbit, force_backend="cpu", **preset.waveform_kwargs())
    full = bbh.PhenomTHMTDIWaveform(**kwargs)
    if not production_buffer:
        kwargs.pop("buffer_time")
    for key in ("order", "run_async"):
        kwargs.pop(key)
    kwargs["waveform_kwargs"] = dict(kwargs["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=12)
    onfly = bbh.PhenomTHMTDIOnFlyWaveform(**{**kwargs, "merger_response": "onfly", "response_epoch": None})
    grid = preset.checked_grid(full)
    geometry = preset.metadata(grid)
    weights, noise = preset.noise_weights(grid, orbit, input_dt=src.dt)
    if not (geometry == source["grid"] == preset.metadata(preset.checked_grid(onfly))
            and json.loads(json.dumps(noise)) == source["noise"]
            and onfly.waveform.coarse_graining_scale_factor == source["onfly_scale"] == 12):
        raise ValueError("Grid, instrument weights configuration or coarse scale differs")
    runtime = production.get("runtime_kwargs") or {}
    binary = Path(find_spec("lisatools_backend_cpu.pycppdetector").origin)
    setup = dict(kind="setup", integration_head=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=VALIDATION, text=True).strip(),
        binary_sha256=sha256(binary.read_bytes()).hexdigest(), direct_head=saved[0]["commit"],
        direct_record_sha256=sha256(record.read_bytes()).hexdigest(), jax_version=jax.__version__,
        numpy_version=np.__version__, row=row, reference_epoch_s=src.ref_epoch, params=params,
        production=production, onfly_scale=12, orbit_span_s=span, grid=geometry, noise=noise,
        onfly_buffer_kwarg_s=kwargs.get("buffer_time"))
    return src, full, onfly, grid, weights, runtime, setup, baseline


def measure(record, emit):
    src, full, onfly, grid, weights, runtime, setup, baseline = prepare(record, 19)
    emit(setup)
    theta = tuple(np.array([v], dtype=np.float64) for v in src.theta)
    a, af = template(full, theta, runtime, grid, "wave_gen_batch")
    b, bf = template(onfly, theta, runtime, grid, "get_amp_phase")
    emit(dict(kind="observed_clocks", pyresponse=af, onfly=bf))

    def power(x):
        return 2 * np.einsum("itf,ijtf,jtf->t", x.conj(), weights, x).real

    ref, prop, err = power(a), power(b), power(b - a)
    if not np.all(np.isfinite([ref, prop, err])) or np.min([ref, prop, err]) < 0:
        raise ValueError("Invalid weighted segment powers")
    first = int(np.flatnonzero((ref > 0) | (prop > 0))[0])
    total = float(np.sqrt(err.sum()))
    mismatch = float(0.5 * power(b / np.sqrt(prop.sum()) - a / np.sqrt(ref.sum())).sum())
    emit(dict(kind="comparison", err=total, mismatch=mismatch, pyresponse_snr=float(np.sqrt(ref.sum())),
              onfly_snr=float(np.sqrt(prop.sum())), first_active_segment=first,
              first_segment_start_s=float(grid.t0 + grid.start[first] * grid.dt),
              first_pyresponse_snr=float(np.sqrt(ref[first])), first_onfly_snr=float(np.sqrt(prop[first])),
              first_fraction_squared_error=float(err[first] / err.sum()), worst_segment=int(np.argmax(err)),
              error_excluding_first=float(np.sqrt(np.delete(err, first).sum())),
              segment_weighted_error=np.sqrt(err).tolist(), direct_branch_err=baseline["err_vs_ref"],
              direct_branch_mismatch=baseline["mismatch"], delta_err=total - baseline["err_vs_ref"],
              delta_mismatch=mismatch - baseline["mismatch"], max_segment_error_difference=float(
                  np.max(np.abs(np.sqrt(err) - baseline["segment_weighted_error"])))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direct-record", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with args.out.open("x") as stream:
        measure(args.direct_record, lambda row: print(json.dumps(row, allow_nan=False), file=stream, flush=True))
