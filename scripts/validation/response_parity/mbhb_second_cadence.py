"""The MBHB on-the-fly defaults at a 2.5 s cadence against dense production on one Run 2 row.

The Run 2 STFT (1-day segments, band and taper from global.yaml) at the data's own 2.5 s
cadence, on the row's catalogue window. Three public models: dense production
(``PhenomTHMTDIWaveform`` with the mbh.yaml block), the on-the-fly defaults (bounded merger,
merger-day clock) and the on-the-fly opted out (``merger_response="onfly"``,
``response_epoch=None``). Both on-the-fly models are scored against production at the
reference and at the archived S2 random-0 proposals at 1x and 10x, with the errors and the
change errors of mbhb_output_catalogue.py.

The Run 2 noise helper needs the 5 s analysis cadence and its decimation filters. Here the
weights come from the Run 2 XYZ sensitivity at 2.5 s without filter or alias terms (the brick
is not decimated). Both models use the same weights, so the numbers compare them with each
other, not with the 5 s receipts in absolute value.

    MOJITO_DATA_PATH=/path/to/mojito_light_2p5s JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \\
        python scripts/validation/response_parity/mbhb_second_cadence.py --index 19 \\
        --out scripts/validation/response_parity/mbhb_output_results/cadence-2p5s/row-19.jsonl
"""
import argparse
import dataclasses
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import jax
import numpy as np

from mbhb_output_changes import VALIDATION, digest, measure_residual
from mbh_heterodyne_vs_production import archived_steps, evaluate, selected_trials
from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_run2_noise import run2_armlength
from mojito_sources import DAY, load_source, orbits
from lisatools.domains import STFTSettings, TDSettings
from lisatools.globalfit.stock.l2d.io import read_yaml
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.sources.bbh import waveform as bbh
from lisatools.sources.bbh.merger_response import minimum_receiver_buffer

CADENCE = 2.5
NOISE = "Run 2 XYZ sensitivity at 2.5 s, no decimation filters, no alias term"
FIVE_S = Path(__file__).resolve().parent / "mbhb_output_results" / "combined"
SETTINGS = ("response_epoch", "merger_response", "merger_backend", "merger_order", "buffer_time")


def build_models(src, preset, production):
    """Dense production and the two on-the-fly objects, as mbhb19_response_baseline.prepare."""
    span = [min(src.t0, src.t_event - production["kwargs"]["Tobs"]) - DAY,
            max(src.t_end, src.t_event) + DAY]
    orbit = orbits(os.environ["MOJITO_DATA_PATH"], span, force_backend="cpu",
                   **preset.orbit_kwargs())
    td = TDSettings(round(src.num * src.dt / CADENCE), CADENCE, t0=src.t0, force_backend="cpu")
    kwargs = dict(production["kwargs"], waveform_t0=src.ref_epoch, data_td_settings=td,
                  sampling_frequency=1 / td.dt, orbits=orbit, force_backend="cpu",
                  **preset.waveform_kwargs())
    dense = bbh.PhenomTHMTDIWaveform(**kwargs)
    for key in ("order", "run_async"):
        kwargs.pop(key)
    kwargs["waveform_kwargs"] = dict(kwargs["waveform_kwargs"], coarse_grain=True,
                                     coarse_graining_scale_factor=12)
    default = bbh.PhenomTHMTDIOnFlyWaveform(**kwargs)
    opted_out = bbh.PhenomTHMTDIOnFlyWaveform(
        **{**kwargs, "merger_response": "onfly", "response_epoch": None})
    assert tuple(getattr(default, k) for k in SETTINGS) == (
        "merger_day", "production", "array", 20, 15000)
    assert (opted_out.response_epoch, opted_out.merger_response, opted_out.buffer_time) == (
        None, "onfly", 15000)
    assert (default.waveform.coarse_graining_scale_factor
            == opted_out.waveform.coarse_graining_scale_factor == 12)
    grids = [preset.checked_grid(m) for m in (dense, default, opted_out)]
    if any(preset.metadata(g) != preset.metadata(grids[0]) for g in grids[1:]):
        raise ValueError("The three models do not share one STFT grid")
    return orbit, span, td, dense, default, opted_out, grids[0]


def noise_weights(config, preset, orbit, td, grid):
    """Run 2 XYZ sensitivity on the 2.5 s grid: no filter or alias response, psd.yaml
    injection, zero foreground. Returns CPU weights (3, 3, NT, NF) and the setup to record."""
    if (orbit.xp is not np or orbit.frame != config["data"]["orbits"]["frame"]
            or orbit.armlength != run2_armlength()):
        raise ValueError("Expected a CPU ICRS orbit with armlength=run2_armlength()")
    sensitivity = config["sensitivity"]
    if sensitivity["class"] != "XYZSensitivityBackend" or not config["window"]["normalize"]:
        raise ValueError("Expected the Run 2 XYZ sensitivity and its sample window")
    kwargs = dict(sensitivity["kwargs"])
    kwargs.pop("galactic_grid_kwargs")
    assert (preset.segment_s, preset.freq_min, preset.freq_max) == (86400.0, 1e-4, 0.09999)
    factory = STFTSettings.make_factory(preset.segment_s, preset.freq_min, preset.freq_max)
    # The factory uses the start and length when the cadence is supplied.
    settings = factory(np.broadcast_to(td.t0, (td.N,)), CADENCE, "cpu")
    if (settings.t0 != grid.t0 or settings.NT != len(grid.start)
            or settings.active_slice != slice(grid.bin_lo, grid.bin_lo + grid.num_freqs)):
        raise ValueError("The noise grid differs from the template grid")
    injection = read_yaml(RUN2_YAML.parent / "blocks/psd.yaml")["injection"]
    psd = np.asarray([10.0 ** injection[key] for key in ("logS_oms", "logS_tm")], dtype=float)
    backend = XYZSensitivityBackend(orbits=orbit, settings=settings, data_td_settings=td,
                                    force_backend="cpu", window_values=grid.window, **kwargs)
    sens = backend("run2_2p5s", psd)
    weights = (2 * settings.df) * np.asarray(sens.invC)
    if (weights.shape != (3, 3, len(grid.start), grid.num_freqs)
            or not np.all(np.isfinite(weights))):
        raise ValueError(f"Invalid noise weights of shape {weights.shape}")
    setup = dict(run_config="mojito_input/mojito_run_2/global.yaml",
                 noise_backend=type(backend).__name__, force_backend="cpu",
                 armlength_m=orbit.armlength, orbit_frame=orbit.frame, analysis_dt_s=td.dt,
                 segments=int(settings.NT), bin_lo=int(settings.ind_min),
                 num_freqs=int(settings.NF_active), df_hz=settings.df, sensitivity_kwargs=kwargs,
                 filters_response=None, alias_frequencies=None, psd_params=psd.tolist(),
                 psd_source="psd.yaml injection", galfor_params=None,
                 foreground="zero foreground", window_values="template grid window",
                 weights_sha256=digest(weights))
    return weights, setup


def run(row, emit):
    start = perf_counter()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("This measurement requires CPU JAX with x64 enabled")
    own = VALIDATION.parents[1] / "src/lisatools/sources/bbh/waveform.py"
    if Path(bbh.__file__).resolve() != own:
        raise ValueError("Run with this checkout's waveform module")
    config = read_yaml(RUN2_YAML)
    preset = dataclasses.replace(load_stft_preset("run2"), name="run2-2p5s", sampling_dt=CADENCE)
    src = load_source(os.environ["MOJITO_DATA_PATH"], "mbh", row)
    block = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")
    production = block["waveform"]
    if src.dt != CADENCE:
        raise ValueError(f"Expected the undecimated {CADENCE} s brick, got {src.dt} s")
    if block["time_reference"] != "mojito" or src.ref_epoch != config["data"]["reference_time"]:
        raise ValueError("Time reference or reference epoch differs from Run 2")
    if (production["kwargs"]["order"], production["kwargs"]["buffer_time"]) != (20, 15000):
        raise ValueError("Expected order 20 and buffer_time 15000 in the Run 2 MBH block")

    table, steps = archived_steps(f"S2_mbh{row}")
    proposals = selected_trials(src.theta, steps, ["random 0"], [1, 10])
    trials = [(0, src.theta)] + [(s, t) for _, s, t in proposals]
    assert [s for s, _ in trials] == [0, 1, 10]
    five_s_file = FIVE_S / f"row-{row:02d}.jsonl"
    five_s = {r["scale"]: r for r in map(json.loads, five_s_file.read_text().splitlines())
              if r["kind"] == "point"}
    if sorted(five_s) != [0, 1, 10] or any(
            digest(t) != five_s[s]["theta_sha256"] for s, t in trials):
        raise ValueError(f"The parameter points differ from {five_s_file}")

    orbit, span, td, dense, default, opted_out, grid = build_models(src, preset, production)
    weights, noise_setup = noise_weights(config, preset, orbit, td, grid)
    kw = production.get("runtime_kwargs") or {}

    from lisatools.response import local_clock, tdionfly
    from lisatools.sources import waveformbase
    from lisatools.sources.bbh import merger_response
    modules = (local_clock, tdionfly, waveformbase, bbh, merger_response)
    binary = Path(find_spec("lisatools_backend_cpu.pycppdetector").origin)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=VALIDATION, text=True)
    models = (("default", default), ("opted_out", opted_out))
    emit(dict(kind="setup", row=row, integration_head=head.strip(),
              source_sha256={m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                             for m in modules},
              binary_sha256=sha256(binary.read_bytes()).hexdigest(), jax_version=jax.__version__,
              numpy_version=np.__version__,
              params=dict(zip(src.names, map(float, src.theta), strict=True)),
              production=production, onfly_scale=12, input_dt_s=src.dt, orbit_span_s=span,
              preset=dataclasses.asdict(preset), grid=preset.metadata(grid),
              grid_sha256=digest(grid.times(np.arange(len(grid.start)))),
              receiver_minimum_buffer_s=minimum_receiver_buffer(orbit, td.dt, default.merger_order),
              models={name: {k: getattr(m, k) for k in SETTINGS} for name, m in models},
              noise=NOISE, noise_setup=noise_setup, step_table=table,
              five_s_receipt=five_s_file.relative_to(VALIDATION).as_posix(),
              five_s_sha256=sha256(five_s_file.read_bytes()).hexdigest()))

    for scale, theta in trials:
        oracle, oracle_info = evaluate(dense, theta, kw, grid)
        args = tuple(np.asarray([v]) for v in theta[-3:])
        merger = default.waveform_t0 + theta[-1] + default.detector_frame_delay(*args).item()
        day = int(np.floor((merger - grid.t0) / grid.duration))
        if not 0 <= day < len(grid.start):
            raise ValueError("Merger day outside observation")
        fits = {name: evaluate(model, theta, kw, grid) for name, model in models}
        if scale == 0:
            ref_oracle, ref_day = oracle, day
            ref_fits = {name: fit for name, (fit, _) in fits.items()}
        days = sorted({ref_day, day})
        origin = default._response_origins(np.atleast_1d(theta[-1]), 1)[0]
        record = dict(kind="point", scale=scale, theta_sha256=digest(theta), merger_day=day,
                      default_origin_s=float(origin), production_sha256=oracle_info["pixel_sha256"],
                      production_evaluation_s=oracle_info["elapsed_s"])
        for name, (fit, info) in fits.items():
            record[name] = measure_residual(fit - oracle, weights, [day])
            record[f"{name}_change"] = measure_residual(
                (fit - ref_fits[name]) - (oracle - ref_oracle), weights, days) if scale else None
            record[f"{name}_sha256"] = info["pixel_sha256"]
            record[f"{name}_evaluation_s"] = info["elapsed_s"]
        emit(record)
    emit(dict(kind="complete", elapsed_s=perf_counter() - start,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
              (1 if sys.platform == "darwin" else 1024)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, required=True, choices=range(20))
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    with ns.out.open("x") as stream:
        run(ns.index, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
