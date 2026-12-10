"""Full-window CPU x64 receiver parity on the two archived Run 2 row-19 draws.

Use RUN_MBH_MERGER_RUN2=1 and MOJITO_DATA_PATH. Set MBH_MERGER_RECEIPT to a
fresh JSONL path to keep the numerical measurements; run under the serial lock.
"""

from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def public(wf, theta, grid):
    receiver = wf._merger_receiver
    apply = receiver._apply_response
    build = wf._production_tracks
    geometry = {}

    def record_labels(*args, **kw):
        clock, xyz = apply(*args, **kw)
        geometry.update(first_sample_index=int(kw["first_sample_index"]),
                        detector_label_sha256=digest(clock), detector_samples=clock.size)
        return clock, xyz

    def record_span(*args, **kw):
        tracks, bounded = build(*args, **kw)
        assert bounded is not None
        geometry["merger_sample_range"] = [int(bounded.first), int(bounded.stop)]
        return tracks, bounded

    with patch.object(receiver, "_apply_response", record_labels), patch.object(wf, "_production_tracks", record_span):
        p, frequency, start = wf(*(np.asarray([v]) for v in theta))
    geometry.update(frequency_hz=frequency.item(), start_s=start.item(), local_shape=list(p.shape))
    return grid.place(p, start)[0], geometry


@pytest.mark.skipif(os.getenv("RUN_MBH_MERGER_RUN2") != "1", reason="opt-in Run 2 waveform fixture")
def test_row19_receiver_parity(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    validation = root / "scripts" / "validation"
    monkeypatch.syspath_prepend(str(validation))
    import jax
    import mbh_knot_timing as timing
    from mbh_knot_sweep import norm, normalized_mismatch, squared_norm
    from mbh_native_hermite import archived_steps, selected_trials
    from mbh_stft_preset import load_stft_preset
    from mojito_sources import load_source
    from lisatools.sources.bbh import merger_response

    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    assert Path(merger_response.__file__).resolve().is_relative_to(root / "src")
    args = SimpleNamespace(backend="cpu", merger_backend="array", merger_response="production",
                           stage="production", stft_preset="run2", mojito=os.environ["MOJITO_DATA_PATH"])
    stored = validation / "response_parity/production_merger/row-19.jsonl"
    archive = [json.loads(s) for s in stored.read_text().splitlines()]
    saved = {r["scale"]: r for r in archive if r["kind"] == "comparison"}
    clocks = {r["scale"]: r["new"] for r in map(json.loads, stored.with_name("clock-audit.jsonl").read_text().splitlines())
              if r["row"] == 19}
    src = load_source(args.mojito, "mbh", 19)
    native, inner, settings = timing.prepare(args, src, np)
    assert json.loads(json.dumps(settings["noise"])) == archive[0]["noise"]
    grid = load_stft_preset("run2").checked_grid(native)
    alternate = type(native)(**{**native.kwargs, "merger_backend": "jax"})
    table, sigma = archived_steps("S2_mbh19")
    trials = [("reference", 0, src.theta), *selected_trials(src.theta, sigma, ["random 0"], [1])]
    assert len(trials) == 2 and table == archive[0]["step_table"]
    sources = ["src/lisatools/sources/bbh/merger_response.py", "src/lisatools/sources/bbh/waveform.py",
               "src/lisatools/sources/waveformbase.py", "src/lisatools/response/directresponse.py",
               "src/lisatools/jax/response/direct.py", "src/lisatools/jax/response/spline.py"]
    dest = Path(os.getenv("MBH_MERGER_RECEIPT", tmp_path / "row-19.jsonl"))
    with dest.open("x") as stream:
        def emit(**fields):
            print(json.dumps(fields, allow_nan=False), file=stream, flush=True)

        emit(kind="setup", row=19, archive=stored.relative_to(root).as_posix(),
             archive_sha256=sha256(stored.read_bytes()).hexdigest(),
             source_sha256={s: sha256((root / s).read_bytes()).hexdigest() for s in sources},
             checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
             binary_sha256=sha256(Path(find_spec("lisatools_backend_cpu.pycppdetector").origin).read_bytes()).hexdigest(),
             test_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), numpy_version=np.__version__,
             jax_version=jax.__version__, precision="binary64", waveform_backend=native.backend_name,
             compiled_receiver=native._merger_receiver.backend_name, jax_receiver=alternate._merger_receiver.backend_name,
             jax_device=str(alternate._merger_device), grid=archive[0]["grid"], stage="production")
        for label, scale, theta in trials:
            gold, labels = public(native, theta, grid)
            test, jax_labels = public(alternate, theta, grid)
            assert alternate._merger_receiver.response.y_gw_flat.devices() == {alternate._merger_device}
            delta = test - gold
            power = squared_norm(inner, gold)
            error = norm(inner, delta)
            gold_hash = digest(gold)
            emit(kind="comparison", draw=label, scale=scale, theta_sha256=digest(theta),
                 labels_equal=jax_labels == labels, labels=labels, jax_labels=jax_labels,
                 archived_pixels_equal=gold_hash == saved[scale]["candidate_sha256"],
                 compiled_sha256=gold_hash, jax_sha256=digest(test),
                 compiled_norm=power**0.5, weighted_error=error, max_pixel=float(abs(delta).max()),
                 normalized_mismatch=normalized_mismatch(inner, test, gold, delta, error, power),
                 differential_error=norm(inner, delta - reference_delta) if scale else None)
            assert labels["detector_label_sha256"] == clocks[scale]["clock_sha256"]
            assert labels == jax_labels and labels["merger_sample_range"] == saved[scale]["merger_sample_range"]
            assert gold_hash == saved[scale]["candidate_sha256"] and digest(theta) == saved[scale]["theta_sha256"]
            assert error < 1e-8 * power**0.5
            if scale == 0:
                reference_delta = delta
        emit(kind="complete", comparisons=len(trials))
