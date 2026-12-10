"""The benchmark CLI routes both direct calls through the requested sampler."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mbh import direct_stft_benchmark as benchmark


def test_native_adapter_and_frozen_transform_use_array_dense_oracle(monkeypatch, tmp_path):
    import lisatools.direct_stft._family as family
    from lisatools.sources.bbh import direct_stft as adapter_module

    grid = SimpleNamespace(start=np.array([0]), nperseg=8, num_freqs=2)
    pixels = np.ones((1, 3, 1, 2), dtype=complex)

    class Adapter:
        def __init__(self, wf, tol, *, family_backend, **kwargs):
            self.family_backend = family_backend
            self.grid = grid

        def tracks(self, *params):
            assert self.family_backend == "native"
            return object()

        def __call__(self, *params):
            assert self.family_backend == "native"
            return pixels, np.array([0.0]), np.array([0.0])

    def direct(tracks, grid, tol, *, family_backend, stats, **kwargs):
        assert family_backend == "native"
        if stats is not None:
            stats.update(
                seconds={key: 0.0 for key, _ in benchmark.STAGES},
                fft_points={},
                rfft_points=24,
                cells=1,
                redone=0,
                full_buffers=1,
                evaluations=8,
                host_steps=dict(fft_lengths=0, chunks=1, check_rounds=0, tree_levels=1),
            )
        return pixels

    def dense(tracks, grid, *, family_backend, stats, **kwargs):
        assert family_backend == "array"
        if stats is not None:
            stats.update(evaluations=8, rfft_points=24)
        return pixels

    monkeypatch.setattr(family, "native_kernel", lambda xp: object())
    monkeypatch.setattr(adapter_module, "MBHDirectSTFT", Adapter)
    monkeypatch.setattr(benchmark, "stft_waveform", lambda *a, **k: SimpleNamespace(nperseg=8))
    monkeypatch.setattr(benchmark, "waveform_grid_specs", lambda alpha: {"hann": (1, 4, "hann")})
    monkeypatch.setattr(benchmark, "direct_stft", direct)
    monkeypatch.setattr(benchmark, "dense_stft", dense)
    out = tmp_path / "bench.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--source",
            "waveform",
            "--systems",
            "mbh_1e6_5e5_tm20",
            "--grids",
            "hann",
            "--family-backend",
            "native",
            "--max-depth",
            "1",
            "--repeat",
            "1",
            "--require-measured",
            "--out",
            str(out),
        ],
    )
    benchmark.main()
    record = json.loads(out.read_text())
    assert record["family_backend"] == "native" and record["dense_family_backend"] == "array"
    assert record["within_tol"] and record["depth"] == 1
    assert record["adapter_worst_segment_l2"] == 0
    assert len(record["seconds"]["adapter"]) == len(record["seconds"]["direct"]) == 1


@pytest.mark.parametrize("strict", [False, True])
def test_oom_preserves_records_and_finishes_remaining_cases(monkeypatch, tmp_path, strict):
    grid = SimpleNamespace(start=np.array([0]), nperseg=8, num_freqs=2)
    monkeypatch.setattr(benchmark, "cached_batch", lambda rows, xp: object())
    monkeypatch.setattr(benchmark, "prototype_grids", lambda alpha: {"hann": grid})

    def bench(tracks, grid, tol, depth, *args, **kwargs):
        if depth == 0:
            raise MemoryError("simulated allocation failure")
        return {"status": "measured", "within_tol": False}

    monkeypatch.setattr(benchmark, "bench", bench)
    out = tmp_path / "bench.jsonl"
    argv = ["bench", "--systems", "mbh_1e6_5e5_tm20", "--grids", "hann",
            "--max-depth", "0", "1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    if strict:
        argv.append("--require-measured")
        with pytest.raises(SystemExit, match="1 of 2") as exc:
            benchmark.main()
        assert exc.value.code != 0
    else:
        benchmark.main()
    cases = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["depth"], r["status"]) for r in cases] == [(0, "out_of_memory"), (1, "measured")]
