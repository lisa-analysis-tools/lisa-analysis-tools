"""Memory tiles at the executor entry points, with small CPU-only tracks."""

from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from scipy.signal.windows import hann

from lisatools.direct_stft import CellTable, CubicTracks, cubic_tracks, knot_summary, stft
from lisatools.reftemplate.grid import SegmentGrid

try:
    from tests._direct_stft_synthetic import merger_tracks
    from tests.test_direct_stft_executor import _select
except ImportError:
    from _direct_stft_synthetic import merger_tracks
    from test_direct_stft_executor import _select


@pytest.fixture(scope="module")
def source():
    nodes = merger_tracks((2500, 3500, 9500), (200, 300, 8000), t0=0)
    labels = nodes.family.copy()
    labels[7] = 0  # three slots in this row, two in its neighbours
    tracks = cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, labels)
    grid = SegmentGrid(0, 5, np.array([0, 155, 320, 516]), 256, hann(256, sym=False), 0, 129)
    return tracks, grid


@pytest.mark.parametrize("run", [stft.dense_stft, stft.direct_stft])
def test_rows_and_tiles_are_bitwise_independent(source, run):
    tracks, grid = source
    alone = np.concatenate([run(_select(tracks, [row]), grid) for row in range(3)])
    assert np.any(alone[0]) and np.any(alone[1]) and not np.any(alone[2])
    for order in ([0, 1, 2], [2, 1, 0]):
        batch = _select(tracks, order)
        reference = {}
        run(batch, grid, stats=reference)
        for limit in (17, 1000, None):
            stats = {}
            got = run(batch, grid, max_pairs=limit, stats=stats)
            np.testing.assert_array_equal(got.view(np.uint64), alone[order].view(np.uint64))
            for key in (
                "cells",
                "evaluations",
                "evaluations_full",
                "fft_points",
                "full_buffers",
                "rfft_points",
            ):
                assert stats[key] == reference[key]
            assert stats["host_steps"]["chunks"] > 0


@pytest.mark.parametrize("limit", [1, 7, 85, 2048])
def test_actual_evaluation_and_fft_tiles(source, monkeypatch, limit):
    tracks, grid = source
    summary = knot_summary(tracks)
    # Interleaved keys. Partial, overlapping and empty extents, multiple FFT lengths.
    family = np.array([1, 2, 0, 2, 1, 0, 2, 0, 0])
    cells = CellTable(
        summary.row[family],
        family,
        [1, 1, 1, 0, 1, 1, 1, 1, 3],
        [3, 0, 8, 2, 21, 21, 2, 64, 1],
        [111, 233, 237, 86, 243, 163, 205, 200, 2],
        0,
        0,
        [1, 1, 1, 4, 4, 4, 4, 8, 8],
        7,
    )
    want, info = stft.transform_cells(tracks, summary, grid, cells, None, max_pairs=None)
    calls = []

    def observe(function, record):
        def wrapped(*args, **kwargs):
            record(args)
            return function(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(stft, "evaluate", observe(stft.evaluate, lambda a: calls.append(a[1].size)))
    fft_inputs = []
    for func in ("fft", "rfft"):
        monkeypatch.setattr(
            np.fft, func, observe(getattr(np.fft, func), lambda a: fft_inputs.append(a[0].shape))
        )
    got, tiled = stft.transform_cells(tracks, summary, grid, cells, None, max_pairs=limit)
    np.testing.assert_array_equal(got, want)
    for key in (
        "energy",
        "outer_energy",
        "band_energy",
        "fft_points",
        "evaluations",
        "evaluations_full",
        "rfft_points",
        "full_buffers",
    ):
        np.testing.assert_equal(tiled[key], info[key])
    assert 0 < max(calls) <= limit
    assert tiled["host_steps"]["chunks"] == len(calls)
    assert all(batch * length <= max(limit, length) for batch, _, length in fft_inputs)
    observed_points = {}
    for batch, nch, length in fft_inputs:
        observed_points[length] = observed_points.get(length, 0) + batch * nch * length
    assert observed_points.pop(grid.nperseg) == tiled["rfft_points"]
    assert observed_points == tiled["fft_points"]


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_limit(source, limit):
    for run in (stft.direct_stft, stft.dense_stft):
        with pytest.raises(ValueError, match="max_pairs"):
            run(*source, max_pairs=limit)


def _tones():
    """Three overlapping families per row hitting the same bins. Row 1 starts mid-segment."""
    n = 768
    row = np.repeat([0, 1, 2], 5)
    labels = np.tile([0, 1, 2, 0, 0], 3)
    knots = np.arange(96)[None, :] * 48.0 + np.choose(row, [-1400, 140, 4000])[:, None]
    freq = (88.25 + 0.125 * labels) / n
    phases = 2 * np.pi * freq[:, None] * knots
    gains = (0.25 + np.arange(row.size) % 4)[:, None, None] * np.array([1.2j, -0.75, 0.6 - 1j])[
        None, :, None
    ]
    tracks = cubic_tracks(knots, np.broadcast_to(gains, (row.size, 3, 96)), phases, row, labels)
    return tracks, SegmentGrid(0, 1, np.array([0, n // 2, n]), n, hann(n, sym=False), 35, 155)


def _on_backend(tracks, xp):
    return CubicTracks(
        xp.asarray(tracks.knots),
        tuple(map(xp.asarray, tracks.envelope)),
        tuple(map(xp.asarray, tracks.phase)),
        xp.asarray(tracks.row),
        xp.asarray(tracks.family),
        tracks.num_rows,
        sample_support=None if tracks.sample_support is None else xp.asarray(tracks.sample_support),
    )


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_direct_batch_identity(backend):
    xp = np if backend == "cpu" else pytest.importorskip("cupy")
    if backend == "cuda" and xp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("requires a CUDA device")
    host, grid = _tones()
    stats = {}
    # tol 1e-4, the default before 2026-12-16, with which this fixture retries cells
    full = stft.direct_stft(_on_backend(host, xp), grid, 1e-4, max_pairs=None, stats=stats)
    assert stats["fft_points"] and stats["full_buffers"] and stats["redone"]
    assert xp.any(full[0]) and xp.any(full[1]) and not xp.any(full[2])
    for rows in ([0], [1], [2], [2, 1, 0], [0, 1, 2]):
        batch = _on_backend(_select(host, rows), xp)
        for limit in (73, 3500, None):
            got = stft.direct_stft(batch, grid, 1e-4, max_pairs=limit)
            # Compare the native bit patterns, including signed zeros. Only the bool leaves CUDA.
            assert xp.array_equal(got.view(xp.uint64), full[xp.asarray(rows)].view(xp.uint64)), (
                rows,
                limit,
            )


def test_checked_spectra_released_between_row_segments(monkeypatch):
    tracks, grid = _tones()
    limit = 73
    stats = {}
    # tol 1e-4 (the default before 2026-12-16), as in the plan of the cost bound below
    want = stft.direct_stft(tracks, grid, 1e-4, max_pairs=None, stats=stats)
    cells = stft.plan_cells(knot_summary(tracks, grid.duration), grid, 1e-4)
    dec = cells.take(cells.D > 1)
    costs = np.zeros(tracks.num_rows * grid.start.size, int)
    np.add.at(costs, dec.row * grid.start.size + dec.segment, grid.nperseg // dec.D)
    # One key can exceed the first-pass budget. Later rounds stream one FFT tile at a time.
    # Allow overlap with the last result of a generator while the next result is produced.
    bound = max(limit, costs.max()) + max(limit, max(stats["fft_points"]))
    assert costs.sum() > bound
    live = weakref.WeakValueDictionary()
    fold = stft._fold

    def measured(*args):
        values, bins = fold(*args)
        live[id(values)] = values
        assert sum(v.shape[0] * v.shape[-1] for v in live.values()) <= bound
        return values, bins

    monkeypatch.setattr(stft, "_fold", measured)
    tiled = {}
    got = stft.direct_stft(tracks, grid, 1e-4, max_pairs=limit, stats=tiled)
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))
    for key in ("fft_points", "evaluations", "redone", "check_rounds", "rfft_points"):
        assert tiled[key] == stats[key]


def test_cuda_ordered_collisions_on_strided_output():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("requires a CUDA device")
    values = np.tile([1e16 + 1j, 1 - 2j, -1e16 - 4j, 1 + 8j], 13)
    keys = np.arange(values.size) % 3
    host = np.ones(7, complex)
    np.add.at(host[::2], keys, values)
    for width in (2, 19, values.size):
        device = cp.ones(7, dtype=cp.complex128)
        for i in range(0, values.size, width):
            stft._add_at(
                device[::2], cp.asarray(keys[i : i + width]), cp.asarray(values[i : i + width])
            )
        cp.testing.assert_array_equal(device.view(cp.uint64), cp.asarray(host.view(np.uint64)))


def test_adapter_uses_workspace_for_dense_fallback(source, monkeypatch):
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    tracks, _ = source
    wave = SimpleNamespace(
        analysis_domain="STFT",
        nperseg=256,
        dt=5,
        data_t0=0,
        tukey_alpha=0.1,
        freq_min=0,
        freq_max=0.1,
        domain_settings=SimpleNamespace(N=768),
        waveform=SimpleNamespace(ells=[2], mms=[2], negative_ls=[], negative_mms=[]),
    )
    adapter = MBHDirectSTFT(wave, tol=0, max_pairs=29, stats=True)
    monkeypatch.setattr(adapter, "tracks", lambda: tracks)
    got, _, _ = adapter()
    stats = {}
    want = stft.dense_stft(tracks, adapter.grid, max_pairs=29, stats=stats)
    np.testing.assert_array_equal(got, want)
    assert adapter.last_stats["host_steps"]["chunks"] == stats["host_steps"]["chunks"] > 1
