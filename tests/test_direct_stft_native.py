"""Numerical, workspace and stream contracts of the native direct family sampler."""

from types import SimpleNamespace

import numpy as np
import pytest

from lisatools.direct_stft import CubicTracks, stft
from lisatools.direct_stft._family import native_kernel
from lisatools.direct_stft._tiling import Workspace

try:
    from tests.test_direct_stft_batch import _on_backend, _select, _tones
except ImportError:
    from test_direct_stft_batch import _on_backend, _select, _tones


def _check_templates(xp, tol):
    host, grid = _tones()
    oracle = stft.direct_stft(host, grid, tol)
    single = xp.concatenate(
        [
            stft.direct_stft(
                _on_backend(_select(host, [r]), xp), grid, tol, family_backend="native"
            )
            for r in range(3)
        ]
    )
    xp.testing.assert_allclose(single, xp.asarray(oracle), atol=2.0e-12, rtol=2.0e-13)
    for order, limit in (([0, 1, 2], 97), ([2, 1, 0], None)):
        got = stft.direct_stft(
            _on_backend(_select(host, order), xp),
            grid,
            tol,
            max_pairs=limit,
            family_backend="native",
        )
        xp.testing.assert_array_equal(
            got.view(xp.uint64), single[xp.asarray(order)].view(xp.uint64)
        )


@pytest.mark.parametrize("tol", [0.0, 1.0e-4])
def test_native_mixed_templates(tol):
    _check_templates(np, tol)


def test_native_tile_budget_and_cache(monkeypatch):
    tracks, grid = _tones()
    prepare = stft.prepare_family_track
    sizes, packed = [], []

    def counted(*args):
        packed.append(1)
        evaluate = prepare(*args)

        def record(sums, family, times, het, start, stop):
            sizes.append(family.size * (stop - start))
            return evaluate(sums, family, times, het, start, stop)

        return record

    monkeypatch.setattr(stft, "prepare_family_track", counted)
    stats = {}
    # tol 1e-4, the default before 2026-12-16, with which this fixture retries cells
    stft.direct_stft(tracks, grid, 1e-4, stats=stats, max_pairs=97, family_backend="native")
    assert len(packed) == 1
    assert 0 < max(sizes) <= 97
    assert len(sizes) == stats["host_steps"]["chunks"]
    assert stats["fft_points"] and stats["redone"] and stats["full_buffers"]


@pytest.mark.parametrize("configured", [False, True])
def test_mbh_adapter_unequal_parts(configured):
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    # Two opposite-m members per binary. build_tdi_tracks returns the parts in
    # reverse order with genuine-length spline arrays, as the waveform can.
    def build(rows):
        parts = []
        for batch, row in reversed(list(enumerate(rows))):
            x = np.arange(4 + 5 * row, dtype=float) * 11.5 + 13 * row
            knots = np.stack((x, x))
            z = (
                np.array([0.1 + 0.4j, -0.3j])[:, None, None]
                * (1 + 0.01 * knots[:, None, :])
                * np.array([1.0, -0.7])[None, :, None]
            )
            slope = np.broadcast_to(np.array([0.15, -0.15])[:, None], knots.shape)
            cs = [
                np.concatenate((v.real, v.imag), axis=1)
                for v in (z, 0.002 * z, 0.0001j * z, -1.0e-6 * z)
            ]
            ps = [slope * knots, slope, 1.0e-4 * slope, 2.0e-6 * slope]
            names = ("y", "c1", "c2", "c3")
            output = SimpleNamespace(
                x=knots,
                fill_splines=True,
                tdi_envelope_spl=SimpleNamespace(**dict(zip(names, cs))),
                phase_ref_spl=SimpleNamespace(**dict(zip(names, ps))),
            )
            if configured:
                output.sample_support = np.tile([x[1], x[-2]], (2, 1))
            parts.append((np.arange(2 * batch, 2 * batch + 2), SimpleNamespace(output=output)))
        return SimpleNamespace(parts=parts, num_modes=2, num_binaries=len(rows))

    wf = SimpleNamespace(
        analysis_domain="STFT",
        nperseg=64,
        dt=1.0,
        data_t0=0.0,
        domain_settings=SimpleNamespace(N=192),
        tukey_alpha=0.1,
        freq_min=0.0,
        freq_max=0.5,
        build_tdi_tracks=build,
        waveform=SimpleNamespace(ells=[2], mms=[2], negative_ls=[2], negative_mms=[-2]),
    )
    oracle = MBHDirectSTFT(wf, tol=0.0)
    native = MBHDirectSTFT(wf, tol=0.0, family_backend="native", max_pairs=19)
    single = np.concatenate([native([row])[0] for row in (0, 1)])
    assert np.any(single[0]) and np.any(single[1])
    for rows in ([0, 1], [1, 0]):
        if configured:
            bounds = [[11.5 + 13 * r, (2 + 5 * r) * 11.5 + 13 * r] for r in rows]
            np.testing.assert_array_equal(
                native.tracks(rows).sample_support, np.repeat(bounds, 2, axis=0)
            )
        got, freq, start = native(rows)
        expected, oracle_freq, oracle_start = oracle(rows)
        np.testing.assert_array_equal(got.view(np.uint64), single[rows].view(np.uint64))
        np.testing.assert_allclose(got, expected, rtol=2e-14, atol=2e-14)
        np.testing.assert_array_equal(freq, oracle_freq)
        np.testing.assert_array_equal(start, oracle_start)


def _samples():
    rng = np.random.default_rng(128)
    k, h, n = 23, 3, 37
    # Distinct native clocks, unequal runs of leading repeats and arbitrary
    # cubics. Discontinuous intervals make an off-by-one visible at every knot.
    knots = 1.0e8 + np.cumsum(rng.uniform(0.25, 2.0, (k, n)), axis=1)
    for i, row in enumerate(knots):
        row[: i % 5] = row[i % 5]
    coeff = rng.normal(size=(4, k, h, n)) + 1j * rng.normal(size=(4, k, h, n))
    phi = rng.uniform(-5.0, 5.0, (4, k, n))
    phi[:, 0] *= 3.0e11  # rounded products matter before reducing large phases
    tracks = CubicTracks(knots, tuple(coeff), tuple(phi), np.zeros(k, int), np.zeros(k, int), 1)
    members = np.full((2, k), -1, dtype=np.int64)
    members[0] = rng.permutation(k)
    members[1, :2] = [3, 0]
    summary = SimpleNamespace(
        members=members, conj=rng.integers(2, size=k).astype(bool), sample_support=None
    )
    boundaries = knots.ravel()
    t = np.concatenate(
        (
            boundaries,
            np.nextafter(boundaries, -np.inf),
            np.nextafter(boundaries, np.inf),
            rng.uniform(knots.min() - 3, knots.max() + 3, 1501),
        )
    )
    family = rng.integers(2, size=t.size, dtype=np.int64)
    return tracks, summary, family, t


@pytest.mark.parametrize("real", [False, True])
def test_member_order_knots_and_support(real):
    tracks, summary, family, times = _samples()
    het = None if real else (times - 1.0e8) ** 2
    oracle = np.stack(
        stft._family_track(tracks, summary, family, times, het, Workspace(None), real)
    )
    full = stft._family_track(tracks, summary, family, times, het, Workspace(None, "native"), real)
    np.testing.assert_allclose(full, oracle, atol=1e-13, rtol=5e-14)
    # Force member tiles narrower than the 23-member family. Feed strided queries.
    work = Workspace(3 * family.size, "native")
    rev = slice(None, None, -1)
    got = stft._family_track(
        tracks, summary, family[rev], times[rev], None if real else het[rev], work, real
    )
    np.testing.assert_array_equal(got[:, rev].view(np.uint64), full.view(np.uint64))
    assert work.chunks == (summary.members.shape[1] + 2) // 3


def _buffers(xp):
    knots = xp.asarray([[0.0, 0.0, 1.0, 3.0], [0.0, 2.0, 4.0, 5.0]])
    rng = np.random.default_rng(85)
    c = xp.asarray(rng.normal(size=(2, 2, 4, 4)) + 1j * rng.normal(size=(2, 2, 4, 4)))
    phase = xp.asarray(rng.uniform(size=(2, 4, 4)))
    return [
        xp.zeros((2, 6, 2)),
        knots,
        c,
        phase,
        xp.asarray([[0, 1], [1, -1]], dtype=xp.int64),
        xp.asarray([False, True]),
        xp.asarray([0, 1, 1, 0, 1, 0], dtype=xp.int64),
        xp.asarray([0.0, 1.0, 2.0, 3.0, 5.0, 8.0]),
        xp.arange(6, dtype=xp.float64) / 5,
    ]


def test_binding_validation_and_readonly():
    kernel = native_kernel(np)
    args = _buffers(np)
    for a in args[1:]:
        a.setflags(write=False)
    kernel(*args, 0, 2)
    assert np.isfinite(args[0]).all() and args[0].any()
    for pos, bad, error in (
        (6, args[6].astype(np.int32), TypeError),
        (0, args[0][:, :, ::-1], TypeError),
        (0, args[0][:0], ValueError),
        (8, args[8][1:], ValueError),
        (1, args[1][:1], ValueError),
        (8, args[0].ravel()[:6], ValueError),
    ):
        altered = args.copy()
        altered[pos] = bad
        with pytest.raises(error):
            kernel(*altered, 0, 2)
    with pytest.raises(ValueError):
        kernel(*args, 1, 3)
    before = args[0].copy()
    kernel(*args, 1, 1)
    np.testing.assert_array_equal(args[0], before)


def test_invalid_indices_confined_to_query():
    kernel = native_kernel(np)
    args = _buffers(np)
    args[6][:] = [0, -1, 1, 200, 0, 1]
    args[4][1, 0] = 2**60
    kernel(*args, 0, 2)
    invalid = np.isnan(args[0])
    assert invalid[:, [1, 2, 3, 5], :].all()
    assert not invalid[:, [0, 4], :].any()


def test_cuda_family_track():
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not count:
        pytest.skip("CUDA device unavailable")

    host = _buffers(np)
    _, knots, c, phi, members, conj, family, times, het = host
    tracks = CubicTracks(
        knots,
        tuple(np.moveaxis(c, -1, 0)),
        tuple(np.moveaxis(phi, -1, 0)),
        np.zeros(2, int),
        np.zeros(2, int),
        1,
    )
    oracle = np.stack(
        stft._family_track(
            tracks, SimpleNamespace(members=members, conj=conj), family, times, het, Workspace(None)
        )
    )
    kernel = native_kernel(cp)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        args = _buffers(cp)
        stream.synchronize()
        # A wrong-stream launch or host read inside the binding breaks replay.
        stream.begin_capture()
        kernel(*args, 0, 2)
        graph = stream.end_capture()
        args[0].fill(0.0)
        graph.launch(stream)
        done = stream.record()
    consumer = cp.cuda.Stream(non_blocking=True)
    with consumer:
        consumer.wait_event(done)
        cp.testing.assert_allclose(args[0], cp.asarray(oracle), atol=2e-14, rtol=2e-14)
        # Caller-owned strided queries need temporary contiguous buffers on this stream.
        # Release those buffers and reuse the pool before waiting for the result.
        tracks, summary, family, times = _samples()
        het = (times - 1.0e8) ** 2
        oracle = np.stack(stft._family_track(tracks, summary, family, times, het, Workspace(None)))
        f, t, angle = (cp.asarray(v)[::-1] for v in (family, times, het))
        got = stft._family_track(
            _on_backend(tracks, cp),
            SimpleNamespace(
                members=cp.asarray(summary.members),
                conj=cp.asarray(summary.conj),
                sample_support=None,
            ),
            f,
            t,
            angle,
            Workspace(None, "native"),
        )
        cp.empty_like(t).fill(cp.nan)
        cp.testing.assert_allclose(got[:, ::-1], cp.asarray(oracle), atol=1e-13, rtol=5e-14)
        _check_templates(cp, 1.0e-4)

        try:
            from tests.test_direct_stft_support import supported_tones
        except ImportError:
            from test_direct_stft_support import supported_tones
        host, grid, want = supported_tones([1, 0, 2])
        for tol in (0.0, 1.0e-4):
            got = stft.direct_stft(_on_backend(host, cp), grid, tol, family_backend="native")
            norm = np.linalg.norm(want, axis=(1, 3))
            error = np.linalg.norm(cp.asnumpy(got) - want, axis=(1, 3))
            assert np.all(error <= max(tol, 3.0e-12) * norm)
