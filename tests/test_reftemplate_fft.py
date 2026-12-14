import numpy as np
import pytest

from lisatools.reftemplate.grid import SegmentGrid
from lisatools.reftemplate._fft import ExactSegmentFFT, aligned_stft


def grid():
    return SegmentGrid(97740739.827664, 5.0, np.arange(6) * 32, 32, np.hanning(32), 2, 11)


@pytest.mark.parametrize("offset,count", [(-32, 128), (32, 96), (224, 32), (0, 192)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_aligned(offset, count, dtype):
    g = grid()
    rng = np.random.default_rng(42)
    dh = rng.normal(size=(3, 3, count)).astype(dtype)
    times = g.t0 + (offset + np.arange(count)) * g.dt
    expected = np.zeros((3, 3, 6, 32), dtype=dtype)
    first, end = max(offset, 0), min(offset + count, 192)
    if first < end:
        expected.reshape(3, 3, -1)[..., first:end] = dh[..., first-offset:end-offset]
    expected *= g.window
    expected = (g.dt * np.fft.rfft(expected, axis=-1))[..., 2:13]
    fn = aligned_stft(g, np, max_elements=250)
    out = fn(times, dh)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(fn(times, dh[[2, 0]]), out[[2, 0]])
    assert fn(times + g.dt, dh) is None  # caller owns the unaligned-grid path


def test_exact_channel_blocks_and_reordered_rows():
    g = grid()
    seg = np.array([0, 2, 3, 5])
    class Tracks:
        def exact_channels(self, row, t):
            return np.cos(((t - g.t0) / g.dt)[None, :] / np.arange(4, 7)[:, None] + row)
    tracks = Tracks()
    rows = np.array([2, 0])
    times = g.times(seg)
    expected = np.stack([g.transform(tracks.exact_channels(i, times.ravel())
                                     .reshape(3, *times.shape)) for i in rows])
    op = ExactSegmentFFT(g, seg, step=3, channels=3, max_elements=400, xp=np)
    result = np.empty_like(expected)
    for rr, ss, pixels in op.blocks(tracks, rows):
        result[rr, :, ss] = pixels
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_segment_delta_includes_exact_segments(device):
    from lisatools import get_backend
    from tests.test_reftemplate_segment_tables import _chirps, _grid, _referenced, SEGMENT, TAIL
    from lisatools.reftemplate.segment_tables import SegmentTables

    if device == "cuda":
        from tests.test_emri_mode_sum_kernel import _gpu_backend

        device = _gpu_backend()
        if device is None:
            pytest.skip("CUDA backend unavailable")
    backend = get_backend(device)
    xp = backend.xp
    g = _grid()
    ctor = dict(n_side=30, precision="double", max_elements=200_000)
    array = _referenced(g, **ctor)
    native = SegmentTables(g, tail=TAIL, xp=xp,
                           native_kernel=backend.reftemplate_segment_tables, **ctor)

    def external_tracks(offsets):
        state = _chirps(offsets)
        exact = state.exact_channels
        # The synthetic source is NumPy; its grid and FFT are owned by the tested backend.
        state.exact_channels = lambda row, t: xp.asarray(exact(row, t.get() if hasattr(t, "get") else t))
        return state

    zero = (0.0, 0.0, 0.0)
    native.set_reference(external_tracks(zero), lambda _: external_tracks(zero))
    assert 0 < native._exact.size < len(g.start)
    offsets = [(1e-3, 0.15 / (np.pi * SEGMENT), 0.0), zero]
    def run(correction, parameters):
        tracks = external_tracks(parameters) if correction is native else _chirps(parameters)
        return correction.delta(correction.relative_envelope(tracks), tracks, np.arange(tracks.num_rows))

    actual = run(native, offsets)
    xp.testing.assert_allclose(actual, xp.asarray(run(array, offsets)), rtol=2e-10, atol=1e-10)
    xp.testing.assert_array_equal(actual[1], 0)
    xp.testing.assert_array_equal(run(native, offsets[::-1]), actual[::-1])
    xp.testing.assert_array_equal(run(native, offsets[0]), actual[:1])
