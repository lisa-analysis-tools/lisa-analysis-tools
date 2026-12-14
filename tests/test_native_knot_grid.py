import pickle

import numpy as np
import pytest

from lisatools.reftemplate import NativeKnotGrid
from lisatools.sources import waveformbase


def test_native_subset_and_edge_duration():
    times = np.array([0., .1, .2, .5, 1., 3., 6., 9., 10., 14., 14.5, 15.])
    selector = NativeKnotGrid(4, edge_seconds=.5)
    np.testing.assert_array_equal(selector(times, None, None), times[[0, 1, 2, 3, 4, 8, 10, 11]])
    assert pickle.loads(pickle.dumps(selector)) == selector
    np.testing.assert_array_equal(NativeKnotGrid(1)(times, None, None), times)
    np.testing.assert_array_equal(NativeKnotGrid(32)(times, None, None), times[[0, 1, -2, -1]])


def test_near_native_density_skips_only_one_in_eight_interior_knots():
    times = np.arange(32.)
    grid = NativeKnotGrid(8, edge_seconds=7, keep=7)
    np.testing.assert_array_equal(grid(times, None, None), np.delete(times, [15, 23]))
    with pytest.raises(ValueError):
        NativeKnotGrid(4, keep=5)


@pytest.mark.parametrize("stride,edge", [(0, 0), (1.5, 0), (True, 0), (2, -1), (2, np.inf)])
def test_invalid_density(stride, edge):
    with pytest.raises(ValueError):
        NativeKnotGrid(stride, edge_seconds=edge)


class _GridWaveform(waveformbase.TDTDIOnFlyWaveformBase):
    """Run the waveform's grid preparation up to the response call."""

    xp = np
    waveform_t0 = tdi_buffer_time = 0.0
    zero_inclination = True

    def __init__(self, grid):
        self.node_grid = grid

    def get_amp_phase(self, *args):
        times = self.xp.arange(12.0)[None, :]
        modes = self.xp.ones((1, 2, 12))
        return times, modes, modes

    def process_amp_phase(self, amp, phase):
        return amp, phase

    def detector_frame_delay(self, ra, dec, merger_time):
        return self.xp.zeros_like(ra)

    def _build_rows(self, samples, delay, buffer_time, sky, num_modes, evaluation_times,
                    fill_splines, nodes=None):
        return samples[0], nodes


@pytest.mark.parametrize("module", ["numpy", "cupy"])
@pytest.mark.parametrize("keep", [1, 4])
def test_native_track_grid_uses_only_resident_times(monkeypatch, module, keep):
    xp = np
    if module == "cupy":
        xp = pytest.importorskip("cupy")
        if not xp.is_available():
            pytest.skip("No CUDA device")
    wave = _GridWaveform(NativeKnotGrid(4, keep=keep))
    wave.xp = xp
    asnumpy = waveformbase.asnumpy

    def host_metadata(array):
        assert array.size == 1, "waveform samples transferred to host"
        return asnumpy(array)

    def unexpected_gradient(*args, **kwargs):
        pytest.fail("native knot selection computed a phase gradient")

    monkeypatch.setattr(waveformbase, "asnumpy", host_metadata)
    monkeypatch.setattr(np, "gradient", unexpected_gradient)
    times, nodes = wave.build_tdi_tracks(0., 0., 0., 0., 0.)
    assert isinstance(nodes, xp.ndarray)
    if keep == 4:
        assert xp.shares_memory(times, nodes)
        xp.testing.assert_array_equal(nodes, times)
    else:
        xp.testing.assert_array_equal(nodes, times[:, [0, 1, 4, 8, 10, 11]])


def test_native_all_knots_still_checks_order():
    wave = _GridWaveform(NativeKnotGrid(4, keep=4))
    with pytest.raises(ValueError, match="increasing"):
        wave.get_evaluation_times(np.array([[0., 2., 1., 3.]]))


def test_generic_grid_receives_frequencies_and_amplitude_magnitudes():
    times = np.tile(np.arange(8.), (2, 1))
    phases = 2 * np.pi * np.array([[-1.], [2.]]) * times
    amps = np.array([[-3.], [4.]]) * np.ones_like(times)

    def grid(t, frequencies, amplitudes):
        np.testing.assert_array_equal(t, times[0])
        np.testing.assert_allclose(frequencies, np.broadcast_to([[1.], [2.]], times.shape))
        np.testing.assert_array_equal(amplitudes, np.abs(amps))
        return t[[0, 3, 5, 7]]

    nodes = _GridWaveform(grid).get_evaluation_times(times, amps, phases)
    np.testing.assert_array_equal(nodes, times[:, [0, 3, 5, 7]])
