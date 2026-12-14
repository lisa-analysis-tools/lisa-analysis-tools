"""Source-local Run 2 noise checks with synthetic LTTs and no source data."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import signal

from lisatools.reftemplate.grid import SegmentGrid
from lisatools.utils.utility import windowfun

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import mojito_run2_noise as noise
import mojito_sources as sources
from heterodyned_templates import make_inner
from scripts.mbh.direct_stft_run2 import segment_inner

sys.path.pop(0)


@pytest.fixture
def grid():
    n = 17280
    window, _ = windowfun("tukey", n, alpha=10000 / 86400)
    return SegmentGrid(1.0e8, 5.0, np.array([0, n]), n, window, 9, 8631)


@pytest.fixture
def orbit():
    return SimpleNamespace(
        armlength=2493162305.42235,
        frame="icrs",
        xp=np,
        LINKS=[12, 23, 31, 13, 32, 21],
        get_light_travel_times=lambda t, links: 8.29 + links * 0.001 + (t - 1e8) * 1e-8,
    )


@pytest.mark.parametrize("phase", [0, 1])
def test_brick_filter_context_keeps_decimation_phase(tmp_path, monkeypatch, phase):
    """The first analysed sample can be the odd input sample of a decimation pair."""
    import h5py

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/validation"))
    import emri_run2_brick as brick

    index = np.arange(120)
    origin, input_dt = 100.25, 2.5
    with h5py.File(path := tmp_path / "source.h5", "w") as file:
        file.attrs["laser_frequency"] = 2.0
        file.create_group("tdis/sampling").attrs.update(t0=origin, size=index.size, dt=input_dt)
        for ch, name in enumerate(("X2", "Y2", "Z2")):
            file[f"tdis/{name}"] = 2.0 * (index + 100 * ch)

    class Decimate:
        def __init__(self, times, data, fs, verbose):
            self.times, self.data = times, data

        def process(self, **filters):
            self.times, self.data = self.times[::2], self.data[:, ::2]

    monkeypatch.setattr(brick, "BaseProcessingStep", Decimate)
    settings = brick.DataSection.model_validate(brick.read_yaml(brick.RUN2_YAML)["data"])
    first = 40 + phase
    start = origin + first * input_dt
    grid = SegmentGrid(start, 5.0, np.array([0, 8]), 8, np.ones(8), 0, 5)
    source = SimpleNamespace(brick=path, t0=start, t_end=start + 80)
    expected = first + 2 * np.arange(16) + 100 * np.arange(3)[:, None]
    target = grid.transform(expected.reshape(3, 2, 8))
    for left_seconds in (0, 20, 200):
        actual = brick.brick_pixels(source, grid, settings, 0, left_days=left_seconds / 86400)
        np.testing.assert_array_equal(actual, target)


def _power(f):
    """Independent coefficient designs from Run 2 global.yaml, in power units."""
    f = np.abs(f)
    power = np.ones_like(f)
    for kind, cutoff in [("highpass", 1e-5), ("lowpass", 0.1)]:
        sos = signal.butter(2, cutoff, btype=kind, fs=0.4, output="sos")
        power *= np.abs(signal.sosfreqz(sos, worN=f, fs=0.4)[1]) ** 4
    fir = signal.firwin(41, 0.1, window=("kaiser", 31.0), fs=0.4)
    taps, beta = signal.kaiserord(186.2, (0.20585 - 0.09432) / 2.0)
    upstream = signal.firwin(taps, (0.20585 + 0.09432) / 2, window=("kaiser", beta), fs=4)
    return (
        power
        * np.abs(signal.freqz(fir, worN=f, fs=0.4)[1]) ** 2
        * np.abs(signal.freqz(upstream, worN=f, fs=4.0)[1]) ** 2
    )


def test_source_local_weights_against_engine_inputs(grid, orbit):
    from lisatools.domains import STFTSettings, TDSettings
    from lisatools.sensitivity import XYZSensitivityBackend

    weights, meta = noise.run2_noise_weights(grid, orbit, input_dt=2.5)
    json.dumps(meta, allow_nan=False)
    assert weights.shape == (3, 3, 2, 8631)
    assert meta["galfor_params"] is None
    assert meta["noise_backend"] == "XYZSensitivityBackend"
    np.testing.assert_allclose(meta["psd_params"], [15e-12, 3e-15], rtol=1e-14, atol=0)

    td = TDSettings(2 * 17280, 5.0, t0=grid.t0, force_backend="cpu")
    settings = STFTSettings.make_factory(86400, 1e-4, 0.09999)(td.t_arr, td.dt, "cpu")
    f = settings.f_arr
    backend = XYZSensitivityBackend(
        orbits=orbit,
        settings=settings,
        data_td_settings=td,
        force_backend="cpu",
        tdi_generation=2,
        noise_symmetry="symmetric",
        mask_percentage=0.0,
        smoothing_sigma=0.0,
        convolve_window=True,
        window_values=grid.window,
        average_transfer_functions=True,
        filters_response=_power(f),
        alias_frequencies=(f - 0.2)[None, :],
        alias_filters_response=_power(f - 0.2)[None, :],
    )
    inv = backend("control", np.array(meta["psd_params"])).invC
    np.testing.assert_allclose(weights, (2 / 86400) * inv, rtol=1e-9, atol=0)
    # Complex XYZ proposal pixels exercise the orientation and factor of four
    # used in STFTDomain's likelihood. Include the alias-sensitive band edge.
    h = np.zeros((3, 2, len(f)), dtype=complex)
    h[:, 1, -2] = [1j, 2.0, 0.5 - 1j]
    h_bin = h[:, 1, -2]
    expected = 4 * settings.df * np.vdot(h_bin, inv[:, :, 1, -2] @ h_bin).real
    assert make_inner(weights)(h, h) == pytest.approx(expected, rel=1e-10)
    assert expected > 0


def test_segment_inner_against_engine_inputs(monkeypatch, grid, orbit):
    """Repeat the engine check above with direct_stft_run2.segment_inner as the inner product.

    Its pixel assertion becomes segment_inner(h, h, weights).sum() == expected.
    """
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "make_inner", lambda w: lambda a, b: segment_inner(a, b, w).sum())
    test_source_local_weights_against_engine_inputs(grid, orbit)


def test_filter_and_signed_alias_power():
    data = noise.DataSection.model_validate(noise.read_yaml(noise.RUN2_YAML)["data"])
    f = np.array([1e-5, 1e-4, 0.031, 0.060, 0.09, 0.09999])
    responses = noise._filter_responses(data, f, input_dt=2.5)
    np.testing.assert_array_equal(responses["alias_frequencies"], (f - 0.2)[None, :])
    np.testing.assert_allclose(responses["filters_response"], _power(f), rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        responses["alias_filters_response"], _power(f - 0.2)[None, :], rtol=1e-12, atol=0
    )
    with pytest.raises(ValueError, match="original L1 cadence"):
        noise._filter_responses(data, f, input_dt=5)


def test_local_foreground_forwards_physical_walker_parameters(monkeypatch, grid, orbit):
    psd = [12e-12, 4e-15]
    galfor = [1e-44, 1.5, 0.001, 0.002, 0.003]

    class Backend:
        def __init__(self, **kwargs):
            assert kwargs["galactic_grid_kwargs"]["t0"] == grid.t0
            assert kwargs["galactic_grid_kwargs"]["response"] == "analytic"
            assert kwargs["orbits"] is orbit and kwargs["window_values"] is grid.window

        def __call__(self, name, psd_params, galfor_params):
            np.testing.assert_array_equal(psd_params, psd)
            np.testing.assert_array_equal(galfor_params, galfor)
            return SimpleNamespace(invC=np.ones((3, 3, 2, 1)))

    monkeypatch.setattr(noise, "XYZSensitivityBackend", Backend)
    _, meta = noise.run2_noise_weights(
        grid, orbit, input_dt=2.5, psd_params=psd, galfor_params=galfor
    )
    assert meta["foreground_geometry"] == "source-local analytic orbit fit"
    assert meta["galfor_params"] == galfor and meta["psd_params"] == psd


def test_rejects_mismatched_comparison_grids(grid, orbit):
    with pytest.raises(ValueError, match="active band"):
        noise.run2_noise_weights(replace(grid, bin_lo=8), orbit, input_dt=2.5)
    with pytest.raises(ValueError, match="Tukey"):
        noise.run2_noise_weights(replace(grid, window=np.ones(grid.nperseg)), orbit, input_dt=2.5)
    orbit.armlength = 2.5e9
    with pytest.raises(ValueError, match="armlength"):
        noise.run2_noise_weights(grid, orbit, input_dt=2.5)


def test_orbits_uses_configured_armlength_only_on_request(monkeypatch):
    import lisatools.detector

    class TestL1:
        def __init__(self, brick, **kwargs):
            self.kwargs = kwargs

        def _ensure_configured(self):
            pass

    monkeypatch.setattr(lisatools.detector, "L1Orbits", TestL1)
    monkeypatch.setattr(sources, "_root", lambda _: "root")
    monkeypatch.setattr(sources, "_brick", lambda *_: "brick")
    assert sources.orbits().kwargs == dict(force_backend="cpu", frame="icrs")
    arm = noise.run2_armlength()
    assert arm == 2493162305.42235
    assert sources.orbits(force_backend="cuda12x", armlength=arm).kwargs == dict(
        force_backend="cuda12x", frame="icrs", armlength=arm
    )


def test_span_reader_passes_nominal_length_and_frame(monkeypatch):
    import lisatools.detector
    import mojito_run2_orbits as reader

    class Probe:
        def __init__(self, filename, **kwargs):
            self.kwargs = kwargs

        def _ensure_configured(self):
            pass

    monkeypatch.setattr(lisatools.detector, "L1Orbits", Probe)
    monkeypatch.setattr(reader, "_root", lambda _: "root")
    monkeypatch.setattr(reader, "_brick", lambda *_: "brick")
    arm = noise.run2_armlength()
    assert arm == 2493162305.42235
    assert reader.orbits(armlength=arm, force_backend="cuda12x").kwargs == dict(
        armlength=arm, frame="icrs", force_backend="cuda12x"
    )
