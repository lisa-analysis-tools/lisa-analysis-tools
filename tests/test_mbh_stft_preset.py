"""Verify the validation grid against the stock data-side STFT, without a waveform."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

VALIDATION = Path(__file__).resolve().parents[1] / "scripts" / "validation"
sys.path.insert(0, str(VALIDATION))
import mbh_native_hermite as hermite
import mbh_knot_timing as timing
from mbh_stft_preset import load_stft_preset

sys.path.pop(0)


def test_timing_production_stage_inherits_detector_support_and_start():
    from mbh_knot_timing import production_options
    from mbh_stft_preset import RUN2_YAML
    from lisatools.globalfit.stock.l2d.io import read_yaml
    from mojito_sources import DAY

    block = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")["waveform"]["kwargs"]
    src = SimpleNamespace(t0=1e7, t_event=2e7, t_end=2.1e7)
    options, span = production_options(src)
    for key in ("buffer_time", "Tobs", "start_freq", "tdi_channels", "tdi_generation", "use_reference_time"):
        assert options[key] == block[key]
    assert span == [src.t0 - DAY, src.t_end + DAY]
    intrinsic = options["waveform_kwargs"]
    assert intrinsic == dict(block["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=12)
    assert "order" not in options and "run_async" not in options


@pytest.mark.parametrize(
    "name,low,high,min_hz,max_hz,taper",
    [("run2", 9, 8639, 0.0001, 0.09999, 10000.0), ("historical", 1, 8640, 1e-5, 0.1, 864.0)],
)
def test_preset_matches_data_stft(name, low, high, min_hz, max_hz, taper):
    from lisatools.domains import STFTSettings, TDSettings, TDSignal
    from lisatools.sources.waveformbase import TDWaveformBase
    from lisatools.utils.utility import windowfun

    p = load_stft_preset(name)
    n = 17280
    td = TDSettings(2 * n + 3, 5.0, t0=97729089.327664 + 850.5, force_backend="cpu")
    wf = SimpleNamespace(
        analysis_domain="STFT",
        nperseg=n,
        dt=td.dt,
        domain_settings=td,
        data_t0=td.t0,
        **p.waveform_kwargs(),
    )
    grid = p.checked_grid(wf)
    settings = STFTSettings.make_factory(86400.0, min_hz, max_hz)(td.t_arr, td.dt, "cpu")
    raw, _ = windowfun("tukey", n, alpha=taper / 86400.0)
    np.testing.assert_array_equal(grid.window, raw)
    assert raw[0] == raw[-1] == 0 and raw[n // 2] == 1
    np.testing.assert_array_equal(grid.times([0, 1]), td.t_arr[: 2 * n].reshape(2, n))
    np.testing.assert_array_equal(settings.t_arr, grid.times([0, 1])[:, 0])
    assert settings.active_slice == slice(low, high + 1)
    assert (grid.bin_lo, grid.num_freqs) == (low, high - low + 1)
    assert np.array_equal(settings.f_arr[[0, -1]], np.array([low, high]) * settings.df)
    assert (low - 1) * settings.df < min_hz <= low * settings.df
    assert high * settings.df <= max_hz < (high + 1) * settings.df
    # Nonperiodic broadband input, with a partial final segment which the engine discards.
    samples = np.random.default_rng(42).standard_normal((3, td.N))
    expected = TDSignal(samples, td).stft(settings, window=raw).arr
    framed = samples[:, : 2 * n].reshape(3, 2, n)
    actual = grid.transform(framed)
    np.testing.assert_array_equal(actual, expected)
    wf.xp = np
    pixels, start_freq = TDWaveformBase.fft(wf, [grid.t0], framed[None].copy())
    np.testing.assert_array_equal(pixels[0], expected)
    assert start_freq[0] == low / grid.duration
    assert p.metadata(grid)["bin_hi_inclusive"] == high
    wf.freq_min = 0.0
    with pytest.raises(ValueError, match="band"):
        p.checked_grid(wf)
    wf.freq_min = min_hz
    wf.tukey_alpha /= 2
    with pytest.raises(ValueError, match="taper"):
        p.checked_grid(wf)
    wf.dt = 2.5
    with pytest.raises(ValueError, match="cadence"):
        p.checked_grid(wf)


@pytest.mark.parametrize("name", [None, "run2", "historical"])
def test_source_waveform_forwards_cadence_once_and_preserves_old_defaults(monkeypatch, name):
    monkeypatch.syspath_prepend(str(VALIDATION))
    src = SimpleNamespace(orbit_span=lambda *, lead: (lead, lead + 1))
    calls = []

    def verified(source, sampling_dt, **options):
        calls.append((sampling_dt, options))
        return 12

    def waveform(source, orbit, *, sampling_dt, lead, **options):
        assert lead == 12
        calls.append((sampling_dt, options))
        return "wf"

    monkeypatch.setattr(hermite.ms, "verified_mbh_lead", verified)

    def orbits(path, span, **kwargs):
        assert kwargs == ({"armlength": 2493162305.42235} if name == "run2" else {})
        return "orbit"

    monkeypatch.setattr(hermite.ms, "orbits", orbits)
    monkeypatch.setattr(hermite.ms, "mbh_waveform", waveform)
    p = load_stft_preset(name) if name else None
    kwargs = {"stft_preset": p} if p else {}
    assert hermite.source_waveform(src, "S2", "dataset", **kwargs) == ("wf", "orbit", 12)
    expected = dict(waveform_kwargs={**hermite.ms.MBH_PHENTAX, "coarse_graining_scale_factor": 12})
    if p:
        expected.update(p.waveform_kwargs())
    assert calls == [(5.0, expected)] * 2


@pytest.mark.parametrize("name", ["run2", "historical"])
def test_timing_waveform_and_cpu_noise_twin(monkeypatch, name):
    monkeypatch.syspath_prepend(str(VALIDATION))
    import mojito_run2_noise as run2

    xp = SimpleNamespace(__name__="fake_gpu")
    orbits_built = []

    def orbits(path, span, *, force_backend, **kwargs):
        assert path == "data" and span == (100, 200)
        assert kwargs == ({"armlength": run2.run2_armlength()} if name == "run2" else {})
        orbit = SimpleNamespace(backend_name=force_backend, xp=np if force_backend == "cpu" else xp)
        orbits_built.append(orbit)
        return orbit

    def waveform(src, orbit, *, sampling_dt, stft_dt, **options):
        assert orbit is orbits_built[0] and sampling_dt == 5
        td = SimpleNamespace(N=20000, t0=100, dt=sampling_dt, xp=xp, backend_name="device")
        return SimpleNamespace(
            domain_settings=td,
            orbits=orbit,
            nperseg=round(stft_dt / sampling_dt),
            analysis_domain="STFT",
            dt=td.dt,
            data_t0=td.t0,
            backend_name="device",
            xp=xp,
            **options,
        )

    noise_meta = dict(
        highpass=True,
        lowpass=True,
        downsample=True,
        upstream_aafilter=True,
        alias_correction=True,
        signed_alias_hz="signed",
        sensitivity_kwargs={"convolve_window": True},
    )

    def run2_weights(grid, orbit, *, input_dt):
        assert name == "run2" and input_dt == 2.5 and grid.bin_lo == 9
        assert orbit is orbits_built[1] and orbit.xp is np
        return [1], noise_meta

    def old_weights(args, source, grid, orbit):
        assert name == "historical" and grid.bin_lo == 1 and source == "mbh"
        assert orbit is orbits_built[1] and orbit.xp is np
        return [1], None

    monkeypatch.setattr(hermite.ms, "orbits", orbits)
    monkeypatch.setattr(hermite.ms, "mbh_waveform", waveform)
    monkeypatch.setattr(run2, "run2_noise_weights", run2_weights)
    monkeypatch.setattr(hermite.h, "noise_weights", old_weights)
    monkeypatch.setattr(hermite.h, "noise_description", lambda args: "historical")
    monkeypatch.setattr(hermite.h, "make_inner", lambda weights: weights)
    args = SimpleNamespace(mojito="data", stage="S4", backend="device", stft_preset=name)
    src = SimpleNamespace(dt=2.5, orbit_span=lambda *, start_freq: (100, 200))
    _, weights, meta = timing.prepare(args, src, xp)
    assert weights == [1] and meta["noise"] == (noise_meta if name == "run2" else "historical")
    assert [o.backend_name for o in orbits_built] == ["device", "cpu"]
    if name == "run2":
        del noise_meta["alias_correction"]
        with pytest.raises(ValueError, match="signed aliases"):
            load_stft_preset(name).noise_weights(
                SimpleNamespace(bin_lo=9), orbits_built[1], input_dt=2.5
            )
