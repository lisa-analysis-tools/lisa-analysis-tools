"""Run 2 proposal inner products on complete, source-local STFT segments.

GeneralSetup preprocesses the observed L1 data and gives XYZSensitivityBackend the
resulting power response, signed aliases, orbit and sample window. The MBH move
passes the model's original windowed dt*rfft pixels to the XYZ likelihood. Contract
these pixels with the segment-resolved weights in direct_stft_run2.segment_inner.
Build the weights outside timing.

The default fixes the PSD at the Run 2 block's injection and sets the foreground
to zero. A historical walker used its own PSD and foreground. With a supplied
foreground the analytic orbit phases are fitted on the local segment epochs.
"""

import numpy as np

from lisatools.domains import STFTSettings, TDSettings
from lisatools.globalfit.preprocessing import BaseProcessingStep
from lisatools.globalfit.stock.l2d.io import DataSection, read_yaml
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.utils.utility import windowfun

if __package__:
    from .mbh_stft_preset import RUN2_YAML, load_stft_preset
else:
    from mbh_stft_preset import RUN2_YAML, load_stft_preset


def run2_armlength():
    """Nominal L1 arm length in metres, for both waveform and noise orbits."""
    return float(read_yaml(RUN2_YAML)["data"]["orbits"]["armlength"])


def _filter_responses(data, freqs, input_dt):
    if input_dt != data.dt / 2:
        raise ValueError(f"Run 2 expects the original L1 cadence of {data.dt / 2:g} s")
    # process() designs the actual SOS and FIRs. Their response depends only
    # on the rates and filter settings, so a short three-channel probe suffices.
    times = np.arange(128) * input_dt
    processor = BaseProcessingStep(times, np.zeros((3, times.size)), 1 / input_dt, verbose=False)
    processor.process(
        highpass_kwargs=data.highpass.model_dump(),
        lowpass_kwargs=data.lowpass.model_dump(),
        downsample_kwargs=dict(target_fs=1 / data.dt, window=data.downsample.window),
        upstream_aafilter_kwargs=data.aafilter.model_dump(),
        alias_correction=data.alias_correction,
        trim_kwargs=dict(duration=0, trimming_type="discard_from_start"),
    )
    aliases = processor.get_alias_response(freqs)
    if aliases is None:
        raise ValueError("Run 2 needs the signed downsampling alias response")
    return dict(
        filters_response=processor.get_total_response(freqs),
        alias_frequencies=aliases[0],
        alias_filters_response=aliases[1],
    )


def _local_settings(grid):
    preset = load_stft_preset("run2")
    n = int(preset.segment_s / preset.sampling_dt)
    nt = len(grid.start)
    if (
        grid.dt != preset.sampling_dt
        or grid.duration != preset.segment_s
        or grid.nperseg != n
        or not nt
        or not np.array_equal(grid.start, n * np.arange(nt))
    ):
        raise ValueError("Expected complete contiguous Run 2 segments at the analysis cadence")
    td = TDSettings(n * nt, grid.dt, t0=grid.t0, force_backend="cpu")
    factory = STFTSettings.make_factory(preset.segment_s, preset.freq_min, preset.freq_max)
    # The factory uses the start and length when the cadence is supplied.
    settings = factory(np.broadcast_to(td.t0, (td.N,)), td.dt, "cpu")
    if settings.active_slice != slice(grid.bin_lo, grid.bin_lo + grid.num_freqs):
        raise ValueError("Expected the full Run 2 active band for window convolution")
    window, _ = windowfun("tukey", n, alpha=preset.taper_s / preset.segment_s)
    if not np.array_equal(grid.window, window):
        raise ValueError("Expected the raw Run 2 Tukey sample window")
    return td, settings


def run2_noise_weights(grid, orbit, *, input_dt, psd_params=None, galfor_params=None):
    """Return CPU weights (3, 3, NT, NF) and JSON-serializable noise metadata.

    Pass the Run 2 proposal grid, a CPU ICRS orbit with run2_armlength(), and
    the brick's original cadence in seconds (src.dt). Optional physical noise
    parameters are [Soms_d, Sa_a] and [Amp, alpha, f_1, kn, f_2], respectively.
    """
    config = read_yaml(RUN2_YAML)
    data = DataSection.model_validate(config["data"])
    if (
        orbit.xp is not np
        or orbit.frame != data.orbits.frame
        or orbit.armlength != data.orbits.armlength
    ):
        raise ValueError("Expected a CPU ICRS orbit with armlength=run2_armlength()")
    td, settings = _local_settings(grid)
    responses = _filter_responses(data, settings.f_arr, input_dt)

    block_dir = RUN2_YAML.parent / "blocks"
    use_injection = psd_params is None
    if use_injection:
        injection = read_yaml(block_dir / "psd.yaml")["injection"]
        psd_params = [10.0 ** injection[key] for key in ("logS_oms", "logS_tm")]
    psd = np.asarray(psd_params, dtype=float)
    if psd.shape != (2,) or not np.all(np.isfinite(psd) & (psd > 0)):
        raise ValueError("Expected two positive physical instrument noise amplitudes")
    if galfor_params is not None:
        galfor_params = np.asarray(galfor_params, dtype=float)
        if galfor_params.shape != (5,) or not np.all(np.isfinite(galfor_params)):
            raise ValueError("Expected five physical galfor parameters")

    sensitivity = config["sensitivity"]
    if sensitivity["class"] != "XYZSensitivityBackend" or not config["window"]["normalize"]:
        raise ValueError("Expected the Run 2 XYZ sensitivity and its sample window")
    kwargs = dict(sensitivity["kwargs"])
    galactic_grid = kwargs.pop("galactic_grid_kwargs")
    use_foreground = galfor_params is not None and galfor_params[0] != 0
    if use_foreground:
        kwargs["galactic_grid_kwargs"] = dict(galactic_grid, t0=grid.t0)
    backend = XYZSensitivityBackend(
        orbits=orbit,
        settings=settings,
        data_td_settings=td,
        force_backend="cpu",
        window_values=grid.window,
        **responses,
        **kwargs,
    )
    sens = backend("run2_local", psd, galfor_params=galfor_params)
    weights = (2 * settings.df) * np.asarray(sens.invC)
    metadata = dict(
        run_config="mojito_input/mojito_run_2/global.yaml",
        noise_backend=type(backend).__name__,
        force_backend="cpu",
        armlength_m=orbit.armlength,
        orbit_frame=orbit.frame,
        t0=grid.t0,
        segments=int(settings.NT),
        input_dt_s=float(input_dt),
        analysis_dt_s=td.dt,
        bin_lo=int(settings.ind_min),
        num_freqs=int(settings.NF_active),
        df_hz=settings.df,
        highpass=data.highpass.model_dump(),
        lowpass=data.lowpass.model_dump(),
        upstream_aafilter=data.aafilter.model_dump(),
        downsample=data.downsample.model_dump(),
        alias_correction=data.alias_correction,
        signed_alias_hz="f - 1 / analysis_dt_s",
        sensitivity_kwargs=kwargs,
        psd_params=psd.tolist(),
        psd_source="psd.yaml injection" if use_injection else "supplied physical amplitudes",
        galfor_params=None if galfor_params is None else galfor_params.tolist(),
        foreground_geometry=(
            "source-local analytic orbit fit" if use_foreground else "zero foreground"
        ),
        cartwheel_fit=getattr(backend, "cartwheel_fit", None),
        proposal_pixels="original windowed dt*rfft",
    )
    return weights, metadata
