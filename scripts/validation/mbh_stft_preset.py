"""Time-frequency settings for the MBHB probes, on each source's validation window.

The observation start and length come from the supplied TD settings. The Run 2
preset reads the segment, band, cadence and taper from the stock global.yaml.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RUN2_YAML = Path(__file__).resolve().parents[2] / "mojito_input/mojito_run_2/global.yaml"


def add_stft_preset_argument(parser):
    parser.add_argument(
        "--stft-preset",
        choices=("run2", "historical"),
        default="run2",
        help="analysis segment, cadence, band and window (default: run2 from global.yaml)",
    )


@dataclass(frozen=True)
class STFTPreset:
    name: str
    sampling_dt: float
    segment_s: float
    freq_min: float
    freq_max: float
    taper_s: float

    def waveform_kwargs(self):
        """Forward these to mbh_waveform/verified_mbh_lead. Pass sampling_dt separately."""
        return dict(
            stft_dt=self.segment_s,
            freq_min=self.freq_min,
            freq_max=self.freq_max,
            tukey_alpha=self.taper_s / self.segment_s,
        )

    def orbit_kwargs(self):
        """Forward to every orbit constructor, including a GPU waveform's CPU noise twin."""
        if self.name == "historical":
            return {}
        from mojito_run2_noise import run2_armlength

        return {"armlength": run2_armlength()}

    def noise_weights(self, grid, orbit, *, input_dt):
        """Return CPU weights and the noise setup to archive with this grid."""
        if self.name == "historical":
            import heterodyned_templates as h

            noise = SimpleNamespace(noise="backend", galfor=None)
            weights, _ = h.noise_weights(noise, "mbh", grid, orbit)
            return weights, h.noise_description(noise)

        from mojito_run2_noise import run2_noise_weights

        weights, meta = run2_noise_weights(grid, orbit, input_dt=input_dt)
        required = (
            "highpass",
            "lowpass",
            "downsample",
            "upstream_aafilter",
            "alias_correction",
            "signed_alias_hz",
        )
        if not all(meta.get(k) for k in required):
            raise ValueError("Run 2 noise setup must record the filters and signed aliases")
        if not meta["sensitivity_kwargs"]["convolve_window"]:
            raise ValueError("Run 2 noise must convolve the STFT sample window")
        return weights, meta

    def checked_grid(self, wf):
        """Check the template grid against the data-side STFT factory and raw windowfun."""
        from lisatools.domains import STFTSettings
        from lisatools.reftemplate import segment_grid
        from lisatools.utils.utility import windowfun

        td = wf.domain_settings
        grid = segment_grid(wf)
        if td.dt != self.sampling_dt or grid.dt != self.sampling_dt:
            raise ValueError(f"{self.name}: expected sample cadence {self.sampling_dt} s")
        # With explicit cadence the engine reads just the first time and the length.
        # Preserve both without allocating the whole observation's host/device time axis.
        times = np.broadcast_to(float(td.t0), (td.N,))
        factory = STFTSettings.make_factory(self.segment_s, self.freq_min, self.freq_max)
        settings = factory(times, self.sampling_dt, "cpu")
        n = settings.get_nperseg(td.dt)
        if (
            grid.nperseg != n
            or grid.duration != self.segment_s
            or grid.t0 != settings.t0
            or not settings.NT
            or not np.array_equal(grid.start, np.arange(settings.NT) * n)
        ):
            raise ValueError(f"{self.name}: template segment placement differs from the engine")
        if (wf.freq_min, wf.freq_max) != (self.freq_min, self.freq_max) or slice(
            grid.bin_lo, grid.bin_lo + grid.num_freqs
        ) != settings.active_slice:
            raise ValueError(f"{self.name}: template frequency band differs from the engine")
        window, _ = windowfun("tukey", n, alpha=self.taper_s / (n * td.dt))
        if not np.array_equal(grid.window, window):
            raise ValueError(f"{self.name}: template taper differs from the engine sample window")
        return grid

    def metadata(self, grid):
        """JSONL setup fields. Bin indices refer to the uncut real FFT."""
        hi = grid.bin_lo + grid.num_freqs - 1
        return dict(
            stft_preset=self.name,
            t0=grid.t0,
            dt=grid.dt,
            segments=len(grid.start),
            nperseg=grid.nperseg,
            segment_duration_s=grid.duration,
            bin_lo=grid.bin_lo,
            bin_hi_inclusive=hi,
            num_freqs=grid.num_freqs,
            freq_min_hz=self.freq_min,
            freq_max_hz=self.freq_max,
            df_hz=1 / grid.duration,
            first_bin_hz=grid.bin_lo / grid.duration,
            last_bin_hz=hi / grid.duration,
            window_type="tukey",
            taper_duration_s=self.taper_s,
            tukey_alpha=self.taper_s / grid.duration,
        )


def load_stft_preset(name="run2", *, global_yaml=RUN2_YAML):
    """Read only the relevant config sections. Loading the whole run would probe GPUs."""
    if name == "historical":
        return STFTPreset(name, 5.0, 86400.0, 1e-5, 0.1, 0.01 * 86400.0)
    if name != "run2":
        raise ValueError(f"Unknown STFT preset {name!r}")

    from pydantic import TypeAdapter
    from lisatools.globalfit.stock.l2d.io import STFTDomain, WindowSection, read_yaml
    from lisatools.globalfit.stock.l2d.typing import Duration

    raw = read_yaml(global_yaml)
    domain = STFTDomain.model_validate(raw["domain"])
    window = WindowSection.model_validate(raw.get("window", {}))
    if window.type != "tukey":
        raise ValueError(f"The MBHB template requires a Tukey window, got {window.type!r}")
    dt = TypeAdapter(Duration).validate_python(raw["data"]["dt"])
    # RunConfig.taper_duration resolves auto from the configured, unsnapped lower bound.
    taper = 1.0 / domain.min_freq if window.taper_duration == "auto" else window.taper_duration
    if not 0 < taper < domain.segment_duration or not np.isclose(
        round(domain.segment_duration / dt) * dt, domain.segment_duration, rtol=1e-10, atol=0
    ):
        raise ValueError("The STFT needs a whole number of samples and a Tukey alpha in (0, 1)")
    return STFTPreset(name, dt, domain.segment_duration, domain.min_freq, domain.max_freq, taper)
