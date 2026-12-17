"""Validation harness: STFT templates heterodyned with a reference against the fallback and the
dense template of today, for one synthetic source (EMRI or MBHB); one text table per run.

(a) at the reference: mismatch of the fallback and of the heterodyned template against the dense
    template (and the mojito signal with --mojito); the two must be equal bit for bit there;
(b) proposals at --scales steps along every sampled parameter and --num-random random
    directions: <dh|dh>, the path and why, the drift, sqrt(<delta|delta>); per scale the worst and
    the median, and the share of each path;
(c) with --precision both: what single precision adds;
(d) wall times (CPU, this machine);
MBHB only: a start-shift sweep at fixed merger time, and where along the signal the error sits.

Settings, step search and inner products are those of the spikes the numbers are compared with
(scripts/emri/ratio_spectrum_tdi_spike.py, scripts/mbh/mbh_ratio_grid_spike.py); the definitions
are printed at the top of every table. Fallbacks: EMRI sparse (default), exact (cubic_tol=-1:
every segment from the exact series) or dense (EMRITDIWaveform: two FEW waveforms alive, ~11 GB);
MBHB onfly (default) or dense (PhenomTHMTDIWaveform with the on-the-fly onset ramp).

--mojito PATH --index I: the reference is catalogue source I of the mojito data set, through
scripts/validation/mojito_sources.py (parameters, window, ICRS orbits, waveform objects); no dense
template then, and (a) compares the fallback with the mojito signal at the data's own spacing.

Noise (--noise): by default every noise-weighted number uses the inverse 3 x 3 covariance of
lisatools.sensitivity.XYZSensitivityBackend, configured as the run configuration NOISE_RUN
configures it, on the harness's own STFT grid with the window of its templates convolved in
(``--noise psd`` / ``psd-full``: the earlier per-channel weights).

    FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS=<FEW data> python \\
        scripts/validation/heterodyned_templates.py --source emri --preset plunging --fallback exact
    PYTHONPATH=<bbhx overlay>:<Phentax/src> python \\
        scripts/validation/heterodyned_templates.py --source mbh --precision both
"""

import argparse
import copy
import gc
import os
import sys
import time
from collections import Counter
from functools import partial
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path += [os.path.join(REPO, "scripts", "emri"), os.path.join(REPO, "scripts", "mbh")]
DAY = 86400.0
EMRI_SCAN = ("m1", "m2", "a", "p0", "e0", "dist", "qK", "phiK", "Phi_phi0", "Phi_r0", "ra", "dec")
MBH_NAMES = ("m1", "m2", "s1z", "s2z", "dist", "phi", "inc", "psi", "ra", "dec", "t_merge")
MBH_THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * DAY)
#: step search of each spike: first offset (relative), tries, accepted <dh|dh> in (low, 1), floor
STEP_SEARCH = {"emri": (1e-7, 4, 0.03, 1e-12), "mbh": (1e-8, 5, 0.05, 1e-30)}
SHIFTS = (-300, -100, -30, -5, 5, 30, 100, 300)
PRESETS, PRECISIONS = ("nonplunging", "plunging"), ("single", "double", "both")
FALLBACKS = ("sparse", "exact", "dense", "onfly")
#: [Hz] With ``--noise psd``, the upper end of every noise-weighted MBHB quantity. lisa_psd_x is
#: zero at c / (2L) = 0.05996 Hz, inside the MBHB band: the two STFT bins next to it weigh up to
#: 1e5 times the 0.01 Hz level, and an error that is not TDI-shaped is then measured there instead
#: of where it is made (87 to 99.7 % of err on mojito rows 1 and 4). Below the cap <h|h> and
#: <dh|dh> move by 0.1 % or less. ``--noise psd-full``: no cap (the tables before 2026-12-06).
MBH_NOISE_BAND_MAX = 0.05
MBH_ERROR_BUDGET = 0.1  # absolute norm of an accepted proposal's error, using windowed XYZ
#: The run configuration whose noise model ``--noise backend`` uses: its global.yaml
#: (``sensitivity``: class and kwargs) and the injections of blocks/psd.yaml and blocks/galfor.yaml.
NOISE_RUN = os.path.join(REPO, "mojito_input", "mojito_run_2")
NOISES = ("backend", "psd", "psd-full")
DEFINITIONS = """\
<a|b> = 2 Re sum over the STFT pixels of the data grid of conj(a) W b, W = 2 / T_seg times the
  inverse 3 x 3 noise covariance of a pixel (X, Y, Z; per segment with --noise backend), so that
  <a|b> = 4 df Re sum conj(a) C^-1 b as lisatools.diagnostic.inner_product; the noise model is on
  the '# noise' line. <h|h> = SNR^2.
mismatch(a, b) = 1 - <a|b> / sqrt(<a|a> <b|b>).
step of a parameter: the offset with <dh|dh> = 1, dh = fallback(reference + offset) -
  fallback(reference) (EMRI: both with the reference's FEW modes, as the spike), found as the
  spikes do (a trial offset rescaled by 0.3 / sqrt(<dh|dh>) until in (low, 1), then linearly).
delta = heterodyned(proposal) - fallback(proposal); err = sqrt(<delta|delta>), the standard
  deviation of the logL error over noise. EMRI: 'err' against the fallback with the reference's
  FEW modes (the harmonics of the heterodyned template), 'err free' against the fallback with its
  own (mode_selection_threshold): the difference is the harmonic-list jump. With
  --pin-fallback-modes, 'err' is against the object's own (pinned) fallback and 'err free'
  against the waveform called directly. list: the free FEW mode list is the reference's (same)
  or not (diff).
path: heterodyned, or 'fallback: <het.last_reason>' (tracks, components, span, limit, not
  finite, drift).
  err in brackets: a row the drift rule refused, heterodyned anyway (h0 + correction), for
  comparison with the spikes (they had no drift rule).
single+ = sqrt(<x|x>), x = template with the single-precision correction - with the double one."""
SETTINGS = {
    "emri": """\
EMRI: FastKerrEccentricEquatorialFlux, mode_selection_threshold 1e-3; data at 10 s from t0 = 2e7 s
  (the preset's length), the waveform from one day before; XYZ TDI-2, equal-arm orbits; STFT 6 h
  segments, Tukey 0.5, 1e-4 to 3e-2 Hz; sparse response every 43200 s, fill n_side 30, exact segs
  via the polarizations; cubic_tol 0.03 (sparse) or -1 (exact); distance rescaled to --snr.""",
    "mbh": """\
MBHB: PhenomTHMTDIOnFlyWaveform, phentax coarse-grained (modes 21, 33, 44 and negatives, atol =
  rtol = 1e-12), start_freq 2e-4 Hz, use_reference_time, merger at day 20; 30 d at 5 s from
  T0 = 97729089.327664 s; XYZ TDI-2, equal-arm orbits; STFT 1 d segments, 1e-5 to 0.1 Hz; dense:
  RampedOnsetReference of the repro script (order 30, buffer 15000 s, from 1e-5 Hz, onset ramp).
  The spike weighted a full FFT of the series, this harness STFT pixels: SNR and steps differ
  slightly from the spike's (both SNRs are printed).""",
}


class _Formatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    p.add_argument("--source", choices=("emri", "mbh"), required=True)
    p.add_argument("--preset", choices=PRESETS, default=PRESETS[0], help="EMRI (8 d; 36 d)")
    p.add_argument("--fallback", choices=FALLBACKS, help="None: sparse (EMRI), onfly (MBHB)")
    p.add_argument("--scales", type=float, nargs="+", default=[1, 10, 100], help="in steps")
    p.add_argument("--num-random", type=int, default=3, help="random directions per scale")
    p.add_argument("--seed", type=int, default=1, help="of the random directions")
    p.add_argument("--precision", choices=PRECISIONS, default="single", help="see (c)")
    p.add_argument("--snr", type=float, default=50.0, help="EMRI: distance rescaled to this SNR")
    p.add_argument("--max-drift", type=float, default=0.6, help="[rad]")
    p.add_argument("--tail", type=float, help="EMRI: kept exact [s]; None: the factory's")
    p.add_argument("--n-side", type=int, help="EMRI: bins per side of the tables; None: factory's")
    p.add_argument("--pin-fallback-modes", action="store_true", help="EMRI: the factory's option")
    p.add_argument("--a", type=float, default=2.0, help="MBHB: marching tolerance factor")
    p.add_argument("--edge-margin", type=float, default=300.0, help="MBHB [s]")
    refine = "MBHB: envelope refinement k, or 'none'; None: the factory's"
    p.add_argument("--refine", type=lambda v: v if v == "none" else float(v), help=refine)
    p.add_argument("--lo", type=float, help="MBHB: usable-node threshold; None: the factory's")
    noise = "backend: NOISE_RUN's XYZSensitivityBackend; psd: the earlier weights (MBHB capped at "
    noise += "MBH_NOISE_BAND_MAX); psd-full: the earlier MBHB weight on the full band"
    p.add_argument("--noise", choices=NOISES, default="backend", help=noise)
    p.add_argument(
        "--galfor",
        type=float,
        nargs=5,
        metavar=("AMP", "ALPHA", "F1", "FKNEE", "F2"),
        help="--noise backend: galactic foreground (the backend's galfor_params, physical units); "
        "None: the injection of NOISE_RUN's galfor block (null there: no foreground)",
    )
    grids = ("default", "marching")
    p.add_argument("--onfly-node-grid", choices=grids, default="default", help="MBHB fallback")
    p.add_argument("--onfly-a", type=float, default=1.0, help="MBHB: a of the marching node grid")
    p.add_argument(
        "--start-freq",
        type=float,
        help="MBHB: on-the-fly start [Hz]; None: 2e-4 (synthetic), the loader's start "
        "before the window (--mojito)",
    )
    p.add_argument("--tobs-days", type=float, help="MBHB: phentax's T [d]; None: the data's")
    p.add_argument("--mojito", metavar="PATH", help="mojito data folder (see above)")
    p.add_argument("--index", type=int, default=0, help="catalogue source, with --mojito")
    p.add_argument(
        "--window",
        type=float,
        nargs=2,
        metavar=("START", "LENGTH"),
        help="--mojito: window [s from the file start]; None: the loader's",
    )
    p.add_argument("--sampling-dt", type=float, help="--mojito: template spacing; None: 2.5 s")
    p.add_argument("--scale", type=float, help="--mojito MBHB: phentax coarse_graining_scale")
    p.add_argument("--tag", help="table name (without .txt); None: from the options")
    p.add_argument("--out", default=os.path.join(HERE, "heterodyned_out"), help="table folder")
    args = p.parse_args()
    allowed = {"emri": ("sparse", "exact", "dense"), "mbh": ("onfly", "dense")}[args.source]
    args.fallback = args.fallback or allowed[0]
    if args.fallback not in allowed:
        p.error(f"--fallback for {args.source}: one of {allowed}")
    if args.mojito and not os.path.isdir(args.mojito):
        p.error(f"--mojito {args.mojito}: no such directory (is the data disk mounted?)")
    if args.mojito and (args.fallback == "dense" or args.onfly_node_grid != "default"):
        p.error("--mojito: the default fallback grid and no dense fallback")
    if args.pin_fallback_modes and (args.source != "emri" or args.fallback == "dense"):
        p.error("--pin-fallback-modes: EMRI with the sparse or exact fallback only")
    return args


class Table:
    """Lines printed and appended to the table file as they come: a crash keeps what was done."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self._file = path, open(path, "w")

    def __call__(self, line=""):
        print(line, flush=True)
        self._file.write(line + "\n")
        self._file.flush()


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def progress(message, since):
    """A line for the log of a long run (not in the table)."""
    print(
        f"[{time.strftime('%H:%M:%S')}, {time.perf_counter() - since:.0f} s] {message}", flush=True
    )


# ---- metrics ------------------------------------------------------------------------------------


def noise_model(args):
    """``(backend kwargs, [S_oms, S_tm], galfor_params or None)`` of ``--noise backend``: the
    ``sensitivity`` section of NOISE_RUN's global.yaml, the noise amplitudes of its psd block's
    injection (``10 ** logS``) and the foreground of ``--galfor`` (NOISE_RUN's galfor injection is
    used only when it is null: there is no mapping of its prior basis here)."""
    import yaml

    def read(*path):
        with open(os.path.join(NOISE_RUN, *path)) as f:
            return yaml.safe_load(f)

    sensitivity = read("global.yaml")["sensitivity"]
    if sensitivity["class"] != "XYZSensitivityBackend":
        raise SystemExit(f"{NOISE_RUN}: --noise backend needs XYZSensitivityBackend")
    injection = read("blocks", "psd.yaml")["injection"]
    amplitudes = np.array([10.0 ** injection["logS_oms"], 10.0 ** injection["logS_tm"]])
    galfor = args.galfor
    if galfor is None and read("blocks", "galfor.yaml").get("injection") is not None:
        raise SystemExit(f"{NOISE_RUN}: its galfor block has an injection; pass it as --galfor")
    return dict(sensitivity["kwargs"]), amplitudes, galfor


def noise_description(args):
    """The '# noise' header line."""
    if args.noise != "backend":
        cap = (
            f"MBHB band capped at {MBH_NOISE_BAND_MAX:g} Hz" if args.noise == "psd" else "full band"
        )
        return (
            f"noise: --noise {args.noise}: per channel, variance 0.5 S(f) T_seg mean(w^2); EMRI "
            "analytic A, E, T TDI-2 sensitivities applied to XYZ; MBHB lisa_psd_x of the repro "
            f"script on each of X, Y, Z ({cap}; zero at c / (2L) = 0.05996 Hz)"
        )
    kwargs, amplitudes, galfor = noise_model(args)
    grid_kwargs = kwargs.pop("galactic_grid_kwargs", None)
    settings = ", ".join(f"{k} {v}" for k, v in kwargs.items())
    foreground = (
        f"foreground {list(galfor)} (galactic grid {grid_kwargs}, t0 the data start)"
        if galfor is not None
        else "no foreground (the galfor block's injection is null; --galfor to set one)"
    )
    return (
        f"noise: XYZSensitivityBackend of {os.path.relpath(NOISE_RUN, REPO)} ({settings}) on this "
        "STFT grid, the window of its templates convolved in (window_values = the grid's window), "
        f"S_oms {amplitudes[0]:.4g}, S_tm {amplitudes[1]:.4g} (its psd injection); {foreground}; "
        "the orbits of the source; full 3 x 3 inverse per segment and pixel; not applied: the "
        "run's filter responses and alias correction (these signals are neither filtered nor "
        "decimated)"
    )


def noise_weights(args, source, grid, orbits):
    """``(X, Y, NT or 1, NF)`` pixel weights ``W`` of :func:`make_inner` on ``grid``, by
    ``--noise``; with the backend, also the line of its set-up."""
    if args.noise != "backend":
        band_max = MBH_NOISE_BAND_MAX if args.noise == "psd" else None
        return pixel_weights(source, grid, band_max)[:, :, None, :], None

    import resource

    from lisatools.domains import STFTSettings
    from lisatools.sensitivity import XYZSensitivityBackend

    kwargs, amplitudes, galfor = noise_model(args)
    grid_kwargs = kwargs.pop("galactic_grid_kwargs", None)
    if galfor is not None and grid_kwargs:  # as the run builder: anchored at the data start
        kwargs["galactic_grid_kwargs"] = {**grid_kwargs, "t0": grid.t0}
    settings = STFTSettings(  # the harness's grid: its segments, bins and sample step
        t0=grid.t0,
        dt=grid.duration,
        df=1.0 / grid.duration,
        NT=grid.start.size,
        NF=grid.nperseg // 2 + 1,
        min_freq=(grid.bin_lo - 0.5) / grid.duration,
        max_freq=(grid.bin_lo + grid.num_freqs - 0.5) / grid.duration,
        sample_cadence=grid.dt,
        force_backend="cpu",
    )
    if (settings.ind_min, settings.NF_active) != (grid.bin_lo, grid.num_freqs):
        raise RuntimeError(f"{settings} is not the grid's band ({grid.bin_lo}, {grid.num_freqs}).")
    tic, before = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    backend = XYZSensitivityBackend(
        orbits=orbits,
        settings=settings,
        force_backend="cpu",
        window_values=np.asarray(grid.window),
        **kwargs,
    )
    sens = backend("harness", amplitudes, galfor_params=galfor)
    weights = 2.0 / grid.duration * np.asarray(sens.invC)  # (X, Y, NT, NF)
    took = time.perf_counter() - tic
    grew = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1e9  # bytes, macOS
    line = (
        f"noise backend: built in {took:.1f} s (galactic grid: {'yes' if galfor is not None else 'no'}), "
        f"process peak +{grew:.2f} GB; weights {weights.shape} {weights.nbytes / 1e6:.0f} MB"
    )
    del backend, sens
    gc.collect()
    return weights, line


def pixel_weights(source, grid, band_max=None):
    """``(X, Y, NF)`` inverse noise matrix of an STFT pixel with ``--noise psd``: zero above
    ``band_max`` [Hz] for an MBHB (None: the full band)."""
    freqs = (grid.bin_lo + np.arange(grid.num_freqs)) / grid.duration
    if source == "emri":
        import compare_sparse_stft_vs_dense as cmp
        from lisatools.utils.utility import AET

        ns = argparse.Namespace(tdi_generation="2nd", stft_dt=grid.duration)
        w_aet = cmp.noise_weights(ns, freqs, grid.window)[:, 0, :]  # (A, NF)
        to_aet = np.stack(AET(*np.eye(3)))  # (A, X)
        return np.einsum("ax,ay,ak->xyk", to_aet, to_aet, w_aet)
    import mbh_onfly_vs_pyresponse_repro as rep

    var = 0.5 * rep.lisa_psd_x(freqs) * grid.duration * np.mean(grid.window**2)
    in_band = np.ones(freqs.size, bool) if band_max is None else freqs <= band_max
    return np.eye(3)[:, :, None] * np.divide(1.0, var, out=np.zeros_like(var), where=in_band)


def make_inner(weights):
    """``inner(a, b)``: Re <a|b> of two ``(3, NT, NF)`` templates with the pixel weights
    ``(X, Y, NF)`` (the same in every segment) or ``(X, Y, NT or 1, NF)``."""
    if weights.ndim == 4 and weights.shape[2] == 1:
        weights = weights[:, :, 0]
    path = "xtk,xyk,ytk->" if weights.ndim == 3 else "xtk,xytk,ytk->"

    def inner(a, b):
        return 2.0 * float(np.real(np.einsum(path, np.conj(a), weights, b)))

    return inner


def norm(inner, x):
    return np.sqrt(max(inner(x, x), 0.0))


def mismatch(inner, a, b):
    return 1.0 - inner(a, b) / np.sqrt(inner(a, a) * inner(b, b))


def stft(grid, x):
    """``(nch, N)`` samples of the data grid -> ``(nch, NT, NF)`` pixels of the grid."""
    return grid.transform(np.asarray(x)[:, grid.start[:, None] + np.arange(grid.nperseg)])


def td_series(ctx, theta):
    """MBHB: the on-the-fly waveform's time series of ``theta`` on the data samples, ``(3, N)``."""
    import mbh_onfly_vs_pyresponse_repro as rep

    return rep.first_signal(ctx.wf.get_td_signals(*theta, td_settings=ctx.td)).astype(float)


def fft_snr(x, dt, band_max):
    """SNR of ``(3, N)`` samples with the MBHB spike's weighting: a full FFT of the series,
    ``4 dt / N / lisa_psd_x(f)`` from 1e-5 Hz to ``band_max``, summed over the
    channels."""
    import mbh_onfly_vs_pyresponse_repro as rep

    f = np.fft.rfftfreq(x.shape[-1], dt)
    band = (f >= 1e-5) & (f <= band_max)
    weight = np.where(band, 1.0 / rep.lisa_psd_x(np.maximum(f, 1e-6)), 0.0)
    return np.sqrt(np.sum(np.abs(np.fft.rfft(x, axis=-1)) ** 2 * weight) * 4.0 * dt / x.shape[-1])


def on_grid(out, grid):
    """One row of a generator's ``(template, start_freqs, start_times)`` on the data grid."""
    template, start_freqs, start_times = (host(v) for v in out)
    first_bin = start_freqs[0] * grid.duration
    if template.shape[-1] != grid.num_freqs or abs(first_bin - grid.bin_lo) > 0.5:
        raise RuntimeError("The dense template is not on the band of the data grid.")
    return grid.place(template, start_times)[0]


def median_time(fn, repeat=3):
    times = []
    for _ in range(repeat):
        tic = time.perf_counter()
        fn()
        times.append(time.perf_counter() - tic)
    return float(np.median(times))


def describe(corr):
    """Node / segment counts of the correction backend and the arrays it holds (its attributes
    and its node splines: private attributes are read)."""
    holders = [corr] + list({id(t.spline): t.spline for t in getattr(corr, "_terms", [])}.values())
    sizes = {id(v): v.nbytes for h in holders for v in vars(h).values() if _is_array(v)}
    held = f"arrays held {sum(sizes.values()) / 1e6:.1f} MB"
    if hasattr(corr, "segment_mode"):  # SegmentTables
        zero, tabled, exact = np.bincount(np.asarray(corr.segment_mode), minlength=3)[:3]
        tables = f"tables {tuple(corr.tables.shape)} {corr.tables.dtype}"
        segments = f"segments {tabled} from tables, {exact} exact, {zero} zero"
        return f"{corr.nodes.size} nodes; {segments}; {tables}; {held}"
    ratio, terms = int((np.asarray(corr.usable).sum(-1) >= 4).sum()), corr.usable[..., 0].size
    refined = f" (marching, refined: refine {corr.refine:g}, lo {corr.lo:g})" if corr.refine else ""
    nodes = f"{corr.nodes.size} nodes{refined}, {corr.times.size} samples"
    return f"{nodes}, {ratio} of {terms} (mode, channel) terms in ratio form; {held}"


def _is_array(v):
    return isinstance(getattr(v, "nbytes", None), (int, np.integer))  # not a dtype or a class


# ---- sources ------------------------------------------------------------------------------------


def emri_waveform(kind, t0, dt, num):
    """``EMRISparseSTFTWaveform`` (sparse: cubic_tol 0.03; exact: -1) or ``EMRITDIWaveform``
    (dense), with the settings of het_inner_products_spike.Setup."""
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
    from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform, EMRITDIWaveform

    few = dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS))
    kw = dict(orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")
    kw.update(waveform_class="FastKerrEccentricEquatorialFlux", waveform_kwargs=few)
    kw.update(waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=num, dt=dt, t0=t0))
    kw.update(sampling_frequency=1.0 / dt, tdi_generation="2nd generation", tdi_channels="XYZ")
    kw.update(tukey_alpha=0.5, stft_dt=21600.0, freq_min=1e-4, freq_max=3e-2)
    if kind == "dense":
        return EMRITDIWaveform(**kw)
    # linear_envelope=False: the constant-amplitude transform of the recorded spikes (the
    # waveform's default before the signed moment became the default)
    kw.update(n_side=30, sparse_dt=43200.0, fallback_via_polarizations=True, linear_envelope=False)
    return EMRISparseSTFTWaveform(cubic_tol=0.03 if kind == "sparse" else -1.0, **kw)


def mbh_waveforms(t0, dt, num, waveform_t0, node_a=None, start_freq=2e-4, tobs=None):
    """The on-the-fly waveform of mbh_ratio_grid_spike.py on one-day STFT segments (its response
    on phentax's nodes, or with ``node_a`` on the marching node grid of that factor), its data
    settings, and the dense generator of the repro script's ``--ref-onset ramp`` (started at
    1e-5 Hz, the on-the-fly onset ramp from its first node: the same truncated signal)."""
    import mbh_onfly_vs_pyresponse_repro as rep  # first: it hides scienceplots
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.reftemplate.marching import marching_node_grid
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    td = TDSettings(num, dt, t0=t0, force_backend="cpu")
    tobs = num * dt if tobs is None else tobs  # phentax's length cap, not the data window
    kw = dict(Tobs=tobs, waveform_t0=waveform_t0, data_td_settings=td, force_backend="cpu")
    kw.update(tdi_generation="2nd generation", tdi_channels="XYZ", sampling_frequency=1.0 / dt)
    kw.update(orbits=EqualArmlengthOrbits(force_backend="cpu"), use_reference_time=True)
    kw.update(stft_dt=DAY, freq_min=1e-5, freq_max=0.1)
    phentax = {**rep.BASE_PHENTAX, "coarse_grain": True}
    node_grid = None if node_a is None else marching_node_grid(a=node_a)
    onfly = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=phentax, start_freq=start_freq, node_grid=node_grid, **kw,
        merger_response="onfly", response_epoch=None,
    )
    kw.update(order=30, buffer_time=15_000, start_freq=1e-5)
    dense = rep.RampedOnsetReference(waveform_kwargs=dict(rep.BASE_PHENTAX), **kw)
    dense.taper = onfly.onset_taper_time

    def generator(*params, **kwargs):  # one row per call
        arrays = [np.atleast_1d(np.asarray(p, dtype=float)) for p in params]
        dense.t_on = float(host(onfly.get_amp_phase(*arrays)[0])[0, 0])
        return dense(*arrays, **kwargs)

    generator.waveform = dense
    return onfly, generator, td


def mojito_source(ctx, args, kind):
    """``--mojito``: catalogue source ``--index`` with its window, ICRS orbits and the scan's
    waveform, from scripts/validation/mojito_sources.py. First, with its own waveform at the data's
    spacing (released before the scan's is built), the lines of (a) against the mojito signal.

    Returns ``(source, waveform of the scan, its TDSettings)``."""
    import mojito_sources as ms  # next to this script

    window = None if args.window is None else tuple(args.window)
    src = ms.load_source(args.mojito, kind, args.index, window=window)
    over = {}
    if kind == "mbh" and args.scale is not None:
        over["waveform_kwargs"] = {**ms.MBH_PHENTAX, "coarse_graining_scale_factor": args.scale}
    if kind == "emri" and args.fallback == "sparse":
        over["cubic_tol"] = 0.03
    if kind == "mbh" and args.start_freq is None:
        lead = ms.verified_mbh_lead(src, args.sampling_dt, **over)
        over["lead"] = lead
        src.notes.append(f"validated automatic start (2PN input lead {lead / DAY:.3f} d)")
        span = src.orbit_span(lead=lead)
    else:
        span = src.orbit_span(args.start_freq)
    orbit = ms.orbits(args.mojito, span)

    def build(sampling_dt):
        if kind == "mbh":
            return ms.mbh_waveform(
                src, orbit, start_freq=args.start_freq, sampling_dt=sampling_dt, **over
            )
        return ms.emri_waveform(src, orbit, sampling_dt=sampling_dt, **over)

    ctx.mojito_lines = against_mojito(src, build(None), kind, args)
    gc.collect()
    ctx.mojito_lines.append(f"  source: {'; '.join(src.notes)}")
    return src, build(args.sampling_dt), ms._template_grid(src, args.sampling_dt)  # private


def against_mojito(src, wf, kind, args):
    """(a) with ``--mojito``: the fallback at the catalogue parameters against the mojito signal on
    the data's own spacing, with a flat and with the noise weight (``--noise``, on this grid), and
    the two norms (EMRI: at the mode thresholds 1e-3 and 1e-5)."""
    from lisatools.reftemplate import segment_grid

    grid = segment_grid(wf)
    d = stft(grid, src.data)
    params = [np.atleast_1d(np.asarray(v, dtype=float)) for v in src.theta]
    flat = np.eye(3)[:, :, None] * np.ones(grid.num_freqs)
    noise, backend_line = noise_weights(args, kind, grid, wf.orbits)
    weights = {"flat": make_inner(flat), "noise": make_inner(noise)}
    lines = [f"  ({backend_line}, data spacing)"] if backend_line else []
    for eps in (1e-3, 1e-5) if kind == "emri" else (None,):
        tic = time.perf_counter()
        h = on_grid(wf(*params, **({} if eps is None else {"mode_selection_threshold": eps})), grid)
        took = time.perf_counter() - tic
        parts = [
            f"{name} mismatch {mismatch(inner, h, d):.2e}, |h| {norm(inner, h):.5g}, "
            f"|d| {norm(inner, d):.5g}"
            for name, inner in weights.items()
        ]
        label = "" if eps is None else f", threshold {eps:g}"
        lines.append(f"  mojito at {grid.dt:g} s{label}: " + "; ".join(parts) + f" ({took:.1f} s)")
    return lines


def setup_emri(ctx, args):
    """The EMRI of the spike: the dense reference template first, alone (one FEW waveform at a
    time; its distance does not matter for a mismatch), then the waveform of the tracks."""
    import compare_sparse_stft_vs_dense as cmp
    from lisatools.reftemplate import segment_grid
    from lisatools.sources.emri.reftemplate import emri_heterodyned_template

    ctx.kw, dense, ctx.h_dense = dict(mode_selection_threshold=1e-3), None, None
    if args.mojito:  # the factories' order is the loader's (EMRI_NAMES = PARAM_NAMES)
        src, ctx.wf, _ = mojito_source(ctx, args, "emri")
        theta0 = [float(v) for v in src.theta]
    else:
        preset = cmp.PRESETS[args.preset]
        values = {**cmp.PARAM_DEFAULTS, **{k: v for k, v in preset.items() if k != "days"}}
        theta0 = [float(values[n]) for n in cmp.PARAM_NAMES]
        t0, dt, num = 2.0e7, 10.0, int(round(preset["days"] * DAY / 10.0))
        if args.fallback == "dense":
            dense = emri_waveform("dense", t0, dt, num)  # alive with the tracks' waveform
        else:
            wf = emri_waveform("dense", t0, dt, num)
            ctx.h_dense = on_grid(wf(*theta0, **ctx.kw), segment_grid(wf))
            del wf
            gc.collect()
        kind = "sparse" if args.fallback == "dense" else args.fallback
        ctx.wf = emri_waveform(kind, t0, dt, num)
    ctx.names, ctx.scan, ctx.theta0 = list(cmp.PARAM_NAMES), EMRI_SCAN, theta0
    ctx.grid = segment_grid(ctx.wf)
    # tail and n_side only when given (a run without them measures the factory's defaults);
    # pin_fallback_modes is always forwarded, see below
    options = dict(fallback=dense, max_drift=args.max_drift)
    given = {"tail": args.tail, "n_side": args.n_side}
    options.update({key: value for key, value in given.items() if value is not None})
    # always explicit: the tables without --pin-fallback-modes were made unpinned (the factory's
    # default before 2026-12-16), and the rows below read the setting from args
    options["pin_fallback_modes"] = bool(args.pin_fallback_modes)
    # the recorded tables (mojito_batch.py runs this harness) predate the 2026-12-17 margin on
    # the reference's harmonic list: the reference keeps the call's own list
    options["reference_threshold_factor"] = 1
    ctx.make = partial(emri_heterodyned_template, ctx.wf, **options)  # make(precision=...)


def setup_mbh(ctx, args):
    """The MBHB of the spike, and the dense reference template."""
    import mbh_onfly_vs_pyresponse_repro as rep
    from lisatools.reftemplate import segment_grid
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    ctx.kw, ctx.names, ctx.scan = {}, list(MBH_NAMES), MBH_NAMES
    # only the grid options given: a run without them measures the factory's defaults
    grid_options = {} if args.lo is None else {"lo": args.lo}
    if args.refine is not None:
        grid_options["refine"] = None if args.refine == "none" else args.refine
    if args.mojito:  # no dense template: (a) is against the mojito signal
        src, ctx.wf, ctx.td = mojito_source(ctx, args, "mbh")
        ctx.theta0 = [float(v) for v in src.theta]
        ctx.t0, ctx.dt, ctx.wf_t0 = float(ctx.td.t0), float(ctx.td.dt), float(src.ref_epoch)
        ctx.grid, ctx.h_dense = segment_grid(ctx.wf), None
        options = dict(method="sparse", fallback=None, a=args.a, max_drift=args.max_drift, **grid_options)
        ctx.make = partial(
            mbh_heterodyned_template, ctx.wf, edge_margin=args.edge_margin, **options
        )
        return
    ctx.theta0 = list(MBH_THETA)
    t0, dt, num, wf_t0 = rep.T0, rep.DT, int(round(30 * DAY / rep.DT)), rep.T0
    ctx.t0, ctx.dt, ctx.wf_t0 = t0, dt, wf_t0
    node_a = args.onfly_a if args.onfly_node_grid == "marching" else None
    tobs = None if args.tobs_days is None else args.tobs_days * DAY
    start_freq = 2e-4 if args.start_freq is None else args.start_freq
    ctx.wf, dense, ctx.td = mbh_waveforms(t0, dt, num, wf_t0, node_a, start_freq, tobs)
    ctx.grid, dense_grid = segment_grid(ctx.wf), segment_grid(dense.waveform)
    keys = ("t0", "dt", "nperseg", "bin_lo", "num_freqs", "window", "start")
    if not all(np.array_equal(getattr(ctx.grid, k), getattr(dense_grid, k)) for k in keys):
        raise SystemExit("The dense MBHB waveform is not on the on-the-fly waveform's STFT grid.")
    ctx.h_dense, fallback = on_grid(dense(*ctx.theta0), dense_grid), None
    if args.fallback == "dense":
        ctx.h_dense, fallback = None, dense
    del dense, dense_grid
    gc.collect()
    options = dict(method="sparse", fallback=fallback, a=args.a, max_drift=args.max_drift, **grid_options)
    ctx.make = partial(mbh_heterodyned_template, ctx.wf, edge_margin=args.edge_margin, **options)


# ---- proposals ----------------------------------------------------------------------------------


def find_step(fallback, theta0, i, h0, inner, search):
    """Offset of parameter ``i`` with <dh|dh> = 1, as the spikes find it; a trial the generator
    refuses counts as <dh|dh> = 1e12 (the EMRI spike's rule)."""
    first, tries, low, floor = search
    step = first * max(abs(theta0[i]), 1.0)
    for _ in range(tries):
        theta = list(theta0)
        theta[i] += step
        try:
            dh = fallback(theta) - h0
            n2 = inner(dh, dh)
        except Exception:  # noqa: BLE001 - see the docstring
            n2 = 1e12
        if low < n2 < 1.0:
            break
        step *= 0.3 / np.sqrt(max(n2, floor))
    return step / np.sqrt(n2)


def make_trials(ctx, sigma, scales, num_random, rng):
    """The spikes' proposals: per scale, each parameter alone, then random directions."""
    trials, names, scan = [], ctx.names, ctx.scan
    for s in scales:
        for n in scan:
            theta = list(ctx.theta0)
            theta[names.index(n)] += s * sigma[n]
            trials.append((n, s, theta))
        for k in range(num_random):
            theta = list(ctx.theta0)
            for n in scan:
                theta[names.index(n)] += s * sigma[n] * rng.normal() / np.sqrt(len(scan))
            trials.append((f"random {k}", s, theta))
    return trials


def evaluate(ctx, label, scale, theta):
    """One proposal: path (``het.last_reason``), drift, <dh|dh>, err, err free, single+, and for
    the EMRI whether the waveform's free FEW mode list differs from the reference's."""
    het, inner, theta, emri = ctx.het, ctx.inner, tuple(theta), ctx.args.source == "emri"
    row = dict(label=label, scale=scale, theta=theta, path="", forced=False, list="-")
    row.update(dict.fromkeys(("drift", "dh2", "err", "err_free", "single"), np.nan))
    try:
        out = host(het(*theta, **ctx.kw)[0])[0]
        reason, row["drift"] = str(het.last_reason[0]), float(het.last_drift[0])
        own = host(het.fallback(*theta, **ctx.pinned)[0])[0]  # the reference's FEW modes
        free = host(ctx.free(*theta, **ctx.kw)[0])[0] if emri else own  # the free selection
        if emri:  # private: the adapter's own FEW call for a mode list
            modes = het.tracks_of._modes_of(theta, dict(ctx.kw))
            row["list"] = "same" if sorted(modes) == sorted(het.tracks_of.modes) else "diff"
    except Exception as exc:  # noqa: BLE001 - e.g. FEW's WaveformDomainError: reported in the row
        row["path"] = f"raised {type(exc).__name__}"
        return row
    row["dh2"] = inner(own - ctx.h0_pin, own - ctx.h0_pin)
    if emri:
        row["err_free"] = norm(inner, out - free)
    if reason == "heterodyned":
        row.update(path="heterodyned", err=norm(inner, out - own))
        if ctx.het64 is not None:
            row["single"] = norm(inner, out - host(ctx.het64(*theta, **ctx.kw)[0])[0])
        return row
    # the object's fallback of this row, bit for bit (pinned: with the reference's modes)
    row["equal"] = bool(np.array_equal(out, own if ctx.args.pin_fallback_modes else free))
    row["path"] = f"fallback: {reason}"
    if reason == "drift":  # heterodyned anyway, for comparison with the spikes
        corr = het.correction
        tracks = het.tracks_of(theta, corr.nodes, **ctx.kw)
        values = corr.relative_envelope(tracks)
        forced = ctx.h0 + host(corr.delta(values, tracks, np.array([0])))[0]
        row.update(err=norm(inner, forced - own), forced=True)
    return row


def fmt(v, spec=".1e"):
    return "-" if np.isnan(v) else format(v, spec)


ROW_HEAD = (
    f"{'direction':>14s} {'scale':>5s} {'<dh|dh>':>9s} {'path':>21s} {'drift':>9s} "
    f"{'err':>9s} {'err free':>9s} {'single+':>9s} {'list':>4s}"
)


def row_line(r):
    err = f"({fmt(r['err'])})" if r["forced"] else fmt(r["err"])
    head = f"{r['label']:>14s} {r['scale']:5g} {fmt(r['dh2'], '.3g'):>9s} {r['path']:>21s}"
    tail = f"{err:>9s} {fmt(r['err_free']):>9s} {fmt(r['single']):>9s} {r['list']:>4s}"
    return f"{head} {fmt(r['drift'], '.2e'):>9s} {tail}"


def stats(rows, key):
    values = [r[key] for r in rows if np.isfinite(r[key])]
    if not values:
        return "-"
    return f"worst {max(values):.1e}, median {np.median(values):.1e} ({len(values)} rows)"


def summarize(ctx, rows, scales):
    table = ctx.table
    for s in scales:
        mine = [r for r in rows if r["scale"] == s]
        het = [r for r in mine if r["path"] == "heterodyned"]
        forced = [r for r in mine if r["forced"]]
        paths = Counter(r["path"] for r in mine)
        table(f"scale {s:g}: " + ", ".join(f"{p} {k}/{len(mine)}" for p, k in paths.items()))
        table(f"  err over the heterodyned rows: {stats(het, 'err')}")
        if ctx.args.source == "mbh" and ctx.args.noise == "backend":
            err = np.array([r["err"] for r in het])
            misses = np.count_nonzero(~np.isfinite(err) | (err > MBH_ERROR_BUDGET))
            table(
                f"  accepted MBHB errors above {MBH_ERROR_BUDGET:g} or nonfinite: {misses}/{len(het)}"
            )
        if ctx.args.source == "emri":
            table(f"  err free over the heterodyned rows: {stats(het, 'err_free')}")
            differ = [r["label"] for r in mine if r["list"] == "diff"]
            table(f"  free FEW mode list differs from the reference's: {len(differ)}/{len(mine)}")
            if differ:
                table(f"    ({', '.join(differ)})")
        if ctx.het64 is not None:
            table(f"  single+ over the heterodyned rows: {stats(het, 'single')}")
        if forced:
            table(f"  err of the drift-refused rows, forced: {stats(forced, 'err')}")
            table(f"  err of the heterodyned and forced rows: {stats(het + forced, 'err')}")
        fallback = [r for r in mine if "equal" in r]
        if fallback:
            equal = f"{sum(r['equal'] for r in fallback)}/{len(fallback)}"
            table(f"  fallback rows equal to the fallback's template bit for bit: {equal}")


def timings(ctx, theta, t_setup):
    """(d): median of 3 calls at ``theta``, a heterodyned proposal when there is one."""
    het, corr, kw = ctx.het, ctx.het.correction, ctx.kw
    tracks = het.tracks_of(theta, corr.nodes, **kw)
    values = corr.relative_envelope(tracks)
    t_het = median_time(lambda: het(*theta, **kw))
    path = "heterodyned" if het.last_heterodyned[0] else "NOT heterodyned"
    t_fallback = median_time(lambda: het.fallback(*theta, **kw))
    t_tracks = median_time(lambda: het.tracks_of(theta, corr.nodes, **kw))
    t_delta = median_time(lambda: corr.delta(values, tracks, np.array([0])))
    ctx.table(f"(d) wall times, CPU, this machine (median of 3; the proposal is {path}):")
    ctx.table(f"  reference set-up {t_setup:.2f} s; fallback call {t_fallback:.3f} s")
    ctx.table(f"  heterodyned call {t_het:.3f} s, of which tracks at the {corr.nodes.size} nodes")
    ctx.table(f"  {t_tracks:.3f} s and the backend's delta alone {t_delta:.3f} s")


def batch_check(ctx, rows):
    """A system's result must not depend on its batch: two near proposals (the first two
    heterodyned rows) and a far one (m1 + 1 %, as in the tests) through the heterodyned object
    as one batch, in two orders, each row against its single call."""
    het, kw, table, inner = ctx.het, ctx.kw, ctx.table, ctx.inner
    near = [r["theta"] for r in rows if r["path"] == "heterodyned"][:2]
    near += [r["theta"] for r in rows][: 2 - len(near)]
    far = (ctx.theta0[0] * 1.01, *ctx.theta0[1:])
    proposals = {"near A": near[0], "near B": near[1], "far": far}
    single, path = {}, {}
    for name, theta in proposals.items():
        single[name] = host(het(*theta, **kw)[0])[0]
        path[name] = "het" if het.last_heterodyned[0] else "fallback"
    table("batch vs single calls (row: path single/batch, then equal bit for bit, or the largest")
    table("  |batch - single| / max |single| and sqrt(<x|x>) of x = batch - single):")
    for order in (("near A", "near B", "far"), ("far", "near B", "near A")):
        batch = [np.array(column) for column in zip(*(proposals[name] for name in order))]
        try:
            out = host(het(*batch, **kw)[0])
        except Exception as exc:  # noqa: BLE001 - reported in the table
            table(f"  {', '.join(order)}: raised {type(exc).__name__}: {exc}")
            continue
        parts = []
        for i, name in enumerate(order):
            x = out[i] - single[name]
            used = "het" if het.last_heterodyned[i] else "fallback"
            same = np.array_equal(out[i], single[name])
            relative = np.abs(x).max() / np.abs(single[name]).max()
            result = "equal" if same else f"{relative:.1e}, {norm(inner, x):.1e}"
            parts.append(f"{name} {path[name]}/{used} {result}")
        table(f"  {', '.join(order)}: " + "; ".join(parts))


# ---- MBHB extras --------------------------------------------------------------------------------


def start_shift_sweep(ctx):
    """Proposals starting SHIFTS seconds later than the reference, at fixed merger time: m1 from
    Newton steps on the start of the tracks at the nodes (the span the validity rule reads)."""
    het, theta0, nodes = ctx.het, ctx.theta0, ctx.het.correction.nodes

    def start(m1):
        return float(het.tracks_of((m1, *theta0[1:]), nodes).span()[0][0])

    m1, t_ref = theta0[0], start(theta0[0])
    slope = (start(m1 * (1 + 1e-4)) - t_ref) / (1e-4 * m1)
    ctx.table(f"start-shift sweep at fixed merger time: m1 changed ({slope:.4g} s/Msun at the")
    ctx.table("reference), the other parameters the reference's; shift = start - reference's [s]")
    ctx.table(f"{'m1 - m1_ref':>12s} {'shift':>7s} " + ROW_HEAD)
    for shift in SHIFTS:
        m = m1 + shift / slope
        for _ in range(2):
            m += (shift - (start(m) - t_ref)) / slope
        row = evaluate(ctx, f"start {shift:+d} s", np.nan, (m, *theta0[1:]))
        ctx.table(f"{m - m1:+12.4e} {start(m) - t_ref:+7.1f} " + row_line(row))


def segment_location(ctx, rows):
    """EMRI: share of <delta|delta> per kind of segment for the worst heterodyned direction of
    each scale: the last 1, 2, 4 tabled segments before the reference's tracks end (just before
    the exact ones), the other tabled segments, and the exact segments."""
    het, table, mode = ctx.het, ctx.table, np.asarray(ctx.het.correction.segment_mode)
    tabled, exact = np.flatnonzero(mode == 1), np.flatnonzero(mode == 2)
    groups = {f"last {k} tabled": tabled[-k:] for k in (1, 2, 4)}
    groups.update({"other tabled": tabled[:-4], "exact": exact})
    table("where the error sits by segment (share of <delta|delta>; 'last k' overlap):")
    for s in sorted({r["scale"] for r in rows}):
        candidates = [r for r in rows if r["scale"] == s and r["path"] == "heterodyned"]
        if not candidates:
            continue
        r = max(candidates, key=lambda row: row["err"])
        delta = host(het(*r["theta"], **ctx.kw)[0])[0]
        delta = delta - host(het.fallback(*r["theta"], **ctx.pinned)[0])[0]
        weights = np.broadcast_to(ctx.weights, (3, 3, *delta.shape[1:]))
        per_segment = 2.0 * np.real(np.einsum("xtk,xytk,ytk->t", delta.conj(), weights, delta))
        shares = ", ".join(
            f"{k} {per_segment[v].sum() / per_segment.sum():.2f}" for k, v in groups.items()
        )
        table(f"  scale {s:g}, worst direction {r['label']} (err {r['err']:.1e}): {shares}")


def error_location(ctx, rows):
    """Share of <delta|delta> by time for the worst heterodyned direction of each scale: delta in
    the time domain (h0 + dh on the samples, minus the fallback's samples), zero outside an
    interval, on the STFT grid; over <delta|delta> of the whole series."""
    het, corr, table, grid = ctx.het, ctx.het.correction, ctx.table, ctx.grid
    if ctx.args.fallback != "onfly":
        table("where the error sits: skipped (needs the on-the-fly fallback's time series)")
        return

    def share(x):
        return norm(ctx.inner, stft(grid, x)) ** 2

    on_samples = copy.copy(corr)
    on_samples.to_domain = lambda times, dh: dh  # the backend's dh on the samples, untransformed
    h0 = ctx.h0_td
    t = ctx.t0 + np.arange(h0.shape[-1]) * ctx.dt
    k0 = int(round((corr.times[0] - ctx.t0) / ctx.dt))
    lo, hi = max(k0, 0), min(k0 + corr.times.size, t.size)
    table("where the error sits (share of <delta|delta>; the intervals do not partition):")
    for s in sorted({r["scale"] for r in rows}):
        candidates = [r for r in rows if r["scale"] == s and r["path"] == "heterodyned"]
        if not candidates:
            continue
        r = max(candidates, key=lambda row: row["err"])
        tracks = het.tracks_of(r["theta"], corr.nodes)
        dh = host(on_samples.delta(corr.relative_envelope(tracks), tracks, np.array([0])))[0]
        own = td_series(ctx, r["theta"])
        delta = h0 - own
        delta[:, lo:hi] += dh[:, lo - k0 : hi - k0]
        total = share(delta)
        t_on, t_merge = t[np.flatnonzero(np.any(own != 0, axis=0))[0]], ctx.wf_t0 + r["theta"][-1]
        parts = {
            "first day of the signal": (t >= t_on) & (t < t_on + DAY),
            "last hour before the merger": (t >= t_merge - 3600.0) & (t < t_merge),
            "after the merger": t >= t_merge,
        }
        shares = ", ".join(f"{k} {share(delta * m) / total:.2f}" for k, m in parts.items())
        table(f"  scale {s:g}, worst direction {r['label']}: <delta|delta> {r['err'] ** 2:.2e}")
        table(f"    (templates), {total:.2e} (time series); {shares}")


# ---- main ---------------------------------------------------------------------------------------


def reference(ctx, args):
    """Set the reference (EMRI: the distance rescaled first) and print its numbers and (a)."""
    het, kw, inner, table, theta0 = ctx.het, ctx.kw, ctx.inner, ctx.table, ctx.theta0
    emri, grid = args.source == "emri", ctx.grid
    if emri and not args.mojito:  # the distance rescaled to the SNR asked for
        h = host(het.fallback(*theta0, **kw)[0])[0]
        theta0[ctx.names.index("dist")] *= np.sqrt(inner(h, h)) / args.snr
    tic = time.perf_counter()
    het.set_reference(*theta0, **kw)
    ctx.t_setup = time.perf_counter() - tic
    if ctx.het64 is not None:
        ctx.het64.set_reference(*theta0, **kw)
    # err compares with the fallback on the reference's FEW modes: the object's own fallback when
    # it pins them, else the fallback called with them; err free with the free selection
    pin = emri and args.pin_fallback_modes
    ctx.pinned = dict(kw) if pin else ({"mode_selection": het.tracks_of.modes} if emri else {})
    ctx.free = ctx.wf if pin else het.fallback
    ctx.h0 = h0 = host(het(*theta0, **kw)[0])[0]
    at_reference = "heterodyned" if het.last_heterodyned[0] else "NOT heterodyned"
    fallback0 = host(het.fallback(*theta0, **kw)[0])[0]
    ctx.h0_pin = host(het.fallback(*theta0, **ctx.pinned)[0])[0] if emri else fallback0
    corr = het.correction
    f_lo, alpha = grid.bin_lo / grid.duration, ctx.wf.tukey_alpha
    table(f"grid: data at {grid.dt:g} s from {grid.t0:.10g} s; {grid.start.size} segments of")
    table(f"  {grid.duration:g} s, {grid.num_freqs} bins from {f_lo:.4e} Hz, Tukey {alpha:g}")
    table("reference: " + ", ".join(f"{n} {v:.10g}" for n, v in zip(ctx.names, theta0)))
    modes = f"{len(het.tracks_of.modes)} FEW modes, " if emri else ""
    components = f"{corr.E0.shape[0]} components x {corr.E0.shape[1]} channels"
    table(f"SNR {np.sqrt(inner(h0, h0)):.1f} (STFT pixels); {modes}{components}")
    if not emri:  # the reference's time series: the spike's SNR, and the error location below
        ctx.h0_td = td_series(ctx, theta0)
        if args.noise != "backend":  # lisa_psd_x on a full FFT: the spike's, not the backend's
            band_max = MBH_NOISE_BAND_MAX if args.noise == "psd" else 0.1
            snr = fft_snr(ctx.h0_td, ctx.dt, band_max)
            table(f"  SNR {snr:.1f} with the spike's full-FFT weighting through {band_max:g} Hz")
        grid_name = f"marching, a = {args.onfly_a:g}" if args.onfly_node_grid == "marching" else ""
        nodes = ctx.wf.build_tdi_tracks(*theta0).eval_times.shape[-1]
        table(f"  on-the-fly response nodes: {grid_name or 'default (phentax)'}, {nodes} per mode")
        arrays = [np.atleast_1d(np.asarray(v, dtype=float)) for v in theta0]
        onset = -float(host(ctx.wf.get_amp_phase(*arrays)[0])[0, 0]) / DAY  # phentax: from merger
        window = (ctx.wf_t0 + theta0[-1] - ctx.t0) / DAY
        table(
            f"  template starts {onset:.3f} d before the merger, {onset - window:.3f} d before "
            "the data"
        )
    table(f"correction ({type(corr).__name__}): {describe(corr)}; h0 {h0.nbytes / 1e6:.1f} MB")
    if emri:  # the values used, read back from the object (the factory's defaults unless given)
        pinned = bool(getattr(het, "pin_fallback_modes", False))
        table(f"  used: n_side {corr.n_side}, tail {corr.tail:g} s; fallback modes pinned {pinned}")
    if args.mojito:  # no dense template; the fallback against the data, once, at 2.5 s
        table("(a) at the reference: the fallback at the catalogue parameters against mojito:")
        for line in ctx.mojito_lines:
            table(line)
    else:
        table("(a) at the reference: mismatch against the dense template:")
        h_dense = fallback0 if ctx.h_dense is None else ctx.h_dense
        same = " (the fallback is the dense template)" if ctx.h_dense is None else ""
        table(f"  fallback {mismatch(inner, fallback0, h_dense):.2e}{same}")
        table(f"  heterodyned {mismatch(inner, h0, h_dense):.2e} (path: {at_reference})")
    equal, largest = np.array_equal(h0, fallback0), np.abs(h0 - fallback0).max()
    table(f"  heterodyned == fallback bit for bit: {equal} (largest |difference| {largest:.1e})")


def main():
    args = parse_args()
    emri = args.source == "emri"
    name = f"{args.preset}_{args.fallback}" if emri else f"{args.fallback}_a{args.a:g}"
    if not emri and args.onfly_node_grid == "marching":
        name += f"_onfly-marching{args.onfly_a:g}"
    if not emri and not args.mojito and (args.start_freq or args.tobs_days) is not None:
        name += f"_start{args.start_freq or 2e-4:g}_tobs{args.tobs_days or 30:g}"
    if emri and args.n_side is not None:
        name += f"_nside{args.n_side}"
    if emri and args.tail is not None:
        name += f"_tail{args.tail:g}"
    if args.pin_fallback_modes:
        name += "_pinned"
    name += f"_{args.precision}" + (f"_mojito{args.index}" if args.mojito else "")
    if args.noise != "backend":
        name += f"_noise-{args.noise}"
    table = Table(os.path.join(args.out, f"{args.tag or args.source + '_' + name}.txt"))

    def shown(text):  # no absolute path of this machine in a table
        for path, label in ((args.mojito, "<mojito>"), (args.out, "<out>")):
            text = text.replace(path, label) if path else text
        return text

    stamp = time.strftime("%Y-%m-%d %H:%M")
    table(shown(f"# heterodyned templates, {stamp}: " + " ".join(sys.argv[1:])))
    table(shown("# options: " + ", ".join(f"{k} {v}" for k, v in vars(args).items())))
    settings = "" if args.mojito else SETTINGS[args.source] + "\n"  # mojito: the loader's
    for line in (settings + DEFINITIONS).splitlines():
        table("# " + line)
    table("# " + noise_description(args))
    tic = time.perf_counter()
    ctx = SimpleNamespace(args=args, table=table)
    (setup_emri if emri else setup_mbh)(ctx, args)
    ctx.weights, backend_line = noise_weights(args, args.source, ctx.grid, ctx.wf.orbits)
    ctx.inner = inner = make_inner(ctx.weights)
    if backend_line:
        table(backend_line)
    ctx.het = het = ctx.make(precision="double" if args.precision == "double" else "single")
    ctx.het64 = ctx.make(precision="double") if args.precision == "both" else None
    table(
        f"waveforms (and the dense reference template) built in {time.perf_counter() - tic:.0f} s"
    )
    reference(ctx, args)

    def pinned(theta):  # the fallback with the reference's FEW modes (EMRI), the fallback (MBHB)
        return host(het.fallback(*theta, **ctx.pinned)[0])[0]

    search, sigma, tic = STEP_SEARCH[args.source], {}, time.perf_counter()
    for n in ctx.scan:
        sigma[n] = find_step(pinned, ctx.theta0, ctx.names.index(n), ctx.h0_pin, inner, search)
        progress(f"step of {n}: {sigma[n]:.3e}", tic)
    table("(b) step (<dh|dh> = 1): " + ", ".join(f"{n} {sigma[n]:.17g}" for n in ctx.scan))
    rng = np.random.default_rng(args.seed)
    if emri:  # the EMRI spike drew its injection first: its random directions come after
        for _ in ctx.scan:
            rng.normal()
    trials = make_trials(ctx, sigma, args.scales, args.num_random, rng)
    table(ROW_HEAD)
    rows, tic = [], time.perf_counter()
    for k, (label, s, theta) in enumerate(trials):
        rows.append(evaluate(ctx, label, s, theta))
        table(row_line(rows[-1]))
        progress(f"proposal {k + 1}/{len(trials)} done", tic)
    summarize(ctx, rows, args.scales)
    near = next((r["theta"] for r in rows if r["path"] == "heterodyned"), tuple(ctx.theta0))
    timings(ctx, near, ctx.t_setup)
    batch_check(ctx, rows)
    if not emri:
        start_shift_sweep(ctx)
        error_location(ctx, rows)
    else:
        segment_location(ctx, rows)
    table(f"done; table in {os.path.relpath(table.path, os.path.dirname(os.path.dirname(HERE)))}")


if __name__ == "__main__":
    main()
