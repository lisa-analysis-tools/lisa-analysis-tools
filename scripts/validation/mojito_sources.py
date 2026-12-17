"""Mojito-light MBHBs and EMRIs for the validation of the heterodyned templates.

For one catalogue source: the parameters in the heterodyned template's positional order, the
mojito signal on a window, the mojito orbits and the two waveform objects of
``docs/reftemplate/guide.md`` configured for that window. Importing this module builds nothing.

Data set (``path``: the folder holding ``catalogues/`` and ``data/``, e.g. the
``mojito_light_2p5s`` folder of the mojito-light download; argument or ``MOJITO_DATA_PATH``):

* Signals: one noiseless file per source, ``data/MBHB/L1/MBHB_*_source<i>_*.h5`` and
  ``data/EMRI/L1/EMRI_*_source<i>_*.h5``; catalogue row ``i`` is file ``source<i>`` (the EMRI
  ``ID`` column is ``i + 1``). TDI-2 ``X2, Y2, Z2`` in Hz at 2.5 s from ``t0 = REF + 850.5 s`` for
  730.5 d; :attr:`MojitoSource.data` is ``X2, Y2, Z2 / laser_frequency`` (Doppler units, as
  ``mojito``'s ``xyz_doppler`` and the global fit's loader), read as a slice of the window only.
* Clock: TCB seconds from ``LISA_EPOCH_TCB`` (2035-01-01). REF = ``TimeReferenceSSBFrame`` of the
  catalogues = ``lisatools.globalfit.recipe.MOJITO_REFERENCE_TIME``: the epoch of every catalogue
  quantity and the ``waveform_t0`` of both waveforms; merger / plunge times are seconds from REF.
* Catalogues: MBHB ``mbhb_cat_mojito_lite_processed_MT_rounding_fixed.hdf5`` (the global fit's
  loader); ``merger_catalogue="original"`` takes ``TimeCoalescencePhenomTPHMSSBFrame`` from
  ``mbhb_cat_mojito_lite_processed_MT.hdf5`` instead (up to 49.6 s apart). EMRI
  ``emri_cat_mojito_lite_processed_MT.hdf5``.
* Frames: sky and polarisation in ICRS, orbits in ICRS (:func:`orbits`); the conversions are the
  global fit's: MBHB ``mbh_catalogue_to_sampling_basis`` + ``make_mbh_transform_container``,
  EMRI ``emri_catalogue_to_waveform_basis`` (see :func:`load_source` for the EMRI order).
* Windows: MBHB the global fit's ``CHOP_WINDOW`` window (``TOBS`` from
  ``WDMSettings.adjust_to_even_bins(40000, 48000, 2.5, 48 d)`` = 47.541 d, starting
  ``max(0, t_c - 0.72 TOBS)`` after the file start with ``t_c`` of the original catalogue, as
  ``full_year_combined_global_fit_settings._mbh_chop_window_offset`` does). EMRI 36 d from 3 h
  after the file start: the EMRI starts at REF (its catalogue epoch), the pyResponse path computes
  nothing in the first ``buffer_time`` (10000 s) after the waveform start and refuses a buffer
  shorter than ~2520 s at 2.5 s (~9470 s at 10 s; ``directresponse.get_projections``), so a window
  at the file start (REF + 850.5 s) cannot be filled. ``window=(start, length)`` [s from the file
  start] overrides either.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import h5py
import numpy as np

__all__ = [
    "REF_EPOCH",
    "MojitoSource",
    "catalogue",
    "chirp_time",
    "emri_waveform",
    "load_source",
    "mbh_waveform",
    "orbits",
    "verified_mbh_lead",
]

DAY = 86400.0
#: ``TimeReferenceSSBFrame`` of both catalogues (checked on load).
REF_EPOCH = 97729089.327664
MSUN_S = 4.925490947641267e-06  # G Msun / c^3 [s]
CATALOGUE_FILES = {
    "mbh": "mbhb_cat_mojito_lite_processed_MT_rounding_fixed.hdf5",
    "mbh_original": "mbhb_cat_mojito_lite_processed_MT.hdf5",
    "emri": "emri_cat_mojito_lite_processed_MT.hdf5",
}
CLASS_FOLDERS = {"mbh": "MBHB", "emri": "EMRI"}
MBH_TOBS_TARGET, MBH_MERGER_FRAC, MBH_WAVELET_BOUNDS = 48 * DAY, 0.72, (40000.0, 48000.0)
EMRI_WINDOW = (3 * 3600.0, 36 * DAY)
#: phentax options of the global fit's MBHB template (global_fit_settings.get_mbh_tdionfly_gen).
#: Scale 12 (phentax's default) matched row 0 of the data as well, 2.6-3.7x cheaper per call.
MBH_PHENTAX = dict(
    higher_modes=[21, 33, 44],
    include_negative_modes=True,
    t_low_fit=True,
    coarse_grain=True,
    coarse_graining_scale_factor=48.0,
    atol=1e-12,
    rtol=1e-12,
)
#: EMRI rows whose ``InclinationAngle`` is pi take x0 = -1 (retrograde): rows 0 and 3 match the
#: data with -1 (noise mismatch 6.8e-4, 1.0e-2) and not with +1 (1.000, 0.961). The global fit's
#: ``emri_catalogue_to_waveform_basis`` gives the same x0 (``cos(InclinationAngle)``); False
#: takes +1 for every row
EMRI_X0_FROM_INCLINATION = True
#: FEW mode-selection threshold of the validation (pass it to every EMRI call)
EMRI_MODE_THRESHOLD = 1e-3


def _root(path=None):
    path = path or os.environ.get("MOJITO_DATA_PATH")
    if not path or not os.path.isdir(os.path.join(path, "catalogues")):
        raise FileNotFoundError(
            f"mojito path {path!r}: needs catalogues/ and data/ (argument or MOJITO_DATA_PATH)"
        )
    return path


def _brick(path, kind, index):
    folder = CLASS_FOLDERS[kind]
    pattern = os.path.join(path, "data", folder, "L1", f"{folder}_*_source{int(index)}_*.h5")
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"{pattern}: {len(found)} files")
    return found[0]


def _file_grid(brick):
    with h5py.File(brick, "r") as f:
        s = f["tdis/sampling"].attrs
        return float(s["t0"]), float(s["dt"]), int(s["size"]), float(f.attrs["laser_frequency"])


def chirp_time(f, m1, m2):
    """Time [s] from GW (2, 2) frequency ``f`` [Hz] to merger: TaylorT2 to 2PN, no spins,
    detector-frame masses [Msun]. Within 4 % of the catalogue on the 20 MBHBs."""
    m = (m1 + m2) * MSUN_S
    eta = m1 * m2 / (m1 + m2) ** 2
    v = (np.pi * m * np.asarray(f, dtype=float)) ** (1.0 / 3.0)
    corr = (
        1
        + (743 / 252 + 11 / 3 * eta) * v**2
        - 32 / 5 * np.pi * v**3
        + (3058673 / 508032 + 5429 / 504 * eta + 617 / 72 * eta**2) * v**4
    )
    return 5 * m / (256 * eta) * v ** (-8) * corr


def _frequency_of_chirp_time(tau, m1, m2):
    """Inverse of :func:`chirp_time` (bisection in log f below the Schwarzschild ISCO)."""
    lo, hi = 1e-7, 1.0 / (6**1.5 * np.pi * (m1 + m2) * MSUN_S)
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if chirp_time(mid, m1, m2) > tau else (lo, mid)
    return float(np.sqrt(lo * hi))


def catalogue(path=None, kind="mbh"):
    """One dict per catalogue row: the raw columns (floats) and derived values.

    MBHB: ``t_merge`` [s from REF] of the rounding-fixed catalogue, ``t_merge_original``,
    ``tau_1e-4``, ``tau_2e-4`` (:func:`chirp_time` [s]), ``f_isco`` [Hz], ``flags``.
    EMRI: ``t_plunge`` [s from REF] (``TimeCoalescenceSSBFrame``: the signal stops within the hour
    after it in the data), ``retrograde`` (``InclinationAngle`` = pi), ``flags``.
    """
    path = _root(path)
    rows = []
    with h5py.File(os.path.join(path, "catalogues", CATALOGUE_FILES[kind]), "r") as f:
        cols = {k: f["Binaries"][k][:] for k in f["Binaries"]}
    if kind == "mbh":
        with h5py.File(os.path.join(path, "catalogues", CATALOGUE_FILES["mbh_original"])) as f:
            original = f["Binaries"]["TimeCoalescencePhenomTPHMSSBFrame"][:]
    for i in range(len(next(iter(cols.values())))):
        row = {k: float(v[i]) for k, v in cols.items()}
        if row["TimeReferenceSSBFrame"] != REF_EPOCH:
            raise ValueError(f"{kind} row {i}: TimeReferenceSSBFrame is not {REF_EPOCH}")
        row["index"], flags = i, []
        if kind == "mbh":
            m1, m2 = row["PrimaryMassSSBFrame"], row["SecondaryMassSSBFrame"]
            row["t_merge"] = row["TimeCoalescencePhenomTPHMSSBFrame"]
            row["t_merge_original"] = float(original[i])
            row["tau_1e-4"], row["tau_2e-4"] = (float(chirp_time(f, m1, m2)) for f in (1e-4, 2e-4))
            row["f_isco"] = 1.0 / (6**1.5 * np.pi * (m1 + m2) * MSUN_S)
            if abs(m1 / m2 - 1) < 0.01 and row["PrimarySpinCompZ"] == row["SecondarySpinCompZ"]:
                flags.append("equal masses and spins")
            inc = row["InclinationAngle"]
            if min(inc, np.pi - inc) < 0.05:
                flags.append("face-on")
        else:
            row["t_plunge"] = row["TimeCoalescenceSSBFrame"]
            row["retrograde"] = abs(row["InclinationAngle"] - np.pi) < 1e-6
            if row["retrograde"]:
                flags.append("InclinationAngle = pi")
        row["flags"] = flags
        rows.append(row)
    return rows


@dataclass
class MojitoSource:
    """One catalogue source on its window (see the module docstring for the conventions)."""

    kind: str
    index: int
    theta: tuple
    names: tuple
    data: np.ndarray  # (3, num) X, Y, Z [Doppler]
    t0: float  # first sample of the window (absolute, same clock as REF)
    dt: float
    num: int
    ref_epoch: float
    row: dict
    brick: str
    notes: list = field(default_factory=list)

    @property
    def t_end(self):
        return self.t0 + self.num * self.dt

    @property
    def t_event(self):
        """Absolute merger (MBHB) or plunge (EMRI) time used by ``theta``."""
        return self.ref_epoch + (self.theta[-1] if self.kind == "mbh" else self.row["t_plunge"])

    def orbit_span(self, start_freq=None, lead=3 * DAY):
        """``(t_lo, t_hi)`` for :func:`orbits`: the signal of :func:`mbh_waveform` /
        :func:`emri_waveform` (with the same ``start_freq`` and ``lead``) plus one day after the
        window; an EMRI starts at REF."""
        if self.kind == "emri":
            return self.ref_epoch - 3600.0, self.t_end + DAY
        tobs = _mbh_start(self, lead)[1] if start_freq is None else self.num * self.dt
        return self.t_event - tobs - DAY, self.t_end + DAY


MBH_NAMES = ("m1", "m2", "s1z", "s2z", "dist", "phi", "inc", "psi", "ra", "dec", "t_merge")
EMRI_NAMES = (
    "m1", "m2", "a", "p0", "e0", "x0", "dist", "qK", "phiK",
    "Phi_phi0", "Phi_theta0", "Phi_r0", "ra", "dec",
)  # fmt: skip


def _mbh_window(path, index, dt, file_n):
    from lisatools.domains import WDMSettings

    nf, nt, _ = WDMSettings.adjust_to_even_bins(*MBH_WAVELET_BOUNDS, dt, MBH_TOBS_TARGET)
    tobs = nf * nt * dt
    with h5py.File(os.path.join(path, "catalogues", CATALOGUE_FILES["mbh_original"])) as f:
        t_c = float(f["Binaries"]["TimeCoalescencePhenomTPHMSSBFrame"][index])
    offset = max(0.0, t_c - MBH_MERGER_FRAC * tobs)
    k0 = int(np.ceil(offset / dt - 1e-9))  # first sample with t - t_file >= offset
    num = int(round(tobs / dt))
    note = (
        f"window: the global fit's MBHB window, {tobs / DAY:.4f} d from {offset / DAY:.4f} d after "
        "the file start (t_c of the original catalogue, as the settings file)"
    )
    return k0, min(num, file_n - k0), note


def load_source(path=None, kind="mbh", index=0, *, window=None, merger_catalogue="fixed", x0=None):
    """The source ``index`` of class ``kind`` (``"mbh"`` | ``"emri"``) on its window.

    Args:
        window: ``(start, length)`` [s from the file start]; ``None``: the module's defaults.
        merger_catalogue: MBHB ``"fixed"`` (the loader's catalogue) or ``"original"``.
        x0: EMRI ``x0``; ``None``: -1 where ``InclinationAngle`` is pi, else +1
            (``EMRI_X0_FROM_INCLINATION``; the global fit's conversion gives the same x0).

    EMRI parameters: ``emri_catalogue_to_waveform_basis`` gives
    ``[m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0]`` with
    ``(qS, phiS)`` ecliptic polar angles converted from the ICRS RA / Dec and ``(qK, phiK)`` the
    catalogue's (not converted). ``EMRISparseSTFTWaveform`` takes
    ``(m1, m2, a, p0, e0, x0, dist, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, ra, dec)`` with
    ``(ra, dec)`` in its orbits' frame and converts them itself (``convert_sky_coords``: ICRS ->
    ecliptic for ICRS orbits): ``(ra, dec)`` = the catalogue's ICRS RA / Dec gives FEW the same
    ``(qS, phiS)`` and the response the ICRS sky, as the global fit's special frame.
    """
    path = _root(path)
    if kind not in CLASS_FOLDERS:
        raise ValueError(f"kind must be 'mbh' or 'emri', got {kind!r}")
    row = dict(catalogue(path, kind)[index])
    brick = _brick(path, kind, index)
    file_t0, dt, file_n, laser = _file_grid(brick)
    lag = file_t0 - REF_EPOCH
    notes = [f"brick {os.path.basename(brick)}; file t0 {file_t0:.6f} s = REF + {lag:.1f} s"]
    if window is None and kind == "mbh":
        k0, num, note = _mbh_window(path, index, dt, file_n)
    else:
        start, length = EMRI_WINDOW if window is None else window
        k0, num = int(round(start / dt)), int(round(length / dt))
        note = f"window: {length / DAY:.4f} d from {k0 * dt / DAY:.4f} d after the file start"
        if k0 < 0 or k0 + num > file_n:
            raise ValueError(f"window {window} leaves the file (0 .. {file_n * dt} s)")
    notes.append(note)
    with h5py.File(brick, "r") as f:
        data = np.stack([f[f"tdis/{c}"][k0 : k0 + num] for c in ("X2", "Y2", "Z2")]) / laser
    notes.append(f"data: X2, Y2, Z2 / laser_frequency {laser:.4g} Hz (Doppler), {num} samples")

    if kind == "mbh":
        from lisatools.globalfit.recipe import mbh_catalogue_to_sampling_basis
        from lisatools.globalfit.stock.erebor import make_mbh_transform_container

        if merger_catalogue not in ("fixed", "original"):
            raise ValueError("merger_catalogue must be 'fixed' or 'original'")
        entry = dict(row)
        if merger_catalogue == "original":
            entry["TimeCoalescencePhenomTPHMSSBFrame"] = row["t_merge_original"]
        sampling = mbh_catalogue_to_sampling_basis(entry)
        theta = make_mbh_transform_container().both_transforms(np.asarray(sampling, dtype=float))
        theta, names = tuple(float(v) for v in np.ravel(theta)), MBH_NAMES
        notes.append(
            f"theta: mbh_catalogue_to_sampling_basis + MBH transform (ICRS, dist Mpc); t_merge of "
            f"the {merger_catalogue} catalogue, {theta[-1]:.3f} s from REF"
        )
    else:
        from lisatools.sources.emri.response import emri_catalogue_to_waveform_basis
        from lisatools.sources.utils import icrs_to_ecliptic

        full = [float(v) for v in emri_catalogue_to_waveform_basis(row)]
        ra, dec = row["RightAscension"] % (2 * np.pi), row["Declination"]
        lam, beta = icrs_to_ecliptic(ra, dec)
        if not np.isclose(np.pi / 2 - beta, full[7]) or not np.isclose(lam % (2 * np.pi), full[8]):
            raise RuntimeError("the class's sky conversion differs from the global fit's")
        if x0 is None:
            x0 = -1.0 if (EMRI_X0_FROM_INCLINATION and row["retrograde"]) else 1.0
        theta = (*full[:5], float(x0), full[6], *full[9:14], ra, dec)
        names = EMRI_NAMES
        notes.append(
            f"theta: emri_catalogue_to_waveform_basis reordered for EMRISparseSTFTWaveform; "
            f"(ra, dec) ICRS (the class converts them to the global fit's qS, phiS); qK, phiK raw; "
            f"x0 {x0:+g} (InclinationAngle {row['InclinationAngle']:.4f}); dist Gpc"
        )
    return MojitoSource(
        kind=kind, index=int(index), theta=theta, names=names, data=data,
        t0=file_t0 + k0 * dt, dt=dt, num=num, ref_epoch=REF_EPOCH, row=row, brick=brick, notes=notes,
    )  # fmt: skip


def orbits(path=None, span=None, *, force_backend="cpu", armlength=None):
    """The mojito orbits in ICRS (``L1Orbits(frame="icrs")``), configured.

    Args:
        armlength: Optional nominal L1 arm length in metres. Omit for the L1Orbits default.
        span: ``(t_lo, t_hi)`` absolute times the light-travel times must cover (the signal, not
            only the data window); ``None``: the whole file, 1.2 GB of LTTs read from the drive.
            Before the first LTT sample (REF + 850.5 s) the LTTs are extended on the same 2.5 s
            grid with the file's first LTT derivatives (linear; an EMRI starts at REF).

    A span of ``D`` days holds ``D * 34560 * 6 * 8`` bytes of LTTs twice (the table and the C++
    copy, 33 MB per day of span) plus ~120 MB of positions, velocities and link vectors on a
    500 s grid over the orbit file (1.37e8 s). The LTTs are the same in every signal brick.
    """
    from lisatools.detector import L1Orbits

    path = _root(path)
    brick = _brick(path, "mbh", 0)

    class _SpanOrbits(L1Orbits):
        def _setup(self):
            with h5py.File(self.filename, "r") as f:
                s = f["ltts/sampling"].attrs
                t0, dt, n = float(s["t0"]), float(s["dt"]), int(s["size"])
                lo, hi = (t0, t0 + (n - 1) * dt) if span is None else span
                k_lo = int(np.floor((lo - t0) / dt))
                k_hi = min(int(np.ceil((hi - t0) / dt)) + 1, n)
                links = ("12", "23", "31", "13", "32", "21")  # lisaconstants LINKS
                first = max(k_lo, 0)
                ltt = np.stack([f[f"ltts/ltt_{k}"][first:k_hi] for k in links], axis=1)
                if k_lo < 0:  # before the file: linear in the first derivative
                    slope = np.array([f[f"ltts/ltt_derivative_{k}"][0] for k in links])
                    back = np.arange(k_lo, 0) * dt
                    ltt = np.concatenate([ltt[:1] + back[:, None] * slope[None, :], ltt])
                self.ltt = ltt
                self.ltt_t = t0 + np.arange(k_lo if k_lo < 0 else first, k_hi) * dt
                pos = np.stack([f[f"orbits/sc_position_{i}"][:] for i in (1, 2, 3)], axis=1)
                vel = np.stack([f[f"orbits/sc_velocity_{i}"][:] for i in (1, 2, 3)], axis=1)
                so = f["orbits/sampling"].attrs
                sc_t0, sc_dt, sc_n = float(so["t0"]), float(so["dt"]), int(so["size"])
            if self.frame != "icrs":
                raise ValueError("the module's orbits are ICRS")
            self.x_base, self.v_base = pos, vel
            self.sc_t_base = sc_t0 + np.arange(sc_n) * sc_dt
            self.size_base, self.dt_base = sc_n, sc_dt
            self.ltt_dt, self.sc_dt = dt, sc_dt
            self.ltt_t0, self.sc_t0 = float(self.ltt_t[0]), sc_t0

    kwargs = {} if armlength is None else {"armlength": armlength}
    orbit = _SpanOrbits(brick, force_backend=force_backend, frame="icrs", **kwargs)
    orbit._ensure_configured()  # copies made by the responses are then shallow
    return orbit


def _mbh_start(source, lead):
    """2PN estimate of the start frequency and a phentax length cap, both for the given lead."""
    m1, m2 = source.theta[0], source.theta[1]
    tau = source.t_event - source.t0 + lead
    return _frequency_of_chirp_time(tau, m1, m2), 1.25 * tau + DAY


def verified_mbh_lead(source, sampling_dt, **overrides):
    """Choose one pre-window start for the catalogue and scan cadences using actual mode times.

    Only the intrinsic modes are needed here. Load the orbit table for the accepted lead after
    this check. Explicit start frequencies (the onset controls) bypass it.
    """
    lead = 3 * DAY
    params = [np.atleast_1d(float(v)) for v in source.theta]
    cadences = dict.fromkeys((source.dt, source.dt if sampling_dt is None else sampling_dt))
    for _ in range(4):
        latest = -np.inf
        for dt in cadences:
            wf = mbh_waveform(source, None, sampling_dt=dt, lead=lead, **overrides)
            times = wf.get_amp_phase(*params)[0]
            onset = source.t_event - source.t0 + float(times[0, 0])
            if not np.isfinite(onset):
                raise ValueError(f"Nonfinite MBHB onset at dt={dt:g} s")
            # Allow the ramp and margins for detector arrival and delayed response.
            latest = max(latest, onset + wf.onset_taper_time + 2 * wf.tdi_buffer_time)
        if latest <= 0:
            return lead
        lead += latest + 3 * DAY
    raise ValueError(f"Cannot place MBHB onset before the data (short by {latest:g} s)")


def _template_grid(source, sampling_dt, *, force_backend="cpu"):
    """``TDSettings`` of the window at ``sampling_dt`` (``None``: the data's spacing)."""
    from lisatools.domains import TDSettings

    dt = source.dt if sampling_dt is None else float(sampling_dt)
    num = int(round(source.num * source.dt / dt))
    if not np.isclose(num * dt, source.num * source.dt):
        raise ValueError(f"sampling_dt {dt} does not divide the window")
    return TDSettings(num, dt, t0=source.t0, force_backend=force_backend)


def mbh_waveform(
    source, orbit, *, start_freq=None, stft_dt=DAY, lead=3 * DAY, sampling_dt=None,
    force_backend="cpu", **overrides
):
    """``PhenomTHMTDIOnFlyWaveform`` on the window of ``source`` (an MBHB).

    ``start_freq=None``: estimate the frequency from a 2PN chirp time with the given lead
    and a phentax cap ``Tobs`` 25 % + 1 d longer. The validation harness supplies the lead
    measured with :func:`verified_mbh_lead`.
    Else ``Tobs`` defaults to the window length (the harness's ``--tobs-days`` default). STFT
    segments of ``stft_dt``, band 1e-5 to 0.1 Hz, XYZ TDI-2, mojito orbits, ``waveform_t0 = REF``,
    phentax options :data:`MBH_PHENTAX`; ``sampling_dt`` as in :func:`emri_waveform` (template
    side only). Pass the same ``force_backend`` to :func:`orbits` for a CUDA waveform and
    its TD grid. ``overrides`` go to the constructor (e.g. ``Tobs``, ``waveform_kwargs``,
    ``node_grid``). Call it with ``source.theta`` (one-element arrays for one row).
    """
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    if source.kind != "mbh":
        raise ValueError("mbh_waveform needs an MBHB source")
    if start_freq is None:
        start_freq, tobs = _mbh_start(source, lead)
    else:
        tobs = source.num * source.dt
    td = _template_grid(source, sampling_dt, force_backend=force_backend)
    kw = dict(
        waveform_kwargs=dict(MBH_PHENTAX),
        Tobs=tobs,
        start_freq=start_freq,
        use_reference_time=True,
        waveform_t0=source.ref_epoch,
        data_td_settings=td,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / td.dt,
        orbits=orbit,
        stft_dt=stft_dt,
        freq_min=1e-5,
        freq_max=0.1,
        force_backend=force_backend,
        merger_response="onfly",
        response_epoch=None,
    )
    kw.update(overrides)
    return PhenomTHMTDIOnFlyWaveform(**kw)


def emri_waveform(source, orbit, *, stft_dt=21600.0, sampling_dt=None, **overrides):
    """``EMRISparseSTFTWaveform`` on the window of ``source`` (an EMRI), as the guide's example:
    FEW ``FastKerrEccentricEquatorialFlux`` with ``EMRI_INSPIRAL_KWARGS`` / ``EMRI_SUM_KWARGS``,
    ``cubic_tol=-1`` (every segment from the exact series), ``fallback_via_polarizations``,
    Tukey 0.5, 1e-4 to 3e-2 Hz, XYZ TDI-2, mojito orbits, ``waveform_t0 = REF`` (the window must
    start ``buffer_time``, 10000 s by default, after REF: see the module docstring).

    ``sampling_dt``: grid spacing of the template (``None``: the data's 2.5 s); another value
    builds the template on the window resampled at that spacing (template side only: the data are
    not decimated). Call with ``*source.theta, mode_selection_threshold=EMRI_MODE_THRESHOLD``.
    """
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
    from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

    if source.kind != "emri":
        raise ValueError("emri_waveform needs an EMRI source")
    td = _template_grid(source, sampling_dt)
    few = dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS))
    kw = dict(
        orbits=orbit,
        force_backend="cpu",
        waveform_kwargs=few,
        waveform_class="FastKerrEccentricEquatorialFlux",
        waveform_t0=source.ref_epoch,
        data_td_settings=td,
        sampling_frequency=1.0 / td.dt,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        tukey_alpha=0.5,
        stft_dt=stft_dt,
        freq_min=1e-4,
        freq_max=3e-2,
        cubic_tol=-1.0,
        fallback_via_polarizations=True,
        linear_envelope=False,  # as recorded: the waveform's default before the signed moment
    )
    kw.update(overrides)
    lead, buffer = source.t0 - source.ref_epoch, kw.get("buffer_time", 10000.0)
    if lead < buffer:
        raise ValueError(
            f"the window starts {lead:.1f} s after REF and the response computes nothing in the "
            f"first buffer_time = {buffer} s after it: start the window later"
        )
    return EMRISparseSTFTWaveform(**kw)
