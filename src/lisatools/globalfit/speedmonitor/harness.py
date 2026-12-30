"""The source harness helpers: one shared home for the monitor and the per-source scripts.

The EMRI, MBH and SOBBH speed / accuracy harnesses all need the same few
pieces, which used to live as copies in each source's scripts
(scripts/emri/emri_batch_speed.py, scripts/mbh/mbh_harness_noise.py,
mbh_cd1l_campaign.py, mbh_batched_mojito_check.py). They live here now, and the
scripts re-export them:

* :func:`harness_sensitivity` / :func:`noise_record` -- the noise every harness
  weights by: TDI-2 XYZ SciRD v1, plus (``foreground=True``) the fitted tanh
  galactic foreground at the window's ``Tobs = Nf * Nt * dt``
  (``stochastic_params=(Tobs,)`` selects
  :class:`~lisatools.stochastic.FittedHyperbolicTangentGalacticForeground`). It
  weights SNRs, matches and data scores only; it is never a run's fitted PSD.
* :func:`run_box` / :class:`RunBox` -- a fit's run box on one grid (layers ``min_freq..max_freq``,
  ``edge`` pixels cropped at each end): optimal SNR, the noise-weighted match of
  two templates, the score of a template against a source-only data stream.
* :func:`find_brick` -- a source's mojito L1 brick; :func:`window_start`,
  :func:`load_l1_data`, :func:`check_window` -- the window the harnesses place
  on it, its source-only TDI stream, and the guard against windows that run past
  the orbits' light-travel-time table.
* :class:`WindowedL1Orbits` -- ``L1Orbits`` reading the light-travel-time table
  over a slice only (the full-mission table never enters memory).
"""

from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np

__all__ = [
    "DAY",
    "MOJITO_REFERENCE_TIME",
    "PRODUCTION_BUFFER_S",
    "FOREGROUND_MODEL",
    "harness_sensitivity",
    "noise_record",
    "MIN_FREQ",
    "MAX_FREQ",
    "EDGE_CROP_WAVELETS",
    "run_box",
    "RunBox",
    "mojito_root",
    "find_brick",
    "find_bricks",
    "catalogue_next_to",
    "brick_sampling",
    "window_start",
    "load_l1_data",
    "check_window",
    "WindowedL1Orbits",
]

DAY = 86400.0
#: the mojito reference epoch (lisatools.globalfit.recipe.MOJITO_REFERENCE_TIME)
MOJITO_REFERENCE_TIME = 97729089.327664
#: the production EMRI wrapper evaluates the response this far past the window end [s]
PRODUCTION_BUFFER_S = 4e4
FOREGROUND_MODEL = "FittedHyperbolicTangentGalacticForeground"


def _fval(x) -> float:
    x = x.get() if hasattr(x, "get") else x
    return float(np.real(np.asarray(x)))


# ---- noise ---------------------------------------------------------------------------
def _grid_tobs(settings) -> float:
    return float(settings.Nf) * float(settings.Nt) * float(settings.data_dt)


def harness_sensitivity(settings, foreground: bool = True, tobs: Optional[float] = None,
                        model: str = "scirdv1"):
    """``XYZ2SensitivityMatrix`` on ``settings``: the instrument alone, or with the fitted
    galactic foreground at ``tobs`` (default ``Nf * Nt * dt`` of the grid)."""
    from lisatools.sensitivity import XYZ2SensitivityMatrix

    if not foreground:
        return XYZ2SensitivityMatrix(settings, model=model)
    t = _grid_tobs(settings) if tobs is None else float(tobs)
    return XYZ2SensitivityMatrix(settings, model=model, stochastic_params=(t,))


def noise_record(settings, foreground: bool = True, tobs: Optional[float] = None,
                 model: str = "scirdv1") -> dict:
    """The fields a record carries about what weighted its noise-weighted numbers."""
    t = (_grid_tobs(settings) if tobs is None else float(tobs)) if foreground else None
    return dict(noise=f"XYZ2 {model}" + (f" + {FOREGROUND_MODEL}" if foreground else ""),
                foreground=bool(foreground), tobs_s=t,
                foreground_tobs_days=None if t is None else t / DAY)


# ---- the run box ---------------------------------------------------------------------
#: the 6-month launcher's run box: band [Hz] and EDGE_CROP_WAVELETS
MIN_FREQ, MAX_FREQ, EDGE_CROP_WAVELETS = 2.5e-4, 2.5e-2, 60


def run_box(nf: int, nt: int, dt: float, t0: float = 0.0, *, edge: int = EDGE_CROP_WAVELETS,
            min_freq: float = MIN_FREQ, max_freq: float = MAX_FREQ, backend: str = "cpu",
            max_time: Optional[float] = None):
    """The run's WDM grid with its active box: band ``[min_freq, max_freq]``, ``edge`` layers
    cropped at each end of the time axis (the end pulled in to ``max_time`` [s after ``t0``]
    when given, e.g. the orbit tables' end). (scripts/sobbh/_sobbh_testbox.py ``run_box``.)"""
    from lisatools.domains import WDMSettings

    layer_dt = nf * dt
    if 2 * int(edge) >= int(nt):
        raise ValueError(f"edge crop {edge} leaves nothing of Nt = {nt}")
    hi = (nt - edge) * layer_dt
    if max_time is not None:
        hi = min(hi, float(max_time))
    if hi <= (edge + 1) * layer_dt:
        raise ValueError("nothing of the box is left before its end (source out of band early?)")
    return WDMSettings(int(nf), int(nt), float(dt), t0=t0, min_freq=min_freq, max_freq=max_freq,
                       min_time=edge * layer_dt, max_time=hi, force_backend=backend)


class RunBox:
    """A fit's run box on one grid, and what it measures of full-grid WDM templates.

    The box is the layers ``min_freq..max_freq`` with ``edge`` pixels cropped at each
    grid end (the launcher's ``EDGE_CROP_WAVELETS``), weighted by
    :func:`harness_sensitivity`. Templates are full-grid ``(3, Nf, Nt)`` WDM arrays.
    After :meth:`set_data` with a source-only stream, :meth:`score` matches a template
    to it. (Port of ``RunBox`` in scripts/emri/emri_batch_speed.py.)
    """

    def __init__(self, nf: int, nt: int, dt: float, backend: str, edge: int = 60,
                 min_freq: float = 2.5e-4, max_freq: float = 2.5e-2, foreground: bool = True):
        from lisatools.domains import WDMSettings

        layer = nf * dt
        self.nf, self.nt, self.dt = int(nf), int(nt), float(dt)
        self.backend, self.edge = str(backend), int(edge)
        self.f_lo, self.f_hi = float(min_freq), float(max_freq)
        self.tobs = float(nf * nt * dt)
        self.foreground = bool(foreground)
        self.dom = WDMSettings(self.nf, self.nt, self.dt, min_freq=min_freq, max_freq=max_freq,
                               min_time=edge * layer, max_time=(nt - edge) * layer,
                               force_backend=backend)
        self.sens = harness_sensitivity(self.dom, self.foreground, tobs=self.tobs)
        self.d = None
        self.dd = None
        self.brick = None

    def crop(self, arr):
        xp = self.dom.xp
        return xp.ascontiguousarray(xp.asarray(arr)[:, self.dom.active_slice_f,
                                                    self.dom.active_slice_t])

    def ip(self, box) -> float:
        """``<a|a>`` of a box-cropped array."""
        from lisatools.analysiscontainer import AnalysisContainer
        from lisatools.domains import WDMSignal

        return _fval(AnalysisContainer(WDMSignal(box, self.dom), self.sens).inner_product())

    def snr(self, full) -> float:
        return float(np.sqrt(self.ip(self.crop(full))))

    def set_data(self, data_td, brick: str) -> None:
        """A time-domain stream ``(3, Nf * Nt)`` on the window's samples -> WDM, cropped."""
        from lisatools.domains import TDSettings, TDSignal, WDMSettings

        xp = self.dom.xp
        n = self.nf * self.nt
        tds = TDSettings(n, self.dt, t0=0.0, force_backend=self.backend)
        full = TDSignal(xp.asarray(data_td), tds).transform(
            WDMSettings(self.nf, self.nt, self.dt, force_backend=self.backend)).arr
        self.d = self.crop(full)
        self.dd = self.ip(self.d)
        self.brick = os.path.basename(str(brick))

    @property
    def data_snr(self) -> Optional[float]:
        return None if self.dd is None else float(np.sqrt(self.dd))

    def score(self, full) -> dict:
        """Template vs the data: ``mm = 1 - <d|h>/sqrt(<d|d><h|h>)`` (noise weighted, no
        time/phase maximisation), ``logL = -1/2 <d-h|d-h>`` (0 for a perfect template),
        ``snr_ratio = sqrt(<h|h>/<d|d>)`` (the amplitude safeguard), ``snr`` = the optimal
        ``sqrt(<h|h>)``, ``snr_det`` = the detected ``<d|h>/sqrt(<h|h>)`` (EMRI dev c8d51a56)."""
        h = self.crop(full)
        hh = self.ip(h)
        rr = self.ip(self.d - h)
        dh = 0.5 * (self.dd + hh - rr)
        return dict(mm=float(1.0 - dh / np.sqrt(self.dd * hh)), logL=float(-0.5 * rr),
                    snr_ratio=float(np.sqrt(hh / self.dd)), snr=float(np.sqrt(hh)),
                    snr_det=float(dh / np.sqrt(hh)))

    def match(self, full_a, full_b) -> float:
        """Noise-weighted mismatch ``1 - <a|b>/sqrt(<a|a><b|b>)`` of two templates on the box
        (no maximisation): the fast-vs-production ``mm_vs_production``."""
        a, b = self.crop(full_a), self.crop(full_b)
        aa, bb, rr = self.ip(a), self.ip(b), self.ip(a - b)
        return float(1.0 - 0.5 * (aa + bb - rr) / np.sqrt(aa * bb))

    def describe(self) -> str:
        fg = (f"+ fitted tanh galactic foreground at Tobs {self.tobs / DAY:g} d"
              if self.foreground else "no galactic foreground")
        return (f"scirdv1 XYZ {fg}, {self.f_lo * 1e3:g}-{self.f_hi * 1e3:g} mHz, "
                f"{self.edge} px edges cropped")


# ---- mojito bricks ---------------------------------------------------------------------
def mojito_root() -> Optional[str]:
    """The mojito tree (``catalogues/`` + ``data/``): ``MOJITO_LIGHT_PATH`` when set, else
    the global-fit monitor's resolution (``MOJITO_INFO_PATH``, the legacy variables, the
    standard cluster / laptop locations)."""
    p = os.environ.get("MOJITO_LIGHT_PATH")
    if p:
        return os.path.expanduser(p)
    from lisatools.globalfit.monitor import resolve_mojito_path

    return resolve_mojito_path()[0]


def find_brick(source_type: str, source_id: int, l1_dir: Optional[str] = None,
               catalog: Optional[str] = None) -> Optional[str]:
    """The source's mojito L1 brick ``<TYPE>_*_L1_source<id>_*.h5`` (its source-only TDI
    stream and the injection orbits), or ``None``.

    An explicit ``l1_dir`` is the only place searched; otherwise ``<root>/data/<TYPE>/L1``
    (:func:`mojito_root`), then ``MOJITO_DATA_PATH``, ``MOJITO_INFO_PATH`` and the
    catalogue's root (two levels above the catalogue file). Each root is tried flat, then
    recursively; the first sorted match wins. ``source1_`` never matches ``source11_``.
    (The search order of scripts/emri/emri_batch_speed.py ``find_emri_brick``.)
    """
    typ = str(source_type).upper()
    if l1_dir:
        roots = [os.path.expanduser(l1_dir)]
    else:
        root = mojito_root()
        roots = [os.path.join(root, "data", typ, "L1")] if root else []
        roots += [os.path.expanduser(os.environ[k]) for k in ("MOJITO_DATA_PATH",
                                                               "MOJITO_INFO_PATH")
                  if os.environ.get(k)]
        if catalog and catalog != "fixed" and os.path.isfile(catalog):
            roots.append(os.path.dirname(os.path.dirname(os.path.abspath(catalog))))
    pat = f"{typ}_*_L1_source{int(source_id)}_*.h5"
    for r in roots:
        if not os.path.isdir(r):
            continue
        hits = (sorted(glob.glob(os.path.join(r, pat)))
                or sorted(glob.glob(os.path.join(r, "**", pat), recursive=True)))
        if hits:
            return hits[0]
    return None


def find_bricks(source_type: str, l1_dir: Optional[str] = None,
                catalog: Optional[str] = None) -> dict:
    """``{source id: brick}`` of every ``<TYPE>_*_L1_source<id>_*.h5`` brick found, searching
    the roots of :func:`find_brick` in its order (the first root holding an id wins; within a
    root, flat before recursive, sorted)."""
    import re

    typ = str(source_type).upper()
    if l1_dir:
        roots = [os.path.expanduser(l1_dir)]
    else:
        root = mojito_root()
        roots = [os.path.join(root, "data", typ, "L1")] if root else []
        roots += [os.path.expanduser(os.environ[k]) for k in ("MOJITO_DATA_PATH",
                                                               "MOJITO_INFO_PATH")
                  if os.environ.get(k)]
        if catalog and catalog != "fixed" and os.path.isfile(catalog):
            roots.append(os.path.dirname(os.path.dirname(os.path.abspath(catalog))))
    pat = re.compile(rf"^{typ}_.*_L1_source(\d+)_.*\.h5$")
    found = {}
    for r in roots:
        if not os.path.isdir(r):
            continue
        flat = sorted(glob.glob(os.path.join(r, f"{typ}_*_L1_source*_*.h5")))
        deep = sorted(glob.glob(os.path.join(r, "**", f"{typ}_*_L1_source*_*.h5"),
                                recursive=True))
        for path in flat + deep:
            m = pat.match(os.path.basename(path))
            if m:
                found.setdefault(int(m.group(1)), path)
    return found


def catalogue_next_to(brick: str, name: str) -> Optional[str]:
    """``<root>/catalogues/<name>`` of the mojito tree a brick sits in
    (``<root>/data/<TYPE>/L1/<brick>``), or ``None``."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(brick)))))
    path = os.path.join(root, "catalogues", name)
    return path if os.path.isfile(path) else None


def brick_sampling(brick: str) -> tuple:
    """``(t0, dt, size)`` of a brick's tdis stream (metadata only)."""
    from mojito import MojitoL1File

    with MojitoL1File(brick) as f:
        ts = f.tdis.time_sampling
        return float(ts.t0), float(ts.dt), int(ts.size)


def window_start(brick: str, start_offset_s: float = 5e4) -> tuple:
    """``(brick t0, sample spacing, first window sample)``: a harness window starts
    ``start_offset_s`` after the brick's first sample (the production wrapper zeroes a buffer
    at its ends), on a sample."""
    from mojito import MojitoL1File

    ts = MojitoL1File(brick).tdis.time_sampling
    i0 = int(round(float(start_offset_s) / float(ts.dt)))
    return float(ts.t0), float(ts.dt), i0


def load_l1_data(brick: str, dt: float, n: int, start_offset_s: float = 5e4,
                 log=print) -> Optional[np.ndarray]:
    """The brick's source-only, noise-free TDI stream on the window of :func:`window_start`,
    decimated to ``dt``: a host ``(3, n)`` array, or ``None`` when the brick ends before the
    window does. Read through ``MojitoL1File.tdis.xyz_doppler`` (X2, Y2, Z2 / laser frequency),
    the accessor the fit's ``L1DataLoader`` uses."""
    from mojito import MojitoL1File

    t0, dt0, i0 = window_start(brick, start_offset_s)
    deci = int(round(dt / dt0))
    if deci < 1 or abs(deci * dt0 - dt) > 1e-9 * dt:
        raise ValueError(f"grid dt={dt} is not a multiple of the brick's {dt0} s sampling")
    xyz = np.asarray(MojitoL1File(brick).tdis.xyz_doppler[i0:i0 + n * deci])[::deci][:n]
    if xyz.shape[0] < n:
        if log is not None:
            log(f"[data] {os.path.basename(brick)} holds {xyz.shape[0]} of the window's {n} "
                f"samples (dt {dt} s): no data comparison")
        return None
    return np.ascontiguousarray(xyz.T)


def check_window(orbits, data_t0: float, span: float, kind: str,
                 buffer_s: float = PRODUCTION_BUFFER_S) -> None:
    """Refuse (with the numbers) a window whose end plus the production wrapper's buffer runs
    past the orbits' light-travel-time table: the response is undefined there. The packaged
    equal-arm file ends REF + 697.9 d, the 731-day mojito L1 bricks' tables REF + 730.5 d."""
    t_hi = float(np.asarray(orbits.ltt_t)[-1])
    need = float(data_t0) + float(span) + float(buffer_s)
    if need > t_hi:
        ref = MOJITO_REFERENCE_TIME
        raise ValueError(
            f"the {span / DAY:g} d window from REF + {(data_t0 - ref) / DAY:.2f} d (+ the "
            f"{buffer_s:g} s production buffer) ends {(need - t_hi) / DAY:.2f} d after the {kind} "
            f"orbits' light-travel-time table (REF + {(t_hi - ref) / DAY:.2f} d). Shorten the "
            f"window (production convention: 180 / 360 / 720 d) or, for equal-arm, use the "
            f"source's L1 brick.")


def _windowed_l1_orbits_class():
    """Build :class:`WindowedL1Orbits` (it subclasses ``lisatools.detector.L1Orbits``; built on
    first access so importing this module stays light)."""
    from lisatools.detector import L1Orbits, icrs_to_ecliptic

    class WindowedL1Orbits(L1Orbits):
        """``L1Orbits`` reading the light-travel-time table only over ``[ltt_lo, ltt_hi]``.

        Identical to the stock ``_setup`` except that the six ltt datasets are sliced on
        read (same ``(t0, dt)`` lattice, contiguous indices), so the full-mission 25 M x 6
        table (1.2 GB) never enters memory. ``_configure`` still builds the position grid
        over the whole mission; outside the ltt slice its ``np.interp`` clamps the ltt
        (only the unit vectors there are approximate, far from the analysis window).
        (From scripts/mbh/mbh_batched_mojito_check.py.)
        """

        def __init__(self, filename, ltt_lo, ltt_hi, **kwargs):
            # _setup runs inside Orbits.__init__, so the bounds must exist first
            self._ltt_lo, self._ltt_hi = float(ltt_lo), float(ltt_hi)
            super().__init__(filename, **kwargs)

        def _setup(self):
            with self.open() as f:
                ts = f.ltts.time_sampling
                dt, t0, size = float(ts.dt), float(ts.t0), int(ts.size)
                i0 = max(0, int(np.floor((self._ltt_lo - t0) / dt)))
                i1 = min(size, int(np.ceil((self._ltt_hi - t0) / dt)) + 1)
                self.ltt = np.asarray(f.ltts.ltts[i0:i1])
                self.ltt_t = t0 + np.arange(i0, i1) * dt
                pos_icrs = f.orbits.positions[:]
                vel_icrs = f.orbits.velocities[:]
                if self.frame == "ecliptic":
                    self.x_base = icrs_to_ecliptic(pos_icrs)
                    self.v_base = icrs_to_ecliptic(vel_icrs)
                else:
                    self.x_base = pos_icrs
                    self.v_base = vel_icrs
                self.sc_t_base = f.orbits.time_sampling.t()
                self.size_base = self.sc_t_base.shape[0]
                self.dt_base = float(f.orbits.time_sampling.dt)
                self.ltt_dt = ts.dt
                self.sc_dt = f.orbits.time_sampling.dt
                self.ltt_t0 = float(self.ltt_t[0])
                self.sc_t0 = float(self.sc_t_base[0])

    WindowedL1Orbits.__module__ = __name__
    WindowedL1Orbits.__qualname__ = "WindowedL1Orbits"
    return WindowedL1Orbits


def __getattr__(name):
    # WindowedL1Orbits is built on first access (``from ...harness import WindowedL1Orbits``
    # works); cached as a module global afterwards, so pickling finds it by name
    if name == "WindowedL1Orbits":
        cls = _windowed_l1_orbits_class()
        globals()["WindowedL1Orbits"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
