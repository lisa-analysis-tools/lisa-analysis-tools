"""EMRI: the direct-to-WDM template against the production template.

Installed port of ``scripts/emri/emri_speed_durations.sh`` and the scripts it
drives, ``emri_direct_stage_timing.py`` (speed) and
``emri_direct_sparse_check.py`` (accuracy), with the helpers of
``emri_batch_speed.py`` (source loader, batch rows) and the shared run box /
brick helpers of :mod:`..harness`. Per duration (``Nt = days * 24`` one-hour
layers, ``Nf = 3600 / dt``):

**speed** -- for every mode threshold in ``thresh``: the production template
(``get_emri_response_wrapper``: FEW + ResponseWrapper, Lagrange order 40,
special frame, sliced onto the data grid, dense TD->WDM transform; the mean of
``reps`` calls) and, for every response grid x lookup (``sparse``/``pixels`` x
``kernel``/``python``), the direct template (``EMRIDirectWDM``, dense
response): one template (mean of ``reps``) with its device-synced stage split,
then ``EMRIDirectWDM.batch`` over ``rows`` parameter rows at every rows-per-call
in ``chunks`` (built on the fit's active band ``band_hz``), with the CuPy pool
footprint. Each template is also scored on the fit's run box (optimal SNR, the
noise-weighted mismatch to production) and, when the source's mojito L1 brick
is used, against its source-only stream (``data``).

**accuracy** -- the sparse response grid (integrator knots + a ``sparse_dt``
cap, exact dense-output carrier at the pixels) against the pixel grid (one
response sample per pixel) against production: flat per-channel mismatch over
the interior, the noise-weighted mismatch to production, SNRs, the data score,
single and batched ms per template, the response points; a compact waveform
comparison (production vs sparse) per threshold.

Record keys (``metrics``): speed ``ms_per_template production_ms speedup
gpu_pool_gb stages_ms{stage: ms per template} snr_direct snr_production
mm_vs_production data_direct{mm,logL,snr_ratio,snr} data_production modes
n_response lookup_effective``; accuracy ``snr_production production_vs_data
<grid>_{single_ms,n_response,mm_vs_prod,snr,mm_vs_production,vs_data,
batch_ms_per_template,batch_n_response} mm_sparse_vs_pixels`` for grid in
pixels, sparse. ``params`` carry ``src days dt nf nt thr grid chunk rows band
brick tobs_s foreground noise data_snr``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .._metrics import flat_mismatch, host
from ..config import SourceConfig, knob
from .base import SourceBench, _check, _headline

__all__ = ["EMRIConfig", "EMRIBench", "FIXED_PARAMS", "load_catalogue_params", "batch_rows"]

LAYER_DT = 3600.0
REF = 97729089.327664          # MOJITO_REFERENCE_TIME: the production wrapper's t_start
#: a plausible plunging EMRI (FEW order, special frame) for runs with no catalogue at hand
FIXED_PARAMS = [1e6, 10.0, 0.9, 10.0, 0.3, 1.0, 1.0, 1.0, 2.0, 0.8, 0.5, 0.1, 0.0, 0.2]
CATALOG_NAME = "emri_cat_mojito_lite_processed_MT.hdf5"

#: (owner path, attribute, label) of the stages timed in one direct template, in print order
_STAGES = (
    ("WD.EMRIDirectWDM", "_mode_list", "1 mode list (FEW call #1 + handoff check)"),
    ("GEN", "__call__", "  FEW generator calls (both)"),
    ("EF.EMRITDIonFly", "__call__", "2 TOF total (FEW call #2 + feed + response)"),
    ("EF.EMRITDIonFly", "mode_amp_phase", "  TOF feed: mode amp/phase"),
    ("EF.EMRITDIonFly", "run_response", "  TOF run_response (input splines + kernel + output)"),
    ("WD.EMRIDirectWDM", "_dense_response", "  DENSE response (kernel + output splines)"),
    ("TF.TDTDIonTheFly", "__init__", "  TOF input splines"),
    ("TF.TDTDIonTheFly", "__call__", "  TOF response kernel + output splines"),
    ("WD.EMRIDirectWDM", "_handoff_may_trip", "  handoff bound (3 fundamentals)"),
    ("WD", "harmonic_tracks_from_holder", "3 harmonic tracks"),
    ("WD", "tracer_from_tof_output", "4 tracer (output spline evals)"),
    ("WD", "accumulate_harmonic_batch", "5 lookup + scatter-add"),
    ("TABLE", "get_wdm_coeffs", "  table get_wdm_coeffs"),
    ("WD", "lookup_sum_kernel", "  FUSED lookup-sum kernel"),
    ("WH", "wdm_chunk_of_td", "6 plunge chunks"),
)


@dataclass
class EMRIConfig(SourceConfig):
    """EMRI direct-to-WDM vs production (emri_speed_durations.sh)."""

    PRESETS = {
        "laptop": dict(dt=20.0, days=(16.0,), thresh=(1e-3,), chunks=(1, 2), rows=4, acc_rows=2,
                       orbits="equal-arm", data=False, reps=1, edge=8,
                       table="wdm_lookup_emri_cx_NF180_DT20_TL32_fd8x0p01_nld2.h5"),
    }

    src: int = knob(1, "catalogue row of the EMRI", type="int")
    dt: float = knob(2.5, "sample spacing [s] (Nf = 3600 / dt; the table must match)",
                     type="float")
    thresh: tuple = knob((1e-3, 1e-5), "FEW mode-selection thresholds", type="float", seq=True)
    table: str = knob("wdm_lookup_emri_cx_NF1440_DT2p5_TL32_fd8x0p01_nld2.h5",
                      "WDM lookup table (its Nf / dt must match the grid)")
    catalog: str = knob("", "EMRI catalogue h5 ('' = <mojito root>/catalogues/"
                            f"{CATALOG_NAME}; 'fixed' = a built-in source, no files)")
    l1_dir: str = knob("", "directory of EMRI L1 bricks (the only place searched when set)")
    orbits: str = knob("auto", "auto (the source's L1 brick when found, else equal-arm), l1 "
                               "(the brick or fail), equal-arm (no data comparison)",
                       choices=("auto", "l1", "equal-arm"))
    start_offset_s: float = knob(5e4, "window start after the brick / reference start [s] "
                                      "(START_OFFSET_S)", type="float")
    grids: tuple = knob(("sparse", "pixels"), "dense-response grids", seq=True,
                        choices=("sparse", "pixels"))
    lookups: tuple = knob(("kernel", "python"), "lookup paths (kernel falls back to python, "
                                                "warned, without the compiled sum)", seq=True,
                          choices=("kernel", "python"))
    chunks: tuple = knob((1, 2, 4, 8, 16, 32), "rows per response call in the batch sweep",
                         type="int", seq=True)
    rows: int = knob(32, "rows of the batch sweep (0: single templates only)", type="int")
    band_hz: tuple = knob((2.5e-4, 2.5e-2), "f_lo,f_hi [Hz]: batch output on these layers only "
                                            "('' = all layers)", type="float", seq=True)
    edge: int = knob(60, "pixels cropped at each grid end for the run box (EDGE_CROP_WAVELETS)",
                     type="int")
    min_freq: float = knob(2.5e-4, "run box low edge [Hz]", type="float")
    max_freq: float = knob(2.5e-2, "run box high edge [Hz]", type="float")
    foreground: bool = knob(True, "add the fitted tanh galactic foreground at the window's Tobs "
                                  "to the run-box sensitivity", type="bool")
    data: bool = knob(True, "score the templates against the source's mojito L1 stream when its "
                            "brick is used", type="bool")
    acc_rows: int = knob(16, "templates timed in the accuracy step's batch", type="int")
    acc_edge: int = knob(20, "layers cropped at each end for the flat mismatch", type="int")
    sparse_dt: float = knob(43200.0, "sparse response grid spacing cap [s]", type="float")
    response: str = knob("dense", "TDI-on-the-fly response of the speed step (spline: legacy)",
                         choices=("dense", "spline"))
    mode_batch: int = knob(64, "harmonics per response batch (legacy)", type="int")
    # ---- checks (the EMRI session's gates)
    mm_prod_tol: float = knob(1e-4, "noise-weighted mismatch to production (foreground-weighted "
                                    "run box; EMRI session 10-02, dev 1d1f47e7)", type="float")
    dlogl_est_tol: float = knob(0.1, "mm_vs_production x snr_production^2 (the expected |dlogL|)",
                                type="float")
    snr_ratio_tol: float = knob(1e-4, "|SNR direct / production - 1|", type="float")
    mm_grid_tol: float = knob(1e-10, "flat mismatch sparse vs pixels", type="float")
    min_speedup: float = knob(1.0, "gate: the default path's (first grid / first lookup) "
                                   "speedup over production must exceed this", type="float")
    regression_tol: float = knob(0.15, "baseline comparison: relative ms-per-template change "
                                       "counted as a regression / improvement", type="float")


def _dlogl_est(mm, snr):
    """``mm * snr^2``: the expected |dlogL| of a template difference (None if not measured)."""
    if mm is None or snr is None:
        return None
    return float(mm) * float(snr) ** 2


def _catalog_path(cfg: EMRIConfig) -> str:
    if cfg.catalog:
        return cfg.catalog
    from ..harness import mojito_root

    root = mojito_root()
    return os.path.join(root or "", "catalogues", CATALOG_NAME)


def load_catalogue_params(catalog: str, src: int) -> list:
    """Catalogue row ``src`` in the FIT's waveform basis (``"fixed"`` = :data:`FIXED_PARAMS`):
    ``emri_catalogue_to_waveform_basis`` -- the special frame, and xI0 from the catalogue's
    InclinationAngle (CD1L EMRIs 0 and 3 are retrograde). As scripts/emri/emri_batch_speed.py
    ``catalogue_params`` (dev 291a57e1)."""
    if catalog == "fixed":
        return list(FIXED_PARAMS)
    import h5py

    from lisatools.sources.emri.waveform import emri_catalogue_to_waveform_basis

    with h5py.File(catalog, "r") as f:
        b = f["Binaries"]
        row = {k: b[k][src] for k in b.keys()}
    return [float(v) for v in emri_catalogue_to_waveform_basis(row)]


def batch_rows(params, n_rows: int, seed: int = 11) -> list:
    """Information-matrix rows (+/- a step per parameter; x0 held), then jittered walker rows."""
    p = np.asarray(params, dtype=float)
    step = np.array([1e-6 * p[0], 1e-6 * p[1], 1e-6, 1e-6, 1e-6, 0.0, 1e-4 * p[6],
                     1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5])
    rows = []
    for i in range(len(p)):
        if step[i] == 0.0:
            continue
        for s in (+1, -1):
            q = p.copy()
            q[i] += s * step[i]
            rows.append(q)
    rng = np.random.default_rng(seed)
    while len(rows) < n_rows:
        rows.append(p + rng.normal(size=p.size) * step * 10)
    return [list(map(float, r)) for r in rows[:n_rows]]


class _Window:
    """One duration's source, orbits, grids, run box and production wrapper (both steps)."""

    def __init__(self, bench: "EMRIBench", nt: int):
        from lisatools.detector import EqualArmlengthOrbits, L1Orbits
        from lisatools.domains import TDSettings, WDMSettings
        from lisatools.globalfit.stock import erebor
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.sources.emri.response import get_emri_response_wrapper

        from ..harness import (RunBox, check_window, find_brick, load_l1_data,
                               window_start)

        c, be = bench.cfg, bench.backend
        self.nf = int(round(LAYER_DT / c.dt))
        self.nt = int(nt)
        self.n = self.nf * self.nt
        self.dt = float(c.dt)
        span = self.n * self.dt
        catalog = _catalog_path(c)
        self.params = load_catalogue_params(catalog, c.src)
        brick = None
        if c.orbits in ("auto", "l1"):
            brick = find_brick("EMRI", c.src, l1_dir=c.l1_dir or None, catalog=catalog)
            if brick is None and c.orbits == "l1":
                raise FileNotFoundError(f"no mojito L1 brick for EMRI source {c.src} "
                                        f"(l1_dir={c.l1_dir!r}, catalog={catalog!r})")
        self.brick = brick
        if brick is None:
            bench.log("orbits: packaged equal-arm (no L1 brick used)")
            self.data_t0 = REF + float(c.start_offset_s)
            self.orbits = EqualArmlengthOrbits(force_backend=be, frame="icrs")
            check_window(self.orbits, self.data_t0, span, "packaged equal-arm")
        else:
            bench.log(f"orbits: L1 brick {brick}")
            t0, dt0, i0 = window_start(brick, c.start_offset_s)
            self.data_t0 = t0 + i0 * dt0
            orb = L1Orbits(brick, force_backend=be, frame="icrs")
            check_window(orb, self.data_t0, span, "L1 brick")
            if be == "cpu":
                # keep the ltt table to [REF - pad, window end + pad] (host memory), as the
                # campaign does; GPU nodes keep the full table
                pad = 1e5
                lo = max(REF - pad, float(orb.sc_t0))
                hi = min(self.data_t0 + span + pad, float(orb._sc_t_base[-1]))
                lt = np.asarray(orb.ltt_t)
                m = (lt >= lo) & (lt <= hi)
                orb.ltt = np.asarray(orb.ltt)[m].copy()
                orb.ltt_t = lt[m].copy()
                orb.ltt_t0 = float(orb.ltt_t[0])
                orb.configure(linear_interp_setup=True)
            self.orbits = orb
        self.box = RunBox(self.nf, self.nt, self.dt, be, edge=c.edge, min_freq=c.min_freq,
                          max_freq=c.max_freq, foreground=c.foreground)
        if c.data and brick is not None:
            d_td = load_l1_data(brick, self.dt, self.n, c.start_offset_s, log=bench.log)
            if d_td is not None:
                self.box.set_data(d_td, brick)
                bench.log(f"data: mojito L1 {self.box.brick} (source only, noise-free): data SNR "
                          f"{self.box.data_snr:.3f} ({self.box.describe()})")
        fit = erebor.get_stock("all_sources")
        off = self.data_t0 - REF
        self.oi = int(round(off / self.dt))
        self.tdi = TDIConfig(fit.general.tdi_gen_str, force_backend=be)
        self.wg = get_emri_response_wrapper(
            Tobs=(self.n + self.oi) * self.dt + 4e4, dt=self.dt, t_start=REF,
            t0_shift_to_data=off - self.oi * self.dt, tdi_config=self.tdi,
            tdi_chan=fit.general.tdi_chan, order=fit.emri.response_order, force_backend=be,
            orbits=self.orbits)
        self.gen = self.wg.waveform_gen.waveform_generator
        self.tds = TDSettings(self.n, self.dt, t0=0.0, force_backend=be)
        self.wdm = WDMSettings(self.nf, self.nt, self.dt, force_backend=be)
        self.backend = be

    def prod(self, thr: float):
        """The production template on the full grid (device array)."""
        from lisatools.domains import TDSignal

        h = self.wg(*self.params, mode_selection_threshold=thr)
        xp = self.wdm.xp
        h = (xp.stack([xp.asarray(c) for c in h]) if isinstance(h, (list, tuple))
             else xp.atleast_2d(h))
        return TDSignal(h[:3, self.oi:self.oi + self.n], self.tds).transform(self.wdm).arr

    def base_params(self, cfg: EMRIConfig) -> dict:
        b = self.box
        return dict(src=cfg.src, nf=self.nf, nt=self.nt, dt=self.dt, backend=self.backend,
                    brick=None if self.brick is None else os.path.basename(self.brick),
                    tobs_s=b.tobs, foreground=b.foreground, noise=b.describe(),
                    data_snr=b.data_snr, snr_edge=cfg.edge)


class EMRIBench(SourceBench):
    name = "emri"
    title = "EMRI direct-to-WDM template"
    Config = EMRIConfig
    replaces = ("scripts/emri/emri_speed_durations.sh",
                "scripts/emri/emri_direct_stage_timing.py",
                "scripts/emri/emri_direct_sparse_check.py")
    description = (
        "<p><b>New:</b> <code>EMRIDirectWDM</code> (dense TDI-on-the-fly response on the sparse "
        "or pixel grid, fused C++/CUDA lookup-sum kernel or the Python tracer + table + "
        "scatter-add), single templates and batched over rows per response call. "
        "<b>Baseline:</b> production &mdash; FEW + <code>ResponseWrapper</code> (Lagrange order "
        "40, special frame) + the dense TD&rarr;WDM transform. <b>Accuracy:</b> noise-weighted "
        "mismatch and SNR ratio to production on the fit&rsquo;s run box, sparse vs pixel grid; "
        "the mojito data score is information (it carries the mode-truncation floor).</p>")

    def __init__(self, ctx, cfg):
        super().__init__(ctx, cfg)
        if not os.path.isfile(cfg.table):
            raise FileNotFoundError(f"EMRI lookup table {cfg.table!r} not found (--emri-table)")
        self._cache_table = None
        self._cache_window = None          # (nt, _Window)

    def _table(self):
        from lisatools.domains import WDMLookupTable

        if self._cache_table is None:
            self._cache_table = WDMLookupTable.from_file(self.cfg.table,
                                                         force_backend=self.backend)
        return self._cache_table

    def _window(self, nt: int) -> _Window:
        if self._cache_window is None or self._cache_window[0] != nt:
            self._cache_window = None
            import gc

            gc.collect()
            self._cache_window = (nt, _Window(self, nt))
        return self._cache_window[1]

    def _band(self, w: _Window):
        if not self.cfg.band_hz:
            return None
        f_lo, f_hi = (float(v) for v in self.cfg.band_hz[:2])
        df = float(w.wdm.layer_df)
        return (max(0, int(np.floor(f_lo / df))), min(w.nf, int(np.ceil(f_hi / df)) + 1))

    def _direct(self, w: _Window, grid: str, lookup: str, band=None, response=None,
                sparse_dt=None):
        from lisatools.sources.emri import wdm_direct as WD

        c = self.cfg
        kw = dict(orbits=w.orbits, tdi_config=w.tdi, t_start=REF, data_t0=w.data_t0,
                  force_backend=self.backend, response=response or c.response,
                  response_grid=grid)
        if lookup is not None:
            kw["lookup"] = lookup
        if band is not None:
            kw["f_band"] = band
        if sparse_dt is not None:
            kw["sparse_dt"] = sparse_dt
        if response is None:
            kw["mode_batch"] = c.mode_batch
        return WD.EMRIDirectWDM(w.gen, self._table(), w.wdm, **kw)

    def _scored(self, w, full, h_prod):
        """``(snr, mm_vs_production or None, data score or None)`` of one full-grid template."""
        box = w.box
        snr = box.snr(full)
        mm = None if h_prod is None else box.match(full, h_prod)
        data = None if box.d is None else box.score(full)
        return snr, mm, data

    # ---- speed (emri_direct_stage_timing.py) --------------------------------------------
    def speed(self, days: float) -> None:
        from lisatools.response import tdionfly as TF
        from lisatools.sources.emri import emritdionfly as EF
        from lisatools.sources.emri import wdm_direct as WD
        import lisatools.wdm_het as WH

        from .._timing import StageClock

        c, dev = self.cfg, self.device
        nt = int(round(float(days) * 86400.0 / LAYER_DT))
        w = self._window(nt)
        band = self._band(w)
        base = dict(w.base_params(c), days=float(days), response=c.response,
                    band=None if band is None else list(band))
        directs = {}
        for g in c.grids:
            for lk in c.lookups:
                d = self.guarded("speed", days, f"{g}/{lk} build",
                                 lambda g=g, lk=lk: self._direct(w, g, lk, band=band),
                                 params=base)
                if d is not None:
                    directs[f"{g}/{lk}"] = d
        owners = dict(WD=WD, EF=EF, TF=TF, WH=WH, GEN=type(w.gen), TABLE=type(self._table()))
        self.log(f"{days:g} d speed: grid Nf={w.nf} Nt={w.nt} dt={w.dt}; band {band}; "
                 f"{', '.join(directs)}")
        with StageClock(dev.sync) as clock:
            for path, attr, label in _STAGES:
                head, _, tail = path.partition(".")
                owner = owners[head] if not tail else getattr(owners[head], tail)
                if hasattr(owner, attr):
                    clock.wrap(owner, attr, label)
            for thr in c.thresh:
                self.guarded("speed", days, f"thr={thr:g}",
                             lambda thr=thr: self._speed_thr(days, w, thr, directs, clock, base),
                             params=dict(base, thr=thr))

    def _speed_thr(self, days, w, thr, directs, clock, base):
        c, dev = self.cfg, self.device
        h_prod = w.prod(thr)                                             # + warm-up
        snr_p, _, data_p = self._scored(w, h_prod, None)
        self.log(f"{days:g} d thr={thr:g}: production optimal SNR {snr_p:.3f} "
                 f"({w.box.describe()})" + (f"; data mm {data_p['mm']:.3e}" if data_p else ""))
        dev.sync()
        t0 = time.perf_counter()
        for _ in range(self.reps):
            w.prod(thr)
        dev.sync()
        t_prod = (time.perf_counter() - t0) / self.reps
        pool = None
        if dev.gpu:
            import cupy

            pool = cupy.get_default_memory_pool()
        for label, direct in directs.items():
            def single(label=label, direct=direct):
                full = direct(*w.params, mode_selection_threshold=thr).arr   # + warm-up
                snr_d, mm_p, data_d = self._scored(w, full, h_prod)
                del full
                dev.sync()
                clock.clear()
                t0 = time.perf_counter()
                for _ in range(self.reps):
                    direct(*w.params, mode_selection_threshold=thr)
                dev.sync()
                t_dir = (time.perf_counter() - t0) / self.reps
                st = dict(direct.last_stats)
                m = dict(ms_per_template=t_dir * 1e3, production_ms=t_prod * 1e3,
                         speedup=t_prod / t_dir if t_dir > 0 else None,
                         stages_ms=clock.per(self.reps, 1e3), stage_calls=clock.calls(self.reps),
                         snr_direct=snr_d, snr_production=snr_p, mm_vs_production=mm_p,
                         data_direct=data_d, data_production=data_p, modes=st.get("modes"),
                         n_response=st.get("n_fine"), lookup_effective=st.get("lookup"))
                self.emit("speed", days, f"{label} thr={thr:g} single", metrics=m,
                          params=dict(base, thr=thr, grid=label, chunk=0, rows=1))
                self.log(f"{days:g} d thr={thr:g} {label}: direct {t_dir * 1e3:.0f} ms, production "
                         f"{t_prod * 1e3:.0f} ms; SNR {snr_d:.3f}/{snr_p:.3f}; mm vs production "
                         f"{mm_p:.3e}")

            self.guarded("speed", days, f"{label} thr={thr:g} single", single,
                         params=dict(base, thr=thr, grid=label, chunk=0))
            if c.rows <= 0:
                continue
            rows = batch_rows(w.params, max(int(c.rows), max(c.chunks)))
            sink = lambda idx, arr: None                                  # noqa: E731 timing only
            for chunk in c.chunks:
                def batched(label=label, direct=direct, chunk=chunk):
                    direct.batch(rows[:min(2, chunk)], chunk_rows=chunk, consume=sink,
                                 mode_selection_threshold=thr)
                    dev.pool_reset()
                    clock.clear()
                    dev.sync()
                    t0 = time.perf_counter()
                    direct.batch(rows, chunk_rows=chunk, consume=sink, mode_selection_threshold=thr)
                    dev.sync()
                    t_b = time.perf_counter() - t0
                    mem = pool.total_bytes() / 1e9 if pool is not None else None
                    st = dict(direct.last_stats)
                    per = t_b / len(rows)
                    m = dict(ms_per_template=per * 1e3, production_ms=t_prod * 1e3,
                             speedup=t_prod / per if per > 0 else None, gpu_pool_gb=mem,
                             stages_ms=clock.per(len(rows), 1e3), stage_calls=clock.calls(),
                             modes=st.get("modes"), n_response=st.get("n_response"),
                             lookup_effective=st.get("lookup"), batch_stats=st)
                    self.emit("speed", days, f"{label} thr={thr:g} {chunk}/call", metrics=m,
                              params=dict(base, thr=thr, grid=label, chunk=int(chunk),
                                          rows=len(rows)))
                    self.log(f"{days:g} d thr={thr:g} {label} batch of {len(rows)} ({chunk} per "
                             f"call): {per * 1e3:.0f} ms per template (production "
                             f"{t_prod * 1e3:.0f}); pool {mem if mem is None else round(mem, 2)} GB")

                self.guarded("speed", days, f"{label} thr={thr:g} {chunk}/call", batched,
                             params=dict(base, thr=thr, grid=label, chunk=int(chunk)))

    # ---- accuracy (emri_direct_sparse_check.py) -------------------------------------------
    def accuracy(self, days: float) -> None:
        from .._metrics import waveform_summary

        c, dev = self.cfg, self.device
        nt = int(round(float(days) * 86400.0 / LAYER_DT))
        nt += nt % 2
        w = self._window(nt)
        base = dict(w.base_params(c), days=float(days), sparse_dt=c.sparse_dt)
        gens = {g: self._direct(w, g, None, response="dense", sparse_dt=c.sparse_dt)
                for g in ("pixels", "sparse")}
        act = slice(int(c.acc_edge), nt - int(c.acc_edge))
        rows = batch_rows(w.params, int(c.acc_rows))
        for thr in c.thresh:
            def one(thr=thr):
                h_prod = host(w.prod(thr))
                rec = dict(snr_production=w.box.snr(h_prod))
                if w.box.d is not None:
                    rec["production_vs_data"] = w.box.score(h_prod)
                tmpl = {}
                for g, d in gens.items():
                    d(*w.params, mode_selection_threshold=thr)                # warm-up
                    dev.sync()
                    t0 = time.perf_counter()
                    tmpl[g] = host(d(*w.params, mode_selection_threshold=thr).arr)
                    dev.sync()
                    rec[f"{g}_single_ms"] = 1e3 * (time.perf_counter() - t0)
                    rec[f"{g}_n_response"] = int(d.n_fine)
                    rec[f"{g}_mm_vs_prod"] = flat_mismatch(tmpl[g], h_prod, act)
                    rec[f"{g}_snr"] = w.box.snr(tmpl[g])
                    rec[f"{g}_mm_vs_production"] = w.box.match(tmpl[g], h_prod)
                    if w.box.d is not None:
                        rec[f"{g}_vs_data"] = w.box.score(tmpl[g])
                    dev.sync()
                    t0 = time.perf_counter()
                    d.batch(rows, chunk_rows=len(rows), mode_selection_threshold=thr)
                    dev.sync()
                    rec[f"{g}_batch_ms_per_template"] = 1e3 * (time.perf_counter() - t0) / len(rows)
                    rec[f"{g}_batch_n_response"] = int(d.last_stats.get("n_response", -1))
                rec["mm_sparse_vs_pixels"] = flat_mismatch(tmpl["sparse"], tmpl["pixels"], act)
                self.emit("accuracy", days, f"thr={thr:g}", metrics=rec,
                          params=dict(base, thr=thr, rows=len(rows)))
                self.save_waveform(days, f"thr{thr:g}_sparse", waveform_summary(
                    h_prod[..., act], tmpl["sparse"][..., act], float(w.wdm.layer_df),
                    float(w.wdm.layer_dt), t0=act.start * float(w.wdm.layer_dt),
                    names=("production", "direct sparse")))
                self.log(f"{days:g} d thr={thr:g}: response points pixels {rec['pixels_n_response']}"
                         f" -> sparse {rec['sparse_n_response']}; mm sparse vs pixels "
                         + "/".join(f"{x:.1e}" for x in rec["mm_sparse_vs_pixels"])
                         + f"; noise-weighted mm vs production pixels "
                           f"{rec['pixels_mm_vs_production']:.2e}, sparse "
                           f"{rec['sparse_mm_vs_production']:.2e}")

            self.guarded("accuracy", days, f"thr={thr:g}", one, params=dict(base, thr=thr))

    # ---- import (emri_speed_durations.sh outputs) -----------------------------------------
    @classmethod
    def ingest(cls, path: str) -> list:
        """Records from an ``emri_speed_durations.sh`` output directory: ``stages.jsonl`` (one
        line per threshold x grid/lookup x rows per call; chunk 0 = a single template) and the
        accuracy step's JSON lines, printed into ``accuracy_<days>d.log`` (one per threshold)."""
        import glob
        import json

        from ..records import make_record

        def jlines(fp, only_json_prefix=False):
            out = []
            with open(fp) as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln or (only_json_prefix and not ln.startswith("{")):
                        continue
                    try:
                        out.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue
            return out

        keys_p = ("src", "days", "dt", "nf", "nt", "backend", "response", "band", "brick",
                  "tobs_s", "foreground", "noise", "data_snr", "thr", "grid", "chunk", "rows",
                  "snr_edge")
        recs = []
        fp = os.path.join(path, "stages.jsonl")
        for d in (jlines(fp) if os.path.isfile(fp) else []):
            p = {k: d.get(k) for k in keys_p}
            m = {k: v for k, v in d.items() if k not in keys_p}
            if m.get("ms_per_template") and m.get("production_ms"):
                m["speedup"] = m["production_ms"] / m["ms_per_template"]
            ch = "single" if not d.get("chunk") else f"{d['chunk']}/call"
            recs.append(make_record("emri", "speed", float(d["days"]),
                                    f"{d['grid']} thr={float(d['thr']):g} {ch}", metrics=m,
                                    params=p))
        keys_a = ("src", "days", "dt", "thr", "backend", "snr_edge", "brick", "tobs_s",
                  "foreground", "noise", "data_snr")
        for fp in sorted(glob.glob(os.path.join(path, "accuracy_*d.log"))):
            for d in jlines(fp, only_json_prefix=True):
                if "mm_sparse_vs_pixels" not in d:
                    continue
                p = {k: d.get(k) for k in keys_a}
                m = {k: v for k, v in d.items() if k not in keys_a}
                recs.append(make_record("emri", "accuracy", float(d["days"]),
                                        f"thr={float(d['thr']):g}", metrics=m, params=p))
        return recs

    @classmethod
    def ingest_console(cls, path: str) -> list:
        """Records from the console of ``emri_speed_durations.sh``: per duration and threshold
        the ``[summary]`` table (ms per template, rounded, every grid/lookup x rows per call),
        its optimal-SNR / mm-vs-production / mojito-data lines, and the accuracy step's
        ``[sparse]`` lines. No stage split (the console does not print it per call)."""
        import re

        from ..records import make_record

        num = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)"
        recs = []
        days = brick = rows = None
        block = None
        acc = {}

        def f(x):
            return float(x)

        def flush_acc():
            for (d, thr), m in sorted(acc.items()):
                p = dict(src=None, days=d, thr=thr, brick=brick, from_console=True)
                recs.append(make_record("emri", "accuracy", d, f"thr={thr:g}", metrics=m,
                                        params=p))
            acc.clear()

        with open(path, errors="replace") as fh:
            lines = [ln.rstrip("\n") for ln in fh]
        i = 0
        while i < len(lines):
            ln = lines[i]
            mt = re.match(r"\[durations\] (\d+) d: .*over (\d+) rows", ln)
            if mt:
                days, rows = float(mt.group(1)), int(mt.group(2))
            mt = re.match(r"\[speed\] orbits: L1 brick (\S+)", ln)
            if mt:
                brick = os.path.basename(mt.group(1))
            mt = re.match(rf"\[summary\] (\d+) d thr=({num}): ms per template \(production ({num})\)",
                          ln)
            if mt:
                d, thr, prod = float(mt.group(1)), f(mt.group(2)), f(mt.group(3))
                head = lines[i + 1].split()[1:]
                cols = [0 if c == "single" else int(c.split("/")[0]) for c in head]
                table, j = {}, i + 2
                while j < len(lines) and lines[j].startswith("  ") and not lines[j].strip(
                        ).startswith(("optimal", "vs mojito")):
                    parts = lines[j].split()
                    table[parts[0]] = [f(v) for v in parts[1:]]
                    j += 1
                snr_p, per, noise, dat = None, {}, None, {}
                while j < len(lines) and lines[j].startswith("  "):
                    t = lines[j].strip()
                    if t.startswith("optimal SNR"):
                        mn = re.match(rf"optimal SNR \((.*)\): production ({num});(.*)", t)
                        if mn:
                            noise, snr_p = mn.group(1), f(mn.group(2))
                            for g, sv, rt, mmv in re.findall(
                                    rf"(\S+) ({num}) \(ratio ({num}), mm vs production ({num})\)",
                                    mn.group(3)):
                                per[g] = (f(sv), f(mmv), f(rt))
                    elif t.startswith("vs mojito data"):
                        for g, a, b, c in re.findall(
                                rf"(\S+) mm ({num}) logL ({num}) SNR ratio ({num})", t):
                            dat[g] = dict(mm=f(a), logL=f(b), snr_ratio=f(c))
                    j += 1
                for g, vals in table.items():
                    for ch, ms in zip(cols, vals):
                        if ms != ms:
                            continue
                        m = dict(ms_per_template=ms, production_ms=prod,
                                 speedup=prod / ms if ms > 0 else None)
                        if ch == 0:
                            sv, mmv, rt = per.get(g, (None, None, None))
                            # the printed ratio carries 7 digits, the SNRs 3 decimals
                            if rt is not None and snr_p is not None:
                                sv = snr_p * rt
                            m.update(snr_direct=sv, snr_production=snr_p, mm_vs_production=mmv,
                                     data_direct=dat.get(g), data_production=dat.get("production"))
                        recs.append(make_record(
                            "emri", "speed", d,
                            f"{g} thr={thr:g} {'single' if ch == 0 else f'{ch}/call'}",
                            metrics=m, params=dict(days=d, thr=thr, grid=g, chunk=ch,
                                                   rows=1 if ch == 0 else rows, brick=brick,
                                                   noise=noise, from_console=True)))
                i = j
                continue
            mt = re.match(rf"\[sparse\] thr=({num}) (.*)", ln)
            if mt and days is not None:
                thr, t = f(mt.group(1)), mt.group(2)
                m = acc.setdefault((days, thr), {})
                m3 = rf"({num})/({num})/({num})"
                mr = re.match(rf"response points pixels (\d+) -> sparse (\d+) \(batch (\d+)\); "
                              rf"mm sparse vs pixels {m3}; vs production: pixels {m3}, sparse {m3}",
                              t)
                if mr:
                    g = [f(x) for x in mr.groups()]
                    m.update(pixels_n_response=int(g[0]), sparse_n_response=int(g[1]),
                             sparse_batch_n_response=int(g[2]), mm_sparse_vs_pixels=g[3:6],
                             pixels_mm_vs_prod=g[6:9], sparse_mm_vs_prod=g[9:12])
                mr = re.match(rf"ms/template single: pixels ({num}), sparse ({num}) \| batch of "
                              rf"(\d+): pixels ({num}), sparse ({num})", t)
                if mr:
                    g = [f(x) for x in mr.groups()]
                    m.update(pixels_single_ms=g[0], sparse_single_ms=g[1],
                             pixels_batch_ms_per_template=g[3], sparse_batch_ms_per_template=g[4])
                mr = re.match(rf"optimal SNR \(.*\): production ({num}), pixels ({num}), sparse "
                              rf"({num}); noise-weighted mm vs production: pixels ({num}), sparse "
                              rf"({num})", t)
                if mr:
                    g = [f(x) for x in mr.groups()]
                    m.update(snr_production=g[0], pixels_snr=g[1], sparse_snr=g[2],
                             pixels_mm_vs_production=g[3], sparse_mm_vs_production=g[4])
                if t.startswith("vs mojito data"):
                    for g, a, b, c in re.findall(
                            rf"(\w+) mm ({num}) logL ({num}) SNR ratio ({num})", t):
                        key = "production_vs_data" if g == "production" else f"{g}_vs_data"
                        m[key] = dict(mm=f(a), logL=f(b), snr_ratio=f(c))
            i += 1
        flush_acc()
        # an accuracy record needs its core numbers; a partial one (cut-off log) is dropped
        return [r for r in recs if r["step"] != "accuracy"
                or "mm_sparse_vs_pixels" in r["metrics"]]

    # ---- report ----------------------------------------------------------------------
    @classmethod
    def checks(cls, records, cfg):
        out = []
        for days in sorted({r["days"] for r in records if r.get("days") is not None}):
            for r in records:
                if r["days"] != days or r["status"] != "ok":
                    continue
                p, m = r["params"], r["metrics"]
                default = (f"{cfg.grids[0]}/{cfg.lookups[0]}" if cfg.grids and cfg.lookups
                           else None)
                if (r["step"] == "speed" and p.get("grid") == default
                        and m.get("speedup") is not None
                        and (p.get("chunk") or 0) in (0, max(cfg.chunks or (0,)))):
                    ch = "single" if not p.get("chunk") else f"{p['chunk']}/call"
                    # the default path (sparse grid, fused kernel) must beat production
                    out.append(_check("emri", days, f"faster than production ({default} "
                                                    f"thr={p['thr']:g} {ch})",
                                      m["speedup"], cfg.min_speedup, op=">",
                                      note="production ms / direct ms per template"))
                # accuracy carried by a speed record (absent when a run's accuracy was dropped)
                if r["step"] == "speed" and p.get("chunk") == 0 and "mm_vs_production" in m:
                    tag = f"{p['grid']} thr={p['thr']:g}"
                    mmp, snr_p = m.get("mm_vs_production"), m.get("snr_production")
                    out.append(_check("emri", days, f"mm vs production ({tag})", mmp,
                                      cfg.mm_prod_tol, note="noise-weighted, run box"))
                    out.append(_check("emri", days, f"mm vs production x SNR^2 ({tag})",
                                      _dlogl_est(mmp, snr_p), cfg.dlogl_est_tol,
                                      note="the expected |dlogL| of the difference"))
                    if m.get("snr_direct") and m.get("snr_production"):
                        out.append(_check("emri", days, f"|SNR ratio - 1| ({tag})",
                                          abs(m["snr_direct"] / m["snr_production"] - 1.0),
                                          cfg.snr_ratio_tol))
                    if m.get("data_direct"):
                        out.append(_check("emri", days, f"data mm ({tag})",
                                          m["data_direct"].get("mm"), 1.0, gating=False,
                                          note="information: carries the mode truncation"))
                if r["step"] == "accuracy":
                    tag = f"thr={p['thr']:g}"
                    out.append(_check("emri", days, f"flat mm sparse vs pixels ({tag})",
                                      max(m["mm_sparse_vs_pixels"]), cfg.mm_grid_tol,
                                      note="max over X/Y/Z"))
                    for g in ("sparse", "pixels"):
                        mmp = m.get(f"{g}_mm_vs_production")
                        out.append(_check("emri", days, f"mm vs production, {g} ({tag})", mmp,
                                          cfg.mm_prod_tol))
                        out.append(_check("emri", days, f"mm vs production x SNR^2, {g} ({tag})",
                                          _dlogl_est(mmp, m.get("snr_production")),
                                          cfg.dlogl_est_tol, note="the expected |dlogL|"))
        return out

    @classmethod
    def headlines(cls, records, cfg):
        out = []
        days_all = sorted({r["days"] for r in records if r.get("days") is not None})
        for r in records:
            if r["step"] != "speed" or r["status"] != "ok" or "ms_per_template" not in r["metrics"]:
                continue
            p, m = r["params"], r["metrics"]
            ch = "single" if p["chunk"] == 0 else f"{p['chunk']}/call"
            out.append(_headline("emri", r["days"], f"{p['grid']} thr={p['thr']:g} {ch} ms/template",
                                 m["ms_per_template"], " ms", tol=cfg.regression_tol))
            if p["chunk"] == 0 and p["grid"] == (f"{cfg.grids[0]}/{cfg.lookups[0]}"
                                                 if cfg.grids and cfg.lookups else ""):
                out.append(_headline("emri", r["days"], f"production thr={p['thr']:g} ms/template",
                                     m["production_ms"], " ms", tol=cfg.regression_tol))
        if days_all:
            d0 = days_all[0]
            best = [r for r in records if r["step"] == "speed" and r["status"] == "ok"
                    and r["days"] == d0 and r["metrics"].get("speedup")]
            if best:
                b = max(best, key=lambda r: r["metrics"]["speedup"])
                out.append(_headline("emri", d0, f"best speedup vs production ({b['params']['grid']}, "
                                                 f"{b['params']['chunk'] or 'single'})",
                                     b["metrics"]["speedup"], "x", better="higher", kpi=True))
        for r in records:
            if r["step"] == "accuracy" and r["status"] == "ok":
                m = r["metrics"]
                out.append(_headline("emri", r["days"], f"mm vs production sparse thr={r['params']['thr']:g}",
                                     m.get("sparse_mm_vs_production"), "", kind="accuracy",
                                     kpi=bool(days_all) and r["days"] == days_all[0]))
        return out

    @classmethod
    def render(cls, records, cfg, waveforms, checks):
        from .._html import details, esc, fms, fnum, panel, table
        from .._plots import line_figure, stage_bars, waveform_figure

        parts = []
        sp = [r for r in records if r["step"] == "speed" and r["status"] == "ok"
              and "ms_per_template" in r["metrics"]]
        days_all = sorted({r["days"] for r in records if r.get("days") is not None})
        if sp:
            ctx = sp[0]["params"]
            src_txt = "" if ctx.get("src") is None else f"Source {esc(ctx.get('src'))}; "
            parts.append(f"<p class='caption'>{src_txt}orbits "
                         f"{esc(ctx.get('brick') or 'packaged equal-arm')}; run box "
                         f"{esc(ctx.get('noise'))}.</p>")
            # summary: ms per template, grid/lookup x (single, chunks), per (days, thr)
            for d in days_all:
                for thr in sorted({r["params"]["thr"] for r in sp if r["days"] == d}):
                    rs = [r for r in sp if r["days"] == d and r["params"]["thr"] == thr]
                    chunks = sorted({r["params"]["chunk"] for r in rs})
                    grids = list(dict.fromkeys(r["params"]["grid"] for r in rs))
                    prod = rs[0]["metrics"]["production_ms"]
                    rows = []
                    for g in grids:
                        row = [esc(g)]
                        for ch in chunks:
                            hit = [r for r in rs if r["params"]["grid"] == g
                                   and r["params"]["chunk"] == ch]
                            if hit:
                                m = hit[0]["metrics"]
                                eff = m.get("lookup_effective")
                                warn = eff and eff not in g
                                row.append((fnum(m["ms_per_template"], ".3g")
                                            + (" *" if warn else ""), "warn" if warn else ""))
                            else:
                                row.append("&ndash;")
                        single = [r for r in rs if r["params"]["grid"] == g and r["params"]["chunk"] == 0]
                        sm = single[0]["metrics"] if single else {}
                        row += [fnum(sm.get("snr_direct"), ".4g"),
                                fnum(sm.get("mm_vs_production"), ".2e"),
                                fnum((sm.get("data_direct") or {}).get("mm"), ".2e")]
                        rows.append(row)
                    head = (["grid/lookup"] + [("single" if ch == 0 else f"{ch}/call") for ch in chunks]
                            + ["SNR", "mm vs prod", "data mm"])
                    snr_p = rs[0]["metrics"].get("snr_production")
                    parts.append(f"<h3>{d:g} d &middot; thr {thr:g}: ms per template "
                                 f"(production {fnum(prod, '.3g')} ms)</h3>" + panel(table(
                                     head, rows,
                                     caption=f"Production optimal SNR {fnum(snr_p, '.4g')}. "
                                             "single = one template (mean of the reps); n/call = "
                                             "EMRIDirectWDM.batch with n rows per response call, per "
                                             "template. * = the kernel lookup fell back to Python "
                                             "(backend built without wdm_lookup_sum). mm vs prod: "
                                             "noise-weighted on the run box; data mm vs the mojito "
                                             "source-only stream (information).")))
            panels = {}
            for d in days_all:
                for thr in sorted({r["params"]["thr"] for r in sp if r["days"] == d}):
                    ser = {}
                    for r in sp:
                        p = r["params"]
                        if r["days"] == d and p["thr"] == thr and p["chunk"] > 0:
                            ser.setdefault(p["grid"], []).append((p["chunk"],
                                                                  r["metrics"]["ms_per_template"]))
                    if ser:
                        panels[f"{d:g} d, thr {thr:g}"] = ser
            if panels:
                hl = {}
                parts.append(panel(line_figure({}, panels=panels, ncols=3, xlabel="rows per call",
                                               ylabel="ms per template", hlines=hl,
                                               alt="ms per template vs rows per call"),
                                   "Batched direct template cost per template against rows per "
                                   "response call. The production cost is in each table heading."))
            stages = {}
            for r in sp:
                p = r["params"]
                if p["chunk"] == 0 and p["thr"] == cfg.thresh[0]:
                    st = {k: v for k, v in (r["metrics"].get("stages_ms") or {}).items()
                          if k[:1].isdigit()}
                    if st:
                        stages[f"{r['days']:g} d {p['grid']}"] = st
            if stages:
                parts.append(panel(stage_bars(stages, unit="ms per template",
                                              alt="direct template stage split"),
                                   f"Top-level stages of one direct template (thr {cfg.thresh[0]:g}),"
                                   " device-synced; the sub-stages are in the details below."))
            inner = []
            for r in [r for r in sp if r["metrics"].get("stages_ms")]:
                st = r["metrics"].get("stages_ms") or {}
                calls = r["metrics"].get("stage_calls") or {}
                rows = [[esc(k), fnum(v, ".3g"), fnum(calls.get(k), ".3g")] for k, v in st.items()]
                inner.append(details(f"{r['days']:g} d &middot; {esc(r['label'])}",
                                     table(["stage", "ms per template", "calls"], rows)))
            if inner:
                parts.append(details("stage split of every configuration", "".join(inner)))
        acc = [r for r in records if r["step"] == "accuracy" and r["status"] == "ok"]
        if acc:
            rows = []
            for r in sorted(acc, key=lambda r: (r["days"], r["params"]["thr"])):
                m = r["metrics"]
                g = max(m["mm_sparse_vs_pixels"])
                rows.append([fnum(r["days"], "g"), fnum(r["params"]["thr"], "g"),
                             f"{m['pixels_n_response']} &rarr; {m['sparse_n_response']}",
                             ("/".join(f"{x:.1e}" for x in m["mm_sparse_vs_pixels"]),
                              "ok" if g <= cfg.mm_grid_tol else "bad"),
                             ("{:.2e}".format(m["pixels_mm_vs_production"]),
                              "ok" if m["pixels_mm_vs_production"] <= cfg.mm_prod_tol else "bad"),
                             ("{:.2e}".format(m["sparse_mm_vs_production"]),
                              "ok" if m["sparse_mm_vs_production"] <= cfg.mm_prod_tol else "bad"),
                             fnum(m["snr_production"], ".4g"), fnum(m["sparse_snr"], ".4g"),
                             fnum((m.get("sparse_vs_data") or {}).get("mm"), ".2e"),
                             fnum(m["pixels_single_ms"], ".3g"), fnum(m["sparse_single_ms"], ".3g"),
                             fnum(m["sparse_batch_ms_per_template"], ".3g")])
            parts.append("<h3>accuracy: sparse vs pixel response grid vs production</h3>" + panel(
                table(["days", "thr", "response pts", "flat mm sparse/pixels X/Y/Z",
                       "mm vs prod (pixels)", "mm vs prod (sparse)", "SNR prod", "SNR sparse",
                       "data mm (sparse)", "pixels ms", "sparse ms", "sparse batch ms"], rows,
                      caption=f"Flat mismatch over the interior ({cfg.acc_edge} layers cropped), "
                              f"noise-weighted mismatch on the run box. Gates: sparse vs pixels "
                              f"&le; {cfg.mm_grid_tol:g}; vs production &le; {cfg.mm_prod_tol:g} "
                              f"and x SNR<sub>prod</sub><sup>2</sup> &le; {cfg.dlogl_est_tol:g} "
                              f"(the expected |dlogL|).")))
        if waveforms:
            figs = [panel(waveform_figure(wf, f"{wf['days']:g} d {wf['label']}"),
                          f"{wf['days']:g} d: production power per pixel, the direct (sparse) "
                          "template's difference map, and both profiles.")
                    for wf in waveforms]
            parts.append("<h3>waveforms</h3>" + figs[0]
                         + (details(f"the other {len(figs) - 1} comparisons", "".join(figs[1:]))
                            if len(figs) > 1 else ""))
        return "".join(parts)
