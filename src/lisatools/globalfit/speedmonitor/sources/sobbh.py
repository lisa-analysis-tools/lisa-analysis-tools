"""SOBBH: the direct-to-WDM lookup scorer against the chunked-heterodyne comp.

Installed port of ``scripts/sobbh/sobbh_speed_durations.sh`` and the three
scripts it drives, ``sobbh_lookup_speed_gpu.py`` (speed), ``sobbh_lookup_gate.py``
(accuracy) and ``sobbh_lookup_mojito.py`` (data), with the shared box of
``_sobbh_testbox.py`` (:func:`..harness.run_box`). Per duration (``Nt = days * 24``
one-hour layers); every grid is the run box -- band ``min_freq..max_freq``, ``edge``
layers cropped at each end -- and every SNR / score is weighted by scirdv1 XYZ plus,
with ``foreground``, the fitted tanh galactic foreground at the window's Tobs:

**speed** -- the production grid (``Nf 1440``, ``dt 2.5 s``; ``laptop``: ``Nf 180``,
``dt 20 s``, the same 3600-s layers), synthetic epoch 0.5 yr,
``EqualArmlengthOrbits``, 2nd-generation TDI, one walker slab whose residual is
the lookup fill of two sources. For every rows-per-call in
``rows`` and every lookup in ``lookups``: ``get_ll_wdm`` (cold, then the median
of ``reps`` warm calls) and ``fill_global_wdm``, the response / pn / tracer /
lookup / inner split, the CuPy pool; against the chunked comp (built once per
duration, ``m_band`` scoring / ``fill_band`` fill): its time, the speedup and
``max|dll|`` (a consistency figure, not an accuracy gate). ``response_profile``
records the response's ``MBHTDIONFLY_TIMING`` stage profile.

**accuracy** -- the gate grid (``gate_nf`` x ``gate_dt``: the table depends on
the layer duration only, the dense reference is a ``gate_backend`` transform).
Per catalogue-like source: the lookup template (``direct.dense``, the Python
path, equal to the kernel to 1e-10, so computed once per duration) against the
batched response's own dense TD->WDM transform on the box -- flat per-channel
mismatch ``1 - Re(O)`` (``gate_edge`` further layers trimmed inside the box; 0 by
default, the box already drops the transform's grid ends), norm ratio,
noise-weighted mismatch, dlogL, SNR. Then per lookup the scoring path:
``max |lnL lookup - exact|`` over ``gate_rows`` rows against the exact container
inner products (and the chunked comp's, with ``gate_chunked``).

**data** -- every SOBHB source with a mojito L1 brick (``mojito_sources``; skipped
when none is found unless ``mojito='require'``): the source's own noiseless stream
on a window starting ``start_offset_s`` after the brick start, its catalogue row
through the stock mapping, the brick's orbits; the lookup template (the first of
``lookups``) and the production template (the stock dense TD TDI-on-the-fly wrap)
scored against it (``data_snr``; per template ``snr``, ``data{mm, logL, snr_ratio,
snr, snr_det}``), ``mm_vs_production`` (lookup vs production) and the warm
``get_ll`` time.

Record keys (``metrics``): speed ``look_first_s look_warm_s look_fill_s
look_{template,response,pn,tracer,lookup,inner}_s snr look_pool_{used,total}_gb
ch_first_s ch_warm_s ch_fill_s ch_pool_{used,total}_gb speedup max_abs_dll
median_abs_dll``; accuracy rows (label ``src<i>``) ``snr mm ratio mm_w mm_w_int
dlogL t_tof_dense_s t_lookup_s``; scoring (label ``scoring/<lookup>``)
``lookup_vs_exact_max_abs chunked_vs_exact_max_abs median_abs_exact
lookup_get_ll_s lookup_fill_s chunked_get_ll_s``; data (label ``src<id> mojito``)
``data_snr snr_catalogue lookup{path,snr,data,t_get_ll_ms} production{snr,data,t_s}
mm_vs_production t_read_s stats``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .._metrics import flat_mismatch_ratio, fval, host
from ..config import SourceConfig, knob
from ..records import select
from .base import SourceBench, _check, _headline

__all__ = ["SOBBHConfig", "SOBBHBench", "SOURCES"]

#: (m1, m2, s1, s2, dist[pc], f_low, phi_c, inc, psi, lam, beta): the gate's catalogue-like rows
SOURCES = np.array([
    [36.0, 29.0, 0.1, -0.2, 0.6e9, 4.5e-3, 0.3, 0.8, 1.1, 2.0, 0.4],
    [50.0, 40.0, 0.3, 0.3, 1.0e9, 8.0e-3, 2.2, 2.1, 0.4, 4.4, -0.7],
    [25.0, 20.0, -0.4, 0.0, 0.3e9, 1.2e-2, 4.0, 1.4, 2.5, 0.7, 1.1],
    [60.0, 55.0, 0.1, 0.2, 0.8e9, 1.5e-2, 1.1, 1.2, 0.7, 3.1, 0.2],
    [20.0, 10.0, 0.0, 0.5, 0.5e9, 6.0e-3, 5.5, 0.3, 1.8, 5.9, -1.2],
    [80.0, 75.0, 0.6, 0.6, 2.0e9, 1.8e-2, 0.9, 1.9, 0.1, 1.5, 0.9],
])

_LAYER_DT = 3600.0
#: layers kept clear of a source's band exit (WDM wavelet support + the cut's own leakage)
BAND_EXIT_MARGIN_LAYERS = 8


def band_exit_time(tof, row, t_lo: float, t_hi: float, step: float, f_top: float):
    """Absolute time [s] at which a source (one chunked-basis ``row``) leaves the box: its
    channel-mean frequency reaches ``f_top`` or every channel's amplitude is zero (merged);
    ``None`` if it stays in band over ``[t_lo, t_hi]``. Evaluated every ``step`` seconds on the
    batched response's splines (``tof`` = a ``SOBBHBatchedTOF``). A source chirping out of the
    box -- or merging -- inside the window puts power above the band (and, on a grid whose
    Nyquist sits at the band top, aliases it back in); the box comparisons stop
    :data:`BAND_EXIT_MARGIN_LAYERS` layers before the exit. (scripts/sobbh/_sobbh_testbox.py)"""
    from lisatools.sources.sobbh.wdm_direct import sobbh_tracer

    out = tof.build(np.atleast_2d(np.asarray(row, dtype=float)), t_lo, t_hi)
    lo, hi = out.t_cover
    t = np.arange(lo, hi, float(step))
    amp, _, f, _ = (np.asarray(host(a)) for a in sobbh_tracer(out, t))
    live = amp[0] != 0.0
    fm = np.where(live, f[0], 0.0).sum(axis=0) / np.maximum(live.sum(axis=0), 1)
    gone = (fm >= f_top) | ~live.any(axis=0)
    k = np.flatnonzero(gone)
    return float(t[k[0]]) if k.size else None


@dataclass
class SOBBHConfig(SourceConfig):
    """SOBBH lookup scorer vs the chunked comp (sobbh_speed_durations.sh)."""

    PRESETS = {
        "laptop": dict(laptop=True, days=(256 / 24.0,), rows=(2, 4), reps=1, gate_rows=2,
                       lookups=("auto",), mojito_sources=(0,)),
    }

    table: str = knob(os.environ.get("SOBBH_LOOKUP_TABLE_PATH", ""),
                      "WDM lookup table (any n_ref table with 3600-s layers; the table depends "
                      "on the layer duration only) [env SOBBH_LOOKUP_TABLE_PATH]")
    # ---- speed grid (sobbh_lookup_speed_gpu.py)
    laptop: bool = knob(False, "speed and data grids Nf 180 / dt 20 s (the laptop preset; the "
                               "same 3600-s layers)", type="bool")
    nf: int = knob(1440, "speed grid layers", type="int")
    dt: float = knob(2.5, "speed grid sample spacing [s]", type="float")
    min_freq: float = knob(2.5e-4, "run box band low edge [Hz] (the 6-month launcher's)",
                           type="float")
    max_freq: float = knob(2.5e-2, "run box band high edge [Hz]", type="float")
    edge: int = knob(60, "run box: layers cropped at each end (EDGE_CROP_WAVELETS; every step)",
                     type="int")
    foreground: bool = knob(True, "add the fitted tanh galactic foreground at the window's Tobs "
                                  "to every SNR / score", type="bool")
    rows: tuple = knob((8, 32, 96, 288), "rows per get_ll call (batch sizes)", type="int",
                       seq=True)
    row_batch: int = knob(32, "lookup comp row_batch", type="int")
    eval_dt: float = knob(43200.0, "response evaluation spacing [s]", type="float")
    interp: str = knob("spline", "table interpolation", choices=("spline", "cubic", "linear"))
    lookups: tuple = knob(("kernel", "python"),
                          "lookup paths: kernel (fused C++/CUDA; fails loudly without a rebuilt "
                          "module), python, auto (kernel when the module has it)", seq=True,
                          choices=("kernel", "python", "auto"))
    n_grid: int = knob(2048, "lookup comp n_grid", type="int")
    buffer_time: float = knob(5000.0, "node-grid padding [s]; must exceed 2 * eval_dt",
                              type="float")
    num_m_layers: int = knob(2, "lookup band: layers each side of the carrier", type="int")
    chunked: bool = knob(True, "time the chunked comp head to head (once per duration)",
                         type="bool")
    m_band: int = knob(3, "chunked scoring band half-width", type="int")
    fill_band: int = knob(8, "chunked fill band half-width", type="int")
    nt_sub: int = knob(32, "chunked Nt_sub", type="int")
    n_sparse: int = knob(256, "chunked N_sparse", type="int")
    n_pad: int = knob(4, "chunked n_pad", type="int")
    response_profile: bool = knob(True, "record the response's MBHTDIONFLY_TIMING stage profile",
                                  type="bool")
    # ---- accuracy gate (sobbh_lookup_gate.py)
    gate_rows: int = knob(4, "rows of the scoring check", type="int")
    gate_nf: int = knob(180, "gate grid layers", type="int")
    gate_dt: float = knob(20.0, "gate grid sample spacing [s]", type="float")
    gate_min_freq: float = knob(2.5e-4, "gate box band low edge [Hz]", type="float")
    gate_max_freq: float = knob(2.4e-2, "gate box band high edge [Hz] (the gate grid's Nyquist "
                                        "is 25 mHz)", type="float")
    gate_edge: int = knob(0, "further layers trimmed at each end of the box for the flat "
                             "mismatch (0: the box's own crop)", type="int")
    gate_backend: str = knob("cpu", "backend of the gate (the dense reference is a TD->WDM "
                                    "transform; cpu as the script)")
    gate_chunked: bool = knob(False, "also score the chunked comp in the gate", type="bool")
    # ---- mojito data (sobbh_lookup_mojito.py)
    mojito: str = knob("auto", "the data step: auto (when SOBHB L1 bricks are found), require "
                               "(fail without bricks), off", choices=("auto", "require", "off"))
    mojito_sources: tuple = knob((), "SOBHB ids of the data step (empty: every id with a brick)",
                                 type="int", seq=True)
    l1_dir: str = knob("", "directory of SOBHB L1 bricks (the only place searched when set)")
    catalog: str = knob("", "SOBHB catalogue (empty: <mojito root>/catalogues/ next to the "
                            "bricks)")
    start_offset_s: float = knob(5e4, "data window start after the brick start [s]",
                                 type="float")
    mojito_production: bool = knob(True, "also score the production (dense TD) template",
                                   type="bool")
    # ---- checks
    mm_tol: float = knob(1e-3, "gate: per-channel flat mismatch limit", type="float")
    ratio_tol: float = knob(2e-3, "gate: per-channel |norm ratio - 1| limit", type="float")
    dll_tol: float = knob(0.5, "scoring: max |lnL lookup - exact| (information)", type="float")
    min_speedup: float = knob(1.0, "gate: the kernel lookup's speedup over the chunked comp at the "
                                   "largest rows per call must exceed this", type="float")
    data_dlogl_tol: float = knob(0.1, "data: mismatch to the mojito stream x data_snr^2 (~|logL|), "
                                      "lookup and production alike (SOBBH session 10-02)",
                                 type="float")
    data_mm_prod_tol: float = knob(1e-5, "data: lookup vs production mismatch (unscaled: the "
                                         "lookup's own fidelity)", type="float")


def _nt(days: float) -> int:
    """``days * 24`` one-hour layers."""
    return int(round(float(days) * 86400.0 / _LAYER_DT))


def _box_summary(ref, new, wdm, names) -> dict:
    """:func:`.._metrics.waveform_summary` of two box arrays on absolute layer / time axes."""
    from .._metrics import waveform_summary

    r = np.asarray(host(ref), dtype=float)
    f_off = int(wdm.ind_min_f) if r.shape[1] == int(wdm.Nf_active) else 0
    t_off = int(wdm.ind_min_t) if r.shape[2] == int(wdm.Nt_active) else 0
    return waveform_summary(r, host(new), float(wdm.layer_df), float(wdm.layer_dt),
                            t0=t_off * float(wdm.layer_dt), f_offset=f_off, names=names)


class SOBBHBench(SourceBench):
    name = "sobbh"
    title = "SOBBH lookup scorer"
    Config = SOBBHConfig
    replaces = ("scripts/sobbh/sobbh_speed_durations.sh", "scripts/sobbh/sobbh_lookup_speed_gpu.py",
                "scripts/sobbh/sobbh_lookup_gate.py", "scripts/sobbh/sobbh_lookup_mojito.py",
                "scripts/sobbh/_sobbh_testbox.py")
    description = (
        "<p><b>New:</b> <code>SOBBHLookupComputations</code> (direct-to-WDM lookup; fused "
        "C++/CUDA kernel or the Python tracer + table path). <b>Baseline:</b> the chunked-"
        "heterodyne comp <code>bbhx.sobbhcomps.SOBBHWDMComputations</code>, timed on the same "
        "residual and rows. <b>Accuracy:</b> the lookup template against the batched "
        "response&rsquo;s dense TD&rarr;WDM transform per catalogue-like source, and the scoring "
        "path&rsquo;s lnL against the exact container inner products. <b>Data:</b> lookup and "
        "production templates against each mojito SOBHB brick.</p>"
        "<p class='caption'>Reading the numbers: the gate&rsquo;s synthetic sources are low SNR "
        "(0.3&ndash;2.2 at 360 d with the foreground), so their mismatches mean more than their lnL "
        "numbers. A mojito source whose lookup AND production both sit at the same mismatch to the "
        "data (e.g. the near-merger, high-spin source 0: 1e-5 at 360 d, 2e-5 at 720 d) shows a "
        "model difference, not a lookup error; the SNR-scaled data gate passes it. Runs before the "
        "band-exit cut (dev b81bd021) are not comparable.</p>")

    def __init__(self, ctx, cfg):
        super().__init__(ctx, cfg)
        if not cfg.table or not os.path.isfile(cfg.table):
            raise FileNotFoundError(f"SOBBH lookup table {cfg.table!r} not found "
                                    "(--sobbh-table or SOBBH_LOOKUP_TABLE_PATH)")
        self._cache_tables = {}
        self._cache_bricks = None

    # ---- shared builders --------------------------------------------------------
    def _table(self, backend):
        from lisatools.domains import WDMLookupTable

        if backend not in self._cache_tables:
            self._cache_tables[backend] = WDMLookupTable.from_file(self.cfg.table,
                                                                   force_backend=backend)
        return self._cache_tables[backend]

    def _comp(self, wdm, ref, backend, lookup, row_batch):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.sources.sobbh.wdm_direct import SOBBHLookupComputations

        c = self.cfg
        return SOBBHLookupComputations(
            wdm, ref, self._table(backend), orbits=EqualArmlengthOrbits(force_backend=backend),
            tdi_config=TDIConfig("2nd generation", force_backend=backend), tdi_type="XYZ",
            n_grid=c.n_grid, buffer_time=c.buffer_time, eval_dt=c.eval_dt,
            num_m_layers=c.num_m_layers, interp=c.interp, kernel=lookup, row_batch=row_batch,
            force_backend=backend, d_d=0.0)

    def _chunked(self, wdm, ref, backend):
        from bbhx.sobbhcomps import SOBBHWDMComputations

        from lisatools.detector import EqualArmlengthOrbits

        c = self.cfg
        return SOBBHWDMComputations(
            wdm, t_ref=ref, Nt_sub=c.nt_sub, n_pad=c.n_pad, N_sparse=c.n_sparse, N_cp_sig=0,
            N_cp_orbit=0, orbits=EqualArmlengthOrbits(force_backend=backend),
            tdi_config="2nd generation", force_backend=backend, d_d=0.0, tdi_type="XYZ")

    # ---- speed (sobbh_lookup_speed_gpu.py) ----------------------------------------
    def speed(self, days: float) -> None:
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.domains import WDMSignal
        from lisatools.utils import stagetimer
        from lisatools.utils.constants import YRSID_SI

        from ..harness import harness_sensitivity, noise_record, run_box

        c, dev, be = self.cfg, self.device, self.backend
        nf, dt = (180, 20.0) if c.laptop else (int(c.nf), float(c.dt))
        nt = _nt(days)
        t0 = int(0.5 * YRSID_SI / dt) * dt
        ref = float(t0)
        tobs = nt * nf * dt
        wdm = run_box(nf, nt, dt, t0, edge=c.edge, min_freq=c.min_freq, max_freq=c.max_freq,
                      backend=be)
        nch, nfa, nta = 3, int(wdm.Nf_active), int(wdm.Nt_active)
        grid = dict(nf=nf, nt=nt, dt=dt, layer_dt=float(wdm.layer_dt), active=[nfa, nta],
                    table=os.path.basename(c.table), edge=int(c.edge),
                    **noise_record(wdm, c.foreground, tobs=tobs))
        self.log(f"{days:g} d speed: grid Nf={nf} Nt={nt} dt={dt} box {nfa}x{nta} (edge {c.edge}); "
                 f"noise {grid['noise']}")

        # one residual slab for every lookup: the lookup fill of two sources
        comp0 = self._comp(wdm, ref, be, "python", c.row_batch)
        data = comp0.xp.zeros(nch * nfa * nta)
        comp0.fill_global_wdm(SOURCES[:2], data, data_index=np.zeros(2, dtype=np.int32),
                              factors=np.ones(2))
        del comp0
        dev.sync()
        ac = AnalysisContainer(WDMSignal(data.reshape(nch, nfa, nta), wdm),
                               harness_sensitivity(wdm, c.foreground, tobs=tobs))
        dev_id = getattr(getattr(data, "device", None), "id", None)
        aca = AnalysisContainerArray([ac], gpus=None if dev_id is None else [int(dev_id)])

        rng = np.random.default_rng(1)
        batches = {}
        for n in c.rows:
            b = np.tile(SOURCES[0], (int(n), 1))
            b[:, 5] += rng.uniform(-0.3, 0.3, int(n)) * float(wdm.layer_df)
            b[:, 6] = rng.uniform(0.0, 2.0 * np.pi, int(n))
            batches[int(n)] = b

        ch = None
        ch_res = {}
        if c.chunked:
            t_b = time.perf_counter()
            ch = self.guarded("speed", days, "chunked build", lambda: self._chunked(wdm, ref, be),
                              params=grid)
            if ch is not None:
                self.log(f"chunked comp: Nt_sub={c.nt_sub} n_chunks={ch.n_chunks} build "
                         f"{time.perf_counter() - t_b:.1f} s")

        for lk in c.lookups:
            comp = self.guarded("speed", days, f"{lk} build",
                                lambda: self._comp(wdm, ref, be, lk, c.row_batch), params=grid)
            if comp is None:
                continue
            path = "kernel" if comp.uses_kernel else "python"
            timing_was = stagetimer.TIMING
            if c.response_profile:
                # as the script's MBHTDIONFLY_TIMING=1: the stage syncs are inside the timings
                stagetimer.TIMING = True
                stagetimer.TIMERS.clear()
                stagetimer.TIMER_COUNTS.clear()
            try:
                for n, batch in batches.items():
                    self.guarded("speed", days, f"{path} rows={n}",
                                 lambda: self._speed_rows(days, comp, ch, ch_res, aca, batch, path,
                                                          grid, (nch, nfa, nta)),
                                 params=dict(grid, rows=n, lookup=path))
            finally:
                if c.response_profile:
                    prof = {k: float(v) for k, v in stagetimer.TIMERS.items()}
                    calls = {k: int(v) for k, v in stagetimer.TIMER_COUNTS.items()}
                    stagetimer.TIMING = timing_was
                    stagetimer.TIMERS.clear()
                    stagetimer.TIMER_COUNTS.clear()
                    if prof:
                        self.emit("speed", days, f"{path} response profile",
                                  metrics=dict(stages_s=prof, calls=calls),
                                  params=dict(grid, lookup=path, kind="response_profile"))
            del comp
            dev.pool_reset()

    def _speed_rows(self, days, comp, ch, ch_res, aca, batch, path, grid, shape):
        from lisatools.utils.utility import asnumpy

        from .._timing import timed

        c, dev = self.cfg, self.device
        n = batch.shape[0]
        idx = np.zeros(n, dtype=np.int32)
        fac = np.ones(n)
        dev.pool_reset()
        spans = {}

        def look_call():
            out = comp.get_ll_wdm(batch, aca, data_index=idx, noise_index=idx)
            spans.update(comp.last_call_spans or {})
            return out

        t_look = timed(look_call, dev.sync, self.reps)
        ll_look = np.asarray(asnumpy(look_call()), dtype=float)
        snr = float(np.median(np.sqrt(np.asarray(asnumpy(comp.h_h_out), dtype=float))))
        buf = comp.xp.zeros(int(np.prod(shape)))
        t_fill = timed(lambda: comp.fill_global_wdm(batch, buf, data_index=idx, factors=fac),
                       dev.sync, self.reps)
        lk_used, lk_total = dev.pool_gb()
        del buf
        dev.pool_reset()
        m = dict(look_first_s=t_look.cold, look_warm_s=t_look.median, look_fill_s=t_fill.median,
                 snr=snr, look_pool_used_gb=lk_used, look_pool_total_gb=lk_total,
                 lookup_stats=dict(comp.last_stats))
        for k in ("template", "response", "pn", "tracer", "lookup", "inner"):
            m[f"look_{k}_s"] = float(spans.get(k, float("nan")))
        if ch is not None:
            if n not in ch_res:                         # the chunked comp once per (duration, n)
                kw = dict(data_index=idx, noise_index=idx, m_band_half_width=c.m_band)
                t_ch = timed(lambda: ch.get_ll_wdm(batch, aca, **kw), dev.sync, self.reps)
                ll_ch = np.asarray(asnumpy(ch.get_ll_wdm(batch, aca, **kw)), dtype=float)
                buf2 = ch.xp.zeros(int(np.prod(shape))) if hasattr(ch, "xp") else \
                    comp.xp.zeros(int(np.prod(shape)))
                t_chf = timed(lambda: ch.fill_global_wdm(batch, buf2, data_index=idx, factors=fac,
                                                         m_band_half_width=c.fill_band),
                              dev.sync, self.reps)
                ch_used, ch_total = dev.pool_gb()
                del buf2
                dev.pool_reset()
                ch_res[n] = dict(ll=ll_ch, ch_first_s=t_ch.cold, ch_warm_s=t_ch.median,
                                 ch_fill_s=t_chf.median, ch_pool_used_gb=ch_used,
                                 ch_pool_total_gb=ch_total)
            r = ch_res[n]
            dll = np.abs(ll_look - r["ll"])
            m.update({k: v for k, v in r.items() if k != "ll"})
            m.update(max_abs_dll=float(dll.max()), median_abs_dll=float(np.median(dll)),
                     speedup=(r["ch_warm_s"] / t_look.median if t_look.median > 0 else None))
        self.emit("speed", days, f"{path} rows={n}", metrics=m,
                  params=dict(grid, rows=n, lookup=path, row_batch=c.row_batch,
                              eval_dt=c.eval_dt, interp=c.interp, m_band=c.m_band,
                              fill_band=c.fill_band, nt_sub=c.nt_sub,
                              num_m_layers=c.num_m_layers))
        self.log(f"{days:g} d {path} rows={n}: get_ll warm {t_look.median:.3f} s (first "
                 f"{t_look.cold:.3f}), fill {t_fill.median:.3f} s"
                 + (f"; chunked {m['ch_warm_s']:.3f} s -> x{m['speedup']:.2f}, max|dll| "
                    f"{m['max_abs_dll']:.2e}" if "ch_warm_s" in m else ""))

    # ---- accuracy (sobbh_lookup_gate.py) -------------------------------------------
    def accuracy(self, days: float) -> None:
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.diagnostic import inner_product
        from lisatools.domains import TDSettings, TDSignal, WDMSignal
        from lisatools.utils.constants import YRSID_SI

        from .._metrics import waveform_summary
        from ..harness import harness_sensitivity, noise_record, run_box

        c = self.cfg
        be = c.gate_backend
        NF, DT, EDGE = int(c.gate_nf), float(c.gate_dt), int(c.gate_edge)
        nt = _nt(days)
        nobs = NF * nt
        t0 = int(0.5 * YRSID_SI / DT) * DT
        ref = float(t0)
        tobs = nobs * DT
        wdm = run_box(NF, nt, DT, t0, edge=c.edge, min_freq=c.gate_min_freq,
                      max_freq=c.gate_max_freq, backend=be)
        grid_t = np.arange(nobs) * DT + t0
        tds = TDSettings(nobs, DT, force_backend=be)
        sens = harness_sensitivity(wdm, c.foreground, tobs=tobs)
        grid = dict(nf=NF, nt=nt, dt=DT, layer_dt=float(wdm.layer_dt), backend=be,
                    eval_dt=c.eval_dt, buffer_time=c.buffer_time, interp=c.interp,
                    table=os.path.basename(c.table), edge=int(c.edge), gate_edge=EDGE,
                    **noise_record(wdm, c.foreground, tobs=tobs))
        self.log(f"{days:g} d accuracy: gate grid Nf={NF} Nt={nt} dt={DT} on {be}, box edge "
                 f"{c.edge}; noise {grid['noise']}")
        comp = self._comp(wdm, ref, be, "python", max(int(c.gate_rows), 1))
        direct = comp.direct

        def dense_truth(row, t_exit=None):
            """The batched response's own dense TD->WDM transform of ``row`` on the box; zero
            from ``t_exit`` on (a source leaving the band aliases back in on this grid, whose
            Nyquist sits at the band top)."""
            out = direct.tof.build(row[None, :], float(grid_t[0]), float(grid_t[-1]))
            td = np.asarray(host(out.eval_tdi(grid_t)))[0]
            if t_exit is not None:
                td[:, grid_t >= t_exit] = 0.0
            return np.asarray(host(TDSignal(td, tds).transform(wdm).arr))

        layer_dt = float(wdm.layer_dt)
        f_top = float(c.gate_max_freq) - 2.0 * float(wdm.layer_df)

        keep = []
        for i, src in enumerate(SOURCES):
            def one(i=i, src=src):
                t_a = time.perf_counter()
                t_exit = band_exit_time(direct.tof, src, float(grid_t[0]), float(grid_t[-1]),
                                        layer_dt, f_top)
                truth = dense_truth(src, t_exit)
                t_tof = time.perf_counter() - t_a
                t_a = time.perf_counter()
                got = np.asarray(host(direct.dense(src[None, :])[0].arr))
                t_look = time.perf_counter() - t_a
                cut_days = None
                if t_exit is not None:
                    t_cut = t_exit - BAND_EXIT_MARGIN_LAYERS * layer_dt
                    drop = np.asarray(direct.t_pixels) >= t_cut
                    truth[..., drop] = 0.0
                    got[..., drop] = 0.0
                    cut_days = (t_cut - float(grid_t[0])) / 86400.0
                ncol = truth.shape[-1]
                sl = slice(EDGE, ncol - EDGE)
                mms = [flat_mismatch_ratio(got[ch, :, sl], truth[ch, :, sl]) for ch in range(3)]
                ac = AnalysisContainer(WDMSignal(truth, wdm), sens)
                h_sig = WDMSignal(got, wdm)
                hh_t = fval(inner_product(WDMSignal(truth, wdm), WDMSignal(truth, wdm), psd=sens))
                hh_l = fval(inner_product(h_sig, h_sig, psd=sens))
                dh = fval(ac.template_inner_product(h_sig))
                # interior-only noise-weighted mismatch (== mm_w with gate_edge 0: the box
                # already drops the dense transform's unreliable grid ends)
                tr_i, got_i = truth.copy(), got.copy()
                if EDGE:
                    for a in (tr_i, got_i):
                        a[..., :EDGE] = 0
                        a[..., ncol - EDGE:] = 0
                ac_i = AnalysisContainer(WDMSignal(tr_i, wdm), sens)
                hh_ti = fval(inner_product(WDMSignal(tr_i, wdm), WDMSignal(tr_i, wdm), psd=sens))
                hh_li = fval(inner_product(WDMSignal(got_i, wdm), WDMSignal(got_i, wdm),
                                           psd=sens))
                dh_i = fval(ac_i.template_inner_product(WDMSignal(got_i, wdm)))
                m = dict(snr=float(np.sqrt(hh_t)), mm=[x for x, _ in mms],
                         ratio=[r for _, r in mms], mm_w=1.0 - dh / np.sqrt(hh_t * hh_l),
                         mm_w_int=1.0 - dh_i / np.sqrt(hh_ti * hh_li),
                         dlogL=-0.5 * (hh_t + hh_l - 2.0 * dh), t_tof_dense_s=t_tof,
                         t_lookup_s=t_look, band_exit_cut_days=cut_days,
                         stats=dict(direct.last_stats))
                self.emit("accuracy", days, f"src{i}", metrics=m,
                          params=dict(grid, src=i, f_low=float(src[5]), kind="source"))
                # on the box: absolute layer / time axes
                boxed = truth.shape[1] == int(wdm.Nf_active)
                f_off = int(wdm.ind_min_f) if boxed else 0
                t_off = int(wdm.ind_min_t) if truth.shape[2] == int(wdm.Nt_active) else 0
                self.save_waveform(days, f"src{i}", waveform_summary(
                    truth[..., sl], got[..., sl], float(wdm.layer_df), float(wdm.layer_dt),
                    t0=(t_off + EDGE) * float(wdm.layer_dt), f_offset=f_off,
                    names=("dense TD->WDM", "lookup")))
                self.log(f"{days:g} d src {i} f_low {src[5]:.4f} snr {m['snr']:.3g} mm "
                         + "/".join(f"{x:.2e}" for x in m["mm"])
                         + f" mm_w {m['mm_w']:.2e} dlogL {m['dlogL']:.3e}"
                         + ("" if cut_days is None else
                            f"  [compared up to day {cut_days:.0f}: leaves the band]"))
                if i < 2:
                    keep.append(truth)

            self.guarded("accuracy", days, f"src{i}", one, params=dict(grid, src=i))

        if len(keep) < 2:
            return
        # ---- scoring: every lookup on one residual, the same rows ----------------------
        data = keep[0] + 0.5 * keep[1]
        del keep
        ac = AnalysisContainer(WDMSignal(data.copy(), wdm),
                               harness_sensitivity(wdm, c.foreground, tobs=tobs))
        aca = AnalysisContainerArray([ac])
        nr = int(c.gate_rows)
        batch = np.tile(SOURCES[0], (nr, 1))
        rng = np.random.default_rng(1)
        batch[:, 5] += rng.uniform(-0.3, 0.3, nr) * float(wdm.layer_df)
        batch[:, 6] = rng.uniform(0, 2 * np.pi, nr)
        idx = np.zeros(nr, dtype=np.int32)
        exact = []
        for r in batch:
            hs = WDMSignal(dense_truth(r), wdm)
            exact.append(fval(ac.template_inner_product(hs))
                         - 0.5 * fval(inner_product(hs, hs, psd=ac.sens_mat)))
        exact = np.asarray(exact)
        ll_ch = t_ch = None
        if c.gate_chunked:
            ch = self._chunked(wdm, ref, be)
            for _ in range(2):                                   # warm, then timed
                t_a = time.perf_counter()
                ll_ch = np.asarray(host(ch.get_ll_wdm(batch, aca, data_index=idx,
                                                      noise_index=idx, m_band_half_width=3)))
                t_ch = time.perf_counter() - t_a
            del ch
        for lk in c.lookups:
            def score(lk=lk):
                comp_k = self._comp(wdm, ref, be, lk, nr)
                path = "kernel" if comp_k.uses_kernel else "python"
                for _ in range(2):                               # warm, then timed
                    t_a = time.perf_counter()
                    ll_look = np.asarray(host(comp_k.get_ll_wdm(batch, aca, data_index=idx,
                                                                noise_index=idx)))
                    t_get = time.perf_counter() - t_a
                buf = np.zeros(3 * int(wdm.Nf_active) * int(wdm.Nt_active))
                t_a = time.perf_counter()
                comp_k.fill_global_wdm(batch, buf, data_index=idx, factors=np.ones(nr))
                t_fill = time.perf_counter() - t_a
                m = dict(lookup_vs_exact_max_abs=float(np.abs(ll_look - exact).max()),
                         median_abs_exact=float(np.median(np.abs(exact))),
                         lookup_get_ll_s=t_get, lookup_fill_s=t_fill)
                if ll_ch is not None:
                    m.update(chunked_vs_exact_max_abs=float(np.abs(ll_ch - exact).max()),
                             chunked_get_ll_s=t_ch)
                self.emit("accuracy", days, f"scoring/{path}", metrics=m,
                          params=dict(grid, rows=nr, lookup=path, kind="scoring"))
                self.log(f"{days:g} d scoring lookup={path}: max|lnL lookup - exact| "
                         f"{m['lookup_vs_exact_max_abs']:.3e} over {nr} rows (median |exact| "
                         f"{m['median_abs_exact']:.3e}); get_ll {t_get:.3f} s, fill {t_fill:.3f} s")

            self.guarded("accuracy", days, f"scoring/{lk}", score, params=dict(grid, lookup=lk))

    # ---- data (sobbh_lookup_mojito.py) ---------------------------------------------
    def _bricks(self) -> dict:
        from ..harness import find_bricks

        if self._cache_bricks is None:
            c = self.cfg
            self._cache_bricks = find_bricks("SOBHB", l1_dir=c.l1_dir or None,
                                             catalog=c.catalog or None)
        return self._cache_bricks

    def has_step(self, step: str) -> bool:
        if step == "data" and self.cfg.mojito == "off":
            return False
        return super().has_step(step)

    def data(self, days: float) -> None:
        c = self.cfg
        bricks = self._bricks()
        if not bricks:
            msg = ("no SOBHB L1 bricks found (--sobbh-l1-dir, MOJITO_LIGHT_PATH, MOJITO_DATA_PATH, "
                   "MOJITO_INFO_PATH)")
            if c.mojito == "require":
                raise FileNotFoundError(msg)
            self.log(f"{days:g} d data: {msg}; skipped")
            self.emit("data", days, "mojito", status="skipped", message=msg,
                      params=dict(kind="mojito"))
            return
        ids = [int(i) for i in c.mojito_sources] or sorted(bricks)
        for sid in ids:
            if sid not in bricks:
                self.emit("data", days, f"src{sid} mojito", status="skipped",
                          message=f"no L1 brick for SOBHB id {sid}",
                          params=dict(kind="mojito", src=sid))
                continue
            self.guarded("data", days, f"src{sid} mojito",
                         lambda sid=sid: self._data_source(days, sid, bricks[sid]),
                         params=dict(kind="mojito", src=sid,
                                     brick=os.path.basename(bricks[sid])))

    def _data_source(self, days: float, sid: int, brick: str) -> None:
        import h5py

        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.diagnostic import inner_product
        from lisatools.domains import TDSettings, TDSignal, WDMSignal
        from lisatools.globalfit.moves.sobbhspecialmove import SOBBHChunkedLikeMove
        from lisatools.globalfit.recipe import MOJITO_REFERENCE_TIME
        from lisatools.globalfit.stock.erebor.injections import sobbh_catalogue_to_waveform_basis
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.sources.sobbh.wdm_direct import SOBBHLookupComputations

        from ..harness import (PRODUCTION_BUFFER_S, WindowedL1Orbits, catalogue_next_to,
                               harness_sensitivity, load_l1_data, noise_record, run_box,
                               window_start)

        c, be, dev = self.cfg, self.backend, self.device
        nf, dt = (180, 20.0) if c.laptop else (int(c.nf), float(c.dt))
        nt = _nt(days)
        nobs = nf * nt
        layer_dt = nf * dt
        catalog = c.catalog or catalogue_next_to(brick, "sobhb_cat_mojito_lite_processed_MT.hdf5")
        if not catalog:
            raise FileNotFoundError(f"no SOBHB catalogue next to {brick} (--sobbh-catalog)")
        with h5py.File(catalog, "r") as f:
            b = f["Binaries"]
            hit = np.flatnonzero(np.asarray(b["ID"][:]).astype(int) == int(sid))
            if hit.size != 1:
                raise KeyError(f"SOBHB id {sid} not (uniquely) in {catalog}")
            row = {k: float(np.asarray(b[k][int(hit[0])])) for k in b
                   if np.asarray(b[k][int(hit[0])]).size == 1}
        wb = sobbh_catalogue_to_waveform_basis(row)
        p = SOBBHChunkedLikeMove.to_chunked_basis(wb)[0]
        rows = p[None, :]
        t_a = time.perf_counter()
        data = load_l1_data(brick, dt, nobs, c.start_offset_s, log=self.log)
        if data is None:
            self.emit("data", days, f"src{sid} mojito", status="skipped",
                      message="the brick is shorter than the window",
                      params=dict(kind="mojito", src=sid, brick=os.path.basename(brick)))
            return
        t_read = time.perf_counter() - t_a
        tb0, dtb, i0 = window_start(brick, c.start_offset_s)
        t0 = tb0 + i0 * dtb
        t_end = t0 + nobs * dt
        # the brick's orbits, the ltt table read over the window only; the window must fit
        # the tables with the production response's read-ahead past its end
        orbits = WindowedL1Orbits(brick, t0 - 1e5, t_end + PRODUCTION_BUFFER_S + 1e5,
                                  force_backend=be, frame="icrs")
        sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N = (
            float(v) for v in tuple(orbits.pycppdetector_args)[:6])
        o_lo = max(sc_t0, ltt_t0)
        o_hi = min(sc_t0 + (sc_N - 1) * sc_dt, ltt_t0 + (ltt_N - 1) * ltt_dt)
        if t0 < o_lo or t_end + PRODUCTION_BUFFER_S > o_hi:
            raise ValueError(f"window [{t0:.0f}, {t_end:.0f}] s (+{PRODUCTION_BUFFER_S:g} s) does "
                             f"not fit the brick's orbit tables [{o_lo:.0f}, {o_hi:.0f}] s "
                             f"({(o_hi - t0) / 86400.0:.1f} d from the window start)")
        # a source chirping out of the box (or merging) inside the window: stop the box
        # BAND_EXIT_MARGIN_LAYERS layers before it leaves (power above the band is not scored)
        from lisatools.sources.sobbh.wdm_direct import SOBBHBatchedTOF

        tdi = TDIConfig("2nd generation", force_backend=be)
        t_exit = band_exit_time(SOBBHBatchedTOF(orbits, tdi, MOJITO_REFERENCE_TIME,
                                                force_backend=be),
                                p, t0, t_end, layer_dt, float(c.max_freq) - 1.0 / layer_dt)
        max_time = (None if t_exit is None
                    else t_exit - t0 - BAND_EXIT_MARGIN_LAYERS * layer_dt)
        wdm = run_box(nf, nt, dt, t0, edge=c.edge, min_freq=c.min_freq, max_freq=c.max_freq,
                      backend=be, max_time=max_time)
        if max_time is not None and max_time < (nt - c.edge) * layer_dt:
            self.log(f"{days:g} d src {sid}: the source leaves the {c.max_freq * 1e3:g}-mHz box "
                     f"(or merges) {(t_exit - t0) / 86400.0:.0f} d into the window; box stops "
                     f"{BAND_EXIT_MARGIN_LAYERS} layers before")
        tobs = nobs * dt
        box_days = (float(wdm.ind_max_t) - float(wdm.ind_min_t) + 1) * layer_dt / 86400.0
        sens = harness_sensitivity(wdm, c.foreground, tobs=tobs)
        xp = wdm.xp
        td_set = TDSettings(nobs, dt, t0=t0, force_backend=be)
        d_sig = TDSignal(xp.asarray(data), td_set).transform(wdm)
        del data
        ac = AnalysisContainer(d_sig, sens)
        d_d = fval(ac.inner_product())
        dev_id = getattr(getattr(d_sig.arr, "device", None), "id", None)
        gpus = None if dev_id is None else [int(dev_id)]
        aca = AnalysisContainerArray([ac], gpus=gpus)
        comp = SOBBHLookupComputations(
            wdm, MOJITO_REFERENCE_TIME, self._table(be), orbits=orbits, tdi_config=tdi,
            tdi_type="XYZ", t_obs_start=t0, eval_dt=c.eval_dt, kernel=c.lookups[0],
            force_backend=be)
        idx = np.zeros(1, dtype=np.int32)
        comp.get_ll_wdm(rows, aca, data_index=idx, noise_index=idx)          # warm
        dev.sync()
        t_a = time.perf_counter()
        for _ in range(max(self.reps, 1)):
            comp.get_ll_wdm(rows, aca, data_index=idx, noise_index=idx)
        dev.sync()
        t_ll = (time.perf_counter() - t_a) / max(self.reps, 1)
        d_h = float(np.asarray(host(comp.d_h_out), dtype=float)[0])
        h_h = float(np.asarray(host(comp.h_h_out), dtype=float)[0])

        def scores(dh, hh):
            return dict(mm=float(1.0 - dh / np.sqrt(d_d * hh)),
                        logL=float(-0.5 * (d_d + hh - 2.0 * dh)),
                        snr_ratio=float(np.sqrt(hh / d_d)), snr=float(np.sqrt(hh)),
                        snr_det=float(dh / np.sqrt(hh)))

        m = dict(data_snr=float(np.sqrt(d_d)), snr_catalogue=row.get("EstimatedSNR"),
                 lookup=dict(path="kernel" if comp.uses_kernel else "python",
                             snr=float(np.sqrt(h_h)), data=scores(d_h, h_h),
                             t_get_ll_ms=1e3 * t_ll),
                 t_read_s=t_read, stats=dict(comp.last_stats),
                 band_exit_days=None if t_exit is None else (t_exit - t0) / 86400.0)
        if c.mojito_production:
            from lisatools.globalfit.stock.erebor.wrappers import SOBBHTDIonFlyWaveWrap
            from lisatools.sources.sobbh.response import get_sobbh_tdionfly_gen

            t_a = time.perf_counter()
            gen = get_sobbh_tdionfly_gen(Tobs=tobs, dt=dt, t_start=t0, tdi_config=tdi,
                                         reference_time=MOJITO_REFERENCE_TIME, orbits=orbits,
                                         force_backend=be)
            t_arr = xp.asarray(t0 + np.arange(nobs) * dt)
            wrap = SOBBHTDIonFlyWaveWrap(gen, t_arr, td_set, wdm, td_window=None, nchannels=3)
            hp = wrap(*wb)
            dev.sync()
            t_prod = time.perf_counter() - t_a
            hh_p = fval(inner_product(hp, hp, psd=sens))
            dh_p = fval(ac.template_inner_product(hp))
            # the lookup scored against the production template
            acp = AnalysisContainer(WDMSignal(xp.asarray(hp.arr).copy(), wdm), sens)
            comp.get_ll_wdm(rows[:1], AnalysisContainerArray([acp], gpus=gpus),
                            data_index=idx[:1], noise_index=idx[:1])
            dh_lp = float(np.asarray(host(comp.d_h_out))[0])
            hh_l = float(np.asarray(host(comp.h_h_out))[0])
            m.update(production=dict(snr=float(np.sqrt(hh_p)), data=scores(dh_p, hh_p),
                                     t_s=t_prod),
                     mm_vs_production=float(1.0 - dh_lp / np.sqrt(hh_p * hh_l)))
            if self.common.waveforms and np.asarray(host(hp.arr)).shape == tuple(
                    d_sig.arr.shape):
                self.save_waveform(days, f"src{sid}_mojito", _box_summary(
                    d_sig.arr, hp.arr, wdm, ("mojito data", "production")))
        self.emit("data", days, f"src{sid} mojito", metrics=m, params=dict(
            kind="mojito", src=sid, brick=os.path.basename(brick), nt=nt, nf=nf, dt=dt,
            box_days=box_days, edge=int(c.edge), start_offset_s=float(c.start_offset_s),
            backend=be, **noise_record(wdm, c.foreground, tobs=tobs)))
        lk = m["lookup"]
        self.log(f"{days:g} d src {sid} data_snr {m['data_snr']:.3g} lookup[{lk['path']}] mm "
                 f"{lk['data']['mm']:.2e} snr_ratio {lk['data']['snr_ratio']:.5f} get_ll "
                 f"{lk['t_get_ll_ms']:.1f} ms"
                 + (f" | production mm {m['production']['data']['mm']:.2e} | lookup vs "
                    f"production mm {m['mm_vs_production']:.2e}" if "production" in m else ""))

    # ---- import (sobbh_speed_durations.sh outputs) ---------------------------------
    @classmethod
    def ingest(cls, path: str) -> list:
        """Records from a ``sobbh_speed_durations.sh`` output directory: ``speed.jsonl``
        (one line per lookup x rows; the chunked comp's numbers ride on the first lookup's
        lines and are shared with the others of the same duration and rows), ``gate.jsonl``
        (per-source lines -- the same for every lookup, kept once per duration -- and one
        ``timing`` line per lookup) and ``mojito.jsonl``. Seconds become ``*_s`` metrics as
        the in-process run writes them; ``days = Nt * 3600 / 86400``."""
        import json

        from ..records import make_record

        def lines(name):
            fp = os.path.join(path, name)
            if not os.path.isfile(fp):
                return []
            out = []
            with open(fp) as fh:
                for ln in fh:
                    ln = ln.strip()
                    if ln:
                        try:
                            out.append(json.loads(ln))
                        except json.JSONDecodeError:
                            continue
            return out

        def days_of(nt):
            return float(nt) * _LAYER_DT / 86400.0

        def fg(v):
            return v if isinstance(v, bool) else (str(v) != "off")

        recs = []
        speed = lines("speed.jsonl")
        ch_by = {}
        for d in speed:
            if d.get("ch_warm") is not None:
                ch_by[(d["nt"], d["rows"])] = d
        for d in speed:
            ch = d if d.get("ch_warm") is not None else ch_by.get((d["nt"], d["rows"]), {})
            m = dict(look_first_s=d.get("look_first"), look_warm_s=d.get("look_warm"),
                     look_fill_s=d.get("look_fill"), snr=d.get("snr"),
                     look_pool_used_gb=d.get("look_pool_used_gb"),
                     look_pool_total_gb=d.get("look_pool_total_gb"),
                     lookup_stats=d.get("lookup_stats"))
            for k in ("template", "response", "pn", "tracer", "lookup", "inner"):
                m[f"look_{k}_s"] = d.get(f"look_{k}")
            if ch:
                m.update(ch_first_s=ch.get("ch_first"), ch_warm_s=ch.get("ch_warm"),
                         ch_fill_s=ch.get("ch_fill"), ch_pool_used_gb=ch.get("ch_pool_used_gb"),
                         ch_pool_total_gb=ch.get("ch_pool_total_gb"))
                if d.get("look_warm"):
                    m["speedup"] = ch.get("ch_warm") / d["look_warm"]
                if d.get("max_abs_dll") is not None:
                    m.update(max_abs_dll=d["max_abs_dll"], median_abs_dll=d.get("median_abs_dll"))
            p = {k: d.get(k) for k in ("nf", "nt", "dt", "rows", "lookup", "row_batch", "eval_dt",
                                       "m_band", "fill_band", "num_m_layers", "nt_sub", "interp",
                                       "edge", "tobs_s", "backend", "tag")}
            p["foreground"] = fg(d.get("foreground", "off"))
            recs.append(make_record("sobbh", "speed", days_of(d["nt"]),
                                    f"{d['lookup']} rows={d['rows']}", metrics=m, params=p))
        seen = set()
        for d in lines("gate.jsonl"):
            if "timing" in d:
                t = d["timing"]
                m = dict(lookup_vs_exact_max_abs=t.get("lookup_vs_exact_max_abs"),
                         lookup_get_ll_s=t.get("lookup_get_ll"), lookup_fill_s=t.get("lookup_fill"),
                         chunked_vs_exact_max_abs=t.get("chunked_vs_exact_max_abs"),
                         chunked_get_ll_s=t.get("chunked_get_ll"))
                recs.append(make_record("sobbh", "accuracy", days_of(t["nt"]),
                                        f"scoring/{t.get('lookup')}", metrics=m, params=dict(
                                            kind="scoring", rows=t.get("rows"),
                                            lookup=t.get("lookup"), nt=t["nt"], tag=d.get("tag"))))
                continue
            key = (d["nt"], d["src"])
            if key in seen:
                continue
            seen.add(key)
            m = {k: d.get(k) for k in ("snr", "mm", "ratio", "mm_w", "mm_w_int", "dlogL",
                                       "t_tof_dense_s", "t_lookup_s", "band_exit_cut_days",
                                       "stats")}
            p = dict(kind="source", src=d["src"], f_low=d.get("f_low"), nt=d["nt"], nf=180,
                     dt=20.0, eval_dt=d.get("eval_dt"), buffer_time=d.get("buffer_time"),
                     interp=d.get("interp"), edge=d.get("edge"), noise=d.get("noise"),
                     foreground=fg(d.get("foreground", "off")), tag=d.get("tag"))
            recs.append(make_record("sobbh", "accuracy", days_of(d["nt"]), f"src{d['src']}",
                                    metrics=m, params=p))
        moj = {}
        for d in lines("mojito.jsonl"):   # appended runs: the last record per (src, days) wins
            moj[(d.get("src"), d.get("days"))] = d
        for d in moj.values():
            m = {k: d.get(k) for k in ("data_snr", "snr_catalogue", "lookup", "production",
                                       "mm_vs_production", "t_read_s", "stats",
                                       "band_exit_days")}
            p = dict(kind="mojito", src=d.get("src"), brick=d.get("brick"), nt=d.get("nt"),
                     nf=d.get("nf"), dt=d.get("dt"), box_days=d.get("box_days"),
                     edge=d.get("edge"), start_offset_s=d.get("start_offset"),
                     backend=d.get("backend"), noise=d.get("noise"), tobs_s=d.get("tobs_s"),
                     foreground=fg(d.get("foreground", "off")), tag=d.get("tag"))
            recs.append(make_record("sobbh", "data", float(d.get("days")),
                                    f"src{d.get('src')} mojito", metrics=m, params=p))
        return recs

    @classmethod
    def ingest_console(cls, path: str) -> list:
        """``data`` records from the console of ``sobbh_lookup_mojito.py`` (the ``[mojito]``
        per-source, per-duration lines and the band-exit notes), for a run whose
        ``mojito.jsonl`` is not at hand. Numbers are as printed (3 significant figures)."""
        import re

        from ..records import make_record

        num = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)"
        cat, brick, exit_d = {}, {}, {}
        recs = []
        with open(path, errors="replace") as fh:
            for ln in fh:
                mt = re.match(rf"\[mojito\] src (\d+): .*catalogue SNR ({num})\s+brick (\S+)", ln)
                if mt:
                    cat[int(mt.group(1))] = float(mt.group(2))
                    brick[int(mt.group(1))] = mt.group(3)
                    continue
                mt = re.match(rf"\[mojito\] src (\d+) (\d+) d: the source leaves .* ({num}) d into "
                              r"the window", ln)
                if mt:
                    exit_d[(int(mt.group(1)), int(mt.group(2)))] = float(mt.group(3))
                    continue
                mt = re.match(
                    rf"\[mojito\] src (\d+)\s+(\d+) d\s+data_snr ({num}) \(catalogue {num}\)\s+"
                    rf"lookup\[(\w+)\] snr ({num}) mm ({num}) snr_ratio ({num}) logL ({num}) "
                    rf"get_ll ({num}) ms(.*)", ln)
                if not mt:
                    continue
                src, days = int(mt.group(1)), int(mt.group(2))
                m = dict(data_snr=float(mt.group(3)), snr_catalogue=cat.get(src),
                         lookup=dict(path=mt.group(4), snr=float(mt.group(5)), t_get_ll_ms=float(
                             mt.group(9)), data=dict(mm=float(mt.group(6)),
                                                     snr_ratio=float(mt.group(7)),
                                                     logL=float(mt.group(8)))),
                         band_exit_days=exit_d.get((src, days)))
                rest = mt.group(10)
                mp = re.search(rf"production mm ({num}) logL ({num})", rest)
                if mp:
                    m["production"] = dict(data=dict(mm=float(mp.group(1)),
                                                     logL=float(mp.group(2))))
                mv = re.search(rf"lookup vs production mm ({num})", rest)
                if mv:
                    m["mm_vs_production"] = float(mv.group(1))
                recs.append(make_record("sobbh", "data", float(days), f"src{src} mojito",
                                        metrics=m, params=dict(kind="mojito", src=src,
                                                               brick=brick.get(src),
                                                               from_console=True)))
        return recs

    # ---- report ------------------------------------------------------------------
    @classmethod
    def checks(cls, records, cfg):
        out = []
        for days in sorted({r["days"] for r in records if r.get("days") is not None}):
            srcs = [r for r in records if r["days"] == days and r["step"] == "accuracy"
                    and r["status"] == "ok" and r["params"].get("kind") == "source"]
            if srcs:
                mm = max(max(r["metrics"]["mm"]) for r in srcs)
                rt = max(max(abs(x - 1.0) for x in r["metrics"]["ratio"]) for r in srcs)
                out.append(_check("sobbh", days, "max per-channel mismatch (6 sources)", mm,
                                  cfg.mm_tol, note="lookup vs dense TD->WDM, interior"))
                out.append(_check("sobbh", days, "max |norm ratio - 1|", rt, cfg.ratio_tol))
            for r in records:
                if (r["days"] == days and r["step"] == "accuracy" and r["status"] == "ok"
                        and r["params"].get("kind") == "scoring"):
                    out.append(_check("sobbh", days,
                                      f"max |lnL - exact| ({r['params']['lookup']})",
                                      r["metrics"].get("lookup_vs_exact_max_abs"), cfg.dll_tol,
                                      gating=False, note=f"{r['params']['rows']} rows"))
            for r in records:
                if (r["days"] != days or r["step"] != "data" or r["status"] != "ok"
                        or r["params"].get("kind") != "mojito"):
                    continue
                m, src = r["metrics"], r["params"]["src"]
                snr2 = None if m.get("data_snr") is None else float(m["data_snr"]) ** 2

                def scaled(mm):
                    return None if (mm is None or snr2 is None) else float(mm) * snr2

                out.append(_check("sobbh", days, f"mojito src {src}: lookup mm vs data x SNR^2",
                                  scaled((m.get("lookup") or {}).get("data", {}).get("mm")),
                                  cfg.data_dlogl_tol, note="~|logL| against the stream"))
                if m.get("production"):
                    out.append(_check("sobbh", days, f"mojito src {src}: lookup vs production mm",
                                      m.get("mm_vs_production"), cfg.data_mm_prod_tol,
                                      note="unscaled: the lookup's own fidelity"))
                    out.append(_check("sobbh", days,
                                      f"mojito src {src}: production mm vs data x SNR^2",
                                      scaled(m["production"].get("data", {}).get("mm")),
                                      cfg.data_dlogl_tol, note="the model vs mojito"))
            sp = [r for r in records if r["days"] == days and r["step"] == "speed"
                  and r["status"] == "ok" and "speedup" in r["metrics"]]
            if sp:
                n_max = max(r["params"]["rows"] for r in sp)
                for r in sp:
                    if r["params"]["rows"] != n_max:
                        continue
                    lk = r["params"]["lookup"]
                    # the fused kernel is the production scorer: it must beat the chunked comp
                    out.append(_check("sobbh", days, f"faster than chunked at {n_max} rows ({lk})",
                                      r["metrics"]["speedup"], cfg.min_speedup, op=">",
                                      gating=lk == "kernel", note="chunked warm / lookup warm"))
        return out

    @classmethod
    def headlines(cls, records, cfg):
        out = []
        days_all = sorted({r["days"] for r in records if r.get("days") is not None})
        for days in days_all:
            sp = [r for r in records if r["days"] == days and r["step"] == "speed"
                  and r["status"] == "ok" and "look_warm_s" in r["metrics"]]
            for r in sp:
                p = r["params"]
                out.append(_headline("sobbh", days, f"{p['lookup']} get_ll {p['rows']} rows",
                                     r["metrics"]["look_warm_s"], " s"))
            if sp:
                n_max = max(r["params"]["rows"] for r in sp)
                ch = [r for r in sp if r["params"]["rows"] == n_max and "ch_warm_s" in r["metrics"]]
                if ch:
                    out.append(_headline("sobbh", days, f"chunked get_ll {n_max} rows",
                                         ch[0]["metrics"]["ch_warm_s"], " s"))
                    best = max(ch, key=lambda r: r["metrics"].get("speedup") or 0)
                    out.append(_headline("sobbh", days, f"speedup vs chunked, {n_max} rows",
                                         best["metrics"].get("speedup"), "x", better="higher",
                                         kpi=days == days_all[0]))
            for r in records:
                if (r["days"] == days and r["step"] == "data" and r["status"] == "ok"
                        and r["params"].get("kind") == "mojito"):
                    lk = r["metrics"].get("lookup") or {}
                    src = r["params"]["src"]
                    out.append(_headline("sobbh", days, f"mojito src {src} lookup mm vs data",
                                         (lk.get("data") or {}).get("mm"), "", kind="accuracy"))
                    out.append(_headline("sobbh", days, f"mojito src {src} get_ll",
                                         lk.get("t_get_ll_ms"), " ms"))
            srcs = [r for r in records if r["days"] == days and r["step"] == "accuracy"
                    and r["status"] == "ok" and r["params"].get("kind") == "source"]
            if srcs:
                out.append(_headline("sobbh", days, "max mismatch (gate)",
                                     max(max(r["metrics"]["mm"]) for r in srcs), "",
                                     kind="accuracy", kpi=days == days_all[0]))
        return out

    @classmethod
    def render(cls, records, cfg, waveforms, checks):
        from .._html import esc, fms, fnum, panel, table, details
        from .._plots import line_figure, stage_bars, waveform_figure

        parts = []
        speed = [r for r in records if r["step"] == "speed" and r["status"] == "ok"
                 and "look_warm_s" in r["metrics"]]
        days_all = sorted({r["days"] for r in records if r.get("days") is not None})
        if speed:
            rows = []
            for r in sorted(speed, key=lambda r: (r["days"], r["params"]["lookup"],
                                                  r["params"]["rows"])):
                m, p = r["metrics"], r["params"]
                rows.append([fnum(r["days"], "g"), esc(p["lookup"]), p["rows"],
                             fms(m.get("look_warm_s")), fms(m.get("look_first_s")),
                             fms(m.get("look_fill_s")), fms(m.get("look_response_s")),
                             fms(m.get("look_pn_s")), fms(m.get("look_tracer_s")),
                             fms(m.get("look_lookup_s")), fms(m.get("look_inner_s")),
                             fms(m.get("ch_warm_s")), fms(m.get("ch_fill_s")),
                             (fnum(m.get("speedup"), ".3g"),
                              "ok" if (m.get("speedup") or 0) > 1 else "warn"),
                             fnum(m.get("max_abs_dll"), ".2e"),
                             fnum(m.get("look_pool_total_gb"), ".3g"),
                             fnum(m.get("ch_pool_total_gb"), ".3g"), fnum(m.get("snr"), ".3g")])
            parts.append("<h3>speed: get_ll per call</h3>" + panel(table(
                ["days", "lookup", "rows", "get_ll", "1st call", "fill", "resp", "pn", "tracer",
                 "lookup", "inner", "chunked", "ch fill", "speedup", "max|dll|", "lk pool GB",
                 "ch pool GB", "snr"], rows,
                caption="Warm get_ll = median of the warm calls after one cold call; resp / pn / "
                        "tracer / lookup / inner = the lookup comp's own span split of one warm "
                        "call (kernel: the fused kernel is <i>lookup</i>, tracer and inner are 0). "
                        "chunked = the chunked comp on the same residual and rows; speedup = "
                        "chunked / lookup; max|dll| = lookup vs chunked lnL, a consistency figure "
                        "(both approximate), not an accuracy gate.")))
            panels = {}
            for d in days_all:
                ser = {}
                for r in speed:
                    if r["days"] != d:
                        continue
                    p, m = r["params"], r["metrics"]
                    ser.setdefault(f"lookup {p['lookup']}", []).append((p["rows"], m["look_warm_s"]))
                    if "ch_warm_s" in m:
                        ser.setdefault("chunked", [])
                        if (p["rows"], m["ch_warm_s"]) not in ser["chunked"]:
                            ser["chunked"].append((p["rows"], m["ch_warm_s"]))
                if ser:
                    panels[f"{d:g} d"] = ser
            parts.append(panel(line_figure({}, panels=panels, ncols=3, xlabel="rows per call",
                                           ylabel="get_ll wall [s]",
                                           alt="get_ll time vs rows per call"),
                               "get_ll wall time per call against rows per call, per duration."))
            stages = {}
            for r in speed:
                p, m = r["params"], r["metrics"]
                n_max = max(x["params"]["rows"] for x in speed if x["days"] == r["days"])
                if p["rows"] == n_max:
                    stages[f"{r['days']:g} d {p['lookup']} {p['rows']} rows"] = {
                        k: (m.get(f"look_{k}_s") or 0.0) * 1e3
                        for k in ("response", "pn", "tracer", "lookup", "inner")}
            parts.append(panel(stage_bars(stages, unit="ms per call",
                                          alt="lookup stage split"),
                               "Stage split of one warm lookup get_ll at the largest rows per call."))
        prof = [r for r in records if r["step"] == "speed" and r["status"] == "ok"
                and r["params"].get("kind") == "response_profile"]
        if prof:
            inner = []
            for r in prof:
                st = r["metrics"]["stages_s"]
                calls = r["metrics"].get("calls", {})
                tot = sum(st.values()) or 1.0
                rows = [[esc(k), fms(v), f"{100 * v / tot:.1f}%", calls.get(k, "")]
                        for k, v in sorted(st.items(), key=lambda kv: -kv[1])]
                inner.append(details(f"{r['days']:g} d &middot; {esc(r['params']['lookup'])}: "
                                     f"response stage profile (total {fms(tot)})",
                                     table(["stage", "total", "share", "calls"], rows)))
            parts.append("<h3>response stage profile (MBHTDIONFLY_TIMING)</h3>"
                         + panel("".join(inner)))
        srcs = [r for r in records if r["step"] == "accuracy" and r["status"] == "ok"
                and r["params"].get("kind") == "source"]
        if srcs:
            rows = []
            for r in sorted(srcs, key=lambda r: (r["days"], r["params"]["src"])):
                m = r["metrics"]
                mmax = max(m["mm"])
                rmax = max(abs(x - 1) for x in m["ratio"])
                rows.append([fnum(r["days"], "g"), r["params"]["src"],
                             fnum(r["params"]["f_low"] * 1e3, ".3g"), fnum(m["snr"], ".3g"),
                             ("/".join(f"{x:.1e}" for x in m["mm"]),
                              "ok" if mmax <= cfg.mm_tol else "bad"),
                             ("/".join(f"{x:.5f}" for x in m["ratio"]),
                              "ok" if rmax <= cfg.ratio_tol else "bad"),
                             fnum(m["mm_w"], ".2e"), fnum(m["mm_w_int"], ".2e"),
                             fnum(m["dlogL"], ".2e"), fnum(m.get("band_exit_cut_days"), ".0f"),
                             fms(m["t_tof_dense_s"]), fms(m["t_lookup_s"])])
            parts.append("<h3>accuracy: lookup template vs dense TD&rarr;WDM</h3>" + panel(table(
                ["days", "src", "f_low mHz", "snr", "mm X/Y/Z", "ratio X/Y/Z", "mm_w",
                 "mm_w interior", "dlogL", "cut at day", "dense ref", "lookup"], rows,
                caption=f"On the run box ({cfg.edge} layers cropped each end, "
                        f"{cfg.gate_min_freq * 1e3:g}-{cfg.gate_max_freq * 1e3:g} mHz): flat "
                        f"mismatch 1 - Re(O) per channel (no maximisation; {cfg.gate_edge} further "
                        f"layers trimmed), ratio = norm(lookup)/norm(dense); mm_w / dlogL "
                        f"noise-weighted (scirdv1 XYZ"
                        f"{' + the fitted tanh foreground at Tobs' if cfg.foreground else ''}); "
                        f"mm_w interior = mm_w with the trimmed layers zeroed. cut at day = a source "
                        f"leaving the band (or merging) inside the window is compared only up to "
                        f"{BAND_EXIT_MARGIN_LAYERS} layers before its exit (its later power would "
                        f"alias back in on this grid). Gates: mm &le; {cfg.mm_tol:g}, |ratio - 1| "
                        f"&le; {cfg.ratio_tol:g}.")))
        sc = [r for r in records if r["step"] == "accuracy" and r["status"] == "ok"
              and r["params"].get("kind") == "scoring"]
        if sc:
            rows = [[fnum(r["days"], "g"), esc(r["params"]["lookup"]), r["params"]["rows"],
                     fnum(r["metrics"].get("lookup_vs_exact_max_abs"), ".3e"),
                     fnum(r["metrics"].get("median_abs_exact"), ".3e"),
                     fnum(r["metrics"].get("chunked_vs_exact_max_abs"), ".3e"),
                     fms(r["metrics"].get("lookup_get_ll_s")), fms(r["metrics"].get("lookup_fill_s")),
                     fms(r["metrics"].get("chunked_get_ll_s"))]
                    for r in sorted(sc, key=lambda r: (r["days"], r["params"]["lookup"]))]
            parts.append(panel(table(
                ["days", "lookup", "rows", "max|lnL - exact|", "median |exact|",
                 "chunked max|lnL - exact|", "get_ll", "fill", "chunked get_ll"], rows,
                caption="The scoring path against the exact container inner products of the dense "
                        "templates on one residual (two sources). kernel and python must agree.")))
        dat = [r for r in records if r["step"] == "data" and r["params"].get("kind") == "mojito"]
        if dat:
            rows = []
            for r in sorted(dat, key=lambda r: (r["days"], r["params"].get("src") or -1)):
                p, m = r["params"], r["metrics"]
                if r["status"] != "ok":
                    rows.append([fnum(r["days"], "g"), esc(p.get("src", "&ndash;")),
                                 (esc(r["status"]), "dim"),
                                 (esc((r.get("message") or "").splitlines()[0][:90]), "left dim")]
                                + ["&ndash;"] * 9)
                    continue
                lk, pr = m.get("lookup") or {}, m.get("production") or {}
                lmm = (lk.get("data") or {}).get("mm")
                pmm = (pr.get("data") or {}).get("mm")
                mvp = m.get("mm_vs_production")
                snr2 = float(m.get("data_snr") or 0.0) ** 2
                ok = lambda v, tol: "ok" if v is not None and v <= tol else "bad"  # noqa: E731
                oks = lambda v: ok(None if v is None else v * snr2, cfg.data_dlogl_tol)  # noqa
                rows.append([
                    fnum(r["days"], "g"), p["src"], "ok", (esc(p.get("brick") or ""), "left dim"),
                    fnum(m.get("data_snr"), ".4g"), fnum(m.get("snr_catalogue"), ".3g"),
                    (fnum(lmm, ".2e"), oks(lmm)),
                    fnum((lk.get("data") or {}).get("snr_ratio"), ".5f"),
                    (fnum(mvp, ".2e"), ok(mvp, cfg.data_mm_prod_tol)) if mvp is not None
                    else "&ndash;",
                    (fnum(pmm, ".2e"), oks(pmm)) if pmm is not None
                    else "&ndash;",
                    fnum(lk.get("t_get_ll_ms"), ".3g") + f" ({esc(lk.get('path', ''))})",
                    fms(pr.get("t_s")), fnum(m.get("band_exit_days"), ".0f")])
            parts.append("<h3>data: templates vs the mojito SOBHB bricks</h3>" + panel(table(
                ["days", "src", "status", "brick", "data SNR", "catalogue SNR", "lookup mm",
                 "lookup SNR ratio", "lookup vs prod mm", "production mm", "get_ll ms",
                 "production", "leaves band day"], rows,
                caption=f"Each source's own noiseless mojito stream on the run box, the window "
                        f"{cfg.start_offset_s:g} s after the brick start, the brick's orbits. mm = "
                        f"1 - &lt;d|h&gt;/sqrt(&lt;d|d&gt;&lt;h|h&gt;), noise-weighted, no "
                        f"maximisation. Gates: lookup and production mm x data SNR<sup>2</sup> "
                        f"&le; {cfg.data_dlogl_tol:g} (~|logL| against the stream); lookup vs "
                        f"production mm &le; {cfg.data_mm_prod_tol:g} unscaled (the lookup's own "
                        f"fidelity).")))
        if waveforms:
            figs = []
            gate_w = [w for w in waveforms if not w["label"].endswith("_mojito")]
            for w in [w for w in waveforms if w["label"].endswith("_mojito")]:
                figs.append(panel(waveform_figure(w, f"{w['days']:g} d {w['label']}"),
                                  f"{w['days']:g} d: the mojito stream against the production "
                                  "template (data step)."))
            waveforms = gate_w
            for d in sorted({w["days"] for w in waveforms}):
                ws = [w for w in waveforms if w["days"] == d]
                worst = max(ws, key=lambda w: float(np.max(w["mismatch"])))
                figs.append(panel(waveform_figure(worst, f"{d:g} d {worst['label']} (worst)"),
                                  f"{d:g} d: the source with the largest mismatch -- dense "
                                  "reference power, the lookup's difference map, and both "
                                  "profiles."))
                rest = [w for w in ws if w is not worst]
                if rest:
                    figs.append(details(f"{d:g} d: the other {len(rest)} sources",
                                        "".join(panel(waveform_figure(w, f"{d:g} d {w['label']}"))
                                                for w in rest)))
            parts.append("<h3>waveforms</h3>" + "".join(figs))
        return "".join(parts)
