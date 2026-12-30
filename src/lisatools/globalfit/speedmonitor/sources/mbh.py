"""MBH: the batched, windowed likelihood (``MBHBatchedLikeMove``) against the stock per-row path.

Installed port of ``scripts/mbh/mbh_batched_gpu_benchmark.py`` (speed) and
``scripts/mbh/mbh_batched_accuracy.py`` (accuracy), the two steps of
``scripts/mbh/mbh_speed_durations.sh``; the noise of ``mbh_harness_noise.py`` and
the brick / orbits helpers of ``mbh_cd1l_campaign.py`` /
``mbh_batched_mojito_check.py`` come from :mod:`..harness`. ONE merger-centred grid,
not a duration sweep (Mike, 2026-10-02: an MBH template is always the 90 d before /
10 d after its merger): ``days`` = 120 (``Nt = round(days * 86400 / (Nf * dt))``
layers, made even; ``Nf 1440``, ``dt 2.5 s`` = one-hour layers, Nt 2880) with the
merger ``merger_day`` = 100 d in; the common ``--days`` do not apply to MBH
(``laptop``: ``Nf 96``, ``dt 10 s``, 2 days, merger mid-grid -- the scripts' smoke):

**grid / source / orbits** -- a WDM grid on ``min_freq..max_freq`` with
``edge_crop`` layers cropped at each end (the run's active box) and the stock
fit's data window (Tukey ``alpha = 2 * taper_wavelets / Nt``). The source is a
mojito MBHB catalogue row (ids 16, 17 built in; others through ``catalogue``)
mapped to the waveform basis by the stock transform. ``orbits='equal-arm'``:
``EqualArmlengthOrbits``, the merger ``merger_day`` in (None: mid-grid), the data
start ``snap_frac * dt`` off the epoch lattice so the lattice snap is exercised
as on mojito. ``auto`` / ``l1`` / ``orbits_file``: the source's own MBHB L1 brick
(:func:`..harness.find_brick`) supplies the orbits
(:class:`..harness.WindowedL1Orbits`, the ltt table read over the grid's span
only) AND the time frame: with ``merger_day`` the grid starts that long before the
catalogue merger, shifted into the file near its ends (``centered_end_guard_s``
kept clear of the file end); with ``merger_day`` None the window starts
``start_offset_s`` after the brick start and a merger outside ``[start, end +
MBH_MERGER_TIME_BUFFER)`` (the production admission rule) is a ``skipped`` record. Every window is checked against its orbits' light-travel-time table
(:func:`..harness.check_window`): equal-arm ends at REF + 697.9 d, so a long
window placed past it is an ``error`` record. Noise everywhere:
:func:`..harness.harness_sensitivity` (scirdv1 XYZ, plus with ``foreground`` the
fitted tanh galactic foreground at ``Tobs = Nf Nt dt``).

**speed** -- ``n_containers`` walker containers each hold the injected truth (the
stock cross-check generator's template, so near-truth rows score near logL = 0,
where the accuracy guard means something); the rows are near-truth jitters
spread round-robin over the walkers. STOCK (``MBH_LIKELIHOOD=full``):
``compute_acs_like`` one row per call through the stock ``PhenomTHMTDIWaveform``
(``get_mbh_phenom_wave_gen``), per response order x phentax T (``default`` =
``MBH_DEFAULT_WAVEFORM_DURATION``, ``window`` = window_before). BATCHED:
``MBHBatchedLikeMove.compute_like`` at ``batch_max_size`` B over ``N = max(2B,
min_rows)`` rows (B ascending), plus the per-walker expose / fold. Per
configuration: s/row (median of ``reps`` un-instrumented passes; the first call of
the shape -- the JIT compile -- is timed separately and kept out), the
device-synced stage split of one more, instrumented pass (instance wraps,
restored afterwards), memory (:class:`.._timing.MemProbe`), OOM (recorded; B
stops growing), and the accuracy guard: max |logL batched - logL stock| on the
first ``n_accuracy`` rows, the stock side being the move's own cross-check
(T = window_before, lattice-snapped epoch, the batched order).

**accuracy** -- per source (``accuracy_sources``, default the speed source): the
truth row and the near rows (t_plunge +/- ``near_dt``, distance x (1 +/-
``near_dist``), phi_ref +/- ``near_phi``); the batched template of ALL rows from
ONE windowed call (t_plunge - snap, as the move generates) against two stock
references: ``stock90`` (snapped epoch, T = window_before, the batched order --
THE ACCEPTANCE GATES ON IT) and ``prod`` (unsnapped, T =
``MBH_DEFAULT_WAVEFORM_DURATION``, order ``prod_order`` -- information: a 30-d
template differs from a 90-d one by model, not by batching). The data are the
reference's own truth template (so logL_R(truth) = 0), in the move's convention.

Record keys. speed, label ``stock o8 T30.44d`` / ``batched o8 B=8`` (``params``: the
grid / window / source / orbits / noise of :meth:`_Context.params` plus ``kind``
stock | batched, ``order``, ``T_days``, ``B``, ``rows``, ``snr``, ``geometry``):
``metrics`` ``s_per_row s_per_row_passes first_call_s s_per_row_instrumented
stages_s_per_row{pol,resp,onset,xform,like|score} stage_calls jit_compile_est_s
instrumented_vs_clean_max_abs_dlogL mem{rss_peak_gb, jax_*_gb, cupy_pool_*_gb,
device_{base,peak,peak_delta,total}_gb}``; stock adds ``logL``; batched adds
``expose_s_per_walker fold_s_per_walker move_telemetry{gen_s_per_row,
score_s_per_row,chunks,fallbacks,outside_box,outside_data} n_batch_fallbacks
accuracy{max_abs_dlogL,dlogL,logL_batched,logL_stock,ok} first_B
max_abs_dlogL_vs_first_B``. Label ``accuracy reference`` (kind
accuracy_reference): ``s_per_row logL``. accuracy, label ``stock90 row0 truth``
(kind accuracy_row; ``src<id> `` prefixed for an extra source): ``dlogL logL_ref
logL_batched mismatch kept_layer_rel_err ref_power_outside_box
ref_snr2_outside_box delta_norm snr_ref snr_batched snr data_snr
vs_ref{mm,logL,snr_ratio,snr} ref_s`` (``snr`` = sqrt<h|h> of the batched template,
``vs_ref`` = it scored against d = R(truth), as mbh_batched_accuracy.py names it);
label ``source`` (kind accuracy_source): ``passed max_abs_dlogL_stock90
max_mismatch_stock90 max_abs_dlogL_prod max_mismatch_prod mm_vs_production snr
data_snr batched_s batched_rows``.

Regression rules (the MBH session's, for a baseline comparison on the same GPU
model and grid): batched s/row at B = 8 more than 10 % above the baseline; any
accuracy breach; any batch fallback; the device-memory delta at B = 8 more than
20 % above the baseline; an OOM at B <= 16 (a gating check here).
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .._metrics import DAY, fval, harness_sensitivity, host, noise_record
from .._timing import is_oom
from ..config import SourceConfig, knob
from ..harness import (MOJITO_REFERENCE_TIME, brick_sampling, check_window, find_brick,
                       window_start)
from .base import SourceBench, _check, _headline

__all__ = ["MBHConfig", "MBHBench", "CATALOGUE"]

HIGHER_MODES = (21, 33, 44)
#: temperature controls of the benchmark move (its test pattern); rows carry no rung
NTEMPS = 2
#: ltt kept beyond the grid's span and the merger [s] (mbh_cd1l_campaign.LTT_PAD)
LTT_PAD = 1.0e5
_TP = 10  # waveform-basis column of t_plunge (seconds after the epoch)

#: Mojito light v1.0.0 MBHB catalogue rows (mbhb_cat_mojito_lite_processed_MT_rounding_fixed.hdf5,
#: ``Binaries/<key>[id]``); only the fields ``mbh_catalogue_to_sampling_basis`` reads.
CATALOGUE = {
    16: dict(
        PrimaryMassSSBFrame=6353521.768, SecondaryMassSSBFrame=3319445.8880000003,
        PrimarySpinCompZ=0.0003555296777408, SecondarySpinCompZ=-0.0280261424292837,
        LuminosityDistance=106935.41534217342, PhaseReferenceSourceFrame=1.2966745697150712,
        InclinationAngle=2.0740226223532474, RightAscension=4.681322677930459,
        Declination=-1.2794628331819926, PolarisationAngle=1.1825694997845275,
        TimeCoalescencePhenomTPHMSSBFrame=9623901.030910421,
    ),
    17: dict(
        PrimaryMassSSBFrame=10458801.18, SecondaryMassSSBFrame=1136216.72,
        PrimarySpinCompZ=0.7266097066250652, SecondarySpinCompZ=0.6075579778343494,
        LuminosityDistance=19711.808522203224, PhaseReferenceSourceFrame=-0.9410828143915088,
        InclinationAngle=1.2292883576129234, RightAscension=3.9808371911125615,
        Declination=0.12866767841950486, PolarisationAngle=1.364812645877738,
        TimeCoalescencePhenomTPHMSSBFrame=50588600.32974778,
    ),
}

#: the scripts' explanatory notes (shown as captions on the page)
NOTES = dict(
    orbits="orbits: the response cost is insensitive to the orbit model (the same pyResponseTDI "
           "kernel over the same sample count; only the tabulated positions / light-travel times "
           "differ), so EqualArmlengthOrbits timings stand for the mojito L1 orbits; "
           "orbits=auto|l1 or orbits_file switch to the source's brick (WindowedL1Orbits, "
           "frame='icrs').",
    s_per_row="s/row: median of the un-instrumented passes after one warm-up call (the JIT) of "
              "the same shape; the first call is reported separately (1st call) and excluded "
              "from s/row.",
    stages="stage columns: s/row of one more pass with a device synchronize at every stage "
           "boundary; other = instrumented s/row - sum(stages) (host overhead, stacking, "
           "placement).",
    batched_stages="batched stages: pol = _aligned_polarizations (phentax), resp(+onset) = "
                   "_apply_response + _zero_onset_warmup, xform = MBHWindowedWDMSignalGen."
                   "_to_domain (segment transform), score = MBHBatchedLikeMove._score_templates. "
                   "stock: pol = wave_gen, resp = _apply_response, xform = _td_to_output_domain "
                   "(full-grid WDM), like = template_likelihood.",
    memory="memory: CuPy pool total_bytes at the configuration's end (pool freed before each "
           "configuration); JAX peak is process-lifetime (B ascending; +inc = the increase in "
           "this configuration); device peak from cudaMemGetInfo every sample_ms (+delta over "
           "the configuration's starting usage).",
    accuracy="accuracy guard: max |logL batched - logL stock| on the first rows; stock = the "
             "move's cross-check generator (T = window_before, snapped epoch, batched order).",
    clear_jax_caches="clear_jax_caches: jax.clear_caches() after EVERY generation and between "
                     "configurations (host-RAM relief for an un-jitted phentax; its cost is "
                     "inside the timings).",
    cpu="CPU backend: proves the paths end to end; NOT a performance measurement (an "
        "un-jitted phentax is eager op-by-op dispatch, dominates every row, and '1st call' "
        "contains no compile).",
)


@dataclass
class MBHConfig(SourceConfig):
    """MBH batched windowed likelihood vs the stock per-row path (mbh_batched_gpu_benchmark.py,
    mbh_batched_accuracy.py)."""

    PRESETS = {
        # the scripts' smoke (WindowedGridAlignedPhentaxTest geometry): 2 days at dt 10 s
        # (960-s layers; Nt 180), T = 12 h, windows scaled to match; min_freq = layer 3
        # (layer 1 borders DC, where the instrument PSD diverges); orbits on a 600-s grid
        # (the default 50-s grid over the 5-yr equal-arm file is ~2 GB of host RAM); JAX
        # caches cleared after every generation (an un-jitted phentax grows ~0.3 GB per
        # call until cleared); no warm expose/fold; accuracy: one near row, a 1-d
        # "production" T in place of 30.44 d (6 h was zeroed by the 15000-s onset warm-up).
        "laptop": dict(
            days=(2.0,), merger_day=None, reps=1, dt=10.0, nf=96, min_freq=1.1e-3, max_freq=2.5e-2, edge_crop=4,
            orbits_dt=600.0, taper_wavelets=2, window_before_days=0.5,
            window_after_days=4.0 / 24, window_pad_days=2.0 / 24, window_margin_days=1.0 / 24,
            batch_sizes=(1, 2), min_rows=4, stock_orders=(8,), stock_T_days=("window",),
            stock_rows=2, n_containers=2, n_accuracy=2, clear_jax_caches=True,
            warm_expose_fold=False, near=1, prod_T_days="1", orbits="equal-arm",
            accuracy_sources=(),
        ),
    }

    # ---- grid (defaults: the production 6-month run, submit_gf_6mo_v9_4gpu.sh)
    nf: int = knob(1440, "WDM frequency layers (Nt = round(days * 86400 / (nf * dt)), made even)",
                   type="int")
    dt: float = knob(2.5, "sample spacing [s]", type="float")
    min_freq: float = knob(2.5e-4, "band low edge [Hz] (the v9 6-month launcher's MIN_FREQ; "
                                   "must resolve to WDM layer >= 2)", type="float")
    max_freq: float = knob(2.5e-2, "band high edge [Hz] (MAX_FREQ)", type="float")
    edge_crop: int = knob(60, "EDGE_CROP_WAVELETS: layers cropped at each grid end (the active "
                              "time box)", type="int")
    taper_wavelets: int = knob(2, "WINDOW_TAPER_WAVELETS: data-window Tukey alpha = 2 K / Nt",
                               type="int")
    window_alpha: Optional[float] = knob(None, "explicit data-window Tukey alpha (overrides "
                                               "taper_wavelets; None: from the taper)",
                                         type="float")
    foreground: bool = knob(True, "noise weighting: XYZ2 scirdv1 + the fitted tanh galactic "
                                  "foreground at Tobs = Nf*Nt*dt (off: the instrument alone)",
                            type="bool")
    # ---- MBH window / generator
    window_before_days: float = knob(90.0, "MBH_WINDOW_BEFORE_DAYS: kept box before the merger "
                                           "(also the batched / stock90 phentax T)",
                                     type="float")
    window_after_days: float = knob(10.0, "MBH_WINDOW_AFTER_DAYS: kept box after the merger",
                                    type="float")
    window_pad_days: float = knob(4.0, "MBH_WINDOW_PAD_DAYS: discarded segment pad each side",
                                  type="float")
    window_margin_days: float = knob(1.0, "MBH_WINDOW_MARGIN_DAYS: box margin each side",
                                     type="float")
    buffer_time: float = knob(15000.0, "response buffer_time [s] (also the check_window buffer)",
                              type="float")
    order: int = knob(8, "batched response order (MBH_RESPONSE_ORDER)", type="int")
    window_decimate: int = knob(int(os.environ.get("MBH_WINDOW_DECIMATE", "1")),
                                "batched window decimation factor (MBH_WINDOW_DECIMATE): "
                                "generator, response and segment transform at decim*dt on "
                                "Nf/decim layers; the epoch snaps onto the decim*dt lattice "
                                "(the stock "
                                "references too, as in the run) [env MBH_WINDOW_DECIMATE]",
                                type="int")
    # ---- sweep
    days: tuple = knob((120.0,), "the merger-centred grid's length [days] (ONE grid, no sweep; "
                                 "the common --days do not apply to MBH)", type="float", seq=True)
    reps: int = knob(1, "clean timed passes per configuration, s/row = their median (the "
                        "scripts time one pass; 0: the common --reps)", type="int")
    batch_sizes: tuple = knob((1, 2, 4, 8, 16, 32), "batch_max_size B values (run ascending; "
                                                    "mbh_speed_durations.sh CHUNKS)",
                              type="int", seq=True)
    min_rows: int = knob(32, "rows per batched pass: N = max(2B, min_rows), rounded up to a "
                             "multiple of B", type="int")
    stock_orders: tuple = knob((8,), "stock response orders (8 = production; 30 only historical)",
                               type="int", seq=True)
    stock_T_days: tuple = knob(("default", "window"),
                               "stock phentax T per configuration: 'default' "
                               "(MBH_DEFAULT_WAVEFORM_DURATION = YRSID/12 = 30.44 d), 'window' "
                               "(window_before) or days", seq=True)
    stock_rows: int = knob(3, "timed stock rows per pass, after one warm-up row "
                              "(mbh_speed_durations.sh REPS)", type="int")
    n_containers: int = knob(4, "walker containers (rows assigned round-robin)", type="int")
    n_accuracy: int = knob(3, "rows in the speed step's accuracy guard", type="int")
    acc_tol: float = knob(0.5, "max |dlogL| (guard and acceptance; the move's MBH_CHECK_LL_TOL)",
                          type="float")
    skip_stock: bool = knob(False, "skip the stock configurations", type="bool")
    skip_batched: bool = knob(False, "skip the batched sweep", type="bool")
    warm_expose_fold: bool = knob(True, "one untimed expose/fold pair before the timed one",
                                  type="bool")
    clear_jax_caches: bool = knob(False, "jax.clear_caches() after every generation and between "
                                         "batched configurations (host-RAM relief for an "
                                         "un-jitted phentax; laptop only)", type="bool")
    # ---- source / orbits
    source_id: int = knob(16, "mojito MBHB id of the speed source (16, 17 built in; others need "
                              "catalogue)", type="int")
    catalogue: str = knob("", "mojito MBHB catalogue hdf5 (reads Binaries/<key>[source_id]; "
                              "empty: the built-in rows)")
    epoch: float = knob(MOJITO_REFERENCE_TIME, "waveform_t0: the epoch t_plunge is relative to "
                                               "(MOJITO_REFERENCE_TIME)", type="float")
    merger_day: Optional[float] = knob(100.0, "merger position in the grid [days] (equal-arm: "
                                              "placed there; brick: the grid is centred on the "
                                              "catalogue merger this far in, shifted into the file "
                                              "near its ends; None: mid-grid / brick start + "
                                              "start_offset_s with the admission rule)",
                                       type="float")
    centered_end_guard_s: float = knob(86400.0, "brick, merger-centred: a grid shifted against the "
                                                "file end stops this far before it (ltt cover)",
                                       type="float")
    snap_frac: float = knob(0.2, "equal-arm: data_t0 offset from the epoch lattice, in dt (0.2 -> "
                                 "+0.5 s at 2.5 s, as mojito)", type="float")
    orbits: str = knob("auto", "equal-arm (synthetic placement), auto (the source's mojito "
                                    "MBHB L1 brick when found, else equal-arm) or l1 (the brick, "
                                    "required): with a brick the orbits are its "
                                    "WindowedL1Orbits(frame='icrs') and the window starts "
                                    "start_offset_s after its start",
                       choices=("equal-arm", "auto", "l1"))
    orbits_file: str = knob("", "this mojito MBHB L1 brick for the speed source (overrides the "
                                "orbits search for source_id)")
    l1_dir: str = knob("", "the only place orbits=auto/l1 look for bricks (empty: "
                           "MOJITO_LIGHT_PATH/data/MBHB/L1, MOJITO_DATA_PATH, MOJITO_INFO_PATH, "
                           "the catalogue's root)")
    start_offset_s: float = knob(float(os.environ.get("START_OFFSET_S", "5e4")),
                                 "brick with merger_day None: window start after the brick's "
                                 "tdis t0 [s] (env START_OFFSET_S; production MBH starts at the "
                                 "file start, 0)", type="float")
    orbits_dt: float = knob(0.0, "EqualArmlengthOrbits grid step [s] (0: the library default "
                                 "50-s linear-interp grid)", type="float")
    jitter_scale: float = knob(1.0, "scale of the speed rows' near-truth jitter", type="float")
    seed: int = knob(0, "jitter seed", type="int")
    # ---- accuracy (mbh_batched_accuracy.py)
    accuracy_sources: tuple = knob((16, 17), "mojito MBHB ids of the accuracy step (empty: "
                                             "source_id; mbh_speed_durations.sh SRCS)",
                                   type="int", seq=True)
    near: int = knob(2, "near-truth rows: 2 = +/-, 1 = + only, 0 = truth only", type="int",
                     choices=(0, 1, 2))
    near_dt: float = knob(0.3, "near rows: t_plunge offset [s]", type="float")
    near_dist: float = knob(5e-4, "near rows: fractional distance offset", type="float")
    near_phi: float = knob(2e-3, "near rows: phi_ref offset [rad]", type="float")
    prod_T_days: str = knob("default", "production reference phentax T: 'default' "
                                       "(MBH_DEFAULT_WAVEFORM_DURATION = 30.44 d) or days")
    prod_order: int = knob(8, "production reference response order", type="int")
    ref_order: int = knob(0, "the gating stock90 reference's response order (0: the batched "
                             "order)", type="int")
    skip_prod: bool = knob(False, "only the gating stock90 reference", type="bool")
    mm_tol: float = knob(1e-6, "acceptance: mismatch vs stock90 below this", type="float")
    # ---- checks / headlines
    headline_batch: int = knob(8, "the B the speedup / memory checks and KPIs quote (else the "
                                  "largest swept B below it)", type="int")
    oom_gate_batch: int = knob(16, "gating: no OOM at B <= this", type="int")
    min_speedup: float = knob(1.0, "gate: batched s/row at headline_batch must beat the stock "
                                   "reference by more than this factor", type="float")


class _NotAdmitted(Exception):
    """The merger falls outside the brick-placed window under the production admission rule
    (``window_start <= t_merge < window_end + MBH_MERGER_TIME_BUFFER``)."""


@dataclass
class _Context:
    """One (duration, source): grid, placement, orbits, noise (the scripts' ``Ctx``)."""

    days: float
    source_id: int
    nf: int
    nt: int
    dt: float
    nt_note: str
    min_freq: float
    max_freq: float
    buffer_time: float
    window_alpha: float
    w_before: float
    w_after: float
    w_pad: float
    w_margin: float
    epoch: float
    cat_src: str
    truth: np.ndarray
    data_t0: float
    t_merge_abs: float
    t0_snapped: float
    snap: float
    placement: str
    td: object
    wdm: object
    orbits: object
    orbits_desc: str
    noise: dict
    brick: Optional[str] = None
    brick_t0: Optional[float] = None
    start_offset_s: Optional[float] = None
    decimate: int = 1

    @property
    def n(self) -> int:
        return self.nf * self.nt

    @property
    def tobs(self) -> float:
        return self.n * self.dt

    @property
    def layer(self) -> float:
        return self.nf * self.dt

    @property
    def xp(self):
        return self.wdm.xp

    def params(self, cfg: MBHConfig) -> dict:
        w = self.wdm
        return dict(
            nf=self.nf, nt=self.nt, dt=self.dt, tobs_days=self.tobs / DAY, layer_s=self.layer,
            nt_note=self.nt_note, active_f=[int(w.ind_min_f), int(w.ind_max_f)],
            active_t=[int(w.ind_min_t), int(w.ind_max_t)], min_freq=self.min_freq,
            max_freq=self.max_freq, edge_crop=int(cfg.edge_crop), window_alpha=self.window_alpha,
            window_days=dict(before=self.w_before / DAY, after=self.w_after / DAY,
                             pad=self.w_pad / DAY, margin=self.w_margin / DAY),
            buffer_time=self.buffer_time, batched_order=int(cfg.order),
            source_id=self.source_id, catalogue_source=self.cat_src, epoch=self.epoch,
            data_t0=self.data_t0, snap=self.snap, t0_snapped=self.t0_snapped,
            merger_day=(self.t_merge_abs - self.data_t0) / DAY, placement=self.placement,
            brick=None if self.brick is None else os.path.basename(self.brick),
            brick_t0=self.brick_t0, start_offset_s=self.start_offset_s, orbits=self.orbits_desc,
            decimate=int(self.decimate), **self.noise)


# ---- builders (module functions of the scripts) ------------------------------------------
def _grid(days: float, cfg: MBHConfig) -> tuple:
    """``(nf, nt, dt, note)``: ``Nt = round(days * 86400 / (Nf dt))``, made even (WDMSettings)."""
    nf, dt = int(cfg.nf), float(cfg.dt)
    nt = int(round(float(days) * DAY / (nf * dt)))
    note = ""
    if nt % 2:
        note = f"Nt {nt} -> {nt - 1} (WDMSettings needs an even layer count)"
        nt -= 1
    if nt < 2:
        raise ValueError(f"{days:g} d at Nf {nf} x dt {dt} s is less than two layers")
    return nf, nt, dt, note


def _load_catalogue(path: str, source_id: int) -> tuple:
    """``(catalogue row, description)``: ``Binaries/<key>[source_id]`` of ``path`` (numeric
    fields, as ``L1DataLoader.load_single_binary``) or the built-in row."""
    if path:
        import h5py

        with h5py.File(path, "r") as f:
            g = f["Binaries"]
            cat = {}
            for k in g.keys():
                v = np.asarray(g[k][int(source_id)])
                if v.dtype.kind in "fiu":
                    cat[k] = float(v)
        return cat, f"{os.path.basename(path)}[{source_id}]"
    if int(source_id) not in CATALOGUE:
        raise ValueError(f"MBHB id {source_id} is not built in ({sorted(CATALOGUE)}); pass "
                         "--mbh-catalogue")
    return dict(CATALOGUE[int(source_id)]), f"built-in mojito MBHB id {source_id}"


def _merger_time_buffer() -> float:
    """The production admission buffer (``SourceMBHSettings.mbh_merger_time_buffer``; env)."""
    from lisatools.globalfit.stock.erebor.source_runtime import SourceMBHSettings

    return float(SourceMBHSettings().mbh_merger_time_buffer)


def _jitter_rows(truth, n: int, scale: float, seed: int) -> np.ndarray:
    """Row 0 = truth; rows 1.. = NEAR-truth jitters (logL within O(1-10) of the truth at
    SNR ~ 500): the region a sampler scores and where the accuracy guard means something."""
    rng = np.random.default_rng(seed)
    rows = np.tile(np.asarray(truth, dtype=np.float64), (n, 1))
    # waveform basis: m1 m2 s1z s2z dist[Mpc] phi_ref inc psi ra dec t_plunge
    rel = np.array([1e-6, 1e-6, 0, 0, 5e-4, 0, 0, 0, 0, 0, 0]) * scale
    add = np.array([0, 0, 1e-5, 1e-5, 0, 2e-3, 1e-4, 1e-4, 1e-5, 1e-5, 0.3]) * scale
    u = rng.uniform(-1.0, 1.0, size=(n - 1, rows.shape[1]))
    rows[1:] *= 1.0 + rel * u
    rows[1:] += add * u
    return rows


def _accuracy_rows(truth, cfg: MBHConfig) -> tuple:
    """``(rows, kinds)``: the truth, then the near rows (+ first)."""
    rows, kinds = [np.array(truth, dtype=np.float64)], ["truth"]
    for sgn in (+1.0, -1.0)[: int(cfg.near)]:
        r = np.array(truth, dtype=np.float64)
        r[_TP] += sgn * float(cfg.near_dt)
        r[4] *= 1.0 + sgn * float(cfg.near_dist)
        r[5] += sgn * float(cfg.near_phi)
        rows.append(r)
        kinds.append("near")
    return np.stack(rows), kinds


def _rows_for(B: int, min_rows: int) -> int:
    n = max(2 * int(B), int(min_rows))
    return int(-(-n // int(B)) * int(B))


def _T_list(tokens, cx: _Context) -> list:
    """``[(token, T seconds)]`` of ``stock_T_days`` tokens."""
    from lisatools.globalfit.stock.erebor.source_runtime import MBH_DEFAULT_WAVEFORM_DURATION

    out = []
    for tok in tokens:
        tok = str(tok).strip()
        if not tok:
            continue
        if tok == "default":
            out.append((tok, float(MBH_DEFAULT_WAVEFORM_DURATION)))
        elif tok == "window":
            out.append((tok, cx.w_before))
        else:
            out.append((tok, float(tok) * DAY))
    return out


def _cache_relief(fn, on: bool):
    """``fn`` followed by ``jax.clear_caches()`` -- ONLY with ``clear_jax_caches`` (laptop).

    An eager (un-jitted) phentax grows the footprint ~0.3 GB per call at the SAME shapes
    (the ``fori_loop`` body is a fresh closure per call, compiled and retained) until the
    caches are cleared. Never on a GPU run: it would throw away the compiled phentax."""
    if not on:
        return fn

    def relieved(*a, **k):
        try:
            return fn(*a, **k)
        finally:
            import jax

            jax.clear_caches()

    return relieved


def _clock(fn, sync) -> tuple:
    """``(fn(), seconds)`` with a device sync before and after."""
    from .._timing import timed

    keep = []
    t = timed(fn, sync, 0, keep)
    return keep[0], t.cold


def _stock_gen(cx: _Context, waveform_t0: float, T: float, order: int, backend: str):
    """The stock ``PhenomTHMTDIWaveform`` through the stock builder itself."""
    from lisatools.globalfit.stock.erebor import wrappers

    return wrappers.get_mbh_phenom_wave_gen(
        data_td_settings=cx.td, waveform_t0=float(waveform_t0), dt=cx.dt, orbits=cx.orbits,
        output_domain_settings=cx.wdm, tukey_alpha=cx.window_alpha, force_backend=backend,
        waveform_duration=float(T), data_span=cx.tobs, higher_modes=HIGHER_MODES,
        phenom_tol=1e-12, start_freq=7e-5, response_order=int(order), buffer_time=cx.buffer_time,
        tdi_gen_str="2nd generation", tdi_chan="XYZ", min_freq=cx.min_freq,
        max_freq=cx.max_freq,
    )


def _evict_stock_gen(gen) -> None:
    """Drop ``gen`` from the stock builder's cache (nothing else keeps it alive)."""
    from lisatools.globalfit.stock.erebor import wrappers

    cache = wrappers._MBH_PHENOM_GEN_CACHE
    for k, v in list(cache.items()):
        if v is gen:
            del cache[k]


def _windowed_adapter(cx: _Context, order: int, backend: str) -> tuple:
    """``(windowed generator, adapter, geom, geometry)``: a mirror of
    ``source_runtime.get_mbh_windowed_gen`` (same generator kwargs), the window set on the
    truth merger (``mbh_window_layers``), its geometry for the records."""
    from lisatools.domains import TDSettings
    from lisatools.globalfit.moves.mbhbatchedmove import mbh_window_layers
    from lisatools.sources.batching import MBHWindowedWDMSignalGen
    from lisatools.sources.bbh.gridaligned import WindowedGridAlignedMBHWaveform

    decim = int(cx.decimate)
    # MBH_WINDOW_DECIMATE: the window's generator / response / transform on the decim*dt lattice
    gen_td = cx.td if decim == 1 else TDSettings(cx.n // decim, cx.dt * decim, t0=cx.data_t0,
                                             force_backend=backend)
    gen = WindowedGridAlignedMBHWaveform(
        waveform_kwargs=dict(higher_modes=list(HIGHER_MODES), include_negative_modes=True,
                             t_low_fit=True, coarse_grain=False, atol=1e-12, rtol=1e-12),
        Tobs=cx.w_before, start_freq=7e-5, use_reference_time=True, waveform_t0=cx.t0_snapped,
        data_td_settings=gen_td, tdi_generation="2nd generation", tdi_channels="XYZ",
        sampling_frequency=1.0 / gen_td.dt, orbits=cx.orbits, order=int(order),
        tukey_alpha=cx.window_alpha, stft_dt=None, freq_min=cx.min_freq, freq_max=cx.max_freq,
        fft_batch_size=1, buffer_time=cx.buffer_time, output_domain_settings=cx.wdm,
        force_backend=backend,
    )
    # the wiring passes the absolute layer-0 time explicitly; here wdm.t0 IS data_t0 either way
    extra = {} if decim == 1 else dict(decimate=decim)
    adapter = MBHWindowedWDMSignalGen(gen, cx.wdm, nchannels=3, tukey_alpha=cx.window_alpha,
                                      t0_abs=float(cx.data_t0), **extra)
    adapter.waveform_t0 = cx.t0_snapped
    adapter.t_plunge_snap = cx.snap
    geom = mbh_window_layers(cx.wdm, cx.t_merge_abs, cx.w_before, cx.w_after, cx.w_pad,
                             cx.w_margin)
    adapter.set_window(geom["n_start"], geom["Nt_keep"], geom["n_pad_lo"], geom["n_pad_hi"])
    w = cx.wdm
    geometry = dict(geom, **adapter.geometry)
    spec = getattr(gen, "window_spec", None)
    geometry.update(
        merger_layer=(cx.t_merge_abs - cx.data_t0) / cx.layer,
        box_clamped_lo=bool(geom["n_start"] == int(w.ind_min_t)),
        box_clamped_hi=bool(geom["n_start"] + geom["Nt_keep"] == int(w.ind_max_t) + 1),
        segment_samples=int(cx.nf * adapter.geometry["Nt_seg"]),
        lattice_samples=None if spec is None else int(spec[1]), grid_samples=int(cx.n),
    )
    return gen, adapter, geom, geometry


def _batched_move(cx: _Context, cfg: MBHConfig, acs, adapter, ref_gen, B: int):
    """``MBHBatchedLikeMove`` built as tests/test_mbh_batched_move.py builds it; its
    ``waveform_gen`` is the production cross-check generator (snapped stock, T = window_before)."""
    from eryn.moves import StretchMove
    from eryn.prior import ProbDistContainer, uniform_dist

    from lisatools.globalfit.moves.mbhbatchedmove import MBHBatchedLikeMove

    nw = int(cfg.n_containers)
    betas = 1 / 1.2 ** np.arange(NTEMPS)
    priors = {"mbh": ProbDistContainer({i: uniform_dist(-1e10, 1e10) for i in range(11)})}
    move = MBHBatchedLikeMove(
        "mbh", (NTEMPS, nw, 1, 11),
        _cache_relief(ref_gen.get_signals_for_residuals, cfg.clear_jax_caches), {}, {}, acs, 1,
        None, priors, [(StretchMove(), 1.0)], betas_all=np.tile(betas, (1, 1)),
        batched_gen=adapter, batch_max_size=int(B), name=f"mbh batched bench B={B}",
        window_before=cx.w_before, window_after=cx.w_after, window_pad=cx.w_pad,
        window_margin=cx.w_margin,
    )
    move._current_leaf = 0
    if cfg.clear_jax_caches:  # laptop only: every batched generation (scoring AND fill)
        move._generate = _cache_relief(move._generate, True)
    return move


def _row_metrics(ac_data, dd: float, sens, h_ref, h_b, box: slice) -> dict:
    """Batched ``h_b`` (kept box) vs reference ``h_ref`` (active box); the data of ``ac_data``
    (``<d|d>`` = ``dd``) are the reference's truth template.

    Besides the acceptance quantities, the EMRI / SOBBH harness names with d = R(truth) over
    the active box and h = the batched template: ``snr`` = sqrt<h|h>, ``data_snr`` =
    sqrt<d|d>, ``vs_ref`` (mbh_batched_accuracy.py's name) = ``mm`` 1 - <d|h>/sqrt(<d|d><h|h>) (so it also charges the
    reference's power outside the kept box, unlike ``mismatch``), ``logL`` -1/2<d-h|d-h>,
    ``snr_ratio`` sqrt(<h|h>/<d|d>), ``snr``."""
    from lisatools.analysiscontainer import AnalysisContainer
    from lisatools.domains import WDMSignal

    xp = h_ref.settings.xp
    r_box = xp.ascontiguousarray(h_ref.arr[..., box])
    hr = np.asarray(host(h_ref.arr))
    hb = np.asarray(host(h_b.arr))
    scale = float(np.abs(hr).max())
    p = hr * hr
    p_tot = float(p.sum())
    ll_ref = fval(ac_data.template_likelihood(h_ref))
    ll_b = fval(ac_data.template_likelihood(h_b))
    dh_b = fval(ac_data.template_inner_product(h_b))
    ac_ref = AnalysisContainer(h_ref, sens)
    hh_ref = fval(ac_ref.inner_product())
    hh_ref_box = fval(ac_ref.template_inner_product(WDMSignal(r_box, h_b.settings)))
    overlap = fval(ac_ref.template_inner_product(h_b, normalize=True))
    snr_b = fval(ac_ref.template_snr(h_b)[0])
    dnorm = fval(ac_data.template_snr(WDMSignal(h_b.arr - r_box, h_b.settings))[0])
    nan = float("nan")
    data_snr = float(np.sqrt(max(dd, 0.0)))
    return dict(
        # an all-zero reference makes every number below vacuous; a gating one FAILS the source
        degenerate_reference=bool(hh_ref <= 0.0),
        logL_ref=ll_ref, logL_batched=ll_b, dlogL=ll_b - ll_ref, mismatch=1.0 - overlap,
        kept_layer_rel_err=float(np.abs(hb - hr[..., box]).max()) / scale if scale > 0 else nan,
        ref_power_outside_box=float(p_tot - p[..., box].sum()) / p_tot if p_tot > 0 else nan,
        ref_snr2_outside_box=1.0 - hh_ref_box / hh_ref if hh_ref > 0 else nan,
        delta_norm=dnorm, snr_ref=float(np.sqrt(max(hh_ref, 0.0))), snr_batched=snr_b,
        snr=snr_b, data_snr=data_snr,
        vs_ref=dict(mm=1.0 - dh_b / (data_snr * snr_b) if data_snr > 0 and snr_b > 0 else nan,
                    logL=ll_b, snr_ratio=snr_b / data_snr if data_snr > 0 else nan, snr=snr_b),
    )


def _noise_label(noise: dict) -> str:
    t = noise.get("tobs_s")
    return noise["noise"] + ("" if t is None else f" (Tobs {t:.0f} s = {t / DAY:.2f} d)")


class MBHBench(SourceBench):
    name = "mbh"
    title = "MBH batched windowed likelihood"
    Config = MBHConfig
    replaces = ("scripts/mbh/mbh_batched_gpu_benchmark.py", "scripts/mbh/mbh_batched_accuracy.py",
                "scripts/mbh/mbh_harness.py",
                "scripts/mbh/mbh_speed_durations.sh (speed + accuracy steps)",
                "scripts/mbh/submit_mbh_batched_gpu_benchmark.sh")
    description = (
        "<p><b>New:</b> <code>MBHBatchedLikeMove</code>, the batched windowed likelihood "
        "(<code>MBH_LIKELIHOOD=batched</code>): <code>batch_max_size</code> rows per phentax "
        "launch on a merger-centred window (90 d before / 10 d after the merger, 1 d margins, "
        "clamped to the active box) through <code>WindowedGridAlignedMBHWaveform</code> + "
        "<code>MBHWindowedWDMSignalGen</code> (a segment WDM transform, 4 d pads cropped), every "
        "row scored on its own container&rsquo;s sub-box. <b>Baseline:</b> the stock per-row "
        "path (<code>MBH_LIKELIHOOD=full</code>: <code>PhenomTHMTDIWaveform</code> through the "
        "container path, full-grid WDM transform), measured in the same harness on the same "
        "containers. <b>Accuracy:</b> the batched template against two stock references &mdash; "
        "<code>stock90</code> (the move&rsquo;s own cross-check: snapped epoch, T = "
        "window_before, the batched order; <b>gates</b>) and <code>prod</code> (the production "
        "default: unsnapped, T = 30.44 d, order 8; information &mdash; the difference from a "
        "30-d template is the model, the inspiral 30-90 d before merger, not batching). "
        "<b>Data step</b> (mbh_cd1l_campaign.py against the real mojito MBHB streams): drawn "
        "from its outputs (<code>ingest</code>); not yet measured in-process.</p>")

    def __init__(self, ctx, cfg):
        super().__init__(ctx, cfg)
        from .._timing import MemProbe

        self._mem = ctx.mem if ctx.mem is not None else MemProbe(self.device)
        self._cache_ctx = None        # ((days, source_id), _Context): one at a time
        self._cache_orbits = None     # (key, orbits): one at a time
        self._cache_truth = {}        # source_id -> (catalogue description, truth row)
        self._cache_bricks = {}       # source_id -> brick path or None

    def durations(self) -> list:
        """The merger-centred grid length(s) of the knob block: MBH never sweeps the common
        ``--days`` (its template is always the 90 d before / 10 d after the merger)."""
        return [float(d) for d in self.cfg.days]

    # ---- shared builders ----------------------------------------------------------------
    def _truth(self, sid: int) -> tuple:
        if sid not in self._cache_truth:
            from lisatools.globalfit.recipe import mbh_catalogue_to_sampling_basis
            from lisatools.globalfit.stock.erebor import make_mbh_transform_container

            cat, src = _load_catalogue(self.cfg.catalogue, sid)
            truth = np.asarray(make_mbh_transform_container().both_transforms(
                np.asarray(mbh_catalogue_to_sampling_basis(cat), float)), float)
            self._cache_truth[sid] = (src, truth)
        return self._cache_truth[sid]

    def _brick(self, sid: int) -> Optional[str]:
        """The source's MBHB L1 brick for the orbits and the window start, or None.

        ``orbits_file`` names it (speed source only); else ``auto`` / ``l1`` search for the
        source's own brick (:func:`..harness.find_brick`); ``l1`` refuses to run without one,
        ``equal-arm`` never looks."""
        c = self.cfg
        if c.orbits_file and sid == int(c.source_id):
            if not os.path.isfile(c.orbits_file):
                raise FileNotFoundError(f"orbits_file {c.orbits_file}: no such file")
            return c.orbits_file
        if c.orbits == "equal-arm":
            return None
        if sid not in self._cache_bricks:
            path = find_brick("MBHB", sid, l1_dir=c.l1_dir or None, catalog=c.catalogue or None)
            if path is None and c.orbits == "l1":
                raise FileNotFoundError(f"orbits=l1: no MBHB L1 brick for source {sid} (set "
                                        "MOJITO_LIGHT_PATH or --mbh-l1-dir)")
            if path is None:
                self.log(f"orbits=auto: no MBHB L1 brick for source {sid}; equal-arm orbits")
            self._cache_bricks[sid] = path
        return self._cache_bricks[sid]

    def _orbits(self, brick, data_t0: float, tobs: float, t_merge_abs: float) -> tuple:
        """``(orbits, description, kind)``; the last one built is kept (equal-arm does not
        depend on the duration)."""
        c, be = self.cfg, self.backend
        if brick is not None:
            from ..harness import WindowedL1Orbits

            # the ltt table read over the grid's span only (LTT_PAD beyond the data and the
            # merger), positions whole
            lo = data_t0 - LTT_PAD
            hi = max(data_t0 + tobs, t_merge_abs) + LTT_PAD
            key = ("l1", brick, lo, hi)
            desc = (f"WindowedL1Orbits({os.path.basename(brick)}, frame='icrs', ltt slice "
                    f"[{lo:.0f}, {hi:.0f}] s)")
            kind = "L1 brick"

            def make():
                return WindowedL1Orbits(brick, lo, hi, force_backend=be, frame="icrs")
        else:
            from lisatools.detector import EqualArmlengthOrbits

            odt = float(c.orbits_dt or 0.0)
            key = ("equal-arm", odt)
            kind = "equal-arm"
            if odt:
                desc = f"EqualArmlengthOrbits(dt={odt:g} s grid)"

                def make():
                    return EqualArmlengthOrbits(force_backend=be, linear_interp_setup=False,
                                                dt=odt)
            else:
                desc = "EqualArmlengthOrbits() (default 50-s linear-interp grid)"

                def make():
                    return EqualArmlengthOrbits(force_backend=be)
        if self._cache_orbits is None or self._cache_orbits[0] != key:
            self._cache_orbits = None
            gc.collect()
            orb = make()
            ensure = getattr(orb, "_ensure_configured", None)
            if callable(ensure):
                ensure()
            self._cache_orbits = (key, orb)
        return self._cache_orbits[1], desc, kind

    def _context(self, days: float, sid: int) -> _Context:
        key = (float(days), int(sid))
        if self._cache_ctx is not None and self._cache_ctx[0] == key:
            return self._cache_ctx[1]
        self._cache_ctx = None
        gc.collect()
        cx = self._make_context(days, int(sid))
        self._cache_ctx = (key, cx)
        return cx

    def _make_context(self, days: float, sid: int) -> _Context:
        from lisatools.domains import TDSettings, WDMSettings
        from lisatools.globalfit.stock.erebor.source_runtime import snap_waveform_t0_to_lattice

        c, be = self.cfg, self.backend
        nf, nt, dt, note = _grid(days, c)
        n = nf * nt
        tobs, layer = n * dt, nf * dt
        alpha = (float(c.window_alpha) if c.window_alpha is not None
                 else min(1.0, 2.0 * int(c.taper_wavelets) / float(nt)))
        cat_src, truth = self._truth(sid)
        epoch = float(c.epoch)
        t_merge_abs = epoch + float(truth[_TP])
        brick = self._brick(sid)
        brick_t0 = start_off = None
        if brick is not None and c.merger_day is not None:
            # a mojito brick, merger-centred (the campaign's ``centered`` placement): its orbits
            # AND its time frame; the grid starts merger_day before the catalogue merger,
            # shifted into the file near its ends
            brick_t0, dt_file, size = brick_sampling(brick)
            i0 = int(round((t_merge_abs - float(c.merger_day) * DAY - brick_t0) / dt))
            hi = int(size * dt_file / dt) - n - int(round(float(c.centered_end_guard_s) / dt))
            if hi < 0:
                raise ValueError(f"{os.path.basename(brick)} holds {size * dt_file / DAY:.2f} d: a "
                                 f"{tobs / DAY:.2f}-d grid does not fit")
            i0 = min(max(i0, 0), hi)
            start_off = i0 * dt
            data_t0 = brick_t0 + start_off
            placement = (f"brick, merger-centred: merger {(t_merge_abs - data_t0) / DAY:.2f} d in "
                         f"(asked {float(c.merger_day):g})")
        elif brick is not None:
            # a mojito brick, the window start_offset_s after its start (the EMRI harness's
            # run box); the catalogue places the merger
            brick_t0, dt_file, i0 = window_start(brick, c.start_offset_s)
            start_off = i0 * dt_file
            data_t0 = brick_t0 + start_off
            buffer = _merger_time_buffer()
            if not data_t0 <= t_merge_abs < data_t0 + tobs + buffer:
                raise _NotAdmitted(
                    f"source {sid} merges {(t_merge_abs - data_t0) / DAY:.2f} d into the "
                    f"{tobs / DAY:g}-d window starting {start_off:.0f} s after the start of "
                    f"{os.path.basename(brick)} (admitted: [0, {(tobs + buffer) / DAY:g}) d, "
                    f"MBH_MERGER_TIME_BUFFER {buffer / DAY:g} d)")
            placement = (f"brick start + {start_off:.0f} s (START_OFFSET_S); merger "
                         f"{(t_merge_abs - data_t0) / DAY:.2f} d in")
        else:
            # merger at merger_day into the grid; data_t0 sits snap_frac*dt off the epoch's
            # lattice so the snap (and the stock path's sub-sample t0 shift) is exercised as
            # on mojito (+0.5 s at dt 2.5 s)
            merger_s = (float(c.merger_day) * DAY if c.merger_day is not None else 0.5 * tobs)
            placement = "merger at merger_day" if c.merger_day is not None else "merger mid-grid"
            k = int(np.rint((float(truth[_TP]) - merger_s) / dt))
            data_t0 = epoch + k * dt + float(c.snap_frac) * dt
        # the run's rule (get_mbh_phenom_gen / get_mbh_windowed_gen): snap onto the decim*dt
        # lattice
        decim = int(c.window_decimate)
        t0_snapped, snap = snap_waveform_t0_to_lattice(epoch, data_t0, dt * decim)
        crop = int(c.edge_crop)
        td = TDSettings(n, dt, t0=data_t0, force_backend=be)
        # t0 = data_t0 explicitly: the batched geometry (mbh_window_layers, the adapter's
        # segment start) is expressed in ABSOLUTE time through wdm.t0
        wdm = WDMSettings(nf, nt, dt, t0=data_t0, min_freq=c.min_freq, max_freq=c.max_freq,
                          min_time=crop * layer if crop else None,
                          max_time=(nt - crop) * layer if crop else None, force_backend=be)
        if int(wdm.ind_min_f) < 2:
            raise ValueError(
                f"min_freq={c.min_freq:g} Hz resolves to WDM layer {wdm.ind_min_f} (layer_df="
                f"{wdm.layer_df:.4g} Hz): layer 1 borders DC, the instrument PSD diverges there "
                f"and the noise term refuses the NaN layer. Use min_freq >= "
                f"{2 * wdm.layer_df:.4g} Hz (erebor fit.py rule: min_freq >= 2 layer_df).")
        orbits, desc, kind = self._orbits(brick, data_t0, tobs, t_merge_abs)
        check_window(orbits, data_t0, tobs, kind, buffer_s=float(c.buffer_time))
        return _Context(
            days=float(days), source_id=sid, nf=nf, nt=nt, dt=dt, nt_note=note,
            min_freq=float(c.min_freq), max_freq=float(c.max_freq),
            buffer_time=float(c.buffer_time), window_alpha=alpha,
            w_before=float(c.window_before_days) * DAY, w_after=float(c.window_after_days) * DAY,
            w_pad=float(c.window_pad_days) * DAY, w_margin=float(c.window_margin_days) * DAY,
            epoch=epoch, cat_src=cat_src, truth=truth, data_t0=float(data_t0),
            t_merge_abs=t_merge_abs, t0_snapped=float(t0_snapped), snap=float(snap),
            placement=placement, td=td, wdm=wdm, orbits=orbits, orbits_desc=desc,
            noise=noise_record(wdm, bool(c.foreground)), brick=brick, brick_t0=brick_t0,
            start_offset_s=start_off, decimate=decim)

    def _containers(self, cx: _Context, h_inj):
        """``n_containers`` walker containers, each holding a copy of ``h_inj``."""
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.domains import WDMSignal

        acs_list = []
        for _ in range(int(self.cfg.n_containers)):
            data = WDMSignal(cx.xp.array(h_inj.arr, copy=True), h_inj.settings)
            acs_list.append(AnalysisContainer(data, harness_sensitivity(cx.wdm,
                                                                        bool(self.cfg.foreground))))
        gpus = None
        if self.device.gpu:
            import cupy

            gpus = [int(cupy.cuda.runtime.getDevice())]
        return AnalysisContainerArray(acs_list, gpus=gpus)

    def _stage_clock(self, prefix: str):
        """A :class:`.._timing.StageClock` that also feeds ``lisatools.utils.stagetimer``."""
        from lisatools.utils import stagetimer

        from .._timing import StageClock

        return StageClock(self.device.sync,
                          lambda lab, dt: stagetimer.record(f"{prefix}/{lab}", dt))

    @staticmethod
    def _stagetimer_report() -> Optional[str]:
        """The stage-timer dump (only when MBHTDIONFLY_TIMING is on: then it carries the
        library's internal stages too); the accumulators are reset either way."""
        from lisatools.utils import stagetimer

        rep = stagetimer.report_timing(reset=True)
        return rep if stagetimer.TIMING else None

    def _config_start(self, clear: bool) -> dict:
        """Per-configuration reset: the optional JAX cache clear, then the memory baseline."""
        if clear and self.cfg.clear_jax_caches:
            try:
                import jax

                jax.clear_caches()
            except Exception:  # noqa: BLE001 - older jax: nothing to clear
                pass
        return self._mem.begin()

    def _not_admitted(self, step: str, days: float, sid: int, label: str, exc) -> None:
        self.log(f"{days:g} d source {sid}: NOT ADMITTED -- {exc}")
        self.emit(step, days, label, status="skipped", message=f"not admitted: {exc}",
                  params=dict(kind="not_admitted", source_id=sid, backend=self.backend))

    # ---- speed (mbh_batched_gpu_benchmark.py) ---------------------------------------------
    def speed(self, days: float) -> None:
        from lisatools.globalfit.stock.erebor.source_runtime import SnappedEpochMBHGen

        c, be = self.cfg, self.backend
        sid = int(c.source_id)
        try:
            cx = self._context(days, sid)
        except _NotAdmitted as exc:
            self._not_admitted("speed", days, sid, "not admitted", exc)
            return
        w = cx.wdm
        self.log(f"{days:g} d speed: grid Nf={cx.nf} Nt={cx.nt} dt={cx.dt} ({cx.tobs / DAY:.2f} d, "
                 f"{cx.layer / 3600:.3g}-h layers) {cx.nt_note}, active f [{w.ind_min_f}, "
                 f"{w.ind_max_f}] t [{w.ind_min_t}, {w.ind_max_t}], window alpha "
                 f"{cx.window_alpha:.4g}; merger {(cx.t_merge_abs - cx.data_t0) / DAY:.3f} d in "
                 f"({cx.placement}); snap {cx.snap:+.6f} s; {cx.orbits_desc}; noise "
                 f"{_noise_label(cx.noise)}")
        nw = int(c.n_containers)
        n_pool = max([_rows_for(int(b), c.min_rows) for b in c.batch_sizes]
                     + [int(c.stock_rows) + 1, int(c.n_accuracy), nw])
        rows = _jitter_rows(cx.truth, n_pool, float(c.jitter_scale), int(c.seed))
        idx = np.arange(n_pool) % nw
        cold = rows[:nw].copy()
        ref_raw = ref_gen = acs = windowed = adapter = stock_move = None
        try:
            # the production cross-check generator (batched mode): snapped epoch, T = window_before
            ref_raw = _stock_gen(cx, cx.t0_snapped, cx.w_before, c.order, be)
            ref_gen = SnappedEpochMBHGen(ref_raw, cx.snap)
            self.log("injecting the truth template (stock, T = window_before, snapped epoch)")
            h_inj = _cache_relief(ref_gen.get_signals_for_residuals, c.clear_jax_caches)(*cx.truth)
            acs = self._containers(cx, h_inj)
            del h_inj
            # the source's optimal SNR (container 0 holds exactly the truth before any expose)
            snr = float(np.sqrt(max(fval(acs.acs.flatten()[0].inner_product()), 0.0)))
            windowed, adapter, geom, geometry = _windowed_adapter(cx, c.order, be)
            base = dict(cx.params(c), backend=be, snr=snr, geometry=geometry)
            self.log(f"source {sid} optimal SNR at {cx.tobs / DAY:g} d: {snr:.2f}; kept layers "
                     f"[{geom['n_start']}, {geom['n_start'] + geom['Nt_keep']}) segment "
                     f"[{geometry['s0']}, {geometry['s0'] + geometry['Nt_seg']}), "
                     f"{geometry['lattice_samples']} lattice samples per row (grid {cx.n})")
            state = {}
            stock_move = _batched_move(cx, c, acs, adapter, ref_gen, 1)
            stock_move.setup_likelihood_here(cold)
            if not c.skip_stock:
                for order in c.stock_orders:
                    for tok, T in _T_list(c.stock_T_days, cx):
                        label = f"stock o{int(order)} T{T / DAY:.4g}d"
                        params = dict(base, kind="stock", order=int(order), T_days=T / DAY,
                                      T_token=tok, rows=int(c.stock_rows),
                                      epoch_kind="unsnapped (production full path)")
                        self.guarded("speed", days, label,
                                     lambda o=int(order), T=T, lab=label, p=params:
                                     self._stock_config(days, cx, stock_move, rows, idx, o, T,
                                                        lab, p),
                                     params=params)
            if not c.skip_batched:
                # stock shapes are still JIT-cached here and the residual is the one every
                # batched configuration scores against; on failure the first batched
                # configuration retries it inside its own error handling
                try:
                    self._accuracy_reference(days, stock_move, rows, idx, state, base)
                except Exception as exc:  # noqa: BLE001
                    self.log(f"accuracy reference failed ({type(exc).__name__}: "
                             f"{str(exc)[:200]}); retried in the sweep")
                    state.pop("ll_ref", None)
            stock_move = None
            if not c.skip_batched:
                self._speed_batched(days, cx, acs, windowed, adapter, ref_gen, rows, idx, cold,
                                    state, base)
        finally:
            stock_move = None
            if ref_raw is not None:
                _evict_stock_gen(ref_raw)
            ref_raw = ref_gen = acs = windowed = adapter = None
            gc.collect()
            self.device.pool_reset()

    def _stock_config(self, days, cx, move, rows, idx, order, T, label, params) -> None:
        """One stock configuration: the per-row container path (``compute_acs_like``) with the
        stock generator at ``order`` x ``T``, unsnapped epoch."""
        c, dev = self.cfg, self.device
        n = int(c.stock_rows)
        sel = list(range(1, 1 + n))
        self.log(f"=== {label}: building")
        start = self._config_start(clear=False)
        clock = self._stage_clock(label)
        gen = None
        hold = {}
        try:
            gen = _stock_gen(cx, cx.epoch, T, order, self.backend)
            hold["sg"] = _cache_relief(gen.get_signals_for_residuals, c.clear_jax_caches)

            def score(i):
                return move.compute_acs_like(rows[i:i + 1], idx[i:i + 1], signal_gen=hold["sg"])[0]

            _, first = _clock(lambda: score(0), dev.sync)
            passes, ll = [], None
            for _ in range(max(1, self.reps)):
                ll, el = _clock(lambda: [score(i) for i in sel], dev.sync)
                passes.append(el / n)
            s_row = float(np.median(passes))
            clock.wrap(gen, "wave_gen", "pol")
            clock.wrap(gen, "_apply_response", "resp")
            clock.wrap(gen, "_td_to_output_domain", "xform")
            for ac in move.acs.acs.flatten():
                clock.wrap(ac, "template_likelihood", "like")
            ll_i, el_i = _clock(lambda: [score(i) for i in sel], dev.sync)
            clock.restore()
            ll = np.asarray(ll, dtype=float)
            m = dict(s_per_row=s_row, s_per_row_passes=passes, first_call_s=first,
                     s_per_row_instrumented=el_i / n, stages_s_per_row=clock.per(n),
                     stage_calls=clock.calls(),
                     instrumented_vs_clean_max_abs_dlogL=float(
                         np.max(np.abs(np.asarray(ll_i, dtype=float) - ll))),
                     jit_compile_est_s=first - s_row, logL=[float(v) for v in ll])
            m["mem"] = self._mem.end(start)
            rep = self._stagetimer_report()
            if rep:
                m["stagetimer"] = rep
            self.emit("speed", days, label, metrics=m, params=params)
            self.log(f"{label}: {s_row:.4g} s/row (first call {first:.3g} s); stages "
                     + ", ".join(f"{k} {v:.3g}" for k, v in m["stages_s_per_row"].items()))
        except Exception as exc:  # noqa: BLE001 - OOM is a result; anything else -> guarded
            clock.restore()
            if not is_oom(exc):
                raise
            self.log(f"{label}: OOM -- {type(exc).__name__}: {str(exc)[:300]}")
            self.emit("speed", days, label, status="oom", message=f"{type(exc).__name__}: {exc}",
                      metrics=dict(mem=self._mem.end(start)), params=params)
        finally:
            if gen is not None:
                _evict_stock_gen(gen)
            gen = None
            hold.clear()  # the closure cell too: nothing keeps the generator alive
            gc.collect()
            self._stagetimer_report()

    def _accuracy_reference(self, days, move, rows, idx, state, base) -> None:
        """Stock logL of the first rows through the move's cross-check path
        (``compute_check_like``: the container path with the move's ``waveform_gen`` =
        snapped stock, T = window_before), on the UNEXPOSED residual every batched
        configuration also scores against. Run once, outside any timed configuration."""
        k = int(self.cfg.n_accuracy)
        self.log(f"accuracy reference: {k} rows through the stock cross-check generator")
        ll_ref, t_ref = _clock(lambda: move.compute_check_like(rows[:k], idx[:k]),
                               self.device.sync)
        state["ll_ref"] = np.asarray(ll_ref, dtype=float).reshape(-1)
        state["ll_ref_s_per_row"] = t_ref / k
        base = {key: v for key, v in base.items() if key != "B"}  # called from a B config too
        self.emit("speed", days, "accuracy reference",
                  metrics=dict(s_per_row=t_ref / k, logL=state["ll_ref"]),
                  params=dict(base, kind="accuracy_reference", rows=k,
                              T_days=base["window_days"]["before"], order=int(self.cfg.order),
                              epoch_kind="snapped (the move's cross-check)"))
        self.log(f"accuracy reference cost: {t_ref / k:.3g} s/row")

    def _speed_batched(self, days, cx, acs, windowed, adapter, ref_gen, rows, idx, cold, state,
                       base) -> None:
        c = self.cfg
        sweep = dict(stop=None, first=None)
        for B in sorted({int(b) for b in c.batch_sizes}):
            N = _rows_for(B, c.min_rows)
            decim = int(cx.decimate)
            label = f"batched o{int(c.order)} B={B}" + (f" decim{decim}" if decim != 1 else "")
            params = dict(base, kind="batched", B=B, rows=N, order=int(c.order),
                          T_days=cx.w_before / DAY, decimate=decim)
            if sweep["stop"]:
                self.emit("speed", days, label, status="skipped", message=sweep["stop"],
                          params=params)
                continue
            self.guarded("speed", days, label,
                         lambda B=B, N=N, lab=label, p=params:
                         self._batched_config(days, cx, acs, windowed, adapter, ref_gen, rows,
                                              idx, cold, B, N, state, lab, p, sweep),
                         params=params)

    def _batched_config(self, days, cx, acs, windowed, adapter, ref_gen, rows, idx, cold, B, N,
                        state, label, params, sweep) -> None:
        """One batched configuration: ``MBHBatchedLikeMove.compute_like`` at ``batch_max_size``
        B over N rows, the stage split, the expose/fold, the accuracy guard."""
        c, dev = self.cfg, self.device
        self.log(f"=== {label}: N={N} rows over {c.n_containers} containers")
        start = self._config_start(clear=True)
        clock = self._stage_clock(label)
        move = None
        exposed = False
        try:
            move = _batched_move(cx, c, acs, adapter, ref_gen, B)
            move.setup_likelihood_here(cold)  # leaf window + per-walker offset
            # first call of this batch shape: phentax (vmap over B) compiles here
            _, first = _clock(lambda: move.compute_like(rows[:B], idx[:B]), dev.sync)
            self.log(f"B={B}: first call {first:.3g} s")
            passes, ll = [], None
            for _ in range(max(1, self.reps)):
                move._stats = move._new_stats()
                ll, el = _clock(lambda: move.compute_like(rows[:N], idx[:N]), dev.sync)
                passes.append(el / N)
            ll = np.asarray(ll, dtype=float)
            st = dict(move._stats)  # the move's own [MBH_BATCH] split of the last clean pass
            s_row = float(np.median(passes))
            m = dict(s_per_row=s_row, s_per_row_passes=passes, first_call_s=first,
                     move_telemetry=dict(gen_s_per_row=st["gen_s"] / N,
                                         score_s_per_row=st["score_s"] / N, chunks=st["chunks"],
                                         fallbacks=st["fallbacks"],
                                         outside_box=st["outside_box"],
                                         outside_data=st["outside_data"]))
            clock.wrap(windowed, "_aligned_polarizations", "pol")
            clock.wrap(windowed, "_apply_response", "resp")
            clock.wrap(windowed, "_zero_onset_warmup", "onset")
            clock.wrap(adapter, "_to_domain", "xform")
            clock.wrap(move, "_score_templates", "score")
            ll_i, el_i = _clock(lambda: move.compute_like(rows[:N], idx[:N]), dev.sync)
            clock.restore()
            m.update(s_per_row_instrumented=el_i / N, stages_s_per_row=clock.per(N),
                     stage_calls=clock.calls(),
                     instrumented_vs_clean_max_abs_dlogL=float(
                         np.max(np.abs(np.asarray(ll_i, dtype=float) - ll))),
                     jit_compile_est_s=first - B * s_row)
            # expose/fold: one warm pair (compiles any new chunk shape), one timed pair
            exposed = True
            if c.warm_expose_fold:
                move.remove_cold_chain_sources(cold)
                move.add_back_in_cold_chain_sources(cold)
            _, t_exp = _clock(lambda: move.remove_cold_chain_sources(cold), dev.sync)
            _, t_fold = _clock(lambda: move.add_back_in_cold_chain_sources(cold), dev.sync)
            exposed = False
            nw = int(c.n_containers)
            m.update(expose_s_per_walker=t_exp / nw, fold_s_per_walker=t_fold / nw,
                     n_batch_fallbacks=int(move.n_batch_fallbacks))
            m["mem"] = self._mem.end(start)
            # ---- accuracy guard (after the memory read-out)
            if state.get("ll_ref") is None:  # normally computed after the stock section
                self._accuracy_reference(days, move, rows, idx, state, params)
            ref = state["ll_ref"]
            k = min(ref.size, ll.size)
            d = ll[:k] - ref[:k]
            amax = float(np.max(np.abs(d)))
            m["accuracy"] = dict(max_abs_dlogL=amax, dlogL=d, logL_batched=ll[:k],
                                 logL_stock=ref[:k], ok=bool(amax <= float(c.acc_tol)))
            if sweep["first"] is None:
                sweep["first"] = (B, ll)
            fb, fll = sweep["first"]
            j = min(ll.size, fll.size)
            m.update(first_B=fb, max_abs_dlogL_vs_first_B=float(np.max(np.abs(ll[:j] - fll[:j]))))
            rep = self._stagetimer_report()
            if rep:
                m["stagetimer"] = rep
            self.emit("speed", days, label, metrics=m, params=params)
            self.log(f"B={B}: {s_row:.4g} s/row (first call {first:.3g} s); stages "
                     + ", ".join(f"{k_} {v:.3g}" for k_, v in m["stages_s_per_row"].items())
                     + f"; expose/fold {m['expose_s_per_walker']:.3g}/"
                       f"{m['fold_s_per_walker']:.3g} s/walker; acc max|dlogL| {amax:.3g}")
        except Exception as exc:  # noqa: BLE001 - OOM stops the sweep; errors -> guarded
            clock.restore()
            if exposed and move is not None:
                try:  # leave the residual as the next configuration expects it
                    move.add_back_in_cold_chain_sources(cold)
                except Exception:  # noqa: BLE001
                    sweep["stop"] = f"B={B}: residual restore failed after an error; sweep stopped"
            if not is_oom(exc):
                raise
            sweep["stop"] = sweep["stop"] or f"a smaller B (B={B}) ran out of memory"
            self.log(f"B={B}: OOM -- {type(exc).__name__}: {str(exc)[:300]}")
            self.emit("speed", days, label, status="oom", message=f"{type(exc).__name__}: {exc}",
                      metrics=dict(mem=self._mem.end(start)), params=params)
        finally:
            move = None
            gc.collect()
            self._stagetimer_report()

    # ---- accuracy (mbh_batched_accuracy.py) -----------------------------------------------
    def accuracy(self, days: float) -> None:
        c = self.cfg
        for sid in (tuple(int(s) for s in c.accuracy_sources) or (int(c.source_id),)):
            prefix = "" if sid == int(c.source_id) else f"src{sid} "
            self.guarded("accuracy", days, f"{prefix}source",
                         lambda sid=sid, prefix=prefix: self._accuracy_source(days, sid, prefix),
                         params=dict(kind="accuracy_source", source_id=sid,
                                     backend=self.backend))

    def _accuracy_source(self, days: float, sid: int, prefix: str) -> None:
        from lisatools.domains import WDMSignal
        from lisatools.globalfit.stock.erebor.source_runtime import MBH_DEFAULT_WAVEFORM_DURATION

        c, be = self.cfg, self.backend
        try:
            cx = self._context(days, sid)
        except _NotAdmitted as exc:
            # a brick-placed window the merger is not admitted to: a skip, never a failure
            self._not_admitted("accuracy", days, sid, f"{prefix}source", exc)
            return
        self.log(f"{days:g} d accuracy: source {cx.cat_src}, grid Nf={cx.nf} Nt={cx.nt} "
                 f"dt={cx.dt}, merger {(cx.t_merge_abs - cx.data_t0) / DAY:.3f} d in "
                 f"({cx.placement}); snap {cx.snap:+.6f} s; {cx.orbits_desc}")
        rows, kinds = _accuracy_rows(cx.truth, c)  # every row gates (truth + near)
        n = int(rows.shape[0])
        # ---- batched: all rows in ONE windowed call, t_plunge - snap (the move's _generate)
        windowed, adapter, geom, geometry = _windowed_adapter(cx, c.order, be)
        rel0 = geom["n_start"] - int(cx.wdm.ind_min_t)
        box = slice(rel0, rel0 + geom["Nt_keep"])
        base = dict(cx.params(c), backend=be, geometry=geometry)
        p = rows.copy()
        p[:, _TP] -= cx.snap
        gen_b = _cache_relief(adapter, c.clear_jax_caches)
        hb_all, t_b = _clock(lambda: gen_b(*p.T), self.device.sync)
        if np.ndim(hb_all.arr) == 4:
            h_b = [WDMSignal(hb_all.arr[i], hb_all.settings) for i in range(n)]
        else:  # one row: the adapter returns an unbatched signal
            h_b = [hb_all]
        windowed = adapter = gen_b = None
        gc.collect()
        self.log(f"batched: {n} rows in one call, {t_b:.3g} s (first call: JIT included)")
        # ---- references: the gating stock90, then (information) the production default
        ref_order = int(c.ref_order or c.order)
        refs = [("stock90", dict(T=cx.w_before, order=ref_order, epoch="snapped",
                                 gating=True))]
        if not c.skip_prod:
            T_prod = (float(MBH_DEFAULT_WAVEFORM_DURATION) if c.prod_T_days == "default"
                      else float(c.prod_T_days) * DAY)
            refs.append(("prod", dict(T=T_prod, order=int(c.prod_order), epoch="unsnapped",
                                      gating=False)))
        sens = harness_sensitivity(cx.wdm, bool(c.foreground))
        results = {}
        for name, meta in refs:
            out = self.guarded(
                "accuracy", days, f"{prefix}{name}",
                lambda name=name, meta=meta: self._accuracy_ref(days, cx, name, meta, rows, kinds,
                                                                h_b, box, sens, base, prefix),
                params=dict(base, kind="accuracy_ref", ref=name))
            if out is not None:
                results[name] = out
        if "stock90" not in results:
            return
        gate = results["stock90"]
        worst_dll = max(abs(m["dlogL"]) for m in gate)
        worst_mm = max(m["mismatch"] for m in gate)
        degenerate = any(m["degenerate_reference"] for m in gate)
        ok = bool(worst_dll <= float(c.acc_tol) and worst_mm < float(c.mm_tol) and not degenerate)
        prod = results.get("prod")
        snr = gate[0]["data_snr"]  # the source's optimal SNR at this duration
        m = dict(passed=ok, degenerate_reference=degenerate, max_abs_dlogL_stock90=worst_dll,
                 max_mismatch_stock90=worst_mm,
                 max_abs_dlogL_prod=None if prod is None else max(abs(x["dlogL"]) for x in prod),
                 max_mismatch_prod=None if prod is None else max(x["mismatch"] for x in prod),
                 # the EMRI harness's mm_vs_production: truth row, batched vs the production
                 # template (noise weighted over the active box, no maximisation)
                 mm_vs_production=None if prod is None else prod[0]["vs_ref"]["mm"],
                 snr=snr, data_snr=snr, batched_s=t_b, batched_rows=n, rows=rows,
                 row_kinds=kinds, acc_tol=float(c.acc_tol), mm_tol=float(c.mm_tol),
                 ref_order=ref_order, batched_order=int(c.order))
        self.emit("accuracy", days, f"{prefix}source", metrics=m,
                  params=dict(base, kind="accuracy_source",
                              prod_T_days=None if prod is None else refs[1][1]["T"] / DAY,
                              prod_order=int(c.prod_order)))
        info = ("" if prod is None else
                f"; vs production stock (information): max|dlogL| {m['max_abs_dlogL_prod']:.3e}, "
                f"max mm {m['max_mismatch_prod']:.3e}")
        self.log(f"[accuracy] src {sid} {days:g} d (Nt {cx.nt}, SNR {snr:.1f}): "
                 f"{'PASS' if ok else 'FAIL'} -- vs stock90 (snapped, T {cx.w_before / DAY:g} d, "
                 f"order {ref_order}; batched order {int(c.order)}) on {len(gate)} truth+near rows: "
                 f"max|dlogL| {worst_dll:.3e} (tol {c.acc_tol:g}), max mm {worst_mm:.3e} "
                 f"(tol {c.mm_tol:g}){info}")

    def _accuracy_ref(self, days, cx, name, meta, rows, kinds, h_b, box, sens, base,
                      prefix) -> list:
        """One stock reference: its template per row, the per-row metrics (one record each),
        the waveform snapshot of the stock90 truth row. Returns the metric dicts."""
        from lisatools.analysiscontainer import AnalysisContainer
        from lisatools.domains import WDMSignal
        from lisatools.globalfit.stock.erebor.source_runtime import SnappedEpochMBHGen

        c = self.cfg
        raw = _stock_gen(cx, cx.t0_snapped if name == "stock90" else cx.epoch, meta["T"],
                         meta["order"], self.backend)
        try:
            gen = SnappedEpochMBHGen(raw, cx.snap) if name == "stock90" else raw
            sg = _cache_relief(gen.get_signals_for_residuals, c.clear_jax_caches)
            h_ref, t_ref = [], []
            for i in range(rows.shape[0]):
                h, t = _clock(lambda i=i: sg(*rows[i]), self.device.sync)
                h_ref.append(h)
                t_ref.append(t)
        finally:
            _evict_stock_gen(raw)
            raw = gen = sg = None
            gc.collect()
        data = WDMSignal(cx.xp.array(h_ref[0].arr, copy=True), h_ref[0].settings)
        ac_data = AnalysisContainer(data, sens)
        dd = fval(ac_data.inner_product())
        out = []
        for i in range(rows.shape[0]):
            m = _row_metrics(ac_data, dd, sens, h_ref[i], h_b[i], box)
            m["ref_s"] = t_ref[i]
            out.append(m)
            self.emit("accuracy", days, f"{prefix}{name} row{i} {kinds[i]}", metrics=m,
                      params=dict(base, kind="accuracy_row", ref=name, ref_T_days=meta["T"] / DAY,
                                  ref_order=meta["order"], ref_epoch=meta["epoch"],
                                  gating=bool(meta["gating"]), row=i, row_kind=kinds[i]))
            self.log(f"src {cx.source_id} row {i} [{kinds[i]}] vs {name} (T "
                     f"{meta['T'] / DAY:.4g} d, order {meta['order']}): dlogL {m['dlogL']:+.3e} | "
                     f"mm {m['mismatch']:.3e} | kept err {m['kept_layer_rel_err']:.2e} | outside "
                     f"box {m['ref_power_outside_box']:.2e} (SNR^2 {m['ref_snr2_outside_box']:.2e})"
                     f" | ||delta|| {m['delta_norm']:.3e} | SNR ref/batched {m['snr_ref']:.2f}/"
                     f"{m['snr_batched']:.2f} | stock {t_ref[i]:.3g} s")
        if name == "stock90":
            try:  # the batched template on its kept box, embedded in the reference's array
                self.save_waveform(days, f"{prefix}stock90 truth",
                                   self._embedded_summary(cx, h_ref[0], h_b[0], box))
            except Exception as exc:  # noqa: BLE001 - a snapshot must not cost the numbers
                self.log(f"waveform snapshot failed: {type(exc).__name__}: {exc}")
        del data, ac_data, h_ref
        gc.collect()
        return out

    @staticmethod
    def _embedded_summary(cx, h_ref, h_b, box) -> dict:
        """Waveform summary of the reference (active box) against the batched template (its
        kept box, zero elsewhere), both on absolute layer indices (the frequency axis padded
        with the ``ind_min_f`` layers below the band)."""
        from .._metrics import waveform_summary

        hr = np.asarray(host(h_ref.arr), dtype=float)
        hb = np.asarray(host(h_b.arr), dtype=float)
        hr = hr.reshape(-1, *hr.shape[-2:])
        hb = hb.reshape(-1, *hb.shape[-2:])
        f0 = int(cx.wdm.ind_min_f)
        ref = np.zeros((hr.shape[0], f0 + hr.shape[1], hr.shape[2]))
        ref[:, f0:] = hr
        new = np.zeros_like(ref)
        new[:, f0:, box] = hb
        return waveform_summary(ref, new, float(cx.wdm.layer_df), float(cx.wdm.layer_dt),
                                t0=int(cx.wdm.ind_min_t) * float(cx.wdm.layer_dt),
                                names=("stock90", "batched"))

    # ---- import (mbh_speed_durations.sh outputs) ------------------------------------------
    @classmethod
    def ingest(cls, path: str) -> list:
        """Records from an ``mbh_speed_durations.sh`` output directory: ``speed.jsonl`` (one
        line per stock / batched configuration plus a ``kind=summary`` line, skipped here) and
        ``accuracy.jsonl`` (``accuracy_row`` per row x reference, ``accuracy_source`` per
        source; a ``skipped_not_admitted`` source becomes a ``skipped`` record). The data
        step's ``data.jsonl`` is kept as ``data`` records (not drawn yet)."""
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

        grid_keys = ("Nf", "Nt", "dt", "edge_crop", "active_t_layers", "source_id",
                     "catalogue_source", "orbits", "brick", "start_offset_s", "noise",
                     "foreground", "tobs_s", "foreground_tobs_days", "placement", "merger_day",
                     "window_days", "Nt_keep", "Nt_seg", "lattice_samples", "grid_samples",
                     "gpu_name", "hostname", "slurm_job_id", "git", "backend", "tag", "mode",
                     "differs_from_emri", "order", "n_start")

        def split(d, extra=()):
            p = {k: d.get(k) for k in grid_keys + tuple(extra) if k in d}
            p.update(nf=d.get("Nf"), nt=d.get("Nt"))
            if "snr_stock90" in d:
                p["snr"] = d["snr_stock90"]
            m = {k: v for k, v in d.items() if k not in grid_keys and k not in extra}
            return p, m

        recs = []
        for d in lines("speed.jsonl"):
            if d.get("kind") not in ("stock", "batched"):
                continue
            p, m = split(d, ("kind", "label", "B", "rows", "T_days", "epoch", "skipped",
                             "error", "oom", "decimate"))
            status = ("oom" if d.get("oom") else "error" if d.get("error")
                      else "skipped" if d.get("skipped") else "ok")
            label = (d.get("label", "") + (f" B={d['B']}" if d.get("kind") == "batched" else ""))
            recs.append(make_record("mbh", "speed", float(d["days"]), label, metrics=m, params=p,
                                    status=status,
                                    message=d.get("error") or d.get("skipped") or ""))
        for d in lines("accuracy.jsonl"):
            kind = d.get("kind")
            if kind == "accuracy_row":
                p, m = split(d, ("kind", "ref", "ref_T_days", "ref_order", "ref_epoch", "row",
                                 "row_kind", "gating", "decimate"))
                p.setdefault("gating", d.get("ref") == "stock90")
                recs.append(make_record("mbh", "accuracy", float(d["days"]),
                                        f"src{d.get('source_id')} {d.get('ref')} row{d.get('row')} "
                                        f"{d.get('row_kind')}", metrics=m, params=p))
            elif kind == "accuracy_source":
                p, m = split(d, ("kind", "status", "reason", "gate", "geometry", "decimate"))
                if "snr_stock90" in d:
                    m["snr"] = d["snr_stock90"]
                ok = d.get("status", "ok") == "ok"
                recs.append(make_record("mbh", "accuracy", float(d["days"]),
                                        f"src{d.get('source_id')} source", metrics=m, params=p,
                                        status="ok" if ok else "skipped",
                                        message="" if ok else f"not admitted: {d.get('reason')}"))
        for d in lines("data.jsonl"):
            pl = d.get("placement") if isinstance(d.get("placement"), dict) else {}
            days = (d.get("days") or pl.get("window_days")
                    or (float(d["tobs_s"]) / DAY if d.get("tobs_s") else 0.0))
            drop = ("knobs", "versions", "argv", "differs_from_emri", "truth_waveform_basis",
                    "placement")
            m = {k: v for k, v in d.items() if k not in drop}
            p = dict(kind="campaign", src=d.get("src"), brick=d.get("brick"),
                     window=d.get("window"), nf=d.get("nf"), nt=d.get("nt"), dt=d.get("dt"),
                     noise=d.get("noise"), foreground=d.get("foreground"),
                     backend=d.get("backend"), host=d.get("host"),
                     git=(d.get("versions") or {}).get("lisatools_git"),
                     merger_days_in_window=pl.get("merger_days_in_window"),
                     placement=pl.get("placement"))
            status = "ok" if d.get("status", "ok") == "ok" else "skipped"
            recs.append(make_record("mbh", "data", float(days), f"src{d.get('src')} data",
                                    metrics=m, params=p, status=status,
                                    message="" if status == "ok" else str(d.get("status"))))
        return recs

    # ---- report ---------------------------------------------------------------------------
    @classmethod
    def checks(cls, records, cfg):
        out = []
        for days in _days_of(records):
            R = [r for r in records if r.get("days") == days]
            src = [r for r in R if r["step"] == "accuracy" and r["status"] == "ok"
                   and r["params"].get("kind") == "accuracy_source"]
            if src:
                ns = len(src)
                out.append(_check("mbh", days, "max |dlogL| vs stock90 (truth + near rows)",
                                  _max(r["metrics"].get("max_abs_dlogL_stock90") for r in src),
                                  cfg.acc_tol, note=f"{ns} source(s); the move's MBH_CHECK_LL_TOL"))
                out.append(_check("mbh", days, "max mismatch vs stock90",
                                  _max(r["metrics"].get("max_mismatch_stock90") for r in src),
                                  cfg.mm_tol, op="<", note="kept box, noise weighted"))
                out.append(_check("mbh", days, "degenerate (all-zero) stock90 references",
                                  sum(1 for r in src if r["metrics"].get("degenerate_reference")),
                                  0, op="==", note="a zero reference makes the gates vacuous"))
                pd = _max(r["metrics"].get("max_abs_dlogL_prod") for r in src)
                if pd is not None:
                    out.append(_check("mbh", days, "max |dlogL| vs prod (30.44-d stock)", pd,
                                      cfg.acc_tol, gating=False,
                                      note="information: a model difference, not batching"))
                    out.append(_check("mbh", days, "max mismatch vs prod",
                                      _max(r["metrics"].get("max_mismatch_prod") for r in src),
                                      cfg.mm_tol, op="<", gating=False, note="information"))
            bat_all = [r for r in R if r["step"] == "speed"
                       and r["params"].get("kind") == "batched"]
            ok_b = _speed_ok(R, "batched")
            if ok_b:
                fb = sum(int(r["metrics"].get("n_batch_fallbacks") or 0) for r in ok_b)
                ob = sum(int((r["metrics"].get("move_telemetry") or {}).get("outside_box") or 0)
                         for r in ok_b)
                guard = _max((r["metrics"].get("accuracy") or {}).get("max_abs_dlogL")
                             for r in ok_b)
                out.append(_check("mbh", days, "batch fallbacks (all B)", fb, 0, op="==",
                                  note="BatchNotLaunchable / domain errors -> per-row path"))
                out.append(_check("mbh", days, "rows outside the kept box (all B)", ob, 0, op="==",
                                  note="window margin / prior sizing"))
                out.append(_check("mbh", days, "speed accuracy guard max |dlogL|", guard,
                                  cfg.acc_tol, note="batched vs the stock cross-check"))
            if bat_all:
                n_oom = sum(1 for r in bat_all if r["status"] == "oom"
                            and int(r["params"].get("B") or 0) <= int(cfg.oom_gate_batch))
                out.append(_check("mbh", days, f"OOM at B <= {cfg.oom_gate_batch}", n_oom, 0,
                                  op="==", note="configurations out of memory"))
            for r in R:
                if (r["step"] == "data" and r["status"] == "ok"
                        and r["params"].get("kind") == "campaign"):
                    m, src = r["metrics"], r["params"].get("src")
                    # the accuracy step's criterion on the real stream, batched vs prod90 only
                    out.append(_check("mbh", days, f"data src {src}: |dlogL| batched vs prod90",
                                      None if m.get("dlogL_batched_prod90") is None
                                      else abs(float(m["dlogL_batched_prod90"])), cfg.acc_tol,
                                      note="batching on the real stream (MBH_CHECK_LL_TOL)"))
                    out.append(_check("mbh", days, f"data src {src}: mm batched vs prod90",
                                      m.get("mm_batched_prod90"), cfg.mm_tol, op="<",
                                      note="template pair, noise weighted"))
                    out.append(_check("mbh", days, f"data src {src}: batched |logL| vs data",
                                      None if m.get("batched_logL") is None
                                      else abs(float(m["batched_logL"])), 10.0, gating=False,
                                      note="information: carries the model vs mojito"))
            ref = _reference(_speed_ok(R, "stock"))
            hb = _at_batch(ok_b, cfg.headline_batch)
            if hb is not None and ref is not None:
                out.append(_check(
                    "mbh", days, f"speedup at B={hb['params']['B']} vs {ref['label']}",
                    ref["metrics"]["s_per_row"] / hb["metrics"]["s_per_row"], cfg.min_speedup,
                    op=">", note="stock s/row / batched s/row"))
            if hb is not None:
                mem = hb["metrics"].get("mem") or {}
                if mem.get("device_peak_delta_gb") is not None:
                    out.append(_check(
                        "mbh", days, f"device peak delta at B={hb['params']['B']} [GB]",
                        mem["device_peak_delta_gb"], mem.get("device_total_gb") or float("inf"),
                        op="<", gating=False, note="vs the device total; baseline rule +20 %"))
        return out

    @classmethod
    def headlines(cls, records, cfg):
        out = []
        days_all = _days_of(records)
        for days in days_all:
            R = [r for r in records if r.get("days") == days]
            kpi = days == days_all[0]
            stock = _speed_ok(R, "stock")
            for r in stock:
                out.append(_headline("mbh", days, f"{r['label']} s/row", r["metrics"]["s_per_row"],
                                     " s"))
            ok_b = _speed_ok(R, "batched")
            for r in ok_b:
                B = r["params"]["B"]
                out.append(_headline("mbh", days, f"batched B={B} s/row", r["metrics"]["s_per_row"],
                                     " s"))
                d = (r["metrics"].get("mem") or {}).get("device_peak_delta_gb")
                if d is not None:
                    out.append(_headline("mbh", days, f"batched B={B} device peak delta", d, " GB",
                                         kind="memory", tol=0.20))
            ref = _reference(stock)
            hb = _at_batch(ok_b, cfg.headline_batch)
            if hb is not None and ref is not None:
                out.append(_headline(
                    "mbh", days, f"speedup at B={hb['params']['B']} vs {ref['label']}",
                    ref["metrics"]["s_per_row"] / hb["metrics"]["s_per_row"], "x",
                    better="higher", kpi=kpi))
            src = [r for r in R if r["step"] == "accuracy" and r["status"] == "ok"
                   and r["params"].get("kind") == "accuracy_source"]
            if src:
                out.append(_headline("mbh", days, "max |dlogL| vs stock90",
                                     _max(r["metrics"].get("max_abs_dlogL_stock90") for r in src),
                                     "", kind="accuracy", kpi=kpi))
                out.append(_headline("mbh", days, "max mismatch vs stock90",
                                     _max(r["metrics"].get("max_mismatch_stock90") for r in src),
                                     "", kind="accuracy", kpi=kpi))
        return out

    @classmethod
    def render(cls, records, cfg, waveforms, checks):
        from .._html import details, esc, fms, fnum, panel, table
        from .._plots import line_figure, stage_bars, waveform_figure

        parts = []
        days_all = _days_of(records)
        speed = [r for r in records if r["step"] == "speed"
                 and r["params"].get("kind") in ("stock", "batched", "accuracy_reference")]
        backends = {r["params"].get("backend") for r in records if r["params"].get("backend")}
        for d in days_all:
            sp = [r for r in speed if r["days"] == d]
            if not sp:
                continue
            ref = _reference(_speed_ok(sp, "stock"))
            info = next((r["params"] for r in sp if "nf" in r["params"]), {})
            parts.append(f"<h3>speed: {d:g} d</h3>"
                         + panel(_speed_table(sp, ref, cfg, esc, fms, fnum, table),
                                 caption=_grid_caption(info, esc)))
            figs = []
            ok_b = _speed_ok(sp, "batched")
            if ok_b:
                hl = {r["label"]: r["metrics"]["s_per_row"] for r in _speed_ok(sp, "stock")}
                figs.append(panel(line_figure(
                    {f"batched o{cfg.order}": [(r["params"]["B"], r["metrics"]["s_per_row"])
                                               for r in ok_b]},
                    xlabel="batch size B", ylabel="s / row", title=f"{d:g} d", hlines=hl,
                    alt=f"s per row vs B, {d:g} d"),
                    "Batched s/row against B (dashed: the stock per-row configurations). The "
                    "batched cost is window-limited (about constant across durations); the stock "
                    "cost grows with the grid."))
            stages = {}
            for r in _speed_ok(sp, "stock") + ok_b:
                st = r["metrics"].get("stages_s_per_row") or {}
                if not st:
                    continue
                row = {k: 1e3 * float(v) for k, v in st.items()}
                inst = r["metrics"].get("s_per_row_instrumented")
                if inst is not None:
                    row["other"] = max(0.0, 1e3 * (float(inst) - sum(float(v)
                                                                    for v in st.values())))
                stages[r["label"]] = row
            if stages:
                figs.append(panel(stage_bars(stages, unit="ms per row",
                                             alt=f"stage split, {d:g} d"),
                                  esc(NOTES["stages"]) + " " + esc(NOTES["batched_stages"])))
            mem_ser = {}
            for key, lab in (("device_peak_delta_gb", "device peak delta"),
                             ("jax_peak_increase_gb", "JAX peak increase"),
                             ("cupy_pool_total_gb", "CuPy pool total")):
                pts = [(r["params"]["B"], (r["metrics"].get("mem") or {}).get(key)) for r in ok_b]
                pts = [(x, y) for x, y in pts if y is not None and np.isfinite(float(y))]
                if pts:
                    mem_ser[lab] = pts
            if mem_ser:
                figs.append(panel(line_figure(mem_ser, xlabel="batch size B", ylabel="GB",
                                              title=f"{d:g} d device memory", logy=False,
                                              alt=f"device memory vs B, {d:g} d"),
                                  esc(NOTES["memory"])))
            parts.extend(figs)
        if speed:
            notes = [NOTES["s_per_row"], NOTES["accuracy"], NOTES["orbits"]]
            if cfg.clear_jax_caches:
                notes.append(NOTES["clear_jax_caches"])
            if "cpu" in backends:
                notes.append(NOTES["cpu"])
            parts.append(details("how to read the speed numbers",
                                 "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in notes) + "</ul>",
                                 open_=False))
        parts.append(_accuracy_html(records, cfg, esc, fms, fnum, panel, table))
        parts.append(_data_html(records, esc, fms, fnum, panel, table))
        if waveforms:
            figs = []
            for w in waveforms:
                figs.append(panel(waveform_figure(w, f"{w['days']:g} d {w['label']}"),
                                  f"{w['days']:g} d: the stock90 truth template (active box) and "
                                  "the batched template (its kept box, zero outside), power maps, "
                                  "difference and profiles; flat mismatch over the active box (so "
                                  "it also charges the reference's power outside the kept box)."))
            parts.append("<h3>waveforms</h3>" + "".join(figs))
        skipped = [r for r in records if r["status"] == "skipped"
                   and r["params"].get("kind") == "not_admitted"]
        if skipped:
            parts.append(panel("<br>".join(
                f"{fnum(r['days'], 'g')} d &middot; {esc(r['step'])} &middot; source "
                f"{esc(r['params'].get('source_id'))}: {esc(r.get('message', ''))}"
                for r in skipped), "Sources the brick-placed window does not admit (skipped)."))
        return "".join(parts)


# ---- report helpers ----------------------------------------------------------------------
def _days_of(records) -> list:
    return sorted({r["days"] for r in records if r.get("days") is not None})


def _max(vals) -> Optional[float]:
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return max(v) if v else None


def _within(v, limit: float, strict: bool = False) -> bool:
    """``v <= limit`` (``<`` with ``strict``); a missing value never passes."""
    if v is None or not np.isfinite(float(v)):
        return False
    return float(v) < float(limit) if strict else float(v) <= float(limit)


def _speed_ok(records, kind: str) -> list:
    """Completed speed records of ``kind`` (stock | batched), batched by B."""
    out = [r for r in records if r["step"] == "speed" and r["status"] == "ok"
           and r["params"].get("kind") == kind and r["metrics"].get("s_per_row")]
    return sorted(out, key=lambda r: r["params"].get("B") or 0)


def _reference(stock: list):
    """The scripts' stock reference: order 8 at T = window_before (the batched model's
    inspiral length), else the first completed stock configuration."""
    ref = None
    for r in stock:
        p = r["params"]
        before = (p.get("window_days") or {}).get("before")
        if (p.get("order") == 8 and before is not None
                and abs(float(p["T_days"]) - float(before)) * DAY < 1.0):
            ref = r
    return ref if ref is not None else (stock[0] if stock else None)


def _at_batch(batched: list, target: int):
    """The completed batched record at B = ``target``, else the largest B below it, else the
    largest B."""
    if not batched:
        return None
    exact = [r for r in batched if int(r["params"]["B"]) == int(target)]
    if exact:
        return exact[0]
    below = [r for r in batched if int(r["params"]["B"]) < int(target)]
    return (below or batched)[-1]


def _grid_caption(p: dict, esc) -> str:
    if not p:
        return ""
    def f(key, spec, scale=1.0):  # a missing / null value must not break the page
        v = p.get(key)
        return "n/a" if v is None else format(float(v) * scale, spec)

    g = p.get("geometry") or {}
    lat = g.get("lattice_samples")
    note = f", {p['nt_note']}" if p.get("nt_note") else ""
    keep_hi = (g.get("n_start") or 0) + (g.get("Nt_keep") or 0)
    return esc(
        f"Grid Nf {p.get('nf')} x Nt {p.get('nt')}, dt {p.get('dt')} s "
        f"({f('tobs_days', '.4g')} d, {f('layer_s', '.3g', 1 / 3600)}-h layers{note}), band "
        f"{f('min_freq', 'g', 1e3)}-{f('max_freq', 'g', 1e3)} mHz, active f layers "
        f"{p.get('active_f')}, t layers {p.get('active_t')}, window alpha "
        f"{f('window_alpha', '.4g')}. Source {p.get('catalogue_source')}, optimal SNR "
        f"{f('snr', '.4g')}; merger {f('merger_day', '.3f')} d in ({p.get('placement')}), snap "
        f"{f('snap', '+.4f')} s. Orbits {p.get('orbits')}. Noise {p.get('noise')}. Window "
        f"{p.get('window_days')} d: kept layers [{g.get('n_start')}, {keep_hi}), segment "
        f"{g.get('Nt_seg')} layers"
        + (f", {lat} lattice samples per row (grid {g.get('grid_samples')})" if lat else "")
        + (f"; window decimated {p.get('decimate')}x (MBH_WINDOW_DECIMATE)"
           if (p.get("decimate") or 1) != 1 else "")
        + f". Backend {p.get('backend')}.")


def _speed_table(sp, ref, cfg, esc, fms, fnum, table) -> str:
    """The scripts' markdown table (``make_table``) as an HTML table."""
    ref_s = None if ref is None else ref["metrics"]["s_per_row"]
    order = {"stock": 0, "batched": 1, "accuracy_reference": 2}
    rows = []
    for r in sorted(sp, key=lambda r: (order.get(r["params"].get("kind"), 3),
                                       r["params"].get("B") or 0, r["label"])):
        m, p = r["metrics"], r["params"]
        st = m.get("stages_s_per_row") or {}
        like = st.get("like", st.get("score"))
        resp = None if "resp" not in st else st["resp"] + st.get("onset", 0.0)
        inst = m.get("s_per_row_instrumented")
        other = None if (inst is None or not st) else inst - sum(st.values())
        s = m.get("s_per_row")
        x = None if (s is None or not ref_s) else ref_s / s
        mem = m.get("mem") or {}
        jax_s = ("&ndash;" if mem.get("jax_peak_gb") is None else
                 f"{fnum(mem['jax_peak_gb'])} (+{fnum(mem.get('jax_peak_increase_gb'))})")
        dev_s = ("&ndash;" if mem.get("device_peak_gb") is None else
                 f"{fnum(mem['device_peak_gb'])} (+{fnum(mem.get('device_peak_delta_gb'))})")
        ef = ("&ndash;" if m.get("expose_s_per_walker") is None else
              f"{fms(m['expose_s_per_walker'])} + {fms(m.get('fold_s_per_walker'))}")
        acc = m.get("accuracy")
        acc_c = ("&ndash;" if acc is None else
                 (fnum(acc.get("max_abs_dlogL"), ".3g"), "ok" if acc.get("ok") else "bad"))
        status = {"ok": ("&ndash;", ""), "oom": ("OOM", "warn"), "skipped": ("skipped", "dim"),
                  "error": ("ERR", "bad")}.get(r["status"], (esc(r["status"]), "dim"))
        is_ref = ref is not None and r is ref
        rows.append([
            (esc(r["label"]) + (" (ref)" if is_ref else ""), "left"), p.get("B", "&ndash;"),
            p.get("rows", "&ndash;"), fms(s),
            (fnum(x, ".3g"), "ok" if (x or 0) > 1 else "") if x is not None else "&ndash;",
            fms(st.get("pol")), fms(resp), fms(st.get("xform")), fms(like), fms(other), ef,
            fms(m.get("first_call_s")), fnum(mem.get("cupy_pool_total_gb")), jax_s, dev_s,
            status, acc_c])
    head = ["config", "B", "rows", "s/row", "x vs " + (esc(ref["label"]) if ref else "ref"),
            "pol", "resp(+onset)", "xform", "like/score", "other", "expose+fold /walker",
            "1st call", "CuPy pool GB", "JAX peak GB (+inc)", "device peak GB (+delta)", "OOM",
            "acc max|dlogL|"]
    return table(head, rows, caption=esc(
        f"{NOTES['s_per_row']} Stage columns: s/row of the instrumented pass. acc = max |dlogL| of "
        f"the first rows vs the stock cross-check (limit {cfg.acc_tol:g}). 'accuracy reference' = "
        "the stock cross-check generator's own cost per row (the residual rebuild path)."))


def _band_vals(v) -> list:
    """Per-band values in band order (a dict keyed '<1', '1-5', ... or a list)."""
    if isinstance(v, dict):
        return list(v.values())
    return list(v or [])


def _data_html(records, esc, fms, fnum, panel, table) -> str:
    """The data step (mbh_cd1l_campaign.py): every template against the real mojito stream."""
    dat = [r for r in records if r["step"] == "data" and r["params"].get("kind") == "campaign"]
    if not dat:
        return ""
    rows = []
    for r in sorted(dat, key=lambda r: (r["days"], r["params"].get("src") or -1)):
        m, p = r["metrics"], r["params"]
        if r["status"] != "ok":
            rows.append([fnum(r["days"], "g"), esc(p.get("src")), (esc(r["status"]), "dim")]
                        + ["&ndash;"] * 9)
            continue
        for t in ("prod", "prod90", "batched"):
            if m.get(f"{t}_logL") is None:
                continue
            rows.append([
                fnum(r["days"], "g"), esc(p.get("src")), esc(t),
                fnum(m.get("data_snr", m.get("snr_data")), ".4g"),
                fnum(p.get("merger_days_in_window"), ".2f"),
                fnum(m.get(f"{t}_logL"), ".4g"), fnum(m.get(f"{t}_mm_data"), ".2e"),
                fnum(m.get(f"{t}_snr_ratio"), ".6f"),
                "/".join(fnum(x, ".3g") for x in _band_vals(m.get(f"{t}_band_resid_snr")))
                or "&ndash;",
                fnum(m.get("mm_batched_prod90"), ".2e") if t == "batched" else "",
                fnum(m.get("dlogL_batched_prod90"), "+.2e") if t == "batched" else "",
                fms(m.get(f"{t}_wall_s"))])
    return ("<h3>data: templates vs the real mojito MBHB streams</h3>" + panel(table(
        ["window d", "src", "template", "data SNR", "merger day", "logL", "mm vs data",
         "SNR opt/data", "resid SNR per band", "mm batched-prod90", "dlogL batched-prod90",
         "wall"], rows,
        caption="mbh_cd1l_campaign.py on the merger-centred window (the merger 100 d in, shifted "
                "into the file near its ends): logL = -1/2 &lt;d-h|d-h&gt; (0 is perfect), mm = "
                "1 - &lt;d|h&gt;/sqrt(&lt;d|d&gt;&lt;h|h&gt;) against the source-only stream, "
                "residual SNR per band "
                "(<1 / 1-5 / 5-15 / 15-25 mHz). prod = the 30.44-d production stock (its model "
                "lacks the inspiral 30-90 d before merger), prod90 = the 90-d stock, batched = the "
                "batched windowed template. Gated: batched vs prod90 (|dlogL| <= 0.5 and mm < "
                "1e-6, the accuracy step's criterion on the real data); everything against "
                "production or the data itself is information (a model difference).")))


def _accuracy_html(records, cfg, esc, fms, fnum, panel, table) -> str:
    srcs = [r for r in records if r["step"] == "accuracy" and r["status"] == "ok"
            and r["params"].get("kind") == "accuracy_source"]
    rows_r = [r for r in records if r["step"] == "accuracy" and r["status"] == "ok"
              and r["params"].get("kind") == "accuracy_row"]
    if not srcs and not rows_r:
        return ""
    parts = ["<h3>accuracy: batched template vs the stock references</h3>"]
    if srcs:
        rows = []
        for r in sorted(srcs, key=lambda r: (r["days"], r["params"].get("source_id"))):
            m = r["metrics"]
            rows.append([
                fnum(r["days"], "g"), r["params"].get("source_id"), fnum(m.get("snr"), ".4g"),
                ("PASS" if m.get("passed") else "FAIL", "ok" if m.get("passed") else "bad"),
                (fnum(m.get("max_abs_dlogL_stock90"), ".3e"),
                 "ok" if _within(m.get("max_abs_dlogL_stock90"), cfg.acc_tol) else "bad"),
                (fnum(m.get("max_mismatch_stock90"), ".3e"),
                 "ok" if _within(m.get("max_mismatch_stock90"), cfg.mm_tol, strict=True)
                 else "bad"),
                fnum(m.get("max_abs_dlogL_prod"), ".3e"), fnum(m.get("max_mismatch_prod"), ".3e"),
                fnum(m.get("mm_vs_production"), ".3e"), fms(m.get("batched_s")),
                m.get("batched_rows")])
        parts.append(panel(table(
            ["days", "source", "SNR", "verdict", "max|dlogL| stock90", "max mm stock90",
             "max|dlogL| prod", "max mm prod", "mm vs production", "batched call", "rows"], rows,
            caption=esc(
                f"Acceptance per source (truth + near rows, vs stock90): |dlogL| <= "
                f"{cfg.acc_tol:g} (the move's MBH_CHECK_LL_TOL) and mismatch < {cfg.mm_tol:g}. "
                "prod = the production stock default (T = 30.44 d, unsnapped, order 8): "
                "information; mm vs production = 1 - <d|h>/sqrt(<d|d><h|h>) of the truth row's "
                "batched template against the production template over the active box. "
                "batched call = all rows in ONE windowed generator call (JIT included)."))))
    if rows_r:
        rows = []
        for r in sorted(rows_r, key=lambda r: (r["days"], r["params"].get("source_id"),
                                               r["params"].get("ref") != "stock90",
                                               r["params"].get("row"))):
            m, p = r["metrics"], r["params"]
            bad = "bad" if p.get("gating") else "warn"
            dll, mm = m.get("dlogL"), m.get("mismatch")
            rows.append([
                fnum(r["days"], "g"), p.get("source_id"), p.get("row"), esc(p.get("row_kind")),
                esc(p.get("ref"))
                + (f" o{p.get('ref_order')}" if p.get("ref_order") is not None else "")
                + ("" if p.get("gating") else " (info)"),
                (fnum(dll, "+.3e"),
                 "ok" if _within(None if dll is None else abs(dll), cfg.acc_tol) else bad),
                (fnum(mm, ".3e"), "ok" if _within(mm, cfg.mm_tol, strict=True) else bad),
                fnum(m.get("kept_layer_rel_err"), ".2e"),
                f"{fnum(m.get('ref_power_outside_box'), '.2e')} / "
                f"{fnum(m.get('ref_snr2_outside_box'), '.2e')}",
                fnum(m.get("delta_norm"), ".3e"),
                f"{fnum(m.get('snr_ref'), '.4g')} / {fnum(m.get('snr_batched'), '.4g')}",
                fnum((m.get("vs_ref") or m.get("data") or {}).get("mm"), ".3e"),
                fms(m.get("ref_s"))])
        parts.append(panel(table(
            ["days", "source", "row", "kind", "ref", "dlogL", "mismatch", "kept err",
             "outside box (power / SNR^2)", "||delta||", "SNR ref / batched", "mm vs data",
             "ref gen"], rows,
            caption=esc(
                "Per row, data = the reference's own noiseless truth template (logL_R(truth) = 0), "
                "noise-weighted as the containers (scirdv1 XYZ, + the fitted tanh foreground at "
                "Tobs when on), in the move's convention. dlogL = logL(batched) - logL(ref); "
                "mismatch = 1 - <R|b>/sqrt(<R|R><b|b>) over the kept box; kept err = max|b - R| / "
                "max|R| over the kept layers; outside box = R's power in the active box outside "
                "the kept box, plain and noise-weighted; ||delta|| = the noise-weighted norm of "
                "b - R over the kept box; mm vs data over the active box (charges the power "
                "outside the kept box). Rows: truth, then near rows (t_plunge +/- "
                f"{cfg.near_dt:g} s, distance x (1 +/- {cfg.near_dist:g}), phi_ref +/- "
                f"{cfg.near_phi:g} rad). (info) = the production reference, not gating."))))
    return "".join(parts)
