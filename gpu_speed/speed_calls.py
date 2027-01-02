"""Times the GPU calls that a global fit repeats. gpu_speed.sh runs it once per variant.

    python speed_calls.py VARIANT --out FOLDER --lisatools CLONE [--backend cuda12x] [--quick]

All sources and all noise are synthetic. The engines come from the builders of the fit, with the
settings of its launchers, on a grid of 180 days. Every time is the time of one call, after warm-up,
with the device synchronised before and after: the median of some blocks of calls, and their spread.

The parts, each on its own (a part or call that fails is reported, and the others still run):

* tdi: the "TDI on the fly" of the galactic binaries. Once the whole Python call, once only its
  compiled function (kernel, launch, and wait) on arrays that exist already.
* gb: what the fit of the galactic binaries repeats. A step at fixed dimension (signal heterodyning)
  and its reference, the lookup likelihood (births and deaths), a template put in and taken out, the
  F-statistic with its references, the information matrix. The chunked likelihood and the swap, which
  the long runs do not call, for one small number of rows only.
* spline: the response from splines of amplitude and phase.
* emri: the template in the WDM domain, from ready-made amplitudes and phases of a usual size, so
  that FastEMRIWaveforms is not needed; and the time series of 128 hours at the end of an inspiral.
* sobbh: lookup likelihood and template of the stellar-mass binaries.
* mbh: the response of the black hole binaries alone, for a ready-made waveform, then the batched
  likelihood with the real waveform (phentax, JAX).
* noise: the likelihood of the noise levels, and the covariance and its inverse for one walker.
* extras: what a small allocation and a wait cost.

With --profile every call runs three times inside a named range, for the profiler.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DAY = 86400.0
#: The parts that a variant can change. The likelihood of the noise is Python and CuPy, which no option
#: of the compiler changes, and `whole` is about GBGPU only.
SOURCES = ("tdi", "gb", "spline", "emri", "sobbh", "mbh")
GB_ONLY = ("tdi", "gb")
PARTS = {"now": SOURCES + ("noise", "extras"), "lto": GB_ONLY,
         "fewer": SOURCES + ("noise",), "fewer-lto": SOURCES + ("noise",),
         "classes": SOURCES, "classes-lto": GB_ONLY, "blocks": GB_ONLY,
         "whole": GB_ONLY, "now-again": GB_ONLY, "raw": ("tdi",), "raw-direct": ("tdi",)}
#: All that `whole` and `now-again` time: enough to compare with "lto", and to see the noise of the machine.
FEW = ("tdi, compiled function: 1024 binaries, 1024 times", "step at fixed dimension: 4096 rows",
         "lookup likelihood: 4096 rows")


def sync(xp):
    if xp is not np:
        xp.cuda.runtime.deviceSynchronize()


def measure(fn, xp, seconds):
    """Median, smallest, largest time of a call, from blocks of at least `seconds`; and its result."""
    begin = time.perf_counter()
    for _ in range(3):
        sync(xp)
        t = time.perf_counter()
        fn()
        sync(xp)
        t = time.perf_counter() - t
        if time.perf_counter() - begin > 20:
            break
    n = max(1, math.ceil(seconds / t))
    blocks = []
    for _ in range(7 if t < 0.5 else 4 if t < 5 else 1):
        sync(xp)
        t = time.perf_counter()
        for _ in range(n):
            result = fn()
        sync(xp)
        blocks.append((time.perf_counter() - t) / n)
    return dict(median=float(np.median(blocks)), low=min(blocks), high=max(blocks), calls=n * len(blocks)), result


class Holder:
    """Data and inverse covariance of some walkers on the whole grid, as the engines read them."""

    def __init__(self, data, invc):
        self.linear_data_arr, self.linear_psd_arr = [data.ravel()], [invc.ravel()]
        self._n = len(data)

    def __len__(self):
        return self._n


class Run:
    def __init__(self, a):
        self.a, self.times, self.results, self.cache = a, {}, {}, {}
        self.out, self.quick = Path(a.out), a.quick
        if a.backend == "cpu":
            self.xp = np
        else:
            import cupy
            self.xp = cupy
        clone = Path(a.lisatools)
        for folder in (clone, clone / "scripts/gb", clone / "scripts/mbh"):
            sys.path.insert(0, str(folder))
        import _gb_testbox
        import gbgpu  # noqa: F401  (registers its backends)
        from tests.reference import fixed_inputs
        self.tb, self.fixed = _gb_testbox, fixed_inputs
        self.rng = np.random.default_rng(1)
        self.nf, self.nt, self.dt = _gb_testbox.grid_args(30 if a.quick else 180, laptop=a.quick)

    # ---- bookkeeping
    def time(self, name, fn, keep=None):
        """Time `fn`; `keep(result)` picks what is compared between the variants."""
        if self.a.variant in ("whole", "now-again") and not self.quick and name not in FEW:
            return
        try:
            if self.a.profile:
                self.profile(name, fn)
                return
            self.times[name], result = measure(fn, self.xp, 0.01 if self.quick else 0.1)
            print(f"{self.a.variant:10s} {name:60s} {1e3 * self.times[name]['median']:10.3f} ms", flush=True)
            if keep is not None:
                x = keep(result)
                self.results[name] = np.array(x.get() if hasattr(x, "get") else x)
        except Exception as e:
            self.failed(name, e)
        self.save()

    def profile(self, name, fn):
        warm, n = (0, 1) if self.quick else (2, 3)
        for _ in range(warm):
            fn()
        sync(self.xp)
        push, pop = self.ranges()
        push(f"call|{n}|{name}")
        for _ in range(n):
            fn()
            sync(self.xp)
        pop()
        print(f"{self.a.variant:10s} {name}", flush=True)

    def ranges(self):
        """Begin and end of a named range in the report of the profiler."""
        if self.xp is np:
            return lambda name: None, lambda: None
        try:
            return self.xp.cuda.nvtx.RangePush, self.xp.cuda.nvtx.RangePop
        except Exception:               # CuPy was built without them
            import nvtx
            return nvtx.push_range, nvtx.pop_range

    def failed(self, what, e):
        traceback.print_exc()
        print(f"== {self.a.variant}: {what} failed: {e!r}"[:300], flush=True)

    def save(self):
        if self.a.profile:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"{self.a.variant}.json").write_text(json.dumps(self.times, indent=1))
        np.savez(self.out / f"{self.a.variant}.npz", **self.results)

    def report_blocks(self, fn):
        """Let the kernel print its registers, its shared memory and how many blocks fit on a multiprocessor."""
        if self.xp is np or self.a.profile:
            return
        names = "GB_SIGHET_V5_VERBOSE", "GB_LOOKUP_VERBOSE"
        os.environ.update(dict.fromkeys(names, "1"))
        try:
            fn()
        finally:
            for name in names:
                del os.environ[name]

    def free(self):
        self.cache.clear()
        gc.collect()
        if self.xp is not np:
            self.xp.get_default_memory_pool().free_all_blocks()

    def once(self, name, make):
        if name not in self.cache:
            self.cache[name] = make()
        return self.cache[name]

    # ---- what several parts need
    @property
    def config(self):
        from lisatools.response.tdiconfig import TDIConfig
        return self.once("config", lambda: TDIConfig("2nd generation", force_backend=self.a.backend))

    @property
    def orbits(self):
        """Orbits on the usual grid of 50 s, but only around the data: less memory."""
        from lisatools.detector import ESAOrbits

        def make():
            t = self.fixed.DATA_T0 + np.arange(-40 * DAY, self.nt * 3600.0 + 40 * DAY, 50.0)
            o = ESAOrbits(t_arr=t, linear_interp_setup=False, force_backend=self.a.backend)
            o.t
            return o
        return self.once("orbits", make)

    @property
    def wdm(self):
        return self.once("wdm", lambda: self.tb.run_box(
            self.nf, self.nt, self.dt, self.fixed.DATA_T0, force_backend=self.a.backend))

    @property
    def general(self):
        """The general settings, as the builders of the fit read them."""
        from lisatools.domains import TDSettings
        b = self.a.backend
        return self.once("general", lambda: SimpleNamespace(
            domain_settings=self.wdm, data_t0=self.fixed.DATA_T0, force_backend=b, orbits=self.orbits,
            gpu_orbits=self.orbits, gpus=None if b == "cpu" else [0], Tobs=self.wdm.Tobs, dt=self.dt,
            data_td_settings=TDSettings(self.wdm.N, self.dt, force_backend=b)))

    @property
    def sens(self):
        return self.once("sens", lambda: self.tb.noise(self.wdm, self.wdm.Tobs, foreground="off", arms="equal")[0])

    def walker(self):
        """One walker on the whole grid: noise only."""
        xp = self.xp
        invc = xp.ascontiguousarray(xp.asarray(self.sens.invC, dtype=float))
        size = xp.sqrt(1.0 / xp.stack([invc[i, i] for i in range(3)]))
        noise = xp.asarray(np.random.default_rng(2).standard_normal(size.shape))
        return Holder((size * noise)[None], invc[None])

    def binaries(self, n):
        f0 = np.resize([20.38e-3, 16.72e-3, 6.22e-3, 3.51e-3, 2.61e-3, 1.4e-3], n)
        r = self.rng
        return np.column_stack([
            np.full(n, 1e-22), f0, 1e-18 * (f0 / 1e-3) ** (11 / 3), np.zeros(n), r.uniform(0, 2 * np.pi, n),
            np.arccos(r.uniform(-1, 1, n)), r.uniform(0, np.pi, n), r.uniform(0, 2 * np.pi, n),
            np.arcsin(r.uniform(-1, 1, n))])

    # ---- the TDI of a galactic binary on the fly
    def tdi(self, raw=None):
        from lisatools.response.tdionfly import GBTDIonTheFly
        xp, T, t0 = self.xp, self.nt * 3600.0, self.fixed.DATA_T0
        sizes = [(1, 1024), (64, 1024), (1024, 256), (1024, 1024), (4096, 1024)]
        for n, N in ([(1, 128), (4, 128)] if self.quick else sizes):
            t = t0 + np.linspace(0.0, 0.99 * T, N)
            gen = GBTDIonTheFly(t, T, t0, N / T, n, tdi_config=self.config, orbits=self.orbits,
                                force_backend=self.a.backend)
            p = self.binaries(n)
            arrays = [xp.zeros(3 * N * n, dtype=complex), xp.zeros(3 * N * n), xp.zeros(3 * N * n),
                      xp.zeros(N * n), xp.asarray(p).ravel().copy(), gen.t_arr.flatten().copy()]
            label = f"{n} binaries, {N} times"

            def signal(_, n=n, N=N, arrays=arrays):
                amp, phase = (a.reshape(n, 3, N)[:64] for a in arrays[1:3])
                return amp * xp.exp(1j * phase)
            if raw is None:
                wave = gen.wave_gen
                self.time(f"tdi, compiled function: {label}",
                          lambda: wave.run_wave_tdi_wrap(*arrays, N, n, 9, 3), signal)
                self.time(f"tdi, whole Python call: {label}", lambda: gen(*p.T))
            else:
                self.time(f"tdi, compiled function: {label}", raw(gen, arrays, N, n), signal)

    # ---- what the fit of the galactic binaries repeats
    def gb(self):
        from gbgpu.gb_likelihood import make_band_likelihood_engine
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
        xp, tb, quick, wdm = self.xp, self.tb, self.quick, self.wdm
        info = self.fixed.production("gb")
        info.t0, info.lookup_table_path = self.fixed.DATA_T0, tb.gb_table()
        info.sighet_nt_layer = self.nt // 36           # the launchers keep 36 hours between two nodes
        lookup = build_gb_wdm_comp(info, self.general, branch="gb")
        info.likelihood = "chunked"
        chunked = build_gb_wdm_comp(info, self.general, branch="gb")
        sighet = build_sighet_engine(info, lookup, branch="gb")
        on_lookup, on_chunked, on_sighet = (
            make_band_likelihood_engine(wdm, gb_wdm_comp=c, nchannels=3, tdi_channel_setup="XYZ")
            for c in (lookup, chunked, sighet))
        active = int(wdm.ind_max_t - wdm.ind_min_t + 1)

        # slabs of five layers, as in the fit: one for each binary that is updated at the same time
        slots = 4 if quick else 256
        p0 = self.binaries(slots)
        lo = tb.slab_lo_for(p0[:, 1], wdm)
        invc = tb.slab_invc(self.sens, wdm, lo)
        fill = dict(waveform_kwargs={}, band_slab_Nf=tb.SLAB_W, slab_min_f=lo)
        data, scratch = (tb.SlabHolder(np.zeros((slots, 3, tb.SLAB_W, active)), invc, lo, xp=xp) for _ in range(2))
        on_lookup.fill_template(data, p0, np.arange(slots), np.full(slots, 1024), factor=+1, **fill)
        for k, (rows, first) in enumerate(((1, 1), (2, 2), (8, 4)) if quick else ((1, 1), (256, 64), (4096, 256))):
            slot = np.arange(rows) % slots
            p = p0[slot].copy()
            p[:, 0] *= 1 + 0.01 * self.rng.standard_normal(rows)
            p[:, 4:7] += 0.01 * self.rng.standard_normal((rows, 3))
            N_vals = np.full(rows, 1024)
            kw = dict(data_index=slot, noise_index=slot, N_vals=N_vals, waveform_kwargs={})

            def refer(n=first):
                on_sighet.clear_in_model()
                on_sighet.setup_in_model(data, p0[:n], np.arange(n))
            self.time(f"reference of the steps: {first} binaries", refer)
            refer(slots)
            same = lambda x: x
            self.time(f"step at fixed dimension: {rows} rows", lambda: on_sighet.get_ll(data, p, **kw), same)
            if k == 2:
                self.report_blocks(lambda: on_sighet.get_ll(data, p, **kw))
            on_sighet.clear_in_model()
            self.time(f"lookup likelihood: {rows} rows", lambda: on_lookup.get_ll(data, p, **kw), same)
            if k == 2:
                self.report_blocks(lambda: on_lookup.get_ll(data, p, **kw))
            if k == 1:
                self.time(f"chunked likelihood: {rows} rows", lambda: on_chunked.get_ll(data, p, **kw), same)
                self.time(f"swap: {rows} rows", lambda: on_lookup.get_swap_ll(
                    data, xp.asarray(p0[slot]), xp.asarray(p), phase_maximize=False, **kw), lambda r: r.ll_diff)
            for what, factor in (("template put in", +1), ("template taken out", -1)):
                self.time(f"{what}: {rows} rows",
                          lambda: on_lookup.fill_template(scratch, p, slot, N_vals, factor=factor, **fill))
            scratch.linear_data_arr[0][:] = 0.0
            on_lookup.fill_template(scratch, p, slot, N_vals, factor=+1, **fill)
            x = scratch.linear_data_arr[0].reshape(slots, 3, -1)[:8]
            self.results[f"template, {rows} rows"] = np.array(x.get() if hasattr(x, "get") else x)
            scratch.linear_data_arr[0][:] = 0.0
        del data, scratch

        # one walker on the whole grid: the F-statistic that looks for new binaries, and the matrices
        from lisatools.globalfit.moves.gb_chol_cache import infomat_engine_env
        from lisatools.sampling.fstat_gridfit import build_sighet_call_fstat, sighet_fstat_ref_margin_hz
        walker = self.walker()
        spacing = sighet_fstat_ref_margin_hz(int(info.sighet_v4_knots), wdm.Tobs)
        n_refs = 8 if quick else 512
        refs = np.zeros((n_refs, 9))
        refs[:, 1] = 4e-3 + spacing * np.arange(n_refs)
        self.time(f"F-statistic, references: {n_refs} frequencies",
                  lambda: sighet.setup_fstat_references(refs, walker, assert_max_df0=0.5 * spacing * (1 + 1e-9)))
        both = lambda r: xp.concatenate([r[0] / xp.abs(r[0]).max(), r[1] / xp.abs(r[1]).max()], axis=1)
        try:
            call = build_sighet_call_fstat(sighet, walker, xp=xp, Tobs=wdm.Tobs,
                                           f0_lims_hz=(4e-3, 4e-3 + (n_refs - 6) * spacing))
            for rows in ((2, 8) if quick else (256, 4096)):
                q = self.binaries(rows)
                q[:, 1] = 4e-3 + self.rng.uniform(0, n_refs - 6, rows) * spacing
                q[:, 2] = 1e-18
                self.time(f"F-statistic, grid: {rows} rows", lambda: call(q), both)
            self.time(f"F-statistic, chunked: {rows // 8} rows",
                      lambda: chunked.get_fstat_ll_wdm(q[:rows // 8], walker), both)
        except Exception as e:
            self.failed("F-statistic", e)
        sighet.clear_fstat_references()
        with infomat_engine_env(sighet):
            for rows in ((1, 4) if quick else (256, 1024)):
                q = self.binaries(rows)
                self.time(f"information matrix: {rows} binaries",
                          lambda: sighet.information_matrix(q, walker, inds=[0, 1, 2, 4, 5, 6, 7, 8],
                                                            noise_index=np.zeros(rows, dtype=np.int32)),
                          lambda g: g / xp.sqrt(xp.einsum("nii->ni", g)[:, :, None] * xp.einsum("nii->ni", g)[:, None]))

    # ---- the response from splines
    def spline(self):
        from lisatools.response.tdionfly import TDTDIonTheFly
        xp, days, t0 = self.xp, 30 * DAY, self.fixed.DATA_T0
        for n, N, nodes in ((1, 64, 64), (2, 128, 64)) if self.quick else ((1, 128, 2048), (16, 1024, 2048), (256, 1024, 2048)):
            tin = np.linspace(-0.01 * days, 1.01 * days, nodes)
            f = np.linspace(1e-3, 3e-3, n)[:, None]
            amp = 1e-21 * (1 + 0.1 * np.cos(2 * np.pi * tin / days)) * np.ones((n, 1))
            phase = 2 * np.pi * (f * tin + 1e-10 * tin ** 2)
            gen = TDTDIonTheFly(xp.asarray(t0 + np.linspace(0.05, 0.95, N) * days), xp.asarray(amp), xp.asarray(phase),
                                N / days, n, n_params=4, t_input=xp.asarray(t0 + tin), tdi_config=self.config,
                                orbits=self.orbits, force_backend=self.a.backend)
            angles = [np.linspace(a, b, n) for a, b in ((0.3, 1.2), (0.1, 1.5), (0.2, 6.0), (-1.0, 1.0))]
            arrays = [xp.zeros(3 * N * n, dtype=complex), xp.zeros(3 * N * n), xp.zeros(3 * N * n), xp.zeros(N * n),
                      xp.asarray(np.array(angles).T).ravel().copy(), gen.t_arr.flatten().copy()]
            wave = gen.wave_gen

            def signal(_):
                amp_, phase_ = (a.reshape(n, 3, N)[:64] for a in arrays[1:3])
                return amp_ * xp.exp(1j * phase_)
            self.time(f"spline response: {n} sources, {N} times",
                      lambda: wave.run_wave_tdi_wrap(*arrays, N, n, 4, 3), signal)

    # ---- the template of an EMRI, from synthetic amplitudes and phases
    def emri_source(self, t_k, modes):
        """Knots, dense-output coefficients of the three phases, harmonics and their amplitudes: what
        FastEMRIWaveforms would give for an inspiral that does not end inside the data."""
        h = np.diff(t_k)
        f, fdot = np.array([1.61e-3, 1.35e-3, 0.93e-3]), np.array([6e-13, 5e-13, 2e-13])
        phase = 2 * np.pi * (f * t_k[:, None] + 0.5 * fdot * t_k[:, None] ** 2)
        C = np.zeros((h.size, 3, 8))
        C[:, :, 0], C[:, :, 1] = phase[:-1], np.diff(phase, axis=0)
        C[:, :, 2] = -np.pi * fdot * h[:, None] ** 2            # with this the polynomial is exact
        all_modes = np.array([(m, k, n) for m in range(1, 6) for k in (-1, 0, 1) for n in range(-2, 9)])
        ok = all_modes @ f
        mkn = all_modes[(ok > 8e-4) & (ok < 2e-2)][:modes].astype(np.int32)
        size = 1e-22 / (1.0 + np.abs(mkn).sum(axis=1)) * np.exp(1j * np.arange(len(mkn)))
        A = np.zeros((len(mkn), h.size, 4), dtype=complex)
        A[:, :, 0] = size[:, None] * (1 + 0.2 * np.arange(h.size) / h.size)
        A[:, :, 1] = size[:, None] * 0.2 / h.size / h
        A = np.concatenate([A, 0.3 * A.conj()])                 # and the partners with -m, -k, -n
        arrays = t_k, C, np.concatenate([mkn, -mkn]), A.real.copy(), A.imag.copy()
        from lisatools.sources.emri import wdm_direct
        if not hasattr(wdm_direct, "DenseInputs"):
            return arrays
        n = len(mkn)            # which harmonic is the partner of which, as the "fewer" code wants to know
        return wdm_direct.DenseInputs(arrays, (np.r_[np.arange(n, 2 * n), np.full(n, -2)].astype(np.int32),
                                               np.r_[np.full(n, 0.3), np.zeros(n)].astype(complex)))

    def emri(self):
        from lisatools.domains import WDMLookupTable
        from lisatools.sources.emri.wdm_direct import EMRIDirectWDM, accumulate_harmonic_batch
        xp, wdm, b = self.xp, self.wdm, self.a.backend
        table = WDMLookupTable.from_file(self.tb.gb_table(), force_backend=b)
        m_lo, m_hi = int(wdm.ind_min_f), int(wdm.ind_max_f) + 1
        t_start = float(wdm.t0) - 10 * DAY
        direct = EMRIDirectWDM(None, table, wdm, orbits=self.orbits, tdi_config=self.config, t_start=t_start,
                               data_t0=float(wdm.t0), force_backend=b, response="dense", f_band=(m_lo, m_hi))
        knots, modes = (20, 6) if self.quick else (80, 112)
        t_k = np.linspace(0.0, wdm.Tobs + 20 * DAY, knots)
        source = self.emri_source(t_k, modes)
        grid = direct._sparse_grid(SimpleNamespace(t_arr=t_k), None)
        pixels = np.arange(direct.pixel_edge, wdm.Nt - direct.pixel_edge)
        t_pix = float(wdm.t0) + pixels * wdm.layer_dt
        same = dict(Nf=wdm.Nf, Nt=wdm.Nt, dt=wdm.data_dt, layer_dt=wdm.layer_dt, layer_df=wdm.layer_df,
                    t0=float(wdm.t0), Nt_sub=direct.Nt_sub, num_m_layers=direct.num_m_layers,
                    fdot_axis_max=direct.fdot_axis_max, pixel_edge=direct.pixel_edge, backend=b, m_lo=m_lo)
        for n in ((1, 2) if self.quick else (1, 8)):
            items = [(source, (0.3 + 0.1 * i, 1.0 + 0.5 * i, 0.4 - 0.1 * i)) for i in range(n)]
            sub_row = np.repeat(np.arange(n), len(source[2]))

            def template():
                """The batched template of EMRIDirectWDM, after the calls to FastEMRIWaveforms."""
                out = direct._dense_response(items, [grid] * n)
                x = np.asarray(out.x.get() if hasattr(out.x, "get") else out.x)
                use = pixels[(t_pix > x[:, 0].max()) & (t_pix < x[:, -1].min())]
                arr = xp.zeros((n, 3, m_hi - m_lo, wdm.Nt))
                kernel = direct._kernel_backend(out)
                if kernel is None:
                    raise RuntimeError("the lookup kernel is missing")
                accumulate_harmonic_batch(
                    arr, table, None, None, use, None, sub_row=sub_row, num_sub=len(sub_row),
                    lookup_kernel=direct._lookup_fn(kernel, out, arr, sub_row, use, m_lo), **same)
                return arr
            size = f"{n} sources, {len(source[2])} harmonics"
            self.time(f"EMRI, response: {size}", lambda: direct._dense_response(items, [grid] * n))
            self.time(f"EMRI, template: {size}", template, lambda x: x[:2, :, ::7])

        # where an inspiral ends inside the data, the fit takes the last 128 layers sample by sample
        n = 1280 if self.quick else 128 * wdm.Nf
        end = t_start + t_k[-1] + 0.25 * n * wdm.data_dt
        ts = end + wdm.data_dt * np.arange(-n, 0)
        self.time(f"EMRI, tail at a plunge: 1 sources, {n} times",
                  lambda: direct._dense_td(items[0], ts, sum_subs=True, stop_taper=120.0), lambda x: x[:, ::53])

    # ---- the stellar-mass binaries
    def sobbh(self):
        from lisatools.globalfit.moves import SOBBHChunkedLikeMove
        from lisatools.globalfit.stock.erebor import source_runtime
        from tests.reference.test_sobbh import SOURCES
        xp, wdm = self.xp, self.wdm
        config = {f"sobbh_{k}": v for k, v in vars(self.fixed.production("sobbh")).items()}
        config.update(nchannels=3, tdi_gen_str="2nd generation", tdi_chan="XYZ", sobbh_use_tdionfly=True,
                      sobbh_reference_time=self.fixed.DATA_T0, sobbh_lookup_table_path=self.tb.gb_table())
        comp = source_runtime.get_sobbh_lookup_comp(self.general, config)
        walker = self.walker()
        buffer = xp.zeros((1, 3) + tuple(wdm.basis_shape_active))
        for n in ((2, 4) if self.quick else (8, 64)):
            p = np.resize(SOBBHChunkedLikeMove.to_chunked_basis(SOURCES), (n, 11)).copy()
            zero = np.zeros(n, dtype=np.int32)
            self.time(f"stellar-mass binary, likelihood: {n} rows",
                      lambda: comp.get_ll_wdm(p, walker, data_index=zero, noise_index=zero), lambda x: x)
            self.time(f"stellar-mass binary, template: {n} rows",
                      lambda: comp.fill_global_wdm(p, buffer, data_index=zero, factors=np.ones(n)))

    # ---- the black hole binaries
    def mbh(self):
        self.mbh_response()
        self.free()
        self.mbh_likelihood()

    def mbh_response(self):
        """The response of a batch, for a ready-made waveform on the window of the fit: 90 days
        before the merger, 14 days after it, on every second sample."""
        from lisatools.response.directresponse import pyResponseTDI
        xp, dt = self.xp, 20.0 if self.quick else 5.0
        for n, days in ((1, 1), (1, 2), (2, 2)) if self.quick else ((1, 1), (1, 104), (8, 104)):
            N = int(days * DAY / dt)
            t = np.arange(N) * dt
            x = xp.asarray(1e-21 * np.exp(2j * np.pi * (2e-4 * t + 1e-11 * t ** 2)) * np.ones((n, 1)))
            response = pyResponseTDI(sampling_frequency=1.0 / dt, num_pts=N, order=8, orbits=self.orbits,
                                     tdi="2nd generation", tdi_chan="XYZ", force_backend=self.a.backend)
            lam, beta = xp.linspace(0.3, 5.0, n), xp.linspace(-1.0, 1.0, n)
            t0 = xp.full(n, self.fixed.DATA_T0)

            def call():
                response.get_projections(x, lam=lam, beta=beta, t0=t0, t_buffer=15000.0)
                return response.get_tdi_delays()
            self.time(f"black holes, response: {n} sources, {N} times", call,
                      lambda tdi: xp.asarray(tdi)[..., ::101])

    def mbh_likelihood(self):
        """The batched likelihood, through the benchmark that lisatools has for it."""
        import jax
        kinds = sorted({d.platform for d in jax.devices()})
        print(f"== {self.a.variant}: JAX computes the waveform of the black holes on: {', '.join(kinds)}", flush=True)
        import mbh_batched_gpu_benchmark as bench
        from lisatools.domains import WDMSignal
        args = ["--backend", self.a.backend, "--n-containers", "4", "--order", "8"]
        args += ["--smoke"] if self.quick else ["--nt", "2880", "--merger-day", "100", "--window-decimate", "2"]
        ctx = bench.build_context(bench.parse_args(args))
        generator, adapter = bench.build_windowed_adapter(ctx)
        empty = WDMSignal(ctx.xp.zeros((3,) + tuple(ctx.wdm.basis_shape_active)), ctx.wdm)
        acs = bench.build_containers(ctx, empty)
        n = 2 if self.quick else 8
        move = bench.build_move(ctx, acs, adapter, SimpleNamespace(get_signals_for_residuals=None), n)
        rows, walker = bench.jitter_rows(ctx.truth, n, 1.0, 0), np.arange(n) % 4
        move.setup_likelihood_here(rows[:4])
        inner, waveform = generator._aligned_polarizations, []

        def timed(*a, **k):
            sync(self.xp)
            t = time.perf_counter()
            r = inner(*a, **k)
            for x in r:
                getattr(x, "block_until_ready", lambda: None)()
            waveform.append(time.perf_counter() - t)
            return r
        if not self.a.profile:
            generator._aligned_polarizations = timed
        self.time(f"black holes, batched likelihood: {n} rows", lambda: move.compute_like(rows, walker), lambda x: x)
        if waveform:             # without the first calls, in which JAX compiles
            w = waveform[3:] or waveform[-1:]
            self.times[f"black holes, of it the waveform: {n} rows"] = dict(
                median=float(np.median(w)), low=min(w), high=max(w), calls=len(w))

    # ---- the noise levels
    def noise(self):
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.domains import WDMSignal
        from lisatools.globalfit.moves.psdmove import PSDMove
        from lisatools.globalfit.stock.erebor.noise import make_galfor_log_transform_container
        xp, wdm, fixed = self.xp, self.wdm, self.fixed
        backend = fixed.noise_backend(wdm)
        data = self.walker().linear_data_arr[0].reshape((3,) + tuple(wdm.basis_shape_active))
        levels, galfor = np.array(fixed.PSD_LEVELS), np.array(fixed.GALFOR_LEVELS)
        walkers = 2 if self.quick else 4
        acs = AnalysisContainerArray(
            [AnalysisContainer(WDMSignal(data.copy(), wdm),
                               backend.matrix_from_params(f"walker_{w}", levels, galfor_params=galfor))
             for w in range(walkers)], gpus=None if xp is np else [0])
        move = PSDMove(acs, {}, sensitivity_backend=backend, name="speed",
                       galfor_transform_fn=make_galfor_log_transform_container())
        log = galfor.copy()
        log[[0, 1, 3, 4]] = np.log10(log[[0, 1, 3, 4]])
        for n in ((2, 4) if self.quick else (8, 24)):
            change = 1 + 0.01 * np.random.default_rng(3).standard_normal((n, 1))
            self.time(f"noise, likelihood: {n} rows", lambda: move._score_rows(
                np.arange(n) % walkers, levels * change, np.tile(log, (n, 1)), None), lambda x: x)
        if not move._batched_route_ready():
            print(f"== {self.a.variant}: the noise likelihood is not the batched one: {move._batch_route_reason}")

        def inverse():
            m = backend.matrix_from_params("walker_0", levels, galfor_params=galfor)
            return m.invC, m.detC
        self.time("noise, covariance and its inverse: 1 walkers", inverse)

    # ---- what a launcher pays besides its kernel
    def extras(self):
        if self.xp is np:
            return
        rt = self.xp.cuda.runtime
        host = np.zeros(200, dtype=np.uint8)

        def allocations(k):
            def fn():
                p = [rt.malloc(host.nbytes) for _ in range(k)]
                for q in p:
                    rt.memcpy(q, host.ctypes.data, host.nbytes, rt.memcpyHostToDevice)
                for q in p:
                    rt.free(q)
            return fn

        self.time("only waiting for an idle device", rt.deviceSynchronize)
        self.time("only 3 small allocations, copies and frees", allocations(3))
        self.time("only 5 small allocations, copies and frees", allocations(5))


def raw_launcher(cutils, folder, direct=False):
    """gb_run_wave_tdi_kernel compiled by CuPy (see raw_module.py), launched as the package does it."""
    import cupy as cp
    from raw_module import KERNEL, write_sources
    source = write_sources(folder, cutils, direct)
    t = time.perf_counter()
    mod = cp.RawModule(code=source, name_expressions=(KERNEL,),
                       options=("-std=c++17", "-default-device", f"-I{folder}"))      # CuPy adds its CUB
    kernel = mod.get_function(KERNEL)
    print(f"CuPy compiled it in {time.perf_counter() - t:.0f} s")
    try:
        print(f"== {'raw-direct' if direct else 'raw'}: {kernel.attributes['num_regs']} registers a thread")
    except Exception as e:                  # only for information
        print(f"the registers are not known: {e!r}")
    orbits_t = np.dtype([("sc_t0", "f8"), ("sc_dt", "f8"), ("sc_N", "i4"), ("ltt_t0", "f8"), ("ltt_dt", "f8"),
                         ("ltt_N", "i4"), ("n_arr", "u8"), ("ltt_arr", "u8"), ("x_arr", "u8"), ("nlinks", "i4"),
                         ("nspacecraft", "i4"), ("armlength", "f8"), ("links", "u8"), ("sc_r", "u8"),
                         ("sc_e", "u8")], align=True)
    tdi_t = np.dtype([("unit_starts", "u8"), ("unit_lengths", "u8"), ("tdi_base_link", "u8"),
                      ("tdi_link_combinations", "u8"), ("tdi_signs_in", "u8"), ("channels", "u8"),
                      ("num_units", "i4"), ("num_channels", "i4")], align=True)
    at = lambda x: x.ctypes.data if isinstance(x, np.ndarray) else x.data.ptr

    def launcher(gen, arrays, N, n):
        shared = 29 * N
        if shared > 48 * 1024:          # CuPy has no call to ask for more
            return None
        (sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N, n_arr, ltt, x, links, r, e, arm) = gen.orbits.pycppdetector_args
        o = np.array((sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N, at(n_arr), at(ltt), at(x), 6, 3, arm,
                      at(links), at(r), at(e)), dtype=orbits_t)
        (starts, lengths, base, comb, signs, channels, units, nch) = gen.tdi_config.pytdiconfig_args
        c = np.array((at(starts), at(lengths), at(base), at(comb), at(signs), at(channels), units, nch), dtype=tdi_t)
        out, amp, phase, ref, params, t = arrays
        i, f = np.int32, np.float64

        def call():
            kernel((n,), (128,), (o, c, f(gen.T), f(gen.t_ref), i(shared), out, amp, phase, ref, params, t,
                                  i(N), i(n), i(9), i(3)), shared_mem=shared)
            cp.cuda.runtime.deviceSynchronize()
        return call
    return launcher


def check_origin(folder):
    """Stop if a package does not come from the environment of this variant."""
    import gbgpu
    import gpubackendtools
    import lisatools
    for m in (gpubackendtools, lisatools, gbgpu):
        print(m.__name__, m.__file__)
        if not Path(m.__file__).resolve().is_relative_to(Path(folder).resolve()):
            sys.exit(f"== {m.__name__} comes from {m.__file__}, not from {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", choices=list(PARTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lisatools", required=True, help="a clone of lisatools: its folders tests and scripts are used")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--quick", action="store_true", help="a few small calls, to test the script")
    ap.add_argument("--parts", nargs="+", help="only these parts")
    ap.add_argument("--profile", action="store_true", help="no timing: run each call in a range for the profiler")
    ap.add_argument("--packages", help="stop if a package is not from this folder")
    ap.add_argument("--cutils", nargs=3, help="variants raw and raw-direct: the folders cutils of the three packages")
    a = ap.parse_args()
    if a.packages:
        check_origin(a.packages)
    r = Run(a)
    for part in a.parts or PARTS[a.variant]:
        t = time.perf_counter()
        try:
            if a.variant.startswith("raw"):
                r.tdi(raw_launcher(a.cutils, r.out / f"{a.variant}_source", direct=a.variant == "raw-direct"))
            else:
                getattr(r, part)()
        except Exception as e:
            r.failed(f"the part {part}", e)
        r.free()
        print(f"part {part}: {time.perf_counter() - t:.0f} s", flush=True)
    r.save()
    for name, m in sorted(sys.modules.items()):        # the compiled parts
        if "_backend_" in name and getattr(m, "__file__", None) and m.__file__.endswith(".so"):
            print(name, m.__file__)


if __name__ == "__main__":
    main()
