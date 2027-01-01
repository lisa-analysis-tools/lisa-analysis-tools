"""Times the frequent GPU calls of the galactic binaries. gpu_speed.sh runs it once per variant.

    python speed_calls.py run VARIANT --out FOLDER --testbox LAT/scripts/gb [--backend cuda12x] [--quick]
    python speed_calls.py table FOLDER        the table of all variants in FOLDER

All sources are synthetic. Every time is the time of one call, after warm-up, with the device
synchronised before and after: the median of seven blocks of calls, and the spread between them.
The calls:

* tdi: `GBTDIonTheFly` of lisatools, the "TDI on the fly" of the galactic binaries. Once the whole
  Python call, once only its compiled function (kernel, launch, and wait) on arrays that exist already.
* the four calls that the fit of the galactic binaries repeats most: a step at fixed dimension
  (signal heterodyning), the reference that these steps need, the lookup likelihood (births, deaths,
  exact values), and the chunked likelihood (temperature swaps and the F-statistic use its kernels).
* spline: the response from splines of amplitude and phase, which the black holes, EMRIs and
  stellar-mass binaries use.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPEATS = 7


def sync(xp):
    if xp is not np:
        xp.cuda.runtime.deviceSynchronize()


def measure(fn, xp, seconds):
    """Median, smallest, largest time of a call, from blocks of at least `seconds`."""
    for _ in range(3):
        sync(xp)
        t = time.perf_counter()
        fn()
        sync(xp)
        t = time.perf_counter() - t
    n = max(1, math.ceil(seconds / t))
    blocks = []
    for _ in range(REPEATS):
        sync(xp)
        t = time.perf_counter()
        for _ in range(n):
            fn()
        sync(xp)
        blocks.append((time.perf_counter() - t) / n)
    return dict(median=float(np.median(blocks)), low=min(blocks), high=max(blocks), calls=n * REPEATS)


class Run:
    def __init__(self, a):
        self.a, self.times, self.results = a, {}, {}
        self.out = Path(a.out)
        if a.backend == "cpu":
            self.xp = np
        else:
            import cupy
            self.xp = cupy
        sys.path.insert(0, str(a.testbox))
        import _gb_testbox
        import gbgpu  # noqa: F401  (registers its backends)
        self.tb = _gb_testbox
        self.rng = np.random.default_rng(1)

    def time(self, name, fn):
        self.times[name] = measure(fn, self.xp, 0.01 if self.a.quick else 0.1)
        print(f"{self.a.variant:10s} {name:60s} {1e3 * self.times[name]['median']:10.3f} ms", flush=True)

    def keep(self, name, x):
        self.results[name] = np.asarray(x.get() if hasattr(x, "get") else x)

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"{self.a.variant}.json").write_text(json.dumps(self.times, indent=1))
        np.savez(self.out / f"{self.a.variant}.npz", **self.results)

    def binaries(self, n):
        f0 = np.resize([20.38e-3, 16.72e-3, 6.22e-3, 3.51e-3, 2.61e-3, 1.4e-3], n)
        r = self.rng
        return np.column_stack([
            np.full(n, 1e-22), f0, 1e-18 * (f0 / 1e-3) ** (11 / 3), np.zeros(n), r.uniform(0, 2 * np.pi, n),
            np.arccos(r.uniform(-1, 1, n)), r.uniform(0, np.pi, n), r.uniform(0, 2 * np.pi, n),
            np.arcsin(r.uniform(-1, 1, n))])

    def orbits(self):
        from lisatools.detector import DefaultOrbits
        return DefaultOrbits(force_backend=self.a.backend, frame="icrs")

    # ---- the TDI of a galactic binary on the fly
    def tdi(self, raw=None):
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import GBTDIonTheFly
        xp, year = self.xp, 365.25 * 86400.0
        t0 = self.tb.REF + self.tb.START_OFFSET_S
        orbits, config = self.orbits(), TDIConfig("2nd generation", force_backend=self.a.backend)
        sizes = [(1, 1024), (64, 1024), (1024, 256), (1024, 1024), (4096, 256), (4096, 1024), (1024, 4096)]
        for n, N in ([(1, 128), (4, 128)] if self.a.quick else sizes):
            t = t0 + np.linspace(0.0, 0.9 * year, N)
            gen = GBTDIonTheFly(t, year, self.tb.REF, N / year, n, tdi_config=config, orbits=orbits,
                                force_backend=self.a.backend)
            p = self.binaries(n)
            arrays = [xp.zeros(3 * N * n, dtype=complex), xp.zeros(3 * N * n), xp.zeros(3 * N * n),
                      xp.zeros(N * n), xp.asarray(p).ravel().copy(), gen.t_arr.flatten().copy()]
            label = f"{n} binaries, {N} times"
            if raw is None:
                wave = gen.wave_gen
                try:
                    wave.run_wave_tdi_wrap(*arrays, N, n, 9, 3)
                except Exception as e:           # 4096 times need more shared memory than some GPUs have
                    print(f"== tdi, {label}: left out: {e}"[:200])
                    continue
                one = lambda: wave.run_wave_tdi_wrap(*arrays, N, n, 9, 3)
                self.time(f"tdi, compiled function: {label}", one)
                self.time(f"tdi, whole Python call: {label}", lambda: gen(*p.T))
            else:
                one = raw(gen, arrays, N, n)
                if one is None:
                    continue
                self.time(f"tdi, compiled function: {label}", one)
            one()
            amp, phase = (a.reshape(n, 3, N)[:64] for a in arrays[1:3])
            self.keep(f"tdi, {label}", amp * xp.exp(1j * phase))

    # ---- the likelihoods of the galactic binaries
    def likelihoods(self):
        xp, tb, quick = self.xp, self.tb, self.a.quick
        nf, nt, dt = tb.grid_args(20 if quick else 180, laptop=quick)
        wdm = tb.run_box(nf, nt, dt, tb.REF + tb.START_OFFSET_S, force_backend=self.a.backend)
        names = dict(chunked="chunked likelihood", lookup_kernel="lookup likelihood",
                     sighet_lookupref="step at fixed dimension")
        engines = tb.build_engines(wdm, self.orbits(), names=list(names), backend=self.a.backend)
        sens, _ = tb.noise(wdm, wdm.Tobs, foreground="off", arms="equal")
        T = int(wdm.ind_max_t - wdm.ind_min_t + 1)
        for rows in ([2, 8] if quick else [256, 4096]):
            slots = min(rows, 4 if quick else 256)
            p0 = self.binaries(slots)
            lo = tb.slab_lo_for(p0[:, 1], wdm)
            data = tb.SlabHolder(np.zeros((slots, 3, tb.SLAB_W, T)), tb.slab_invc(sens, wdm, lo), lo, xp=xp)
            engines["chunked"].fill_template(data, p0, np.arange(slots), np.full(slots, 1024), factor=+1,
                                             waveform_kwargs={}, band_slab_Nf=tb.SLAB_W, slab_min_f=lo)
            slot = np.arange(rows) % slots
            p = p0[slot].copy()
            p[:, 0] *= 1 + 0.01 * self.rng.standard_normal(rows)
            p[:, 4:7] += 0.01 * self.rng.standard_normal((rows, 3))
            kw = dict(data_index=slot, noise_index=slot, N_vals=np.full(rows, 1024), waveform_kwargs={})
            for name, what in names.items():
                e = engines[name]
                if name == "sighet_lookupref":
                    refer = lambda: e.setup_in_model(data, p0, np.arange(slots))
                    self.time(f"reference of the steps: {slots} binaries", refer)
                    refer()
                self.time(f"{what}: {rows} rows", lambda: e.get_ll(data, p, **kw))
                self.keep(f"{what}, {rows} rows", e.get_ll(data, p, **kw))
                if name == "sighet_lookupref":
                    e.clear_in_model()

    # ---- the response from splines
    def spline(self):
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import TDTDIonTheFly
        xp, days = self.xp, 30 * 86400.0
        t0 = self.tb.REF + self.tb.START_OFFSET_S
        orbits, config = self.orbits(), TDIConfig("2nd generation", force_backend=self.a.backend)
        for n in ([2] if self.a.quick else [1, 16, 256]):
            N, nodes = (128, 64) if self.a.quick else (1024, 2048)
            tin = np.linspace(-0.01 * days, 1.01 * days, nodes)
            f = np.linspace(1e-3, 3e-3, n)[:, None]
            amp = 1e-21 * (1 + 0.1 * np.cos(2 * np.pi * tin / days)) * np.ones((n, 1))
            phase = 2 * np.pi * (f * tin + 1e-10 * tin ** 2)
            gen = TDTDIonTheFly(xp.asarray(t0 + np.linspace(0.05, 0.95, N) * days), xp.asarray(amp), xp.asarray(phase),
                                N / days, n, n_params=4, t_input=xp.asarray(t0 + tin), tdi_config=config,
                                orbits=orbits, force_backend=self.a.backend)
            angles = [np.linspace(a, b, n) for a, b in ((0.3, 1.2), (0.1, 1.5), (0.2, 6.0), (-1.0, 1.0))]
            arrays = [xp.zeros(3 * N * n, dtype=complex), xp.zeros(3 * N * n), xp.zeros(3 * N * n), xp.zeros(N * n),
                      xp.asarray(np.array(angles).T).ravel().copy(), gen.t_arr.flatten().copy()]
            wave = gen.wave_gen
            self.time(f"spline, compiled function: {n} sources, {N} times",
                      lambda: wave.run_wave_tdi_wrap(*arrays, N, n, 4, 3))
            self.time(f"spline, whole Python call: {n} sources, {N} times", lambda: gen(*angles))
            amp_, phase_ = (a.reshape(n, 3, N)[:64] for a in arrays[1:3])
            self.keep(f"spline, {n} sources", amp_ * xp.exp(1j * phase_))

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


def run(a):
    if a.packages:
        check_origin(a.packages)
    r = Run(a)
    if a.variant.startswith("raw"):
        r.tdi(raw_launcher(a.cutils, r.out / f"{a.variant}_source", direct=a.variant == "raw-direct"))
    else:
        for part in (r.tdi, r.likelihoods, r.spline, r.extras):
            try:
                part()
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"== {a.variant}: the part {part.__name__} failed: {e!r}"[:300])
            r.save()
    r.save()
    for name, m in sorted(sys.modules.items()):        # the compiled parts
        if "_backend_" in name and getattr(m, "__file__", None) and m.__file__.endswith(".so"):
            print(name, m.__file__)


def table(folder):
    order = ["now", "lto", "whole", "raw", "raw-direct", "now-again"]
    names = [v for v in order if (Path(folder) / f"{v}.json").exists()]
    if not names or names[0] != "now":
        print("there is no result of the variant 'now'")
        return 1
    times = {v: json.loads((Path(folder) / f"{v}.json").read_text()) for v in names}
    print("Milliseconds per call (half of the spread in %), then how many times faster the other variants are.")
    print(f"{'':58s}{'now':>17s}" + "".join(f"{v:>16s}" for v in names[1:]))
    spread = lambda t: 50 * (t["high"] - t["low"]) / t["median"]
    for call, t in times["now"].items():
        row = f"{call:58s}{1e3 * t['median']:11.3f} {spread(t):3.0f} %"
        for v in names[1:]:
            o = times[v].get(call)
            row += f"{t['median'] / o['median']:9.2f}x {spread(o):3.0f} %" if o else f"{'-':>16s}"
        print(row)
    print("\nHow much of a call does not grow with the number of binaries (from the two largest numbers):")
    groups = {}
    for call, t in times["now"].items():
        if ": " in call and not call.startswith("only"):
            what, size = call.split(": ")
            n, rest = size.split(" ", 1)
            groups.setdefault((what, rest), []).append((int(n), t["median"]))
    for (what, rest), pts in groups.items():
        if len(pts) > 1:
            (n1, t1), (n2, t2) = sorted(pts)[-2:]
            fixed = t1 - n1 * (t2 - t1) / (n2 - n1)
            print(f"  {what}, {rest.split(', ')[-1]}: about {1e3 * max(fixed, 0):.3f} ms, "
                  f"{100 * max(fixed, 0) / t2:.0f} % of the call with {n2}")
    print("\nLargest difference of the results against 'now', relative to the largest value:")
    with np.load(Path(folder) / "now.npz") as ref:
        for v in names[1:]:
            with np.load(Path(folder) / f"{v}.npz") as x:
                off = {k: float(np.abs(x[k] - ref[k]).max() / np.abs(ref[k]).max()) for k in ref.files if k in x.files}
            worst = sorted(off, key=off.get)[-1:]
            print(f"  {v}: " + (f"{off[worst[0]]:.1e} ({worst[0]}), {len(off)} results" if worst else "nothing to compare"))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("run")
    b.add_argument("variant")
    b.add_argument("--out", required=True)
    b.add_argument("--testbox", required=True, help="the folder scripts/gb of lisatools")
    b.add_argument("--backend", default="cpu")
    b.add_argument("--quick", action="store_true", help="a few small calls, to test the script")
    b.add_argument("--packages", help="stop if a package is not from this folder")
    b.add_argument("--cutils", nargs=3, help="variants raw and raw-direct: the folders cutils of the three packages")
    c = sub.add_parser("table")
    c.add_argument("folder")
    a = ap.parse_args()
    sys.exit(table(a.folder) if a.what == "table" else run(a))
