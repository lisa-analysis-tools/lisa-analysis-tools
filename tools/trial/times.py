"""Times of the responses on one core, and their results, for one state of the code.

    python times.py NAME OUT TESTBOX     (TESTBOX: the folder scripts/gb)
"""
import json
import sys
import time

import numpy as np

name, out, testbox = sys.argv[1:4]
only = sys.argv[4] if len(sys.argv) > 4 else None
sys.path[:0] = [testbox, testbox + "/../.."]
import _gb_testbox as tb
import bbhx, gbgpu  # noqa: F401
from lisatools.detector import DefaultOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly, SOBBHTDIonTheFly, TDTDIonTheFly

rng, YEAR, T0 = np.random.default_rng(1), 365.25 * 86400.0, tb.REF + tb.START_OFFSET_S
orbits, config = DefaultOrbits(force_backend="cpu", frame="icrs"), TDIConfig("2nd generation", force_backend="cpu")
times, results = {}, {}


def clock(what, fn, seconds=0.6, blocks=9):
    if only and only not in what:
        return
    fn(); t = time.perf_counter(); fn(); t = time.perf_counter() - t
    n, all_ = max(1, int(np.ceil(seconds / t))), []
    if only:                            # for the profiler: some seconds of the same call
        for _ in range(int(8 / t)):
            fn()
        return
    for _ in range(blocks):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        all_.append((time.perf_counter() - t) / n)
    times[what] = [float(np.median(all_)), min(all_), max(all_)]
    print(f"{name:5s} {what:42s} {1e3 * times[what][0]:9.3f} ms  ({1e3 * min(all_):.3f} to {1e3 * max(all_):.3f})", flush=True)


def binaries(n):
    f0 = np.resize([20.38e-3, 16.72e-3, 6.22e-3, 3.51e-3, 2.61e-3, 1.4e-3], n)
    return np.column_stack([np.full(n, 1e-22), f0, 1e-18 * (f0 / 1e-3) ** (11 / 3), np.zeros(n), rng.uniform(0, 6, n),
                            np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 3, n), rng.uniform(0, 6, n), rng.uniform(-1.2, 1.2, n)])


def response(what, gen, params, n, N, npar):
    if only and only not in what:
        return
    a = [np.zeros(3 * N * n, complex), np.zeros(3 * N * n), np.zeros(3 * N * n), np.zeros(N * n),
         np.ascontiguousarray(params).ravel().copy(), gen.t_arr.flatten().copy()]
    wave = gen.wave_gen
    clock(what, lambda: wave.run_wave_tdi_wrap(*a, N, n, npar, 3))
    wave.run_wave_tdi_wrap(*a, N, n, npar, 3)
    results[what] = a[0].reshape(n, 3, N)
    results[what + ", amplitude and phase"] = (a[1] * np.exp(1j * a[2])).reshape(n, 3, N)


n, N = 6, 1024
response("galactic binaries, TDI on the fly", GBTDIonTheFly(T0 + np.linspace(0, .9 * YEAR, N), YEAR, tb.REF, N / YEAR, n,
         tdi_config=config, orbits=orbits, force_backend="cpu"), binaries(n), n, N, 9)
n = 4
p = np.column_stack([[36.0, 30, 50, 20], [29.0, 25, 40, 18], [.1, 0, .3, -.2], [0, .2, -.1, .1], [4e8, 3e8, 8e8, 2e8],
                     [0.012, 0.015, 0.010, 0.02], [.3, 1, 2, 3], [.4, 1, 2, 2.5], [.2, .9, 1.5, 2.8], [1., 2, 3, 5], [-.5, 0, .4, 1]])
response("stellar-mass binaries, closed form", SOBBHTDIonTheFly(T0 + np.linspace(0, .25 * YEAR, N), YEAR, T0, N / YEAR, n,
         tdi_config=config, orbits=orbits, force_backend="cpu"), p, n, N, 11)
days, tin = 30 * 86400.0, np.linspace(-0.01, 1.01, 2048) * 30 * 86400.0
f = np.linspace(1e-3, 2e-2, n)[:, None]
amp = 1e-21 * (1 + 0.1 * np.cos(2 * np.pi * tin / days)) * np.ones((n, 1))
gen = TDTDIonTheFly(T0 + np.linspace(.05, .95, N) * days, amp, 2 * np.pi * (f * tin + 1e-10 * tin ** 2), N / days, n, n_params=4,
                    t_input=T0 + tin, tdi_config=config, orbits=orbits, force_backend="cpu")
response("spline response (MBHB, EMRI, stellar-mass)", gen, np.array([[.3, .1, .2, -1], [.8, 1, 2, 0], [1.2, 1.5, 6, 1], [2, 2, 3, .5]]), n, N, 4)
from tests.test_tdi_dense import TDDenseTest  # noqa: E402

TDDenseTest.setUpClass()
dense, par = TDDenseTest()._random_dense("cpu", N=1000), TDDenseTest.params
clock("dense response (EMRI)", lambda: dense.channels(par, sum_subs=True))
if not only:
    results["dense response (EMRI)"] = np.asarray(dense.channels(par, sum_subs=True))
if only and not ("chunked" in only or "step" in only):
    sys.exit()

nf, nt, dt = tb.grid_args(20, laptop=True)
wdm = tb.run_box(nf, nt, dt, T0)
engines = tb.build_engines(wdm, orbits, names=["chunked", "lookup_kernel", "sighet_lookupref"], backend="cpu")
sens, _ = tb.noise(wdm, wdm.Tobs, foreground="off", arms="equal")
slots, rows, T = 4, 8, int(wdm.ind_max_t - wdm.ind_min_t + 1)
p0 = binaries(slots); lo = tb.slab_lo_for(p0[:, 1], wdm); slot = np.arange(rows) % slots
data = tb.SlabHolder(np.zeros((slots, 3, tb.SLAB_W, T)), tb.slab_invc(sens, wdm, lo), lo)
d0 = np.random.default_rng(3).standard_normal((slots, 3, tb.SLAB_W, T))          # the same data for every state
invc = tb.slab_invc(sens, wdm, lo); d0 /= np.sqrt(np.abs(np.einsum("nccwt->ncwt", invc)) + 1e-300)
data = tb.SlabHolder(d0, invc, lo)
p = p0[slot].copy(); p[:, 0] *= 30; p[:, 4:7] += 0.01 * rng.standard_normal((rows, 3))
kw = dict(data_index=slot, noise_index=slot, N_vals=np.full(rows, 1024), waveform_kwargs={})
for e, what in (("chunked", "chunked likelihood"), ("lookup_kernel", "lookup likelihood"), ("sighet_lookupref", "step at fixed dimension")):
    eng = engines[e]
    if e.startswith("sig"):
        eng.setup_in_model(data, p0, np.arange(slots))
    clock(what, lambda: eng.get_ll(data, p, **kw))
    if only:
        continue
    results[what] = np.asarray(eng.get_ll(data, p, **kw))
if not only:
    json.dump(times, open(f"{out}/{name}.json", "w")); np.savez(f"{out}/{name}.npz", **results)
