"""The new waveform of GBGPU on a GPU, against the CPU.

    python waveform_gpu.py          about three minutes (estimate), on the first GPU
    python waveform_gpu.py cpu      the same without a GPU, to test this program

Run it in any folder, with GBGPU `fd-closed-form` and lisatools `all-open-changes` installed. Every
line "== waveform, ..., limit ..." is one check: the number, its limit, and ok or NOT OK. A check
that fails does not stop the others. Exit code 0 means that all are ok.

WHERE THE LIMITS COME FROM. The CPU version agrees with the response in the time domain (request 46 of
GBGPU), so here the GPU only has to give the numbers of the CPU. Both run the same formulas and differ
in the last digit of a sine or of a sum. The phase is about a million radians, and at low frequencies
X, Y, Z are small differences of large numbers, so a last digit becomes up to about 1e-7 of the
template at 0.5 mHz. With `cpu` the second side has 2 pi more in every phase and the next larger number
for every frequency, which shows the size of this rounding: 6e-8 of the norm for templates, 9e-7 of
<h|h> for likelihoods, 8e-6 for the F-statistic, which solves for four amplitudes, and 1e-4 of the
diagonal for information matrices, which are made of small differences. The limits are ten times this,
or a little more. The largest values come from the binary at 0.5 mHz, which is weak in these data.

THE FREQUENCY KERNELS are those of GBFDComputations. Their templates also have to be those of GBGPU: the abrupt start
and end of the data are in closed form in both.

THE GROUPS. gather_gb_samples runs on a synthetic chain, on the CPU and on the GPU, and must give the
same groups, sample for sample. The groups that the old waveform gave are stored in this file.
"""
import contextlib
import hashlib
import os
import sys
import time
import traceback
import warnings
from types import SimpleNamespace
from unittest import mock

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
warnings.filterwarnings("ignore")

import numpy as np

GPU = sys.argv[1:] != ["cpu"]
GROUPS_OF_THE_OLD_WAVEFORM = "6572c3b219b863fd 5430b6aa346a453b"  # the chain, and its groups
TEMPLATES, NUMBERS, FSTAT, MATRICES = 1e-6, 1e-5, 1e-4, 1e-3  # see above
ENDS = 3e-3  # two ways to the same template: 9e-4 on the CPU, from the fewer times that GBGPU takes at 20 mHz
results = []


def say(what, value, limit, good, more=""):
    """One line for one check."""
    results.append(bool(good))
    print(f"== waveform, {what}: {value}, limit {limit}: {'ok' if good else 'NOT OK'}{more and ' (' + more + ')'}", flush=True)


def small(what, value, limit, more=""):
    """A number that has to be below its limit; nan is not."""
    say(what, f"{value:.1e}", f"{limit:.0e}", value < limit, more)


@contextlib.contextmanager
def check(what):
    """An error counts as a failed check, and the program goes on."""
    try:
        yield
    except Exception as error:
        traceback.print_exc()
        say(what, f"stopped with {type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"[:200], "none", False)


try:
    if GPU:
        import cupy as xp_two

        xp_two.zeros(1)
    else:
        xp_two = np
    import gbgpu
    from gbgpu.gbcomps import GBFDComputations, GBWDMComputations
    from gbgpu.gbgpu import GBGPU
    from gbgpu.thirdbody import GBGPUThirdBody
    from gbgpu.utils.utility import get_N
    from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
    from lisatools.domains import FDSettings, WDMSettings
    from lisatools.globalfit import gathergalaxy
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.sources.gb import GBXYZTDIWaveform
    from lisatools.utils.constants import YRSID_SI

    TWO = gbgpu.get_backend("gpu" if GPU else "cpu").name.split("_")[-1]
except Exception as error:
    traceback.print_exc()
    print(f"== waveform, start: NOT OK, {type(error).__name__}: {error}")
    sys.exit(1)

SIDES = (("cpu", np), (TWO, xp_two))
START = 0.3 * YRSID_SI
DT = 15.0
NUM = 2 * int(0.25 * YRSID_SI / DT)  # half a year
T = NUM * DT
LENGTH = NUM // 2 + 1


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def make_orbits(kind, backend):
    """Orbits on a table with a step of 600 s, which is small and exact enough."""
    return kind(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend=backend)


def binaries(f0, seed=1, chirp_mass=0.4):
    """Rows (amp, f0, fdot, fddot, phi0, iota, psi, lam, beta)."""
    rng, f0 = np.random.default_rng(seed), np.asarray(f0, dtype=float)
    n, fdot = len(f0), 5.8e-7 * chirp_mass ** (5 / 3) * f0 ** (11 / 3)
    return np.array([
        np.full(n, 1e-22), f0, fdot, 11 / 3 * fdot**2 / f0, rng.uniform(0, 6.2, n), rng.uniform(0.3, 2.8, n),
        rng.uniform(0, 3.1, n), rng.uniform(0, 6.2, n), rng.uniform(-1.3, 1.3, n)]).T


def for_side(i, rows):
    """The parameters for one side; without a GPU the second side has the same binaries, rounded differently."""
    rows = np.array(rows)
    if i == 1 and not GPU:
        rows[:, 4] += 2 * np.pi
        rows[:, 1] = np.nextafter(rows[:, 1], 1.0)
    return SIDES[i][1].asarray(rows)


def apart(two, one):
    """Largest |two - one| / |one| over the sources (first axis)."""
    two, one = host(two), host(one)
    axes = tuple(range(1, one.ndim))
    return float(np.sqrt((np.sum(np.abs(two - one) ** 2, axis=axes) / np.sum(np.abs(one) ** 2, axis=axes)).max()))


SOURCES = binaries([0.5e-3, 1.1e-3, 3.03e-3, 6.2e-3, 12.4e-3, 20.1e-3])


# ---- 1. GBGPU, method by method
def templates():
    for arms, kind in (("equal", EqualArmlengthOrbits), ("ESA", ESAOrbits)):
        for tdi2 in (False, True):
            what = f"run_wave, {arms} arms, TDI {2 if tdi2 else 1}"
            with check(what):
                out = []
                for i, (backend, _) in enumerate(SIDES):
                    gb = GBGPU(orbits=make_orbits(kind, backend), force_backend=backend, t0=START)
                    gb.run_wave(*for_side(i, SOURCES).T, T=T, dt=DT, tdi2=tdi2)
                    out.append((host(gb.XYZf), host(gb.AETf[:, :2]), host(gb.start_inds)))
                assert np.array_equal(out[0][2], out[1][2]), "the first bins differ"
                small(what, max(apart(out[1][k], out[0][k]) for k in (0, 1)), TEMPLATES, "0.5 to 20 mHz")
    with check("run_wave with a third body"):
        third, out = np.array([[2000.0, 0.4, 0.3, 1.2, 0.6], [500.0, 1.0, 0.6, 0.4, 0.1]]), []
        for i, (backend, xp) in enumerate(SIDES):
            gb = GBGPUThirdBody(orbits=make_orbits(EqualArmlengthOrbits, backend), force_backend=backend, t0=START)
            gb.run_wave(*for_side(i, SOURCES[[2, 4]]).T, *third.T, T=T, dt=DT, tdi2=True)
            out.append(host(gb.XYZf))
        small("run_wave with a third body", apart(out[1], out[0]), TEMPLATES)


def likelihoods():
    """The methods that compare with data: 6 binaries, 2 data sets, X, Y, Z with a full noise matrix."""
    rng, rows = np.random.default_rng(2), np.array([0, 1, 0, 1, 1, 0], dtype=np.int32)
    settings = dict(T=T, dt=DT, tdi2=True)
    gbs = [GBGPU(orbits=make_orbits(ESAOrbits, b), force_backend=b, t0=START) for b, _ in SIDES]
    data = np.zeros((2, 3, LENGTH), dtype=complex)
    gbs[0].generate_global_template(SOURCES, rows, data, tdi_channel_setup="XYZ", **settings)
    level = np.abs(data).max()
    data += 0.01 * level * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    ripple = 1.0 + 0.3 * np.cos(np.arange(LENGTH) / 50.0)
    noise = (np.array([[1.0, -0.3, -0.2], [-0.3, 1.2, -0.3], [-0.2, -0.3, 0.9]])[:, :, None] * ripple).astype(complex) / level**2 * T
    noise = np.stack([noise, 1.7 * noise])
    other = SOURCES.copy()
    other[:, 1] += 0.4 / T
    other[:, 0] *= 1.2
    out = [{}, {}]
    for i, (gb, (_, xp)) in enumerate(zip(gbs, SIDES)):
        d, w, index = xp.asarray(data), xp.asarray(noise), xp.asarray(rows)
        common = dict(data_index=index, noise_index=index, tdi_channel_setup="XYZ", **settings)
        with check("get_ll"):
            gb.d_d = 0.0
            like = gb.get_ll(for_side(i, SOURCES), d, w, **common)
            out[i]["get_ll"] = np.array([host(like), host(gb.d_h).real, host(gb.d_h).imag, host(gb.h_h).real])
            out[i]["norm"] = host(gb.h_h).real
        with check("swap_likelihood_difference"):
            like = gb.swap_likelihood_difference(for_side(i, SOURCES), for_side(i, other), d, w, **common)
            out[i]["swap_likelihood_difference"] = np.array([host(like), host(gb.add_remove).real, host(gb.add_add).real])
        with check("get_fstat_ll"):
            like = gb.get_fstat_ll(for_side(i, SOURCES)[:, [1, 2, 3, 7, 8]], d, w, **common)
            out[i]["get_fstat_ll"] = np.array([host(like)])
        with check("generate_global_template"):
            buffer = xp.zeros((2, 3, LENGTH), dtype=complex)
            gb.generate_global_template(for_side(i, SOURCES), index, buffer, tdi_channel_setup="XYZ",
                                        factors=xp.asarray([1.0, -1.0, 2.0, 0.5, 1.0, 1.0]), **settings)
            out[i]["generate_global_template"] = host(buffer)
        with check("information_matrix"):
            # amplitude, frequency and its drift in units of about one
            unit = np.array([1e-22, 1 / T, 1 / T**2])
            scaled = np.array(for_side(i, SOURCES).tolist())
            scaled[:, :3] /= unit
            back = {k: (lambda x, u=float(unit[k]): x * u) for k in range(3)}
            weight = xp.asarray(np.array([1.0, 1.1])[:, None] * ripple / level**2 * T)
            for name, eps, inds in (("information_matrix", 1e-4, [0, 1, 2, 4, 5, 6, 7, 8]), ("information_matrix, default step", 1e-9, [0, 4, 5, 6])):
                out[i][name] = host(gb.information_matrix(
                    xp.asarray(scaled), weight, inds=np.array(inds), eps=eps, parameter_transforms=back, data_length=LENGTH, **settings))
    one, two = out
    for name in ("get_ll", "swap_likelihood_difference", "get_fstat_ll"):
        with check(name):
            small(name, np.abs((two[name] - one[name]) / one["norm"]).max(), FSTAT if name == "get_fstat_ll" else NUMBERS, "of <h|h>")
    with check("generate_global_template"):
        small("generate_global_template", apart(two["generate_global_template"], one["generate_global_template"]), TEMPLATES)
    for name in ("information_matrix", "information_matrix, default step"):
        with check(name):
            size = np.sqrt(np.einsum("nii->ni", one[name]))
            small(name, np.abs((two[name] - one[name]) / (size[:, :, None] * size[:, None, :])).max(), MATRICES, "of the diagonal")


# ---- 2. the waveform class of lisatools
def lisatools_class():
    with check("GBXYZTDIWaveform of lisatools"):
        out = []
        for i, (backend, _) in enumerate(SIDES):
            wave = GBXYZTDIWaveform(orbits=make_orbits(ESAOrbits, backend), force_backend=backend)
            wave.wave_gen.t0_abs = START
            out.append(np.array([host(wave(row, T, DT)) for row in for_side(i, SOURCES)]))
        small("GBXYZTDIWaveform of lisatools", apart(out[1], out[0]), TEMPLATES)


# ---- 3. time and memory
def speed():
    def clock(gb, xp, number, repeat):
        rows = xp.asarray(binaries(np.random.default_rng(3).uniform(1e-3, 6e-3, number)))
        times = []
        for _ in range(repeat):
            tic = time.perf_counter()
            gb.run_wave(*rows.T, T=YRSID_SI, dt=10.0, tdi2=True, N=256)
            if GPU and xp is not np:
                xp.cuda.Device().synchronize()
            times.append(time.perf_counter() - tic)
        return min(times)

    seconds = {}
    with check("time of run_wave on the CPU"):
        gb = GBGPU(orbits=make_orbits(ESAOrbits, "cpu"), force_backend="cpu", t0=START)
        seconds["cpu"] = {n: clock(gb, np, n, r) for n, r in ((1, 5), (1000, 1))}
        print(f"== waveform, times on one CPU core (a year, TDI 2): 1 binary {1e3 * seconds['cpu'][1]:.1f} ms, 1,000 binaries {seconds['cpu'][1000]:.2f} s")
    with check("time of run_wave on the GPU"):
        if GPU:
            xp_two.get_default_memory_pool().free_all_blocks()
            free = xp_two.cuda.Device().mem_info[0]
        gb = GBGPU(orbits=make_orbits(ESAOrbits, TWO), force_backend=TWO, t0=START)
        sizes = (1, 1000, 20000) if GPU else (1, 1000)
        seconds["two"] = {n: clock(gb, xp_two, n, 3 if GPU else 1) for n in sizes}
        print("== waveform, times on the GPU (the same): " + ", ".join(f"{n:,} binaries {1e3 * s:.1f} ms" for n, s in seconds["two"].items()))
        ratio = seconds["two"][1000] / seconds["cpu"][1000]
        say("time of 1,000 binaries on the GPU, in units of one CPU core", f"{ratio:.3f}", "1 (0.05 would be good)" if GPU else "2", ratio < (1 if GPU else 2))
        last = seconds["two"][sizes[-1]]
        say(f"time of {sizes[-1]:,} binaries", f"{last:.2f} s", "20 s", last < 20, f"{1e6 * last / sizes[-1]:.1f} microseconds each")
        if GPU:
            # the pool keeps what it once had, so this is the highest use, but for the work space of the kernels
            used = (free - xp_two.cuda.Device().mem_info[0]) / 2**30
            say("memory taken on the GPU for 20,000 binaries", f"{used:.2f} GB", "4 GB", used < 4)
            xp_two.get_default_memory_pool().free_all_blocks()


# ---- 4. the groups of gather_gb_samples
def chain_of_samples(sources=24, steps=12):
    """A chain as a sampler of galactic binaries stores it: sources in any order, some close together."""
    rng = np.random.default_rng(11)
    f0 = np.sort(10 ** rng.uniform(np.log10(8e-4), np.log10(1.2e-2), sources))
    close = rng.random(sources) < 0.3
    close[0] = False
    f0[close] = f0[np.flatnonzero(close) - 1] + rng.uniform(0.3, 2.5, close.sum()) / T
    mean, snr = binaries(f0, seed=12), 10 ** rng.uniform(np.log10(6), np.log10(60), sources)
    turn = 1 + 2 * np.pi * f0 * 500
    zero = 0 * f0
    width = np.array([zero, 1.5 / (np.pi * T * snr), 6 / (np.pi * T**2 * snr), zero, 2 / snr, 1.5 / snr, 1.5 / snr, 3 / (turn * snr), 3 / (turn * snr)]).T
    chain = mean + width * rng.normal(size=(steps, sources, 9))
    present = rng.random((steps, sources)) < 0.9
    order = np.argsort(rng.random((steps, sources)), axis=1)
    return mean, snr, np.take_along_axis(chain, order[..., None], 1), np.take_along_axis(present, order, 1), np.arange(sources)[order]


def group(gb, xp):
    """Groups as sets of (step, place), and the time."""
    mean, snr, chain, present, who = chain_of_samples()
    settings = dict(T=T, dt=DT, tdi_channel_setup="XYZ", tdi2=True, start_freq_ind=0)
    inverse = np.eye(3)[:, :, None] * np.full(LENGTH, 1e42)
    gb.d_d = 0.0
    gb.get_ll(xp.asarray(mean), xp.zeros((3, LENGTH), dtype=complex), xp.asarray(inverse), **settings)
    chain[..., 0] = (mean[:, 0] * snr / np.sqrt(host(gb.h_h).real))[who]
    chain[..., 1] *= 1e3  # the sampler has the frequency in mHz

    def physical(x):
        x = np.array(x)
        x[..., 1] *= 1e-3
        return x

    edges = np.linspace(0, 0.015, 31)
    widths = get_N(np.full(30, 1e-30), 0.5 * (edges[1:] + edges[:-1]), T, oversample=2)
    if xp is np:
        gb.backend.set_cuda_device = lambda gpu: None
    np.random.seed(5)
    tic = time.perf_counter()
    with mock.patch.object(gathergalaxy, "GPU_AVAILABLE", True), mock.patch.object(gathergalaxy, "xp", xp), \
            mock.patch.object(gathergalaxy, "tqdm", lambda x, **kwargs: x):
        groups = gathergalaxy.gather_gb_samples(
            np.arange(LENGTH) / T, SimpleNamespace(both_transforms=physical), gb, settings, edges, widths, None,
            SimpleNamespace(invC=inverse), 0, gb_samples=chain.copy(), gb_inds=present.copy(), num_compare_samples=5, overlap_lim=0.5)
    seconds = time.perf_counter() - tic
    place = {float(f): (s, k) for s, row in enumerate(chain[..., 1]) for k, f in enumerate(row)}
    return {frozenset(place[float(f)] for f in host(g)[:, 1]) for g in groups}, seconds


def fingerprint(groups):
    text = str(sorted(sorted(g) for g in groups))
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def groups():
    with check("gather_gb_samples"):
        out = []
        for backend, xp in SIDES if GPU else SIDES[:1]:
            out.append(group(GBGPU(orbits=make_orbits(EqualArmlengthOrbits, backend), force_backend=backend, t0=START), xp))
        same = len(out[0][0] & out[-1][0])
        if GPU:
            say("groups of gather_gb_samples, the same on the GPU as on the CPU", f"{same} of {len(out[0][0])}",
                "all", out[0][0] == out[1][0], f"{sum(map(len, out[1][0]))} samples")
            say("time of gather_gb_samples on the GPU", f"{out[1][1]:.1f} s", f"{out[0][1]:.1f} s, one CPU core", out[1][1] < out[0][1])
        else:
            print(f"   {len(out[0][0])} groups, {out[0][1]:.1f} s; fingerprint {chain_print()} {fingerprint(out[0][0])}")
        chain, stored = GROUPS_OF_THE_OLD_WAVEFORM.split()
        if chain == chain_print():
            say("groups of gather_gb_samples, the same as with the old waveform", fingerprint(out[-1][0]), stored, fingerprint(out[-1][0]) == stored)
        else:
            print("   this numpy draws another chain than the one with the stored groups, so that comparison is left out")


def chain_print():
    _, _, chain, present, who = chain_of_samples()
    return hashlib.sha1(np.round(chain[..., 1] * T, 3).tobytes() + present.tobytes() + who.tobytes()).hexdigest()[:16]


# ---- 5. the wavelet kernels, which lost the switch for cuFFTDx
class Holder:
    """Data and inverse noise, in the form that the kernels read."""

    def __init__(self, xp, data, inverse):
        self.linear_data_arr = [xp.ascontiguousarray(xp.asarray(data)).ravel()]
        self.linear_psd_arr = [xp.ascontiguousarray(xp.asarray(inverse)).ravel()]
        self.acs_total_entries = 1

    def __len__(self):
        return 1


def wavelets():
    """Template, inner products, swap and F-statistic of the chunked heterodyne: 4 binaries, 15 days."""
    Nf, Nt, dt = 256, 512, 10.0
    rows = binaries([1.31e-3, 5.02e-3, 1.3102e-3, 11.3e-3], seed=4)
    rows[:, 0] = 1e-21
    other = rows.copy()
    other[:, 1] += 3e-7
    other[:, 4] += 0.5
    rng, out = np.random.default_rng(6), [{}, {}]
    data = inverse = None
    for i, (backend, xp) in enumerate(SIDES):
        with check("wavelet kernels"):
            wdm = WDMSettings(Nf, Nt, dt, t0=START, min_freq=1e-4, max_freq=2e-2, min_time=40 * Nf * dt,
                              max_time=(Nt - 40) * Nf * dt, force_backend=backend)
            comp = GBWDMComputations(
                wdm, t_ref=START, Nt_sub=128, n_pad=16, N_sparse=256, N_cp_sig=0, N_cp_orbit=0, d_d=0.0,
                orbits=make_orbits(ESAOrbits, backend), tdi_config="2nd generation", tdi_type="XYZ", force_backend=backend)
            shape, index = (3, int(wdm.Nf_active), int(wdm.Nt_active)), xp.zeros(len(rows), dtype=xp.int32)
            template = xp.zeros(int(np.prod(shape)))
            comp.fill_global_wdm(for_side(i, rows), template, data_index=index, factors=xp.ones(len(rows)))
            out[i]["template"] = host(template)[None]
            if data is None:
                data = host(template).reshape(shape) * 1.1
                data = data + 0.1 * np.abs(data).max() * rng.normal(size=shape)
                a = rng.normal(size=(3, 3) + shape[1:])
                inverse = np.einsum("ac...,bc...->ab...", a, a) / np.abs(data).max() ** 2
            holder = Holder(xp, data, inverse)
            comp.get_ll_wdm(for_side(i, rows), holder, data_index=index, noise_index=index)
            out[i]["inner products"] = np.array([host(comp.d_h_out), host(comp.h_h_out)])
            out[i]["norm"] = host(comp.h_h_out)
            swap = comp.get_swap_ll_wdm(for_side(i, rows), for_side(i, other), holder, data_index=index, noise_index=index)
            out[i]["swap"] = np.array([host(x) for x in swap[2:7]])
            for fold in (0, 1):
                N, M = comp.get_fstat_ll_wdm(for_side(i, rows), holder, data_index=index, noise_index=index, fstat_fold=fold)
                out[i][f"F-statistic, fold {fold}"] = np.concatenate([host(N).reshape(len(rows), -1), host(M).reshape(len(rows), -1)], axis=1)
    one, two = out
    with check("wavelet kernels, template"):
        small("wavelet kernels, template", apart(two["template"], one["template"]), TEMPLATES)
    for name in ("inner products", "swap"):
        with check(f"wavelet kernels, {name}"):
            small(f"wavelet kernels, {name}", np.abs((two[name] - one[name]) / one["norm"]).max(), NUMBERS, "of <h|h>")
    for name in ("F-statistic, fold 0", "F-statistic, fold 1"):
        with check(f"wavelet kernels, {name}"):
            small(f"wavelet kernels, {name}", np.abs(two[name] - one[name]).max() / np.abs(one[name]).max(), NUMBERS, "of the largest")


# ---- 6. the frequency-domain kernels, with the abrupt start and end of the data in closed form
def frequency_kernels():
    """Templates and inner products of GBFDComputations, and the same templates from GBGPU."""
    out, rng, N = [{}, {}], np.random.default_rng(8), 1024
    inverse = (np.array([[1.0, -0.3, -0.2], [-0.3, 1.2, -0.3], [-0.2, -0.3, 0.9]])[:, :, None] * np.full(LENGTH, 1e42))[None]
    data = None
    for i, (backend, xp) in enumerate(SIDES):
        with check("frequency kernels"):
            orbits, rows = make_orbits(ESAOrbits, backend), for_side(i, SOURCES)
            comp = GBFDComputations(FDSettings(LENGTH, 1 / T, force_backend=backend), START, N_sparse=N, orbits=orbits,
                                    tdi_config=TDIConfig("2nd generation", force_backend=backend), force_backend=backend)
            templates = xp.zeros((len(rows), 3, LENGTH), dtype=complex)
            comp.fill_global(rows, templates, data_index=xp.arange(len(rows), dtype=xp.int32))
            out[i]["template"] = host(templates)
            if data is None:
                data = out[0]["template"].sum(0)
                data = (data + 0.01 * np.abs(data).max() * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape)))[None]
            comp.get_ll_fd(rows, Holder(xp, data, inverse))
            out[i]["inner products"], out[i]["norm"] = np.array([host(comp.d_h_out), host(comp.d_h_im_out), host(comp.h_h_out)]), host(comp.h_h_out)
            gb, other = GBGPU(orbits=orbits, force_backend=backend, t0=START), rows.copy()
            other[:, 4] *= -1  # GBGPU has the other sign of the phase
            gb.run_wave(*other.T, T=T, dt=DT, tdi2=True, N=N)
            first = host(gb.start_inds)
            out[i]["GBGPU"] = np.array([h[:, f : f + N] for h, f in zip(out[i]["template"], first)]), host(gb.XYZf)
    one, two = out
    with check("frequency kernels, template"):
        small("frequency kernels, template", apart(two["template"], one["template"]), TEMPLATES)
    with check("frequency kernels, inner products"):
        small("frequency kernels, inner products", np.abs((two["inner products"] - one["inner products"]) / one["norm"]).max(), NUMBERS, "of <h|h>")
    with check("frequency kernels against GBGPU"):
        small("frequency kernels against GBGPU, both on the GPU", apart(*two["GBGPU"]), ENDS, "0.04 without the closed form for the ends")


def main():
    if GPU:
        name = xp_two.cuda.runtime.getDeviceProperties(0)["name"].decode()
        print(f"== waveform, on {name}, backend {TWO}, gbgpu {gbgpu.__version__}")
    begin = time.perf_counter()
    for part in (templates, likelihoods, lisatools_class, wavelets, frequency_kernels, speed, groups):
        with check(part.__name__):
            part()
        print(f"   {part.__name__}: done after {time.perf_counter() - begin:.0f} s", flush=True)
    print(f"== waveform, {sum(results)} of {len(results)} checks ok")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
