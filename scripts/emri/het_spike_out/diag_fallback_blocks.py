"""How is the exact-fill fallback's mode sum (polarizations_from_item) structured?

Counts, for one window the size of an exact 1-day segment of the GPU run (17280 samples at 5 s plus
the response's left margin of buffer_time / dt = 3000 samples), the host-driven blocks
(trajectory knot interval x chunk) and the array operations per block (ufunc calls, a lower bound
of the kernel launches a GPU array library needs). CPU only; run from the worktree root.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "scripts/emri")
import compare_sparse_stft_vs_dense as cmp  # noqa: E402
from lisatools.detector import EqualArmlengthOrbits  # noqa: E402
from lisatools.domains import TDSettings  # noqa: E402
from lisatools.sources.emri import sparse_tracks as st  # noqa: E402
from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS  # noqa: E402
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform  # noqa: E402

DAY = 86400.0
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
DT = 5.0
days, t0 = 36.0, 2.0e7

params = dict(cmp.PARAM_DEFAULTS)
params.update({k: v for k, v in cmp.PRESETS["plunging"].items() if k != "days"})
wf = EMRISparseSTFTWaveform(
    orbits=EqualArmlengthOrbits(force_backend="cpu"), waveform_class="FastKerrEccentricEquatorialFlux",
    waveform_kwargs=dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)),
    waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=int(round(days * DAY / DT)), dt=DT, t0=t0),
    sampling_frequency=1.0 / DT, tdi_generation="2nd generation", tdi_channels="XYZ", tukey_alpha=0.5,
    stft_dt=DAY, freq_min=1e-4, freq_max=1e-1, cubic_tol=1e-2, fallback_via_polarizations=True,
    force_backend="cpu")
theta = [params[n] for n in cmp.PARAM_NAMES]
source, _, _ = wf._track_source(*theta, mode_selection_threshold=EPS)
item = source.items[0]
(t_k, C, mkn, amp_re, amp_im), _ = item
t_k = np.asarray(t_k, dtype=float)
mkn = np.asarray(mkn)
print(f"eps {EPS:g}: {mkn.shape[0]} harmonics (-m partners included), largest |m|, |k|, |n| = "
      f"{np.abs(mkn).max(axis=0).tolist()}; {t_k.size} trajectory knots over {(t_k[-1] - t_k[0]) / DAY:.1f} d, "
      f"knot spacing median {np.median(np.diff(t_k)) / DAY:.2f} d, min {np.diff(t_k).min() / 3600:.2f} h")


class Counted(np.ndarray):
    calls = 0

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        Counted.calls += 1
        inputs = tuple(np.asarray(i) if isinstance(i, Counted) else i for i in inputs)
        if out is not None:
            kwargs["out"] = tuple(np.asarray(o) if isinstance(o, Counted) else o for o in out)
        res = getattr(ufunc, method)(*inputs, **kwargs)
        return res.view(Counted) if isinstance(res, np.ndarray) else res


class CountingNumpy:
    """numpy, except that ``asarray`` hands out ``Counted`` views, so every operation on the
    function's inputs and on what derives from them goes through ``__array_ufunc__``."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def asarray(a, dtype=None):
        return np.asarray(a, dtype=dtype).view(Counted)


XP = CountingNumpy()
blocks = 0
orig_powers = st._phase_powers
phases_used = sum(1 for j in range(3) if np.any(mkn[:, j]))


def counting_powers(phi, u_max, xp):
    global blocks
    blocks += 1
    return orig_powers(phi, u_max, xp)


st._phase_powers = counting_powers
n_win = 17280 + 3000
for label, start_day in (("early window", 3.0), ("mid window", 18.0), ("late window (near the plunge)", 34.0)):
    t_few = start_day * DAY + np.arange(n_win) * DT
    for chunk in (4096, 65536):
        tic = time.perf_counter()
        st.polarizations_from_item(item, t_few, xp=np, chunk=chunk)
        el = time.perf_counter() - tic
        Counted.calls, blocks = 0, 0
        st.polarizations_from_item(item, t_few, xp=XP, chunk=chunk)
        nb = blocks // max(phases_used, 1)
        print(f"  {label}, {n_win} samples, chunk {chunk:6d}: {nb:3d} blocks, {Counted.calls:5d} ufunc calls "
              f"({Counted.calls / max(nb, 1):.0f} per block), CPU {el * 1e3:.0f} ms")
