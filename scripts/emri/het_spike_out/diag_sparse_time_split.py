"""Where does one sparse template spend its time? The same timing wrappers that can be pasted
into gf_dev/emri_dense_vs_sparse.py on the GPU box, tried here on the CPU (36 d plunging preset
at the box's grid: 1-day segments, 5 s, eps 1e-4, cubic_tol 1e-2). Run from the worktree root."""
import functools
import sys
import time

import numpy as np

sys.path.insert(0, "scripts/emri")
import compare_sparse_stft_vs_dense as cmp  # noqa: E402
from lisatools.detector import EqualArmlengthOrbits  # noqa: E402
from lisatools.domains import TDSettings  # noqa: E402
from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS  # noqa: E402
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform  # noqa: E402

# ---------------------------------------------------------------- paste from here ...
import lisatools.sources.emri.sparse_tracks as _st
import lisatools.sources.windowed_response as _wr
import lisatools.stft_tracks as _tr

SPLIT = {}


def _sync():
    try:
        import cupy

        cupy.cuda.Stream.null.synchronize()
    except Exception:
        pass


def _timed(fn, key):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _sync()
        tic = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync()
        n, t = SPLIT.get(key, (0, 0.0))
        SPLIT[key] = (n + 1, t + time.perf_counter() - tic)
        return out

    return wrapper


_st.polarizations_from_item = _timed(_st.polarizations_from_item, "mode sum (polarizations_from_item)")
_wr.response_on_window = _timed(_wr.response_on_window, "response on windows (response_on_window)")
_st.EMRITrackSource.td_channels = _timed(_st.EMRITrackSource.td_channels, "exact time series, total (td_channels)")
_st.EMRITrackSource.eval_tracks = _timed(_st.EMRITrackSource.eval_tracks, "tracks at the segment midpoints (eval_tracks)")
_st.EMRITrackSource.__init__ = _timed(_st.EMRITrackSource.__init__, "sparse response + splines (EMRITrackSource)")
_tr.STFTTrackAccumulator.__call__ = _timed(_tr.STFTTrackAccumulator.__call__, "track fill (STFTTrackAccumulator)")


def report_split(label, total):
    print(f"{label}: {total:.3f} s in total")
    for key, (n, t) in SPLIT.items():
        print(f"    {t:8.3f} s  {n:4d} calls  {key}")
    SPLIT.clear()
# ---------------------------------------------------------------- ... to here

DAY = 86400.0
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
    buffer_time=15000, linear_envelope=False, force_backend="cpu")  # as recorded
theta = [params[n] for n in cmp.PARAM_NAMES]
kw = dict(mode_selection_threshold=1e-4)
wf(*theta, **kw)                      # warm-up
SPLIT.clear()
tic = time.perf_counter()
wf(*theta, **kw)
total = time.perf_counter() - tic
mode = wf.last_segment_mode[0]
print(f"segments: {int((mode == 1).sum())} tracks, {int((mode == 2).sum())} exact, {int((mode == 0).sum())} empty")
report_split("sparse template (CPU)", total)
