"""Mojito EMRIs at the grid of the user's GPU run: why are segments filled from the exact series?

Reads the catalogue parameters as gf_dev/emri_dense_vs_sparse.py does, builds the sparse template
on the CPU (ESA orbits here instead of the L1 orbits of the data file, and the catalogue's
(ra, dec) passed as they are: the sky position is not the box's, the intrinsic evolution is) and
prints the exact-segment diagnostic of diag_exact_reasons.py. Run from the sparse worktree root.

Usage: probe_mojito_exact.py <diag_exact_reasons.py> <source index> [more indices]
"""
import sys
import time

import h5py
import numpy as np

from lisatools.detector import ESAOrbits
from lisatools.domains import TDSettings
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

# the paste block of the diagnostic (capture of the classification + report_exact_reasons)
text = open(sys.argv[1]).read()
block = text.split("# ---------------------------------------------------------------- paste from here ...")[1]
block = block.split("# ---------------------------------------------------------------- ... to here")[0]
exec(block, globals())

CAT = "/Volumes/as_storage/mojito/mojito_light_2p5s/catalogues/emri_cat_mojito_lite_processed_MT.hdf5"
REF = 97729089.327664            # MOJITO_REFERENCE_TIME = waveform_t0
DT, N = 5.0, 12335239            # the box's data after trimming
T0 = REF + 720000.0              # 720000 s trimmed from the start
STFT_DT, EPS, CUBIC_TOL = 28800.0, 1e-4, 1e-2


def source_params(i):
    with h5py.File(CAT, "r") as f:
        b = {k: float(f["Binaries"][k][i]) for k in f["Binaries"]}
    return np.array([
        b["PrimaryMassSSBFrame"], b["SecondaryMassSSBFrame"], b["PrimarySpinParameter"], b["SemiLatusRectum"],
        b["Eccentricity"], np.cos(b["InclinationAngle"]), b["LuminosityDistance"] * 1e-3,
        b["PolarAnglePrimarySpin"], b["AzimuthalAnglePrimarySpin"], b["AzimuthalPhase"], b["PolarPhase"],
        b["RadialPhase"], b["RightAscension"], b["Declination"]]), b


wf = EMRISparseSTFTWaveform(
    orbits=ESAOrbits(force_backend="cpu"), waveform_class="FastKerrEccentricEquatorialFlux",
    waveform_kwargs=dict(sum_kwargs={"pad_output": True},
                         inspiral_kwargs={"DENSE_STEPPING": 0, "buffer_length": int(1e3), "err": 1e-8},
                         amplitude_kwargs={}),
    waveform_t0=REF, data_td_settings=TDSettings(N=N, dt=DT, t0=T0), sampling_frequency=1.0 / DT,
    tdi_generation="2nd generation", tdi_channels="XYZ", order=30, tukey_alpha=0.116, buffer_time=15000,
    stft_dt=STFT_DT, freq_min=1e-4, freq_max=1e-1, cubic_tol=CUBIC_TOL, fallback_via_polarizations=True,
    linear_envelope=False, force_backend="cpu")  # as recorded: constant amplitude

for i in (int(v) for v in sys.argv[2:]):
    theta, b = source_params(i)
    print(f"\n=== source {i}: m1 {theta[0]:.4g}, m2 {theta[1]:.4g}, a {theta[2]:.4g}, p0 {theta[3]:.4g}, "
          f"e0 {theta[4]:.3g}, x0 {theta[5]:+.0f}; coalescence {b['TimeCoalescenceSSBFrame'] / 86400:.0f} d after the "
          f"reference time", flush=True)
    tic = time.perf_counter()
    try:
        wf(*theta, mode_selection_threshold=EPS)
    except Exception as exc:
        print(f"  failed: {repr(exc)[:300]}", flush=True)
        continue
    mode = wf.last_segment_mode[0]
    print(f"  segments: {int((mode == 1).sum())} tracks, {int((mode == 2).sum())} exact, {int((mode == 0).sum())} empty "
          f"(CPU {time.perf_counter() - tic:.0f} s)", flush=True)
    report_exact_reasons()
    sys.stdout.flush()
