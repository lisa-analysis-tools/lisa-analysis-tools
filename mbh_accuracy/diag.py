"""Where path B differs from the exact signal around the merger, in steps of 0.05 s."""
import numpy as np
import mbh_accuracy as m
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.globalfit.stock.erebor import wrappers
from lisatools.globalfit.stock.erebor.injections import mbh_phentax_injection_full_basis
from lisatools.response.tdiconfig import TDIConfig

for kind, cls, tm in (("equal", EqualArmlengthOrbits, 15 * m.DAY + 1234.567), ("esa", ESAOrbits, 15 * m.DAY + 1234.567),
                      ("equal", EqualArmlengthOrbits, 15 * m.DAY + 1236.0)):
    orbits = cls(force_backend="cpu")
    row = mbh_phentax_injection_full_basis(tm); row[4] *= 1e3
    span = 36 * m.DAY
    exact = m.Reference(row, m.Tables(orbits, m.T0 + tm), span)
    t = np.arange(tm - 700.0, tm + 900.0, 0.05)
    ref = exact(t)
    gen = wrappers.get_mbh_tdionfly_gen(dt=5.0, t_start=m.T0, dur_s=span, orbits=orbits, waveform_duration=span,
                                        tdi_config=TDIConfig("2nd generation", force_backend="cpu"), force_backend="cpu")
    a = [float(v) for v in row]
    out = gen(*a[:7], a[8], a[9], a[7], a[10])
    b = np.asarray(out.eval_tdi(m.T0 + t))                    # (modes, 3, times)
    peak = np.abs(ref).max()
    d = (b.sum(axis=0) - ref) / peak
    print(f"== {kind} tm {tm}: largest difference {np.abs(d).max():.2e} of the peak")
    for ch in range(3):
        big = np.where(np.abs(d[ch]) > 1e-6)[0]
        groups = np.split(big, np.where(np.diff(big) > 20)[0] + 1) if big.size else []
        for g in groups[:25]:
            i = g[np.argmax(np.abs(d[ch][g]))]
            print(f"  {'XYZ'[ch]} {t[g[0]] - tm:+9.2f} to {t[g[-1]] - tm:+9.2f} s: {d[ch][i]:+.1e}; signal there {ref[ch][i] / peak:+.2e}")
    nodes = np.asarray(out.t_arr)[0] - m.T0 - tm
    amp, ph = np.asarray(out.tdi_amp), np.asarray(out.tdi_phase)
    near = (nodes > -700) & (nodes < 900)
    for mode in range(amp.shape[0]):
        for ch in range(3):
            j = np.abs(np.diff(ph[mode, ch][near]))
            A = np.abs(amp[mode, ch][near])
            k = np.where((j > 1.0) & (A[1:] > 1e-7 * peak))[0]
            if k.size:
                print(f"  mode {mode} {'XYZ'[ch]}: phase steps above 1 rad at", " ".join(
                    f"{nodes[near][i]:+.2f}s:{j[i]:.2f}(amp {A[i] / peak:.0e})" for i in k[:8]))
    sc = (nodes > -100) & (nodes < 100)
    print("  spacing of the points near the merger", np.diff(nodes[sc]).min(), np.diff(nodes[sc]).max())
