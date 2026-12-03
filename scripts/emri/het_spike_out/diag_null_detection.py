"""Why does the kernel's amplitude sign-flip detection miss TDI nulls on the EMRI response grid?

Evidence at the component boundary: the raw complex channels M(t_k) of every harmonic on the
response grid (``TDDenseTDIonTheFly.channels``) against the amplitude/phase the kernel
extracts from them (``new_extract_amplitude_and_phase`` + ``new_unwrap_phase``).
"""
import sys, argparse, os
import numpy as np
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
cmp = sp.cmp
args = argparse.Namespace(preset="plunging", days=None, eps=1e-3, snr=50.0, stft_dt=21600.0, cubic_tol=0.03,
                          n_side=30, tdi_fallback=False, sparse_dt=float(os.environ.get("SPARSE_DT", 43200)))
su = sp.Setup(args)
names = cmp.PARAM_NAMES
theta0 = np.array([su.params[n] for n in names], dtype=float)
modes = su.modes_of(theta0, args.eps)
ref = su.evaluate(theta0, modes, fill=False)
src = ref["source"]; resp = su.response; item = src.items[0]
t_grid = sp.host(src._out.x)[0]                                    # absolute response times
h = np.diff(t_grid)
print(f"sparse_dt {args.sparse_dt:g}: response grid {t_grid.size} points; spacing [h] min {h.min() / 3600:.3g} "
      f"median {np.median(h) / 3600:.3g} max {h.max() / 3600:.3g}; ratio of neighbouring intervals: "
      f"median {np.median(np.maximum(h[1:] / h[:-1], h[:-1] / h[1:])):.2f}, max {np.max(np.maximum(h[1:] / h[:-1], h[:-1] / h[1:])):.1f}")


def run(t_abs):
    dense, par = resp._dense_kernel([item], t_abs[None, :])[:2]
    out = dense(par, return_spline=False)
    M = sp.host(dense.channels(par, sum_subs=False, stop_taper=0.0))
    return sp.host(out.tdi_amp), sp.host(out.tdi_phase), sp.host(out.phase_ref), M


def true_crossings(M):
    """(sub, ch, k): the complex channel passes through zero between k and k + 1: M[k+1] is
    anti-parallel to M[k] after removing the smooth phase drift (linear extrapolation of the
    two steps around), i.e. M[k+1] / M[k] has a negative real part once that drift is out."""
    ph = np.angle(M[..., 1:] * np.conj(M[..., :-1]))               # (S, ch, N - 1) wrapped steps
    return ph


amp, tph, pref, M = run(t_grid)
S, nch, N = amp.shape
print("kernel output vs raw channels, max |amp exp(-i (tdi_phase + phase_ref)) - M| / max|M|:",
      np.abs(amp * np.exp(-1j * (tph + pref[:, None, :])) - M).max() / np.abs(M).max())
A = np.abs(M)
# what the kernel does: local minima of |M| and its two second-difference tests (uniform-grid formulas)
i = np.arange(1, N - 1)
is_min = (A[..., i] < A[..., i - 1]) & (A[..., i] < A[..., i + 1])
dA1 = A[..., i + 1] + A[..., i - 1] - 2 * A[..., i]
dA2 = -A[..., i + 1] + A[..., i - 1] - 2 * A[..., i]
dA3 = -A[..., i + 1] + A[..., i - 1] + 2 * A[..., i]
with np.errstate(divide="ignore", invalid="ignore"):
    t1 = np.abs(dA2 / dA1) < 0.1
    t2 = np.abs(dA3 / dA1) < 0.1
flag = is_min & (t1 | t2)
# the same tests with the grid's real spacing (second divided differences of the signed sequence)
h0, h1 = h[i - 1], h[i]
def dd2(a_m, a_0, a_p):
    return 2.0 * ((a_p - a_0) / h1 - (a_0 - a_m) / h0) / (h0 + h1)
n1 = dd2(A[..., i - 1], A[..., i], A[..., i + 1])
n2 = dd2(A[..., i - 1], A[..., i], -A[..., i + 1])
n3 = dd2(A[..., i - 1], -A[..., i], -A[..., i + 1])
with np.errstate(divide="ignore", invalid="ignore"):
    u1 = np.abs(n2 / n1) < 0.1
    u2 = np.abs(n3 / n1) < 0.1
flag_nu = is_min & (u1 | u2)
# ground truth: sign changes of the amplitude and pi steps of the phase after a drift-aware
# modulo-pi unwrap of the kernel's own output (the spike's Envelope logic)
env = sp.Envelope(src)
print(f"local minima of |M| (sub, channel, knot): {int(is_min.sum())}; flagged as zero crossings by the kernel's test "
      f"{int(flag.sum())}; with spacing-aware second differences {int(flag_nu.sum())}")
res = tph + (pref - sp.host(src._out.carrier(t_grid)))[:, None, :]
steps = []
r = res.copy()
for k in range(1, N):
    pred = r[..., k - 1]
    if k > 1:
        pred = pred + (r[..., k - 1] - r[..., k - 2]) * (t_grid[k] - t_grid[k - 1]) / (t_grid[k - 1] - t_grid[k - 2])
    n = np.rint((r[..., k] - pred) / np.pi)
    for s, c in zip(*np.nonzero(n)):
        steps.append((int(s), int(c), k, float(r[s, c, k] - pred[s, c])))
    r[..., k:] -= np.pi * n[..., None]
print(f"pi steps left in the kernel's phase (missed crossings): {len(steps)} in {len({(s, c) for s, c, _, _ in steps})} (sub, channel) pairs, "
      f"{len({s for s, _, _, _ in steps})} harmonics")
kinds = dict(at_min=0, test_fails_uniform_formula_only=0, test_fails_both=0, not_a_min=0, at_edge=0)
shown = 0
for s, c, k, jump in steps:
    # the crossing is between knots k - 1 and k: the minimum sample is k - 1 or k
    cand = [j for j in (k - 1, k) if 1 <= j <= N - 2]
    if not cand:
        kinds["at_edge"] += 1; continue
    mins = [j for j in cand if is_min[s, c, j - 1]]
    if not mins:
        kinds["not_a_min"] += 1
    else:
        j = mins[0]
        if flag_nu[s, c, j - 1] and not flag[s, c, j - 1]:
            kinds["test_fails_uniform_formula_only"] += 1
        elif not flag[s, c, j - 1]:
            kinds["test_fails_both"] += 1
        else:
            kinds["at_min"] += 1
    if c == 0 and shown < 8:
        shown += 1
        j = k if (k <= N - 2 and A[s, c, k] < A[s, c, k - 1]) else k - 1
        j = min(max(j, 1), N - 2)
        print(f"  sub {s} ch {c} step {jump:+.2f} rad between knots {k - 1} and {k} (t = {(t_grid[k - 1] - 2e7) / 86400:.3f}, {(t_grid[k] - 2e7) / 86400:.3f} d):"
              f" |M| at {j - 1},{j},{j + 1} = {A[s, c, j - 1]:.3e} {A[s, c, j]:.3e} {A[s, c, j + 1]:.3e}; intervals [h] {h[j - 1] / 3600:.3f}, {h[j] / 3600:.3f};"
              f" is_min {bool(is_min[s, c, j - 1])}; kernel ratios {abs(dA2[s, c, j - 1] / dA1[s, c, j - 1]):.2f}, {abs(dA3[s, c, j - 1] / dA1[s, c, j - 1]):.2f};"
              f" spacing-aware {abs(n2[s, c, j - 1] / n1[s, c, j - 1]):.2f}, {abs(n3[s, c, j - 1] / n1[s, c, j - 1]):.2f}")
print("missed crossings by cause:", kinds)
# false positives: flagged minima that are not crossings would show as an amplitude sign change with a pi step too
# same harmonics on an evenly spaced grid of the same extent and size
t_uni = np.linspace(t_grid[0], t_grid[-1], t_grid.size)
ampu, tphu, prefu, Mu = run(t_uni)
resu = tphu + (prefu - sp.host(src._out.carrier(t_uni)))[:, None, :]
nstep = 0
r = resu.copy()
for k in range(1, N):
    pred = r[..., k - 1]
    if k > 1:
        pred = pred + (r[..., k - 1] - r[..., k - 2])
    n = np.rint((r[..., k] - pred) / np.pi)
    nstep += int((n != 0).sum())
    r[..., k:] -= np.pi * n[..., None]
print(f"evenly spaced grid of {t_uni.size} points (spacing {np.diff(t_uni)[0] / 3600:.2f} h): pi steps left in the kernel's phase: {nstep}; "
      f"amplitude sign changes {int((np.diff(np.sign(ampu), axis=-1) != 0).sum())} (response grid: {int((np.diff(np.sign(amp), axis=-1) != 0).sum())})")
