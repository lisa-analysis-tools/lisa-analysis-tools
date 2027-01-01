"""Make the picture of docs/source/concepts/how_the_global_fit_works.md. Simulated data.

    python docs/figures/residual_idea.py docs/source/concepts/residual_idea.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.globalfit.stock.erebor.injections import SyntheticGBProcessingStep
from lisatools.sensitivity import X2TDISens, get_sensitivity

DT, DAYS = 20.0, 30
N = int(DAYS * 86400 / DT)
F_MHZ = np.array([3.09, 3.27, 3.41, 3.58, 3.66, 3.83, 4.02, 4.21, 4.34])
STRAIN = np.array([0.9, 2.2, 2.4, 1.3, 3.0, 0.6, 1.8, 0.8, 1.1]) * 1e-22

rng = np.random.default_rng(4)
orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
window = np.hanning(N)
f = np.fft.rfftfreq(N, DT)
to_asd = np.sqrt(2 / (np.sum(window**2) * DT)) * DT


def channel_x(rows):
    """The spectrum of channel X, for a list of galactic binaries."""
    step = SyntheticGBProcessingStep(N * DT, DT, 1e4, injection_params=rows, orbits=orbits, verbose=False)
    return to_asd * np.fft.rfft(window * np.asarray(step.data)[0][:N])


n = len(F_MHZ)
truth = np.column_stack([
    STRAIN, F_MHZ * 1e-3, np.full(n, 1e-16), np.zeros(n), rng.uniform(0, 2 * np.pi, n),
    np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, np.pi, n), rng.uniform(0, 2 * np.pi, n),
    np.arcsin(rng.uniform(-1, 1, n))])
fitted = truth.copy()                              # as far off as a fit would be
fitted[:, 0] *= 1 + 0.02 * rng.normal(size=n)
fitted[:, 4] += 0.03 * rng.normal(size=n)

level = get_sensitivity(f[1:], sens_fn=X2TDISens, model="scirdv1", return_type="ASD")
noise = np.zeros(f.size, complex)
noise[1:] = level / np.sqrt(2) * (rng.normal(size=f.size - 1) + 1j * rng.normal(size=f.size - 1))
data, templates = channel_x(truth) + noise, channel_x(fitted)

ink, grey, blue = "#191919", "#8a8a8a", "#257de0"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink, "text.usetex": False,
                     "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharex=True, sharey=True)
panels = [(data, ink, "data"), (templates, blue, f"templates of {n} binaries"), (data - templates, ink, "residual")]
for ax, (spectrum, colour, name) in zip(axes, panels):
    ax.semilogy(1e3 * f, np.abs(spectrum), color=colour, lw=1.0)
    ax.semilogy(1e3 * f[1:], level, color=grey, lw=1.6, ls="--")
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("frequency [mHz]")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666", which="both")
axes[0].set_xlim(3.0, 4.45)
axes[0].set_ylim(2e-22, 7e-20)
axes[0].set_ylabel(r"channel X  [Hz$^{-1/2}$]")
axes[2].text(4.43, 4.4e-20, "dashed: level of the noise", ha="right", color="#666666", fontsize=9)
fig.tight_layout(w_pad=2.8)
for left, right, sign in ((0, 1, "−"), (1, 2, "=")):
    x = 0.5 * (axes[left].get_position().x1 + axes[right].get_position().x0)
    fig.text(x, 0.56, sign, ha="center", va="center", fontsize=22)
fig.savefig(sys.argv[1], dpi=130)
