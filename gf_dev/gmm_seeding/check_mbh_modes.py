"""Seed the MBH walkers around the modes of the real search candidates (numeric spread, no waveform) and report.

Run from the worktree root:  python gf_dev/infomat/wt_python.py gf_dev/gmm_seeding/check_mbh_modes.py
Prior, transform and periodicity as the mbh block of mojito_input/mojito_run_2 builds them; the spread is that
block's fallback_spread; walkers and ladder are those of its global.yaml (42 walkers, 12 rungs of ratio 1.2).
"""

import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ereborpriors.stock.mojitolight import MBHBPrior

from lisatools.globalfit.searches import MBHBSearchInterface

CANDIDATES = "/data/asantini/globalfit/erebor_org_setup/search_results/mbh/candidates_with_multimodality"
SPREAD = np.array([1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-1, 1e-1, 1e-2, 1e-2, 1e-1])
TOBS = 713 * 86400.0
NUM_WALKERS, BETAS = 42, 1.2 ** -np.arange(12.0)
OUT = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(level=logging.WARNING)
np.random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

prior = MBHBPrior.prior_factory(observation_time=TOBS)
basis = list(prior.get_input_basis())
interface = MBHBSearchInterface(
    search_type="point_estimate",
    multimodal=True,
    spread=SPREAD,
    transform=prior.get_transforms(),
    search_path=CANDIDATES,
    periodic={"mbh": prior.get_periodic()},
    max_resample_tries=500,
)
print("sampling basis:", basis)

points = interface.wrap_periodic(interface.read_samples_from_file())
modes = interface.mode_mask(points)
files = sorted(f for f in os.listdir(CANDIDATES) if f.endswith(".npy"))
inside = np.isfinite(prior.logpdf(points[modes]))
print(f"{modes.sum()} modes of {len(points)} sources; {int((~inside).sum())} modes outside the prior")
for (leaf, mode), ok in zip(np.argwhere(modes), inside):
    if not ok:
        point = points[leaf, mode]
        each = [name for i, name in enumerate(basis) if not np.isfinite(prior.priors_in[i].logpdf(point[i : i + 1])[0])] \
            if hasattr(prior, "priors_in") else "?"
        print(f"  OUTSIDE: {files[leaf]} mode {mode}: {dict(zip(basis, point.tolist()))} -> {each}")

draws = interface.generate_initial_draws(None, NUM_WALKERS, BETAS, priors={"mbh": prior})
print("draws", draws.shape, "all finite:", bool(np.isfinite(draws).all()),
      "all inside the prior:", bool(np.isfinite(prior.logpdf(draws.reshape(-1, len(basis)))).all()))
print(f"{'leaf':>4} {'file':<22} {'modes':>5}  walkers per mode (beta 1)        max resample passes")
for leaf in range(len(points)):
    counts = np.bincount(interface.mode_labels[0, :, leaf], minlength=modes.shape[1])[modes[leaf]]
    print(f"{leaf:>4} {files[leaf]:<22} {int(modes[leaf].sum()):>5}  {str(counts.tolist()):<32} "
          f"{int(interface.resample_passes[:, leaf].max())}")

ra, sin_dec = [i for i, name in enumerate(basis) if name in ("alpha", "lam", "ra")][0], \
    [i for i, name in enumerate(basis) if name in ("sin_delta", "sin_beta", "sin_dec")][0]
eight = [leaf for leaf in range(len(points)) if modes[leaf].sum() == 8]
fig, axes = plt.subplots(1, len(eight), figsize=(6 * len(eight), 4.5), squeeze=False)
for ax, leaf in zip(axes[0], eight):
    for temp, (color, label) in {len(BETAS) - 1: ("0.75", f"beta {BETAS[-1]:.2f}"), 0: ("C0", "beta 1")}.items():
        ax.scatter(draws[temp, :, leaf, ra], draws[temp, :, leaf, sin_dec], s=14, color=color, label=label)
    ax.scatter(points[leaf, modes[leaf], ra], points[leaf, modes[leaf], sin_dec], marker="x", s=90, color="k",
               label="search modes")
    ax.set(xlabel=basis[ra], ylabel=basis[sin_dec], title=f"{files[leaf]} (leaf {leaf}): {NUM_WALKERS} walkers",
           xlim=(0, 2 * np.pi), ylim=(-1, 1))
    ax.legend(fontsize=8)
fig.tight_layout()
path = os.path.join(OUT, "mbh_mode_seeds_sky.png")
fig.savefig(path, dpi=130)
print("figure:", path)
