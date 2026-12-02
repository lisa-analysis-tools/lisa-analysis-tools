"""Are the derivative steps of one mode of an MBH source good for its other modes?

NOT RUN YET (2026-12-02: all 8 cards were taken by a production run). Needs one GPU.

For every mode of one search candidate: the information matrix with the steps estimated at the source's FIRST
mode (what the multimodal seeding does: the generator caches the steps per source) against the matrix with the
steps estimated at the mode itself. Prints both sets of steps and the ratio of the 1-sigma widths.

The waveform, noise and domain are those of the information-matrix dev harness (dev_infomat.py / eps_scan.py in
the infomat-eps-guard worktree), which takes the 4th visible device:

    CUDA_VISIBLE_DEVICES=0,1,2,<gpu> python gf_dev/infomat/wt_python.py gf_dev/gmm_seeding/step_reuse.py \
        [candidate file, default candidate_0_18.npy]

To check before trusting the numbers: the harness has its own TOBS and time reference (dev_infomat.TOBS,
MOJITO_REFERENCE_TIME); the candidates' t_c must be in the frame its waveform expects.
"""

import os
import sys

import numpy as np

HARNESS = "/data/asantini/globalfit/erebor_org_setup/lisa-analysis-tools/.claude/worktrees/infomat-eps-guard/gf_dev/infomat"
CANDIDATES = "/data/asantini/globalfit/erebor_org_setup/search_results/mbh/candidates_with_multimodality"
sys.path.insert(0, HARNESS)
import dev_infomat as dev  # noqa: E402  (selects the device at import)
import eps_scan as es  # noqa: E402
from ereborpriors.stock.mojitolight import MBHBPrior  # noqa: E402

from lisatools.diagnostic import estimate_eps, info_matrix  # noqa: E402

np.set_printoptions(linewidth=220, precision=3)
name = sys.argv[1] if len(sys.argv) > 1 else "candidate_0_18.npy"

wave, _, _, transform, tf_settings, sens = es.setup()
prior = MBHBPrior.prior_factory(dev.TOBS)
basis = list(prior.get_input_basis())
# physical rows (one per mode) -> sampling basis, as the search interface reads them
modes = transform.both_inverse_transforms(np.load(os.path.join(CANDIDATES, name)))
kwargs = dict(parameter_transforms=transform, basis_settings=tf_settings, inner_product_kwargs=dict(psd=sens))


def sigma(info):
    scale = np.sqrt(np.diag(info))
    return np.sqrt(np.diag(np.linalg.inv(info / np.outer(scale, scale)))) / scale


print(f"{name}: {len(modes)} modes; basis {basis}")
first = estimate_eps(wave, modes[0], **kwargs)
print(f"mode 0 steps {np.asarray(first)}")
worst = 0.0
for mode, point in enumerate(modes[1:], start=1):
    own = estimate_eps(wave, point, **kwargs)
    ratio = sigma(info_matrix(first, wave, point, **kwargs)) / sigma(info_matrix(own, wave, point, **kwargs))
    worst = max(worst, float(np.abs(ratio - 1).max()))
    print(f"mode {mode} own steps        {np.asarray(own)}")
    print(f"mode {mode} steps reused/own {np.asarray(first) / np.asarray(own)}")
    print(f"mode {mode} sigma reused/own {ratio}", flush=True)
print(f"largest |sigma ratio - 1| over the modes: {worst:.3e}")
