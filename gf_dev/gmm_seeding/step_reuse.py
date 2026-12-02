"""Are the derivative steps of one mode of an MBH source good for its other modes?

NOT RUN YET (2026-12-02: all 8 cards were taken by a production run). Needs one GPU.

For every mode of one search candidate, the covariance of ``InfoMatrixGenerator`` (the object the seeding
calls, with its prior support and prior precision) twice:

* reused: one generator, every mode called with the same ``leaf`` -> the steps estimated at the source's FIRST
  mode serve the others (what ``multimodal`` seeding does);
* own: ``clear(leaf)`` before each mode -> the steps are estimated at the mode itself.

Prints both sets of steps, the ratio of the 1-sigma widths, and every mode whose covariance fails with the
reused steps (in a run such a mode takes ``fallback_spread`` and shows up in ``fallback_leaves``): the steps are
kept inside the prior only where they were estimated, so a mode near a prior edge (|sin_delta| ~ 1) may fail.

The waveform, noise and domain are those of the information-matrix dev harness (dev_infomat.py / eps_scan.py in
the infomat-eps-guard worktree), which takes the 4th visible device at import:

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

from lisatools.globalfit.infomatrix import InfoMatrixGenerator  # noqa: E402

np.set_printoptions(linewidth=220, precision=3)
name = sys.argv[1] if len(sys.argv) > 1 else "candidate_0_18.npy"
LEAF = 0

wave, _, _, transform, tf_settings, sens = es.setup()
prior = MBHBPrior.prior_factory(dev.TOBS)
basis = list(prior.get_input_basis())
# physical rows (one per mode) -> sampling basis, as the search interface reads them
modes = transform.both_inverse_transforms(np.load(os.path.join(CANDIDATES, name)))
print(f"{name}: {len(modes)} modes; basis {basis}")


def covariance(gen, point):
    """(sigma, steps), or (None, error) when the generator fails at the point."""
    try:
        cov = gen(point, wave, sens, tf_settings, leaf=LEAF, parameter_transforms=transform)
    except Exception as error:  # what the seeding catches for the fallback
        return None, error
    return np.sqrt(np.diag(cov)), np.asarray(gen.last["eps"])


reused, own = InfoMatrixGenerator(prior), InfoMatrixGenerator(prior)
worst, failed = 0.0, []
for mode, point in enumerate(modes):
    own.clear(LEAF)
    sigma_own, steps_own = covariance(own, point)
    sigma_reused, steps_reused = covariance(reused, point)
    if sigma_own is None or sigma_reused is None:
        failed.append(mode)
        print(f"mode {mode} FAILED: own steps -> {steps_own if sigma_own is None else 'ok'}; "
              f"reused steps -> {steps_reused if sigma_reused is None else 'ok'}", flush=True)
        continue
    ratio = sigma_reused / sigma_own
    worst = max(worst, float(np.abs(ratio - 1).max()))
    print(f"mode {mode} own steps        {steps_own}")
    print(f"mode {mode} steps reused/own {steps_reused / steps_own}")
    print(f"mode {mode} sigma reused/own {ratio}", flush=True)
print(f"largest |sigma ratio - 1| over the modes: {worst:.3e}; failed modes: {failed}")
