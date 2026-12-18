"""Seed walkers of the EMRI on the real waveform: how far from the reference point does each seed put the waveform?

    python dev_emri_seed_distance.py [run|dev] [results.npz]

Needs the results of dev_infomat_emri_directions.py (default ./emri_directions_<run|dev>_results.npz) and the same
set-up. For 60 walkers each drawn from the refined information-matrix covariance, from the plain-axes one and from
the spread of the run that made the chain, and for 60 samples of the chain itself, it logs the waveform distance
``<h(x) - h(x0) | h(x) - h(x0)>`` from the max-likelihood sample ``x0`` (half of it is the drop in log-likelihood
without noise; a Gaussian posterior gives a median of 11.3 in 12 dimensions). Written to the working directory:
emri_seed_distance_<run|dev>.npz.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dev_infomat_emri_directions as runner  # the card and the settings (first argument), through dev_infomat_emri

import numpy as np

from infomat_directions import run_emri_seed_test

# search.spread of the run that made the chain (run_config.yaml of test_emri_psd_runtime_act_ensemble)
RUN_SPREAD = np.array([1e-6] * 5 + [1e-3] * 7)

if __name__ == "__main__":
    path = sys.argv[2] if len(sys.argv) > 2 else f"./emri_directions_{runner.SETTINGS}_results.npz"
    results = dict(np.load(path))
    s = runner.set_up()
    covariances = {
        "refined": results["cov_refined"],
        "plain_axes": results["cov_plain_axes"],
        "run_spread": np.diag(RUN_SPREAD**2),
    }
    run_emri_seed_test(
        s["wave_gen"], s["container"], s["prior"], s["samples"], results["point"], covariances, dict(psd=s["psd"]),
        s["tf_settings"], waveform_kwargs=runner.WAVEFORM_KWARGS, save_path=f"./emri_seed_distance_{runner.SETTINGS}.npz",
    )
