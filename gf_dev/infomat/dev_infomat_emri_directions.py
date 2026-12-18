"""Information matrix of the EMRI along chosen directions (infomat_directions.py), against the chain.

The set-up (card, data, orbits, waveform generator, sensitivity, chain path) is imported from dev_infomat_emri.py,
so this follows whatever that script is set to. It is looked for next to this file first, then in gf_dev/infomat of
the main checkout:

    python dev_infomat_emri_directions.py

Logged for every pass: the smallest eigenvalue of the matrix in its own directions (1 = uncorrelated), how much the
result changes between two derivative steps, and the variance ratios to the chain. Written to the working
directory: emri_directions_results.npz (every covariance, in the initial sampling basis) and
emri_directions_corner.png (chain with the final covariance on top).
"""
import logging
import os
import sys

sys.path.append("/data/asantini/globalfit/erebor_org_setup/lisa-analysis-tools/gf_dev/infomat")

import dev_infomat_emri as dev  # selects the card: before anything else touches cupy or jax

import matplotlib.pyplot as plt
import numpy as np
import cantuccio
from ereborpriors.stock.mojitolight import EMRIPrior
from eryn.backends import HDFBackend

from infomat_directions import run_emri_test

logger = logging.getLogger(__name__)

# keywords of every waveform call, e.g. dict(mode_selection_threshold=1e-3) as in the run that made the chain
WAVEFORM_KWARGS = {}
PASSES = 3

if __name__ == "__main__":
    loader = dev.get_loader()
    orbits, gpu_orbits, data_td_settings, tf_settings = dev.get_orbits_settings(loader)
    wave_gen = dev.get_waveform_generator(gpu_orbits, data_td_settings)
    sensitivity_backend = dev.get_sensitivity_backend(gpu_orbits, tf_settings)
    sensitivity_backend.set_sensitivity_matrix()

    # the chain was sampled in the initial basis: the directions replace a change of sampling basis
    prior = EMRIPrior.prior_factory()
    container = prior.get_transforms()

    eryn_backend = HDFBackend(dev.SAMPLES_PATH, name="global_fit")
    chain = eryn_backend.get_chain(discard=100, temp_index=0)["emri"]
    logl = eryn_backend.get_log_like(discard=100, temp_index=0).flatten()
    samples = chain[..., 0, :].reshape(-1, chain.shape[-1])

    output = run_emri_test(
        wave_gen, container, prior, samples, logl, dict(psd=sensitivity_backend), tf_settings,
        passes=PASSES, waveform_kwargs=WAVEFORM_KWARGS,
    )

    fig, axs = cantuccio.cornerplot(samples)
    fig = cantuccio.overlay_covariance(fig=fig, covariance=output["cov_refined"], means=output["point"])
    plt.savefig("./emri_directions_corner.png", dpi=300)
    logger.info("corner plot saved to ./emri_directions_corner.png")
