"""How the EMRI information matrix along refined directions depends on the derivative step, the stencil and the
mode threshold of the waveform.

    python dev_emri_step_scan.py [run|dev] [results.npz]

Starts from the refined covariance of dev_infomat_emri_directions.py (default ./emri_directions_<run|dev>_results.npz):
its principal axes are the directions. For each mode threshold, derivative step (in units of waveform distance) and
stencil it computes the matrix with lisatools.diagnostic.info_matrix_along_directions and logs it against the chain
and against the first case. Written to the working directory: emri_step_scan_<run|dev>.npz.
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dev_infomat_emri_directions as runner  # the card and the settings (first argument), through dev_infomat_emri

import numpy as np

from infomat_directions import compare_covariances, compare_with_samples
from lisatools.diagnostic import info_matrix_along_directions
from lisatools.globalfit.infomatrix import _PriorSupport

logger = logging.getLogger(__name__)

THRESHOLDS = (1e-3, 1e-5)
# (derivative step in units of waveform distance, five-point stencil)
CASES = ((1.0, True), (0.5, True), (2.0, True), (3.0, True), (1.0, False), (0.3, False))

if __name__ == "__main__":
    path = sys.argv[2] if len(sys.argv) > 2 else f"./emri_directions_{runner.SETTINGS}_results.npz"
    results = dict(np.load(path))
    s = runner.set_up()
    point, cov = results["point"], results["cov_refined"]
    names = list(s["prior"].priors_in.keys())

    sigma = np.sqrt(np.diag(cov))
    values, vectors = np.linalg.eigh(cov / np.outer(sigma, sigma))
    directions = sigma[:, None] * vectors * np.sqrt(values)  # principal axes, one standard deviation long

    calls = [0]

    def waveform(*args, **kwargs):
        calls[0] += 1
        return s["wave_gen"].get_signals_for_residuals(*args, **kwargs)

    saved, first = {"point": point}, None
    for threshold in THRESHOLDS:
        for step, more_accurate in CASES:
            label = f"threshold {threshold:.0e}, step {step}, {'five' if more_accurate else 'three'}-point"
            before = calls[0]
            try:
                out = info_matrix_along_directions(
                    waveform, point, directions, parameter_transforms=s["container"], prior=_PriorSupport(s["prior"]),
                    inner_product_kwargs=dict(psd=s["psd"]), steps=(step,), more_accurate=more_accurate,
                    basis_settings=s["tf_settings"], waveform_kwargs=dict(mode_selection_threshold=threshold),
                )
            except Exception as error:
                logger.info("%s: failed (%s: %s)", label, type(error).__name__, error)
                continue
            sigma_ratio, low, high = compare_with_samples(out["cov"], s["samples"])
            line = f"{label}: variance ratio to the chain {low:.3f} to {high:.3f}"
            if first is None:
                first = out["cov"]
            else:
                _, low, high = compare_covariances(out["cov"], first)
                line += f", to the first case {low:.3f} to {high:.3f}"
            logger.info("%s; smallest eigenvalue %.2e, %d waveforms", line, out["smallest_eigenvalue"], calls[0] - before)
            logger.info("   sigma ratio to the chain: %s", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, sigma_ratio)))
            saved[f"cov_{threshold:.0e}_{step}_{'five' if more_accurate else 'three'}"] = out["cov"]
            np.savez(f"./emri_step_scan_{runner.SETTINGS}.npz", **saved)
