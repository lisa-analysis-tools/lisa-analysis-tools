"""The generator's plain route (step ladder along the parameters) on the real EMRI: the baseline of ``refine_passes``.

    python wt_python.py dev_emri_plain_route.py <scratch directory> [emri_yaml_seeding.npz]

Builds the run as ``dev_emri_yaml_seeding.py`` does (scratch copy of the saved configuration) and, at the search
point of that script's result file, calls ``InfoMatrixGenerator`` without ``refine_passes`` as the search
interface would (``cap=True``): once with the waveform as the likelihood calls it, once with the mode threshold
1e-5. For each it logs what the generator reports or the error it raises, the covariance against the chain and
against the refined one of the result file, and the waveform distance of 60 draws from it (with the waveform as
the likelihood calls it). Nothing is seeded or sampled. Written to the working directory:
``emri_plain_route.npz``.
"""
import logging
import sys
import warnings
from pathlib import Path

import dev_emri_yaml_seeding as seeding  # sets the visible card before anything imports cupy or JAX

import numpy as np

CASES = (
    ("plain route, waveform as the likelihood calls it", {}),
    ("plain route, mode threshold 1e-5", dict(waveform_kwargs=dict(mode_selection_threshold=1e-5))),
)
NUM_WALKERS = 60

logger = logging.getLogger("emri_plain_route")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scratch = Path(sys.argv[1]).absolute()
    scratch.mkdir(parents=True, exist_ok=True)
    reference_file = dict(np.load(sys.argv[2] if len(sys.argv) > 2 else "./emri_yaml_seeding.npz"))
    point, cov_refined = reference_file["point"], reference_file["cov"]
    config = seeding.scratch_config(seeding.RUN_CONFIG, scratch)

    from eryn.backends import HDFBackend

    from infomat_directions import compare_covariances, compare_with_samples, draw_inside_prior
    from lisatools import domains
    from lisatools.diagnostic import _place_on_grid, covariance, inner_product
    from lisatools.globalfit.infomatrix import InfoMatrixGenerator
    from lisatools.globalfit.stock.l2d.io import load_run
    from lisatools.globalfit.stock.l2d.load_settings import build_curr_info

    curr = build_curr_info(load_run(config))
    info, general = curr.source_info["emri"], curr.general_info
    signal_gen, prior = info.signal_gen, info.info_matrix_gen.prior
    names = list(info.search_interface.sampling_basis)
    grid = general.input_data_residual_array.settings
    psd = general.sensitivity_backend("info_matrix", **general.fixed_psd_kwargs)

    def signal(x):
        h = signal_gen(*x)
        return _place_on_grid(h, grid) if isinstance(h, domains.DomainBase) else h

    def distance(a, b):
        diff = a.settings.associated_class(a.arr - b.arr, a.settings)
        return float(seeding.to_host(inner_product(diff, diff, psd=psd)))

    samples = HDFBackend(str(seeding.CHAIN), name="global_fit").get_chain(
        discard=seeding.CHAIN_DISCARD, temp_index=0
    )["emri"]
    samples = samples[..., 0, :].reshape(-1, samples.shape[-1])
    reference = signal(point)
    rng = np.random.default_rng(0)

    saved = dict(point=point, names=np.array(names))
    for number, (label, kwargs) in enumerate(CASES):
        gen = InfoMatrixGenerator(prior, distance_cap=1.0, **kwargs)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cov = gen(point, signal_gen, psd, grid, leaf=0, cap=True)
        except Exception as error:  # noqa: BLE001  (whether this route works is the question)
            logger.info("%s: failed (%s: %s)", label, type(error).__name__, str(error)[:1500])
            continue
        last = gen.last
        logger.info(
            "%s: %.1f s, steps %s, condition number %.3e, %d directions capped, extents %s, %d cap waveforms, "
            "%d warnings",
            label, last["time"], np.array2string(last["eps"], precision=2), last["condition"], last["capped"],
            np.array2string(np.sort(last["extents"]), precision=3), last["cap_waveforms"], len(caught),
        )
        for which, matrix in (("before the cap", covariance(info_mat=last["info_matrix"], prior_precision=gen.prior_precision)), ("as seeded (capped)", cov)):
            sigma_ratio, low, high = compare_with_samples(matrix, samples)
            _, low_refined, high_refined = compare_covariances(matrix, cov_refined)
            logger.info(
                "   %s: variance ratio to the chain %.3g to %.3g, to the refined matrix %.3g to %.3g", which, low, high,
                low_refined, high_refined,
            )
            logger.info("   sigma ratio to the chain: %s", ", ".join(f"{n} {r:.2g}" for n, r in zip(names, sigma_ratio)))
        seeds, passes = draw_inside_prior(rng, point, cov, prior, NUM_WALKERS)
        distances = np.full(NUM_WALKERS, np.inf)
        for w, x in enumerate(seeds):
            try:
                distances[w] = distance(signal(x), reference)
            except Exception:  # noqa: BLE001  (a failed waveform is a result here)
                pass
        logger.info("   %d draws (%d redraw passes): waveform distance from the search point %s", NUM_WALKERS, passes, seeding.summary(distances))
        saved.update({f"cov_{number}": cov, f"eps_{number}": last["eps"], f"distances_{number}": distances})
        np.savez("./emri_plain_route.npz", **saved)
    logger.info("done")
