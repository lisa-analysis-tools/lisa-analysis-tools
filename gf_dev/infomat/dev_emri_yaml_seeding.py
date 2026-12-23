"""EMRI walkers seeded from the information matrix through the pipeline's own path. Nothing is sampled.

    python wt_python.py dev_emri_yaml_seeding.py <scratch directory> [run_config.yaml]

Builds a run from a scratch copy of its saved configuration (default: the EMRI + noise test run that made the
reference chain) in which the EMRI search reads ``spread: info_matrix`` and the block has the ``info_matrix``
section below. There is no ``fallback_spread``: a failure of the matrix stops the script instead of seeding with
numbers. The copy writes to the scratch directory only (output and submission folders moved, no prior file, no
flow); the saved configuration and the run's folders are not touched.

It then

1. seeds through ``GlobalFit.load_info`` (search interface -> generator -> cap -> draws inside the prior) and
   logs what the generator reports;
2. checks that the generator's waveform keywords change the waveform of the block's ``SignalGen``;
3. measures the waveform distance ``<dh|dh>`` of every seeded walker from the search point, per temperature,
   with the waveform as the likelihood calls it (a Gaussian in 12 linear parameters has median 11.3);
4. compares the covariance with the chain of the reference run;
5. repeats the matrix with the waveform as the likelihood calls it (no keywords), from the plain axes.

One card: ``CUDA_VISIBLE_DEVICES`` (default 3) is set before anything imports cupy or JAX. Written to the working
directory: ``emri_yaml_seeding.npz``.
"""
import logging
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import yaml

RUNS = Path("/data/asantini/globalfit/erebor_org_setup/mojito_runs")
RUN_CONFIG = RUNS / "test_emri_psd_runtime_act_ensemble_artifacts" / "run_config.yaml"
CHAIN = RUNS / "test_emri_psd_runtime_act_ensemble_parameter_estimation_main.h5"
CHAIN_DISCARD = 100
# the block's section under test
INFO_MATRIX = dict(refine_passes=5, distance_cap=1.0, waveform_kwargs=dict(mode_selection_threshold=1e-5))

logger = logging.getLogger("emri_yaml_seeding")


def scratch_config(source: Path, scratch: Path) -> Path:
    """Copy of the saved configuration that seeds the EMRI from the information matrix and writes to ``scratch``."""
    with open(source) as f:
        raw = yaml.safe_load(f)
    raw["run"].update(
        name="emri_infomat_seeding_check", output_dir=str(scratch), submission_dir=str(scratch / "submission")
    )
    raw["compute"]["gpus"] = [0]  # the one visible card
    for block in raw["blocks"].values():
        if block.get("priors"):
            block["priors"]["output_file"] = None
    emri = raw["blocks"]["emri"]
    emri["search"]["spread"] = "info_matrix"
    emri["search"].pop("fallback_spread", None)
    emri["info_matrix"] = INFO_MATRIX
    emri["flow"] = None
    path = scratch / "run_config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return path


def to_host(x):
    return x.get() if hasattr(x, "get") else x


def summary(values) -> str:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return f"no finite value ({len(values)} walkers)"
    low, median, high = np.percentile(finite, [16, 50, 84])
    return f"median {median:.4g} (16-84%: {low:.4g} to {high:.4g}, largest {finite.max():.4g}, {len(values) - len(finite)} failed)"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scratch = Path(sys.argv[1]).absolute()
    scratch.mkdir(parents=True, exist_ok=True)
    config = scratch_config(Path(sys.argv[2]) if len(sys.argv) > 2 else RUN_CONFIG, scratch)

    from eryn.backends import HDFBackend
    from mpi4py import MPI

    from infomat_directions import compare_covariances, compare_with_samples
    from lisatools import domains
    from lisatools.diagnostic import _place_on_grid, covariance, inner_product
    from lisatools.globalfit.infomatrix import InfoMatrixGenerator, _PriorSupport
    from lisatools.globalfit.run import GlobalFit
    from lisatools.globalfit.searches import pad_ladder
    from lisatools.globalfit.stock.l2d.io import load_run
    from lisatools.globalfit.stock.l2d.load_settings import build_curr_info

    cfg = load_run(config)
    logger.info("EMRI search: %s", cfg.blocks["emri"].search.model_dump())
    logger.info("EMRI info_matrix: %s", cfg.blocks["emri"].info_matrix.model_dump())
    curr = build_curr_info(cfg)
    gf = GlobalFit(curr, MPI.COMM_WORLD)
    priors = {}
    for name in gf.engine_info.branch_names:
        priors.update(curr.source_info[name].priors)

    # ---- 1. the seeding, as a run does it
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = gf.load_info(priors)
    logger.info("load_info: %.1f s", time.perf_counter() - start)
    for warning in caught:
        if "InfoMatrixGenerator" in str(warning.message):
            logger.info("generator warning: %s", warning.message)
    info = curr.source_info["emri"]
    interface, gen, signal_gen = gf.search_interfaces()["emri"], info.info_matrix_gen, info.signal_gen
    assert interface.spread == "info_matrix" and interface.fallback_spread is None
    assert interface.fallback_leaves == [], interface.fallback_leaves
    last = gen.last
    assert last, "the generator was not called"
    point, names = last["point"], list(interface.sampling_basis)
    logger.info("search point: %s", dict(zip(names, point.tolist())))
    logger.info(
        "generator: %.1f s, refine %s, condition number %.3e, %d directions capped, extents %s, %d cap waveforms",
        last["time"], last["refine"], last["condition"], last["capped"],
        np.array2string(np.sort(last["extents"]), precision=3), last["cap_waveforms"],
    )

    general = curr.general_info
    grid = general.input_data_residual_array.settings
    psd = general.sensitivity_backend("info_matrix", **general.fixed_psd_kwargs)
    logger.info("noise of the matrix: %s", general.fixed_psd_kwargs)

    def signal(x, **kwargs):
        h = signal_gen(*x, **kwargs)
        return _place_on_grid(h, grid) if isinstance(h, domains.DomainBase) else h

    def squared_norm(a, b=None):
        if b is not None:
            a = a.settings.associated_class(a.arr - b.arr, a.settings)
        return float(to_host(inner_product(a, a, psd=psd)))

    # ---- 2. the waveform keywords through the block's SignalGen
    reference = signal(point)
    smooth = signal(point, **gen.waveform_kwargs)
    timings = {}
    for label, kwargs in (("as the likelihood calls it", {}), (f"with {gen.waveform_kwargs}", gen.waveform_kwargs)):
        start = time.perf_counter()
        for _ in range(3):
            signal(point, **kwargs)
        timings[label] = (time.perf_counter() - start) / 3
    between = squared_norm(smooth, reference)
    logger.info(
        "waveform at the search point: <h|h> %.1f as the likelihood calls it, %.1f with the generator's keywords; "
        "<dh|dh> between the two %.4g; seconds per call %s",
        squared_norm(reference), squared_norm(smooth), between, {k: round(v, 3) for k, v in timings.items()},
    )
    assert between > 0.0, "the generator's waveform keywords do not change the waveform"

    # ---- 3. the seeds
    coords, inds = state.branches_coords["emri"], state.branches_inds["emri"]
    betas = pad_ladder(getattr(info, "betas", None), gf.ntemps)
    support = _PriorSupport(gen.prior_of(0))
    logger.info("seeds: shape %s, leaves on %s, betas %s", coords.shape, inds.sum(axis=-1)[:, 0].tolist(), betas.tolist())
    distances = np.full(coords.shape[:2], np.inf)
    for t in range(coords.shape[0]):
        walkers = coords[t, :, 0, :]
        outside = int(np.sum(~np.isfinite(to_host(support.logpdf(walkers)))))
        for w, x in enumerate(walkers):
            try:
                distances[t, w] = squared_norm(signal(x), reference)
            except Exception as error:  # noqa: BLE001  (a failed waveform is a result here)
                logger.info("temperature %d walker %d: waveform failed (%s)", t, w, error)
        logger.info(
            "temperature %d (beta %.4g): %d walkers outside the prior; waveform distance from the search point %s",
            t, betas[t], outside, summary(distances[t]),
        )

    # ---- 4. against the chain of the reference run
    samples = HDFBackend(str(CHAIN), name="global_fit").get_chain(discard=CHAIN_DISCARD, temp_index=0)["emri"]
    samples = samples[..., 0, :].reshape(-1, samples.shape[-1])
    chain_sigma = samples.std(axis=0)
    prior_precision = gen.prior_precisions(0)[0]
    cov = covariance(info_mat=last["info_matrix"], prior_precision=prior_precision)
    sigma_ratio, low, high = compare_with_samples(cov, samples)
    logger.info("covariance before the cap against the chain: variance ratio %.3f to %.3f", low, high)
    logger.info("   sigma ratio: %s", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, sigma_ratio)))
    seed_ratio = coords[0, :, 0, :].std(axis=0) / chain_sigma
    logger.info("   cold seeds (60 walkers), sigma ratio: %s", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, seed_ratio)))
    offset = (point - samples.mean(axis=0)) / chain_sigma
    logger.info("   search point minus chain mean, in chain sigmas: %s", ", ".join(f"{n} {v:+.2f}" for n, v in zip(names, offset)))

    saved = dict(
        point=point, names=np.array(names), info_matrix=last["info_matrix"], cov=cov, extents=last["extents"],
        seeds=coords[:, :, 0, :], betas=betas, distances=distances, prior_precision=prior_precision,
    )
    np.savez("./emri_yaml_seeding.npz", **saved)

    # ---- 5. the same matrix with the waveform as the likelihood calls it, from the plain axes
    rough = InfoMatrixGenerator(gen.prior, refine_passes=INFO_MATRIX["refine_passes"], distance_cap=INFO_MATRIX["distance_cap"])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rough(point, signal_gen, psd, grid, leaf=0, cap=True)
        for warning in caught:
            if "InfoMatrixGenerator" in str(warning.message):
                logger.info("without keywords, generator warning: %s", warning.message)
        last = rough.last
        cov_rough = covariance(info_mat=last["info_matrix"], prior_precision=prior_precision)
        sigma_ratio, low, high = compare_with_samples(cov_rough, samples)
        _, low_smooth, high_smooth = compare_covariances(cov_rough, cov)
        logger.info(
            "without keywords: %.1f s, refine %s, %d directions capped, extents %s; variance ratio to the chain "
            "%.3f to %.3f, to the matrix with keywords %.3f to %.3f",
            last["time"], last["refine"], last["capped"], np.array2string(np.sort(last["extents"]), precision=3),
            low, high, low_smooth, high_smooth,
        )
        logger.info("   sigma ratio to the chain: %s", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, sigma_ratio)))
        np.savez("./emri_yaml_seeding.npz", cov_without_keywords=cov_rough, **saved)
    except Exception as error:  # noqa: BLE001  (whether this route works is the question)
        logger.info("without keywords: failed (%s: %s)", type(error).__name__, error)
    logger.info("done")
