"""Sample files of the EMRIs of a run, drawn from the information matrix at the catalogue values.

On a card, through the run's own seeding (the files hold the walkers ``spread: info_matrix`` would seed with):

    python wt_python.py write_emri_seed_samples.py <run_config.yaml> <folder> [rows per file, default 5000]
        [--sources 5,7]

On CPU, from a covariance saved by ``dev_emri_yaml_seeding.py`` (a check of the files, not a new matrix):

    python wt_python.py write_emri_seed_samples.py --saved emri_yaml_seeding.npz <folder> [rows per file]

``<folder>`` gets one ``.npy`` per EMRI, in the waveform basis; it must hold no sample file yet. A run then seeds
its EMRIs from it with ``search_type: samples`` and ``search_path: <folder>``, and the file of an EMRI can be
replaced by the samples of a real search of it (same columns, ``d_L`` in Gpc).

The run is built from a scratch copy of the configuration, next to ``<folder>``, in which the EMRI search is
``catalog`` with ``spread: info_matrix`` (no ``fallback_spread``: a source without a matrix stops the script) and
the block keeps its own ``info_matrix`` section, or gets the one below if it has none; the flow and the stage
settings of the block are left out (nothing here samples). The copy writes to the
scratch folder only; the configuration given and the folders of its run are not touched.

``--sources`` builds only those EMRIs of ``data.source_ids.emri`` (a first pass on one source, about 5 minutes).
The leaf numbers in the file names then count the subset: such a folder is not the one a run of all the EMRIs
reads.

After writing, the folder is read back as a run would (``samples`` search, mixture, walkers inside the prior) and
the distance of 60 walkers from each file's cloud is printed: a median near the number of parameters is a match.

One card: set ``CUDA_VISIBLE_DEVICES`` to a free one (the script picks none); it is read before anything imports
cupy or JAX.
"""
import logging
import os
import sys
from pathlib import Path

SAVED = "--saved" in sys.argv
if SAVED:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
elif __name__ == "__main__" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
    sys.exit("Set CUDA_VISIBLE_DEVICES to one free card (see nvidia-smi): the script does not pick one.")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import yaml

# the block's section when the configuration has none
INFO_MATRIX = dict(refine_passes=5, distance_cap=1.0, waveform_kwargs=dict(mode_selection_threshold=1e-5))
NUM_WALKERS = 60

logger = logging.getLogger("emri_seed_samples")


def scratch_config(source: Path, scratch: Path, sources: list | None = None) -> Path:
    """Copy of the configuration that seeds the EMRIs from the information matrix and writes to ``scratch``."""
    with open(source) as f:
        raw = yaml.safe_load(f)
    raw["run"].update(name="emri_seed_samples", output_dir=str(scratch), submission_dir=str(scratch / "submission"))
    raw["compute"]["gpus"] = [0]  # the one visible card
    if sources is not None:
        raw["data"]["source_ids"]["emri"] = sources
    for block in raw["blocks"].values():
        if block.get("priors"):
            block["priors"]["output_file"] = None
    emri = raw["blocks"]["emri"]
    emri["search"].update(search_type="catalog", search_path=None, spread="info_matrix")
    emri["search"].pop("fallback_spread", None)
    if not emri.get("info_matrix"):
        emri["info_matrix"] = INFO_MATRIX
    emri["flow"] = None
    emri["stages"] = {}  # stage settings of the flow are refused without it; nothing here starts a stage
    path = scratch / "run_config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return path


def interface_of_run(config: Path):
    """The EMRI search interface of the run, with its ``curr`` and priors."""
    from mpi4py import MPI

    from lisatools.globalfit.run import GlobalFit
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
    return gf.search_interfaces()["emri"], curr, priors


def interface_of_saved(saved: Path, scratch: Path):
    """An EMRI interface that scatters around the point of a saved result with its covariance. CPU only."""
    from ereborpriors.stock.mojitolight import EMRIPrior

    from lisatools.globalfit.searches import EMRISearchInterface

    result = np.load(saved)
    prior = EMRIPrior.prior_factory()
    assert list(prior.get_input_basis()) == list(result["names"]), "the saved result has another sampling basis"
    transform = prior.get_transforms()
    point_file = scratch / "point.npy"
    np.save(point_file, transform.both_transforms(result["point"][None]))
    interface = EMRISearchInterface(
        "point_estimate", transform=transform, search_path=str(point_file), spread=result["cov"],
        periodic={"emri": prior.get_periodic()},
    )
    return interface, None, {"emri": prior}


def check_folder(interface, curr, priors, folder: Path, num_leaves: int) -> None:
    """Seed from the folder as a run would and print how far the walkers are from each file's cloud."""
    reader = type(interface)("samples", transform=interface.transform, search_path=str(folder),
                             leaf_priors=interface.leaf_priors)
    reader.periodic = interface.periodic
    samples = reader.read_samples_from_file(curr)
    walkers = reader.generate_initial_draws(curr, NUM_WALKERS, np.ones(1), num_leaves_max=num_leaves, priors=priors)[0]
    for leaf in range(samples.shape[0]):
        mean, sigma = samples[leaf].mean(axis=0), samples[leaf].std(axis=0)
        values, vectors = np.linalg.eigh(np.cov(samples[leaf] / sigma, rowvar=False))

        def distance(points):
            return np.sum((((points - mean) / sigma) @ vectors) ** 2 / values, axis=1)

        logger.info(
            "source %d: distance of the %d walkers from the file's cloud, median %.1f (largest %.1f); "
            "of the file's own rows, median %.1f; %d parameters",
            leaf, NUM_WALKERS, np.median(distance(walkers[:, leaf])), distance(walkers[:, leaf]).max(),
            np.median(distance(samples[leaf])), samples.shape[-1],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    arguments = [argument for argument in sys.argv[1:] if argument != "--saved"]
    sources = None
    if "--sources" in arguments:
        at = arguments.index("--sources")
        sources = [int(value) for value in arguments[at + 1].split(",")]
        del arguments[at:at + 2]
    source, folder = Path(arguments[0]).absolute(), Path(arguments[1]).absolute()
    num_samples = int(arguments[2]) if len(arguments) > 2 else 5000
    scratch = folder.parent / f"{folder.name}_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    if SAVED:
        interface, curr, priors = interface_of_saved(source, scratch)
    else:
        interface, curr, priors = interface_of_run(scratch_config(source, scratch, sources))
    paths = interface.write_seed_samples(curr, priors, str(folder), num_samples=num_samples)
    logger.info("columns of the files: %s", list(interface.transform.output_basis))
    check_folder(interface, curr, priors, folder, len(paths))
