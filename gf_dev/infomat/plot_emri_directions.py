"""Chain of the EMRI with covariances and seed walkers on top, as offsets from the point. No card needed.

    CUDA_VISIBLE_DEVICES= python plot_emri_directions.py [emri_directions_run_results.npz]

With the results file of dev_infomat_emri_directions.py: the plain-axes matrix, the refined one and the
measured-quantities one as ellipses, and walkers drawn from the refined one as dots.

With the results file of dev_emri_yaml_seeding.py (emri_yaml_seeding.npz): the covariance the run's seeding
computed at the search point, and the walkers it seeded (coldest temperature) as dots.

Without a file: the covariance of the chain itself around the max-likelihood sample. That is what a correct information
matrix gives when the posterior is Gaussian, so the figure shows the best case of seeding from a matrix at one point.

In both cases the crosses are walkers drawn with the diagonal spread of the run that made the chain. Each set of
walkers is also given a distance from the chain: the median of chi2 = offset^T inv(chain covariance) offset, which
is 11.3 for walkers that follow the chain in 12 dimensions.

Writes <prefix>_intrinsic.png (the first five parameters) and <prefix>_all.png in the working directory.
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import cantuccio
from ereborpriors.stock.mojitolight import EMRIPrior
from eryn.backends import HDFBackend

from infomat_directions import compare_covariances

CHAIN = "/data/asantini/globalfit/erebor_org_setup/mojito_runs/test_emri_psd_runtime_act_ensemble_parameter_estimation_main.h5"
RUN_SPREAD = np.array([1e-6] * 5 + [1e-3] * 7)  # search.spread of the run's configuration: one sigma per parameter
NUM_WALKERS = 60
COLORS = ["C3", "k", "C2"]


def chi2_to_chain(walkers, point, chain_cov):
    """``offset^T inv(chain_cov) offset`` per walker, through the unit-diagonal matrix."""
    sigma = np.sqrt(np.diag(chain_cov))
    values, vectors = np.linalg.eigh(chain_cov / np.outer(sigma, sigma))
    white = ((walkers - point) / sigma) @ vectors / np.sqrt(values)
    return np.sum(white**2, axis=1)


def figure(samples, point, names, covariances, walker_sets, columns, path):
    data = {f"d {names[i]}": samples[:, i] - point[i] for i in columns}
    fig, axs = cantuccio.cornerplot(data)
    handles = [Line2D([], [], color="cornflowerblue", label="chain (68% and 90%)")]
    for (label, cov), color in zip(covariances.items(), COLORS):
        fig = cantuccio.overlay_covariance(fig=fig, covariance=cov[np.ix_(columns, columns)], colors=color)
        handles.append(Line2D([], [], color=color, label=f"{label} (68% and 90%)"))
    for label, walkers, marker, color in walker_sets:
        for row, i in enumerate(columns):
            for col, j in enumerate(columns[:row]):
                ax = axs[row, col]
                limits = ax.get_xlim(), ax.get_ylim()
                ax.scatter(
                    walkers[:, j] - point[j], walkers[:, i] - point[i], s=14, marker=marker, color=color,
                    linewidths=0.8, zorder=5,
                )
                ax.set_xlim(limits[0])
                ax.set_ylim(limits[1])
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="", label=label))
    fig.legend(handles=handles, loc="upper right", fontsize=max(9, 2 * len(columns)))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    results = dict(np.load(sys.argv[1])) if len(sys.argv) > 1 else None
    backend = HDFBackend(CHAIN, name="global_fit")
    chain = backend.get_chain(discard=100, temp_index=0)["emri"]
    logl = backend.get_log_like(discard=100, temp_index=0).flatten()
    samples = chain[..., 0, :].reshape(-1, chain.shape[-1])
    names = list(EMRIPrior.prior_factory().priors_in.keys())
    chain_cov = np.cov(samples, rowvar=False)

    if results is None:
        point = samples[int(np.argmax(logl))]
        covariances = {"covariance of the chain, at the max-likelihood sample": chain_cov}
        prefix = "emri_seeds_best_case"
    elif "seeds" in results:
        point = results["point"]
        covariances = {"information matrix, as the run seeds": results["cov"]}
        prefix = os.path.splitext(os.path.basename(sys.argv[1]))[0] + "_seeds"
    else:
        point = results["point"]
        labels = dict(
            cov_plain_axes="information matrix, plain axes", cov_refined="information matrix, refined",
            cov_measured_refined="information matrix, measured quantities",
        )
        covariances = {label: results[key] for key, label in labels.items() if key in results}
        prefix = os.path.splitext(os.path.basename(sys.argv[1]))[0].replace("_results", "") + "_seeds"
    seed_label, seed_cov = [(label, cov) for label, cov in covariances.items() if "plain" not in label][0]

    rng = np.random.default_rng(0)
    if results is not None and "seeds" in results:
        first = (f"{results['seeds'].shape[1]} walkers seeded by the run", results["seeds"][0], "o", "C0")
    else:
        first = (f"{NUM_WALKERS} walkers from: {seed_label}", rng.multivariate_normal(point, seed_cov, size=NUM_WALKERS, method="svd"), "o", "C0")
    walker_sets = [
        first,
        (f"{NUM_WALKERS} walkers from the run's spread", point + RUN_SPREAD * rng.standard_normal((NUM_WALKERS, len(point))), "x", "C1"),
    ]

    for label, cov in covariances.items():
        sigma_ratio, lowest, highest = compare_covariances(cov, chain_cov)
        print(f"{label}: variance ratio to the chain from {lowest:.3g} to {highest:.3g}")
        print("   sigma ratio:", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, sigma_ratio)))
    for label, walkers, _, _ in walker_sets:
        chi2 = chi2_to_chain(walkers, point, chain_cov)
        print(f"{label}: chi2 to the chain, median {np.median(chi2):.3g}, smallest {chi2.min():.3g}, largest {chi2.max():.3g}")
    chi2 = chi2_to_chain(samples, point, chain_cov)
    print(f"the chain itself around the point: chi2 median {np.median(chi2):.3g}, 99th percentile {np.percentile(chi2, 99):.3g}")

    figure(samples, point, names, covariances, walker_sets, list(range(5)), f"./{prefix}_intrinsic.png")
    figure(samples, point, names, covariances, walker_sets, list(range(len(names))), f"./{prefix}_all.png")
