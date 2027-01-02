"""Every density that enters a birth or a death is the density of its own draws.

A birth is accepted with the density of the proposal itself, not with a ratio of
two of its values. A forgotten constant (a unit, the width of a box) therefore
changes how many sources a run finds, and nothing fails: the draws look right and
the density looks right. For the warm start it was once a factor of 1000, between
mHz and Hz.

The check needs draws and densities only. For draws ``x`` from ``q``, any
normalized ``h`` and any region ``A`` in which ``q`` is not zero,

    mean over x of [ h(x) / q(x), x in A ]  =  probability of A under h .

Here ``h`` is a sum of small Gaussians around other draws of ``q``, and ``A``
leaves out the places where ``q`` is lowest, which keeps the weights small. The
same is asked of the mean of every parameter, so that an error that depends on
the place shows as well.

``test_no_class_is_missing`` fails when a class with draws and a density is added
and not listed here.
"""

import ast
import json
import os
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import lisatools
from lisatools.sampling.fstat_proposal import (
    GridSpec,
    FStatProposal4D,
    build_peak_gmm,
    pe_extrinsic_logpdf,
    pe_extrinsic_rvs,
    stacked_in_cell_mode,
)
from lisatools.sampling.gb_two_groups import TwoGroupPrior

TOBS = 7.776e6
BIN = 1e3 / TOBS                                      # mHz
ANGLES = {3: 2 * np.pi, 5: np.pi, 6: 2 * np.pi}       # their densities may be periodic, their draws are not
FLOOR = ([0.001, 1.0, 0.001, 0.0, -1.0, 0.0, 0.0, -1.0, -5.0],
         [40.0, 30.0, 1.0, 2 * np.pi, 1.0, np.pi, 2 * np.pi, 1.0, 5.0])

#: the classes with ``rvs`` and ``logpdf`` in the package and where they are checked
HERE = {
    "F0McGMMSampling", "TwoGroupPrior", "GalaxySkyDistPrior", "GalaxyPrior3D",            # priors
    "FStatProposal4D", "StackedFStatProposal4D", "GroupedStackedFStatProposal",           # F-statistic
    "CombIntrinsicProposal", "MixtureProposal", "UniformFloorMixture", "FdotAxisBirth",
    "RatioTightenedBirth",
    "WarmStartComponents", "WarmSelfMixer", "ParaSearchHolder",                           # earlier samples
    "FullGaussianMixtureModel", "ColumnPermutedProposal",
}
NOT_A_BIRTH = {
    "_Start": "places the first sample of a single-walker fit",
    "GMMFit": "a fit whose mixture goes into FullGaussianMixtureModel",
    "BaseSourcePrior": "a container of other priors", "_GPUPriorWrapper": "a container of other priors",
    "LogUniformLinear": "prior of the black hole mergers and the EMRIs, whose number is fixed",
    "EMRIKerrDomainPrior": "prior of the EMRIs, whose number is fixed",
    "AmplitudeFrequencySNRPrior": "no fit uses it", "SNRPrior": "no fit uses it",
    "GBPriorWrap": "no fit uses it",
    "Prior": "a description of what the contract for plug-ins asks of a prior, no density (globalfit/api.py)",
}


class Pair:
    """Draws and a density that are two functions."""

    def __init__(self, rvs, logpdf):
        self.rvs, self.logpdf = rvs, logpdf


def everywhere(x):
    return np.ones(len(x), dtype=bool)


def rising(x):
    return x[:, 8] > -0.5


def falling(x):
    return x[:, 8] < -0.5


def both_sides(dist, near=everywhere, periods=None, n=40000, width=0.4, centres=1000, seed=1):
    """Both sides of the identity for ``1`` and for every parameter, with the error of their difference.

    Returns:
        tuple: ``left``, ``right`` and ``error``, each ``(1 + ndim,)``, and the
        share of the draws that have no density.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(dist.rvs(size=(n,)), dtype=float).reshape(n, -1)
    log_q = np.asarray(dist.logpdf(x.copy()), dtype=float)
    lost = 1.0 - np.isfinite(log_q).mean()
    x, log_q = x[np.isfinite(log_q)], log_q[np.isfinite(log_q)]
    half = len(x) // 2
    shape = x[half:][near(x[half:])]
    middle, scale = shape.mean(axis=0), shape.std(axis=0)
    factor = np.linalg.cholesky(np.cov((shape / scale).T).reshape(len(scale), -1) * width ** 2
                                + 1e-10 * np.eye(len(scale)))
    c = shape[rng.choice(len(shape), min(centres, len(shape)), replace=False)]
    y = c[rng.integers(len(c), size=n)] + (rng.standard_normal((n, len(scale))) @ factor.T) * scale
    lowest = np.quantile(log_q[half:][near(x[half:])], 0.1) - 1e-9

    def region(points, density):
        inside = near(points) & (density > lowest)
        for col, period in (periods or {}).items():
            inside &= (points[:, col] >= 0.0) & (points[:, col] < period)
        return inside

    with np.errstate(all="ignore"):
        log_q_y = np.nan_to_num(np.asarray(dist.logpdf(y.copy()), dtype=float), nan=-np.inf)
    of_y = np.column_stack([np.ones(n), (y - middle) / scale]) * region(y, log_q_y)[:, None]

    x, log_q = x[:half], log_q[:half]
    log_h, white = np.empty(half), np.linalg.solve(factor, ((c - middle) / scale).T).T
    points = np.linalg.solve(factor, ((x - middle) / scale).T).T
    for i in range(0, half, 2000):
        p = points[i:i + 2000]
        far = (p ** 2).sum(1)[:, None] + (white ** 2).sum(1) - 2 * p @ white.T
        low = far.min(axis=1)
        log_h[i:i + 2000] = np.log(np.exp(-0.5 * (far - low[:, None])).mean(axis=1)) - 0.5 * low
    log_h -= np.log(np.diag(factor)).sum() + np.log(scale).sum() + 0.5 * len(scale) * np.log(2 * np.pi)
    weight = region(x, log_q) * np.exp(log_h - log_q)
    of_x = np.column_stack([np.ones(half), (x - middle) / scale]) * weight[:, None]
    error = np.sqrt(of_x.var(axis=0) / half + of_y.var(axis=0) / n)
    return of_x.mean(axis=0), of_y.mean(axis=0), error, lost


class BirthTest(unittest.TestCase):

    def assertDensityOfItsDraws(self, dist, near=everywhere, lost=0.0, **kwargs):
        left, right, error, without = both_sides(dist, near, **kwargs)
        self.assertLessEqual(without, lost, "draws that have no density")
        self.assertGreater(right[0], 0.02, "the region is too small to say anything")
        self.assertLess(error[0], 0.1 * right[0], "too few draws to say anything")
        self.assertLess(np.abs(left - right).max() / right[0], 0.3, (left / right[0], right / right[0]))
        self.assertLess((np.abs(left - right) / error).max(), 5.0, (left, right, error))


def stock_prior(**settings):
    from lisatools.globalfit.stock.erebor.gb import GBSetup
    from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoFgGBSettings

    gb = GBNoFgGBSettings()
    gb.f0_lims, gb.Tobs, gb.dt = [6e-3, 2.5e-2], TOBS, 5.0
    for name, value in settings.items():
        setattr(gb, name, value)
    setup = GBSetup(gb)
    np.random.seed(2)
    setup.init_sampling_info()
    return setup.priors["gb"]


class PriorTest(BirthTest):
    """Births from the prior; the prior is also in the ratio of every other birth."""

    def test_of_the_long_runs(self):
        """The Galaxy, and frequency and chirp mass together."""
        for galaxy in (True, False):
            with self.subTest(galaxy=galaxy):
                self.assertDensityOfItsDraws(stock_prior(use_galaxy_prior=galaxy), periods=ANGLES)

    def test_with_detached_and_transferring_binaries(self):
        for near in (rising, falling):
            with self.subTest(near.__name__):
                self.assertDensityOfItsDraws(stock_prior(two_group_prior=True), near, periods=ANGLES)

    def test_with_amplitude_instead_of_distance(self):
        self.assertDensityOfItsDraws(stock_prior(use_astrophysical_f0_mc_prior=False), periods=ANGLES)


class FStatisticTest(BirthTest):
    """The real grids of a small band around 20.38 mHz, fitted to a made-up F-statistic."""

    BAND, MC = np.array([20.30e-3, 20.35e-3, 20.40e-3, 20.45e-3]), [0.01, 1.0]
    KNOBS = dict(FSTAT_PEAKS_PER_BAND="3", FSTAT_N_ALPHA="3", FSTAT_N_SINDELTA="3", FSTAT_COMB_NSKY="2")

    @staticmethod
    def statistic(params):
        """One peak at 20.38 mHz, in the shape that ``compute_fstat`` expects."""
        f0 = np.asarray(params)[:, 1] * 1e3
        n, m = np.zeros((len(f0), 4)), np.zeros((len(f0), 10))
        n[:, 0] = np.sqrt(120.0 * np.exp(-0.5 * ((f0 - 20.38) / 5e-3) ** 2))
        m[:, [0, 4, 7, 9]] = 1.0
        return n, m

    def births(self, axis, comb=0.0, **kwargs):
        from lisatools.sampling import fstat_gridfit as fit

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = mock.patch.dict(os.environ, FSTAT_FDOT_AXIS=str(int(axis)), **self.KNOBS)
        env.start()
        self.addCleanup(env.stop)
        fit.run_fstat_grid_fit(
            self.statistic, xp=np, Tobs=TOBS, band_edges_hz=self.BAND, f0_lims_hz=(20.30e-3, 20.45e-3),
            mc_lims=self.MC, cache_dir=folder.name, ratio_max=5.0)
        return fit.build_gb_birth_distribution(**{**dict(
            cache_dir=folder.name, mc_lims=self.MC, A_lims=[1e-24, 1e-21], dist_lims=[0.1, 30.0],
            fdot_astro_ratio_max=5.0, floor_eps=0.1, comb_weight=comb, tobs=TOBS, seed=3), **kwargs})

    @staticmethod
    def peak(x):
        return np.abs(x[:, 1] - 20.38) < 0.02

    def test_of_the_long_runs(self):
        """The grid in the frequency derivative. Draws at the very end of its axis
        need a chirp mass above the box; they have no density and are refused."""
        births = self.births(True, comb=0.3)
        for name, near in dict(peak=self.peak, rest=lambda x: ~self.peak(x)).items():
            with self.subTest(name):
                self.assertDensityOfItsDraws(births, near, periods=ANGLES, lost=0.005, n=100000)

    def test_with_detached_and_transferring_binaries(self):
        births = self.births(True, comb=0.3, groups=TwoGroupPrior((20.3, 20.45), self.MC))
        for near in (rising, falling):
            with self.subTest(near.__name__):
                self.assertDensityOfItsDraws(
                    births, lambda x: self.peak(x) & near(x), periods=ANGLES, lost=0.005, n=100000)

    def test_with_the_node_values_between_the_nodes(self):
        births = self.births(True)
        with stacked_in_cell_mode(births, "trilinear") as on:
            self.assertDensityOfItsDraws(births, self.peak, periods=ANGLES, lost=0.005, n=100000)
        self.assertIsInstance(on, bool)

    def test_with_a_grid_in_chirp_mass_and_the_narrow_ratio(self):
        ratio = dict(tobs=TOBS, phase_rad=2 * np.pi, eps=0.1, w_min=0.05)
        for name, kwargs in dict(narrow=dict(ratio_tight=ratio), blind={}).items():
            with self.subTest(name):
                self.assertDensityOfItsDraws(self.births(False, **kwargs), self.peak, periods=ANGLES, n=100000)

    def test_one_grid_alone_and_a_mixture_fitted_to_the_peaks(self):
        """The two forms that only the scripts for one band use."""
        spec = GridSpec((3.0, 3.01), (0.1, 1.0), (0.0, 2 * np.pi), (-1.0, 1.0), 12, 4, 5, 4)
        births = FStatProposal4D.from_grid(spec.axes(), np.random.default_rng(15).random(spec.shape) * 3.0, seed=16)
        self.assertDensityOfItsDraws(births)
        width, cov = np.full(4, 0.2), np.eye(4)[None] * 0.05
        low, high = np.array([0.1, 3.0, 1.0, -0.5]), np.array([1.0, 3.01, 2.0, 0.5])
        births = build_peak_gmm([[np.array([1.0])], [width[None]], [cov], [np.linalg.inv(cov)],
                                 [np.linalg.det(cov)], [low], [high]])
        np.random.seed(17)
        self.assertDensityOfItsDraws(births)

    def test_with_amplitude_instead_of_distance(self):
        births = self.births(False, dist_lims=None, fdot_astro_ratio_max=None)
        self.assertDensityOfItsDraws(births, self.peak, periods=ANGLES, n=100000)


class WarmStartTest(BirthTest):
    """Births from the samples of an earlier run, of the run itself and of the search in its residual."""

    LOAD = dict(new_tobs=TOBS, floor_box=FLOOR, circ_images=3, seed=4)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def sampled_basis(self, name="old.npz", shift=0.0):
        """A file of the first kind: one Gaussian per source in the sampled parameters."""
        from lisatools.globalfit.warmstart.proposal import CIRCULAR_COLS, COLUMN_NAMES

        means = np.array([[8.0, 3.0 + shift, 0.6, 3.0, 0.3, 1.2, 4.0, 0.2, 0.05],
                          [12.0, 3.1 + shift, 0.5, 6.0, -0.4, 0.2, 1.0, -0.5, -0.1]])
        sigma = np.array([0.5, 0.2 * BIN, 0.01, 1.2, 0.3, 0.6, 0.1, 0.05, 0.02])
        path = os.path.join(self.folder, name)
        meta = dict(tobs=TOBS, column_names=COLUMN_NAMES, f0_units="mHz",
                    circular_cols={str(k): v for k, v in CIRCULAR_COLS.items()})
        np.savez(path, means=means, covs=np.stack([np.diag(sigma ** 2)] * 2), p=np.array([0.6, 0.3]),
                 mult=np.ones(2), n_members=np.full(2, 100), island_id=np.arange(2),
                 f0_window_edges=np.array([[2.9, 3.2]]), meta=json.dumps(meta))
        return path

    def test_in_the_sampled_parameters(self):
        from lisatools.globalfit.warmstart.proposal import WarmStartComponents

        path = self.sampled_basis()
        for eps in (0.0, 0.05):
            with self.subTest(floor=eps):
                births = WarmStartComponents.from_npz(path, floor_eps=eps, **self.LOAD)
                self.assertDensityOfItsDraws(births, lambda x: np.abs(x[:, 1] - 3.0) < BIN, periods=ANGLES)

    def test_in_the_measured_parameters(self):
        """The basis of the long runs, f_mid in Hz: the case with the factor of 1000."""
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container
        from lisatools.globalfit.warmstart import basis
        from lisatools.globalfit.warmstart.proposal import WarmStartComponents

        to_z = basis.build_map(make_gb_transform_container(
            use_chirp_mass=True, use_fdot_astro=True, use_distance=True), Tobs=TOBS)
        source = np.array([[8.0, 3.0, 0.5, 3.0, 0.3, 1.2, 4.0, 0.2, 0.05]])
        sigma = np.array([0.1, 2e-9, 1e-16, 1.2, 0.3, 0.6, 0.1, 0.05, 0.08])
        cov = np.diag(sigma ** 2)
        cov[1, 2] = cov[2, 1] = -0.5 * sigma[1] * sigma[2]
        for groups, near in ((None, everywhere), (TwoGroupPrior((1.0, 30.0)), rising),
                             (TwoGroupPrior((1.0, 30.0)), falling)):
            births = WarmStartComponents(
                to_z.to_internal(source), cov[None], np.ones(1), basis="observable", floor_eps=0.05, groups=groups,
                map_params=basis.map_params_from_map(to_z), bounded_cols={4: (-1.0, 1.0)}, **self.LOAD)
            with self.subTest(groups=groups is not None, near=near.__name__):
                self.assertDensityOfItsDraws(
                    births, lambda x: (np.abs(x[:, 1] - 3.0) < BIN) & near(x), periods=ANGLES)

    def test_the_uniform_floor(self):
        from lisatools.globalfit.warmstart.proposal import WarmStartComponents

        births = WarmStartComponents.from_npz(self.sampled_basis(), floor_eps=0.5, **self.LOAD)
        self.assertDensityOfItsDraws(births, lambda x: np.abs(x[:, 1] - 3.05) > 0.2, periods=ANGLES)

    def test_the_refit_of_the_run_itself(self):
        """Whichever of its containers a propose uses."""
        from lisatools.globalfit.warmstart import self_refit
        from lisatools.globalfit.warmstart.proposal import WarmStartComponents

        old, new = self.sampled_basis(), self.sampled_basis("new.npz", shift=0.01)
        load = {**self.LOAD, "floor_eps": 0.05}
        load.pop("seed")
        births = self_refit.WarmSelfMixer(
            WarmStartComponents.from_npz(old, seed=6, **load), epoch_root=self.folder, split=(1.0, 1.0, 1.0),
            load_kwargs=load, build_seed=7, tag=8, name="rj_warm_pe")
        births.self_full = WarmStartComponents.from_npz(new, seed=9, **load)
        for choice, f0 in (("original", 3.0), ("full", 3.01)):
            with self.subTest(choice):
                births.choice = choice
                self.assertDensityOfItsDraws(births, lambda x: np.abs(x[:, 1] - f0) < BIN, periods=ANGLES)


    def test_the_search_in_the_residual(self):
        """The file as the search writes it, from made-up samples of two binaries."""
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container
        from lisatools.globalfit.warmstart import para_search
        from lisatools.globalfit.warmstart.self_refit import epoch_dir

        rng, finds = np.random.default_rng(5), []
        for band, f0 in enumerate((3.0, 3.1)):
            x = np.column_stack([
                2.0 * np.exp(0.1 * rng.standard_normal(500)), f0 + 0.1 * BIN * rng.standard_normal(500),
                rng.uniform(0.2, 0.4, 500), rng.uniform(1, 4, 500), rng.uniform(0.2, 0.9, 500),
                rng.uniform(0.5, 2.5, 500), 1.0 + 0.1 * rng.standard_normal(500),
                0.2 + 0.05 * rng.standard_normal(500), rng.uniform(-0.4, 0.4, 500)])
            finds.append(dict(band=band, f0_hz=f0 * 1e-3, fdot=1e-17, F1=40.0, lnl2=40.0, opt_snr=9.0,
                              det_snr=9.0, opt_med=9.0, det_med=9.0, edge=False, samples=x, best=x[0]))
        found = para_search.empty_finds(0)
        para_search._pack_finds(found, finds)
        found.update(bands=np.arange(2), steps=np.full(2, 100), converged=np.ones(2, dtype=bool),
                     band_finds=np.ones(2, dtype=int))
        sources = para_search.merge_finds([found], tobs=TOBS, radius_bins=4.0, seed=0)
        para_search.write_epoch(
            epoch_dir(self.folder, 0), sources, [found], tobs=TOBS,
            transform_fn=make_gb_transform_container(use_chirp_mass=True, use_fdot_astro=True, use_distance=True),
            manifest_extra=dict(epoch=0, built_at_clock=0))
        load = {**self.LOAD, "floor_eps": 0.05}
        load.pop("seed")
        births = para_search.ParaSearchHolder(epoch_root=self.folder, load_kwargs=load, build_seed=1)
        self.assertTrue(births._adopt(0, None, 0))
        self.assertEqual(births.active.basis, "observable")
        self.assertDensityOfItsDraws(births, lambda x: np.abs(x[:, 1] - 3.0) < BIN, periods=ANGLES)


class RefitMixtureTest(BirthTest):
    """The mixtures in a box of their own (``rj_refit``, the serial search, the peaks of the grids)."""

    def samples(self):
        rng = np.random.default_rng(10)
        middle = np.array([[8.0, 3.0, 0.5, 0.1, 2.0, 0.1], [12.0, 3.1, 0.4, -0.3, 4.0, -0.4]])
        width = np.array([1.0, 0.3 * BIN, 0.1, 0.2, 0.2, 0.1])
        return middle[:, None] + width * rng.standard_normal((2, 2000, 6))

    def test_the_container_of_the_serial_search(self):
        from lisatools.sampling.gmm import fit_gb_gmm_rj_container

        np.random.seed(11)
        births = fit_gb_gmm_rj_container(self.samples(), use_chirp_mass=True, use_cupy=False, max_comp=2,
                                         fdot_astro_ratio_max=5.0, use_distance=True)
        self.assertDensityOfItsDraws(births, lambda x: np.abs(x[:, 1] - 3.0) < 2 * BIN, periods=ANGLES)


class InsideTheMoveTest(BirthTest):
    """What a move draws in place of the container's uniform distance and angles."""

    N = 40000

    def test_the_angles_around_the_best_ones(self):
        rng = np.random.default_rng(12)
        best = [np.full(self.N, v) for v in (6.0, 0.4, 0.2, np.log(5.0))]      # phi0, iota, psi, ln SNR

        def logpdf(x):
            return pe_extrinsic_logpdf(x[:, 0], x[:, 1], x[:, 2], *(b[:len(x)] for b in best), eps=0.05)

        births = Pair(lambda size: np.column_stack(pe_extrinsic_rvs(*best, eps=0.05, rand=rng.random)), logpdf)
        self.assertDensityOfItsDraws(births, periods={0: 2 * np.pi, 2: np.pi})

    def test_the_distance_or_amplitude_around_the_best_one(self):
        """Cut where the SNR falls below the limit, with and without the uniform floor."""
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        for first, middle, box in (("dist", np.log(8.0), (0.001, 40.0)), ("A", np.log(1e-22), (-57.8, -43.7))):
            move = object.__new__(GBSpecialBase)
            move.transform_fn, move.branch_name = SimpleNamespace(input_basis=[first]), "gb"
            move._log_dist_range_cache, move._slot0_range_cache = np.log(box[1] - box[0]), box
            centre, sigma, alpha = (np.full(self.N, v) for v in (middle, 0.3, 0.8))
            for eps in (0.0, 0.1):
                def rvs(size):
                    v = centre + sigma * np.asarray(move._truncnorm_std_draw(self.N, alpha))
                    v = np.exp(v) if first == "dist" else v
                    floor = np.random.rand(self.N) < eps
                    return np.where(floor, box[0] + (box[1] - box[0]) * np.random.rand(self.N), v)[:, None]

                def logpdf(x):
                    m = len(x)
                    out = move._slot0_log_proposal_floored(
                        x[:, 0], centre[:m], sigma[:m], alpha[:m], None, eps)
                    return np.where(out > -1e299, out, -np.inf)

                np.random.seed(13)
                with self.subTest(first=first, floor=eps), mock.patch.object(
                        GBSpecialBase, "xp", new=np, create=True):
                    self.assertDensityOfItsDraws(Pair(rvs, logpdf))


class CompletenessTest(unittest.TestCase):

    def test_no_class_is_missing(self):
        found = set()
        for path in pathlib.Path(lisatools.__file__).parent.rglob("*.py"):
            if "jax" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ClassDef):
                    names = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
                    if {"rvs", "logpdf"} <= names:
                        found.add(node.name)
        self.assertEqual(found, HERE | set(NOT_A_BIRTH))

    def test_a_wrong_constant_is_noticed(self):
        """5 % for the constant, or a slope of the density of 10 % per width."""
        rng = np.random.default_rng(14)
        cov = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]])

        def pair(error):
            return Pair(lambda size: rng.multivariate_normal(np.zeros(3), cov, size),
                        lambda x: -0.5 * np.einsum("ni,ij,nj->n", x, np.linalg.inv(cov), x)
                        - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1] + error(x))

        check = BirthTest()
        check.assertDensityOfItsDraws(pair(lambda x: 0.0))
        for error in (lambda x: np.log(1.05), lambda x: 0.1 * x[:, 2]):
            with self.assertRaises(AssertionError):
                check.assertDensityOfItsDraws(pair(error))


if __name__ == "__main__":
    unittest.main()
