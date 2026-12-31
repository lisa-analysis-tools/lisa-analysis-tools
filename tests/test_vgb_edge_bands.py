"""Sources in the first and the last sub-band.

The GB moves leave out the first and the last band of their grid: the f0 prior
ends at the inner edges, so these are empty guard bands. The verification
binaries have a fixed f0 and no such prior. Their grid is cut off at the limits
of the data band, so the first band can hold the lowest binaries. With the
edge bands closed for them too, no in-model step and no swap between
temperatures ever reached these binaries, at any temperature: phase,
inclination and polarisation kept their start values, and only the ridge move,
which does not use bands, still changed distance, chirp mass and the frequency
derivative ratio.

``EdgeBandFitTest`` runs a small fit with one binary in the first band, one in
the middle and one in the last band. The other tests check the band rule, its
use in the swap grid, and what a set-up says about a source that no move can
reach.
"""

import contextlib
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit.moves import gbspecialstretch
from lisatools.globalfit.moves.gbbands import closed_band_sources, open_band_range
from lisatools.globalfit.moves.gbspecialstretch import (
    GBSpecialBase,
    GBSpecialStretchMove,
    VGBSpecialStretchMove,
    _tempering_open_remainder,
)
from lisatools.globalfit.stock.erebor.vgb import VGBSetup

GRID_LOG = "lisatools.globalfit.moves.gbspecialstretch"


class BandRuleTest(unittest.TestCase):

    def test_open_range(self):
        self.assertEqual(open_band_range(13), (1, 12))
        self.assertEqual(open_band_range(13, edge_bands_open=True), (0, 13))
        self.assertEqual(open_band_range(1), (0, 1))
        self.assertEqual(open_band_range(1, edge_bands_open=True), (0, 1))

    def test_only_the_fixed_frequency_move_opens_the_edge_bands(self):
        self.assertTrue(VGBSpecialStretchMove.edge_bands_open)
        self.assertFalse(GBSpecialBase.edge_bands_open)
        self.assertFalse(GBSpecialStretchMove.edge_bands_open)

    def test_closed_sources(self):
        edges = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-3
        f0 = np.array([0.5, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]) * 1e-3
        np.testing.assert_array_equal(
            closed_band_sources(f0, edges), [True, True, False, False, True, True, True])
        np.testing.assert_array_equal(
            closed_band_sources(f0, edges, edge_bands_open=True),
            [True, False, False, False, False, False, True])


class PriorInformationTest(unittest.TestCase):
    """What the known binaries add to the information matrix of the likelihood."""

    def _information(self, dist_col=0):
        from eryn.priors import UniformDistribution

        other = SimpleNamespace(minimum=0.0, maximum=1.0)       # not uniform
        box = {0: UniformDistribution(0.0, 40.0), 1: UniformDistribution(0.0, 2.0),
               2: UniformDistribution(-5.0, 5.0), 3: other}
        move = SimpleNamespace(
            xp=np, branch_name="vgb", _dist_col=dist_col,
            gpu_priors={"vgb": SimpleNamespace(priors_in=box)})
        return GBSpecialBase._prior_information(move, 5)

    def test_inverse_variance_of_a_uniform_prior(self):
        np.testing.assert_allclose(self._information(), [0.0, 3.0, 0.12, 0.0, 0.0])

    def test_only_the_distance_is_left_out(self):
        np.testing.assert_allclose(
            self._information(dist_col=None), [12.0 / 1600.0, 3.0, 0.12, 0.0, 0.0])

    def test_only_the_known_binaries_use_it(self):
        self.assertTrue(VGBSpecialStretchMove.infomat_add_prior)
        self.assertFalse(GBSpecialBase.infomat_add_prior)
        self.assertFalse(GBSpecialStretchMove.infomat_add_prior)


class SwapGridTest(unittest.TestCase):
    """The swap units visit every open band once and open that band's residual."""

    def _bands(self, num_bands, units, edge_bands_open, start):
        nw, nt = 4, 3
        move = SimpleNamespace(
            num_bands=num_bands, ntemps=nt, nwalkers=nw, edge_bands_open=edge_bands_open,
            _permute_walkers_for_swaps=lambda: np.random.permutation(nw))
        sorter = SimpleNamespace(
            get_special_band_index=lambda t, w, b: (t * nw + w) * 10**6 + b)
        grid = GBSpecialStretchMove._tempering_swap_grid(move, sorter, start, units=units)
        band = np.asarray(grid[0])
        self.assertEqual(band.shape, (grid[4], nw, nt))
        return np.unique(band)

    def test_units_cover_the_open_bands(self):
        for edge_open in (False, True):
            for nb in (1, 4, 5, 13):
                for units in (2, 3, 9):
                    first, stop = open_band_range(nb, edge_open)
                    seen = []
                    for start in range(units):
                        bands = self._bands(nb, units, edge_open, start)
                        rem = _tempering_open_remainder(start, units, first_band=first)
                        self.assertTrue(np.all(bands % units == rem),
                                        f"nb={nb} units={units} start={start}")
                        seen.append(bands)
                    np.testing.assert_array_equal(
                        np.sort(np.concatenate(seen)), np.arange(first, stop))


class SetUpCheckTest(unittest.TestCase):
    """A source that no move can reach is reported when the run is set up."""

    def _setup(self, f0_mhz, *, min_freq=2.5e-4, max_freq=2.1e-3, band_layers=1):
        from lisatools.domains import WDMSettings

        n = len(f0_mhz)
        inst = VGBSetup.__new__(VGBSetup)
        inst.domain_settings = WDMSettings(
            Nf=720, Nt=60, dt=5.0, min_freq=min_freq, max_freq=max_freq)
        inst.Tobs = 720 * 60 * 5.0
        inst.oversample = 4
        inst.band_layers = band_layers
        inst.band_unit_stride = 2
        inst.band_edges_mode = "uniform"
        inst.sample_distance = False
        inst.fixed_params = np.column_stack([f0_mhz, np.zeros(n), np.zeros(n)])
        inst.start_freq, inst.end_freq = min_freq, max_freq
        inst.fdot_lims = [-1e-14, 1e-14]
        inst.logger = SimpleNamespace(info=lambda *a, **k: None)
        return inst

    def test_binaries_in_the_first_and_the_last_band_are_accepted(self):
        inst = self._setup([0.3117, 1.2, 2.05])
        inst.init_band_structure()
        band = np.searchsorted(inst.band_edges, [0.3117e-3, 1.2e-3, 2.05e-3], side="right") - 1
        self.assertEqual(band.tolist(), [0, 6, inst.num_sub_bands - 1])

    def test_a_binary_below_the_grid_is_an_error(self):
        # the data floor lies below the binary, the first whole layer above it
        with self.assertRaisesRegex(ValueError, r"leaf 1 \(f0 = 2\.6\d*e-04 Hz\).*MIN_FREQ"):
            self._setup([0.3117, 0.26, 1.2]).init_band_structure()

    def test_a_binary_above_the_grid_is_an_error(self):
        with self.assertRaisesRegex(ValueError, r"1 VGB source.*leaf 2.*MAX_FREQ"):
            self._setup([0.3117, 1.2, 2.0899]).init_band_structure()

    def test_the_check_uses_the_coarsened_grid(self):
        inst = self._setup([0.3117, 1.2, 2.05], band_layers=4)
        inst.init_band_structure()
        self.assertEqual(inst.num_sub_bands, 4)

    def test_frequency_domain_window_of_the_last_band(self):
        """In the FD the last band's window ends at the grid's upper edge."""
        inst = self._setup([1.2])
        inst.domain_settings = object()
        inst.band_edges = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-3
        inst.band_N_vals = np.array([64, 64, 64])
        half = 32 / inst.Tobs
        inst.fixed_params = np.array([[(4e-3 - 1.01 * half) * 1e3, 0.0, 0.0]])
        inst._check_sources_in_grid()
        inst.fixed_params = np.array([[(4e-3 - 0.99 * half) * 1e3, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "leaf 0"):
            inst._check_sources_in_grid()

    def test_galactic_binaries_in_a_closed_band_are_a_warning(self):
        from lisatools.globalfit.recipe import _warn_closed_band_sources

        edges = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-3
        with self.assertNoLogs("lisatools.globalfit.recipe", level="WARNING"):
            self.assertEqual(_warn_closed_band_sources([2.1e-3, 2.9e-3], edges), 0)
        with self.assertLogs("lisatools.globalfit.recipe", level="WARNING") as cm:
            self.assertEqual(
                _warn_closed_band_sources([1.5e-3, 1.5e-3, 2.5e-3, 3.2e-3], edges), 3)
        self.assertIn("1.500000e-03, 3.200000e-03", cm.output[0])
        self.assertIn("[2.000000e-03, 3.000000e-03]", cm.output[0])


class NeverScoredTest(unittest.TestCase):
    """A fixed source that no step reached has no <h|h>; the log says so once."""

    def _write_back(self, move, hh):
        nw, nleaves = 2, 3
        sub = SimpleNamespace(d_h=np.full((nw, nleaves), np.nan),
                              h_h=np.full((nw, nleaves), np.nan))
        state = SimpleNamespace(sub_states={"vgb": sub})
        t, w, l = (a.ravel() for a in np.meshgrid([0], [0, 1], [0, 1, 2], indexing="ij"))
        move._sorter_dh = move._sorter_hh = np.asarray(hh, dtype=float)
        GBSpecialBase._scatter_leaf_products(
            move, state, np.ones(6, dtype=bool), (t, w, l), None)

    def test_named_once(self):
        move = SimpleNamespace(branch_name="vgb", name="vgb_pe", _f0_col=None)
        with self.assertLogs(GRID_LOG, level="WARNING") as cm:
            self._write_back(move, [1, 1, np.nan, 1, 1, np.nan])
            self._write_back(move, [1, 1, np.nan, 1, 1, np.nan])
        self.assertEqual(len(cm.output), 1)
        self.assertIn("leaves [2]", cm.output[0])

    def test_silent_when_all_are_scored_or_the_branch_samples_f0(self):
        with self.assertNoLogs(GRID_LOG, level="WARNING"):
            self._write_back(SimpleNamespace(
                branch_name="vgb", name="vgb_pe", _f0_col=None), [1.0] * 6)
            self._write_back(SimpleNamespace(
                branch_name="vgb", name="gb", _f0_col=1), [np.nan] * 6)


@contextlib.contextmanager
def _small_vgb_fit(f0_mhz, dist_kpc):
    """A 2.5 day synthetic fit of known binaries on the CPU, 0.25 to 2.1 mHz.

    ``fdot_astro_ratio`` is measured as 1 / Tobs**2: over 2.5 days a likelihood
    step in it is 1e4 times wider than over nine months. The prior box is
    widened by about as much, so that the ratio of step to box is the one of a
    long run.

    The information matrix comes from the lookup table, as in the long runs.
    The other route takes a fixed step in the frequency derivative that is far
    too small for so short a fit: numerical noise then sets that entry, and
    the width of the step comes out 4e4 times too small.
    """
    import h5py

    from lisatools.globalfit.moves import Move
    from lisatools.globalfit.stock import erebor
    from lisatools.globalfit.stock.erebor.transforms import (
        McDistFdotAstroQuad, gb_amp_from_dist)

    f0 = np.asarray(f0_mhz, dtype=float) * 1e-3
    d = np.asarray(dist_kpc, dtype=float)
    n = f0.size
    mc = np.full(n, 0.4)
    _, _, fdot_gr, _ = McDistFdotAstroQuad()(d, f0, mc, np.zeros(n))
    catalogue = dict(
        Amplitude=gb_amp_from_dist(f0, mc, d), GW22FrequencySSBFrame=f0,
        GW22FrequencyDerivativeSourceFrame=fdot_gr, ChirpMassSSBFrame=mc,
        LuminosityDistance=d * 1e-3, TrueAnomaly=np.linspace(1.0, 4.0, n),
        InclinationAngle=np.linspace(1.0, 2.0, n), PolarisationAngle=np.linspace(0.6, 2.2, n),
        RightAscension=np.linspace(0.5, 5.0, n), Declination=np.linspace(-0.8, 0.8, n))
    env = dict(VGB_START_FACTOR="0", VGB_INMODEL_PROPOSAL="observable",
               VGB_INMODEL_OBSERVABLE_EIGEN="axis", SIGHET_INFOMAT_ENGINE="lookup")
    with tempfile.TemporaryDirectory() as root, \
            mock.patch.dict(os.environ, env), \
            mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0):  # memory
        os.makedirs(os.path.join(root, "catalogues"))
        path = os.path.join(root, "catalogues", "vgb_cat_mojito_lite_processed.hdf5")
        with h5py.File(path, "w") as f:
            for key, value in catalogue.items():
                f[f"Binaries/{key}"] = value
        fit = erebor.vgb_lite(data_mode="synthetic", mojito_data_path=root,
                              file_store_dir=os.path.join(root, "out") + os.sep)
        g = fit.general
        g.nf, g.nt, g.dt = 720, 60, 5.0
        g.min_freq, g.max_freq = 2.5e-4, 2.1e-3
        g.nwalkers, g.num_iterations, g.random_seed = 2, 10, 11
        fit.vgb.chirp_mass_basis = True          # the ridge move needs Mc sampled
        fit.vgb.ntemps = 2
        fit.vgb.betas = np.array([1.0, 0.8])     # close, so that most swaps are accepted
        fit.vgb.num_repeat_proposals = 10
        fit.vgb.fdot_astro_ratio_max = 6.0e4
        fit.vgb.sighet_ref_build = fit.vgb.sighet_anchor_engine = "lookup"
        fit.recipe.stages[0].moves.append(Move("vgb_ridge_gibbs", branch="vgb"))
        fit.build()
        yield fit


class EdgeBandFitTest(unittest.TestCase):
    """One binary each in the first, a middle and the last band."""

    F0_MHZ = (0.3117, 1.2, 2.05)

    @classmethod
    def setUpClass(cls):
        cls.warnings = []
        handler = logging.Handler(level=logging.WARNING)
        handler.emit = lambda record: cls.warnings.append(record.getMessage())
        logging.getLogger(GRID_LOG).addHandler(handler)
        cls.addClassCleanup(logging.getLogger(GRID_LOG).removeHandler, handler)
        with _small_vgb_fit(cls.F0_MHZ, (0.01, 0.05, 0.1)) as fit:
            info = fit.source_info["vgb"]
            cls.names = list(info.transform.input_basis)
            cls.edges = np.asarray(info.band_edges)
            rows = []
            for model, state in fit.sample(store=False):
                sub = state.sub_states["vgb"]
                rows.append(np.array(sub.branch.coords, copy=True))
            cls.chain = np.array(rows)          # (row, temperature, walker, leaf, parameter)
            cls.band_info = {k: np.array(sub.band_info[k]) for k in (
                "band_num_proposed", "band_num_accepted", "band_swaps_proposed")}
            cls.h_h = np.array(sub.h_h)
            cls.lnl_state = np.array(state.log_like).ravel()
            cls.lnl_direct = np.array(model.analysis_container_arr.likelihood()).ravel()
        cls.bands = np.searchsorted(
            cls.edges, np.array(cls.F0_MHZ) * 1e-3, side="right") - 1

    def test_the_binaries_sit_where_they_should(self):
        self.assertEqual(self.bands.tolist(), [0, 6, len(self.edges) - 2])

    def test_every_parameter_of_every_binary_moves_at_every_temperature(self):
        """Every walker starts at the catalogue values, so one new value is a move.

        The chirp mass is changed by the ridge move, in the cold chain only: it
        reaches the other temperature through a swap.
        """
        nt, nleaves = self.chain.shape[1], self.chain.shape[3]
        self.assertEqual((nt, nleaves, len(self.names)), (2, 3, 6))
        for leaf in range(nleaves):
            for t in range(nt):
                for j, name in enumerate(self.names):
                    with self.subTest(band=int(self.bands[leaf]), temperature=t, parameter=name):
                        x = self.chain[:, t, :, leaf, j]
                        self.assertGreater(np.unique(x).size, 1)

    def test_steps_and_swaps_are_proposed_in_the_edge_bands(self):
        prop = self.band_info["band_num_proposed"][self.bands]
        self.assertTrue(np.all(prop > 0))
        np.testing.assert_array_equal(prop[0], prop[1])
        np.testing.assert_array_equal(prop[2], prop[1])
        swaps = self.band_info["band_swaps_proposed"]
        self.assertTrue(np.all(swaps[self.bands] > 0))
        self.assertEqual(np.unique(swaps).size, 1)      # the same number in every band

    def test_every_binary_accepts_a_good_share_of_its_steps(self):
        """At least 30 %, in every band and at both temperatures.

        The lowest binary is faint, and its frequency derivative is measured
        to 5000 times the width of the prior box. A step with the width of the
        likelihood alone ends outside the box: 0.5 % was accepted. With the
        information of the prior in the matrix the share was 0.61 to 0.84 in
        the six cells over 12 seeds of 80 steps. It spreads like a binomial
        share, so with the 200 steps here a value below 0.3 by chance has a
        probability below 1e-15.
        """
        share = (self.band_info["band_num_accepted"] / np.maximum(
            self.band_info["band_num_proposed"], 1))[self.bands]
        self.assertGreater(share.min(), 0.3, np.array2string(share, precision=2))

    def test_the_likelihood_in_the_edge_bands_is_complete(self):
        """The change credited step by step equals the change of the residual.

        The move compares the two after its steps and after its swaps; from a
        difference of 1e-4 on it warns and starts again from the residual. A
        band window that cuts off a template, or a swap whose sources were not
        taken out of the residual first, shows up here.
        """
        self.assertEqual([w for w in self.warnings if "drift" in w], [])
        self.assertEqual([w for w in self.warnings if "never been scored" in w], [])
        self.assertTrue(np.all(np.isfinite(self.h_h)))
        self.assertGreater(np.abs(self.lnl_state).min(), 1e-3)
        np.testing.assert_allclose(self.lnl_state, self.lnl_direct, rtol=0, atol=1e-6)


class NeverScoredWarningTest(unittest.TestCase):
    """A binary that no step has reached is named, but not when another rank has its bands."""

    def warned(self, owned):
        move = SimpleNamespace(branch_name="vgb", name="vgb_pe", _f0_col=None, _owned_band_range=owned)
        move._sorter_dh = move._sorter_hh = np.array([9.0, 9.0, np.nan])
        sub = SimpleNamespace(d_h=np.full((1, 3), np.nan), h_h=np.full((1, 3), np.nan))
        rows = (np.zeros(3, int), np.zeros(3, int), np.arange(3))
        with self.assertLogs(gbspecialstretch.logger, level="WARNING") as caught:
            gbspecialstretch.logger.warning("one line, so that there is one")
            gbspecialstretch.GBSpecialBase._scatter_leaf_products(
                move, SimpleNamespace(sub_states={"vgb": sub}), np.ones(3, bool), rows, rows)
        return any("never been scored" in line for line in caught.output)

    def test_named_with_one_rank(self):
        self.assertTrue(self.warned(None))

    def test_silent_when_ranks_share_the_walker(self):
        self.assertFalse(self.warned((0, 5)))


if __name__ == "__main__":
    unittest.main()
