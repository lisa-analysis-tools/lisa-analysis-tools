"""Tests for the L2D gb block: schema, run-level checks and the build of its GB setup.

The gb block is a source block set up like ``mbh.yaml``: ``pe_move`` names the GB special move and its knobs.
The build runs on the CPU, on a one-day STFT grid of two-hour segments; the move itself needs the band
machinery of a full run and is not built here.
"""

# Pre-existing env shims (see tests/test_quintic_response.py): the installed
# scienceplots raises AttributeError at import, and eryn.utils.plot uses a bare
# ``typing`` name without importing it. Both must run before importing lisatools.
import sys as _sys

_sys.modules["scienceplots"] = None

import builtins as _builtins
import typing as _typing

_builtins.typing = _typing

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import yaml
from pydantic import ValidationError

from lisatools.globalfit.stock.l2d import load_settings
from lisatools.globalfit.stock.l2d.blocks.gb import GBBlock, gb_move_kwargs
from lisatools.globalfit.stock.l2d.io import RunConfig, load_run
from lisatools.globalfit.stock.l2d.load_settings import load_blocks, load_general_setup

from tests.test_l2d_blocks import cpu_raw
from tests.test_l2d_load_settings import FakeL1

RUN_FOLDERS = {
    name: Path(__file__).resolve().parents[1] / "mojito_input" / name
    for name in ("gb_psd_galfor_dffr", "galaxy_psd_filter_response")
}
CANDIDATES_FILE = "gb_candidates.hdf5"
MOJITO_REFERENCE_TIME_S = 97729089.327664
# * Two candidates inside the stock prior, at the catalogue's reference epoch.
CANDIDATE_COLUMNS = dict(
    Amplitude=[1.0e-22, 3.0e-23],
    GW22FrequencySSBFrame=[2.5e-3, 7.0e-3],
    GW22FrequencyDerivativeSourceFrame=[1.0e-17, -2.0e-18],
    TrueAnomaly=[1.0, 7.0],
    InclinationAngle=[0.4, 2.0],
    PolarisationAngle=[2.0, -1.0],
    RightAscension=[4.0, 0.5],
    Declination=[-0.2, 1.1],
    TimeReferenceSSBFrame=[MOJITO_REFERENCE_TIME_S, MOJITO_REFERENCE_TIME_S],
    ID=[0, 1],
)
# ? Sampling basis: ln A, f0 [mHz], fdot, phi0, cos iota, psi, alpha, sin delta.
SPREAD = [1.0e-3, 1.0e-9, 1.0e-19, 1.0e-2, 1.0e-2, 1.0e-2, 1.0e-3, 1.0e-3]
STFT_DOMAIN = {"type": "stft", "min_freq": 1e-4, "max_freq": 2.9e-2, "segment_duration": "2 h"}
# the reference run's pe_move knobs, as the run folders write them out
REFERENCE_PE_MOVE_KWARGS = dict(
    stretch_probability=0.0, num_stationary_fim_steps=1, run_swaps=True, use_prior_removal=False,
    phase_maximize=False, ranks_needed=0,
)
# the block's default: the Fisher matrix held for 50 proposals (the interval the Fisher-proposal study recommends)
DEFAULT_PE_MOVE_KWARGS = {**REFERENCE_PE_MOVE_KWARGS, "num_stationary_fim_steps": 50}


def write_candidates(path: Path) -> None:
    """A candidates file of layout version 0.2: catalogue columns at the root, the search's in a group."""
    with h5py.File(path, "w") as handle:
        for column_name, values in CANDIDATE_COLUMNS.items():
            handle.create_dataset(column_name, data=np.asarray(values))
        handle.create_dataset("Search/SignalToNoiseRatio", data=[12.0, 8.0])


def gb_raw(block_changes=None, **data_changes):
    """A CPU run with a gb block on a one-day STFT grid."""
    block = {"type": "gb", "priors": {"class": "mojitolight.GBPrior"}, **(block_changes or {})}
    raw = cpu_raw({"gb": block})
    raw["domain"] = dict(STFT_DOMAIN)
    # * A small grid of 2 h segments: the auto taper (1/min_freq = 10000 s) would not fit one, so taper 1 h of each.
    raw["window"] = {**raw.get("window", {}), "taper_duration": "1 h"}
    raw["data"] = {**raw["data"], "source_types": ["noise", "gb"], **data_changes}
    return raw


def gb_search(**changes):
    return {"search_type": "point_estimate", "search_path": CANDIDATES_FILE, "spread": SPREAD, **changes}


class _GBConfig(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        write_candidates(self.run_dir / CANDIDATES_FILE)

    def config(self, block_changes=None, burn_in=False, **data_changes) -> RunConfig:
        raw = gb_raw(block_changes, **data_changes)
        if burn_in:  # the stock recipe's stages burn-in and pe
            raw["recipe"] = {"class": "StockRecipe", "kwargs": {"burn_in_iterations": 10}}
        with warnings.catch_warnings():
            # ? A block without a search warns that its branch starts empty.
            warnings.simplefilter("ignore", UserWarning)
            return RunConfig.model_validate(raw, context={"run_dir": self.run_dir})

    def assertConfigError(self, message: str, block_changes=None, **data_changes) -> None:
        with self.assertRaises(ValidationError) as caught:
            self.config(block_changes, **data_changes)
        self.assertIn(message, str(caught.exception))


class GBSchemaTest(_GBConfig):
    def test_defaults_are_the_reference_rj_prior_move(self):
        block = self.config().blocks["gb"]
        self.assertIsInstance(block, GBBlock)
        self.assertEqual((block.nleaves, block.num_prop_repeats), (8000, 50))
        # * The reference ladder: ratio 1.2, with the hottest rung at T = 1e4.
        self.assertEqual((block.tempering.ntemps, block.tempering.ratio, block.tempering.Tmax), (None, 1.2, 1e4))
        self.assertEqual(block.waveform.class_name, "GBGPU")
        self.assertEqual(block.pe_move.class_name, "GBSpecialRJPriorMove")
        self.assertEqual(block.pe_move.kwargs, DEFAULT_PE_MOVE_KWARGS)

    def test_proposals_belong_to_the_pe_move(self):
        self.assertConfigError("takes no inner_moves", {"inner_moves": [{"class": "StretchMove", "weight": 1.0}]})

    def test_pe_move_class_and_kwargs(self):
        self.assertConfigError("is not available here", {"pe_move": {"class": "TDMBHSpecialMove"}})
        for kwargs, message in (
            ({"acs": None}, "filled in by the builder"),
            ({"stretch_probabilty": 0.5}, "does not accept"),
            ({"debug_settings": {"mem_prob": True}}, "does not accept"),
            ({"debug_settings": True}, "must be a mapping"),
        ):
            with self.subTest(kwargs=kwargs):
                self.assertConfigError(message, {"pe_move": {"class": "GBSpecialRJPriorMove", "kwargs": kwargs}})

    def test_debug_settings_mapping_becomes_the_dataclass(self):
        from lisatools.globalfit.moves.gbdebug import GBDebugSettings

        pe_move = {"class": "GBSpecialRJPriorMove", "kwargs": {"debug_settings": {"mem_probe": True}}}
        kwargs = gb_move_kwargs(self.config({"pe_move": pe_move}).blocks["gb"])
        self.assertEqual(kwargs["debug_settings"], GBDebugSettings(mem_probe=True))

    def test_stage_attributes_of_the_block_and_of_one_extra_move(self):
        from lisatools.globalfit.stock.l2d.build_recipe import (
            fixes_move_search_part, fixes_search_part, stage_move_attributes,
        )

        extra = {"class": "GBFStatRJMove", "weight": 0.1}
        fix = {"apply_settings": {"fix_search_part": True}}
        write_candidates(self.run_dir / CANDIDATES_FILE)  # seeded: an unseeded block has no moves to set
        seeded = {"search": gb_search()}
        cfg = self.config({
            **seeded,
            "stages": {"burn-in": {"attributes": {"stretch_probability": 0.5}},
                       "pe": {"attributes": {"stretch_probability": 0.0}}},
            "extra_moves": {
                "fstat": {**extra, "stages": {"burn-in": {"attributes": {"num_stationary_fim_steps": 1}}}},
                "second": {**extra, "stages": {"pe": {"attributes": fix}}},
            },
        }, burn_in=True)
        order = ["burn-in", "pe"]
        self.assertEqual(stage_move_attributes(cfg, "burn-in", order),
                         {"gb": {"stretch_probability": 0.5}, "gb.fstat": {"num_stationary_fim_steps": 1}})
        self.assertEqual(
            stage_move_attributes(cfg, "pe", order),
            {"gb": {"stretch_probability": 0.0}, "gb.fstat": {"num_stationary_fim_steps": 1}, "gb.second": fix},
        )
        self.assertFalse(fixes_search_part(cfg, "gb", "burn-in", order))
        self.assertTrue(fixes_search_part(cfg, "gb", "pe", order))
        block_level = self.config({**seeded, "stages": {"pe": {"attributes": fix}}}, burn_in=True)
        self.assertTrue(fixes_search_part(block_level, "gb", "pe", order))
        self.assertFalse(fixes_search_part(self.config(seeded, burn_in=True), "gb", "pe", order))
        # * per move: the move's own stages or the block's, not another extra move's
        self.assertFalse(fixes_move_search_part(cfg, "gb", "fstat", "pe", order))
        self.assertTrue(fixes_move_search_part(cfg, "gb", "second", "pe", order))
        self.assertFalse(fixes_move_search_part(cfg, "gb", "second", "burn-in", order))
        self.assertTrue(fixes_move_search_part(block_level, "gb", "fstat", "pe", order))

        for stages, message in (
            ({"later": {"attributes": {"a": 1}}}, "extra_moves x stages ['later'] are not recipe"),
            ({"pe": {"attributes": {"moves[last]": 1}}}, "cannot read"),
            ({"pe": {"num_prop_repeats": 3}}, "Extra inputs are not permitted"),
        ):
            with self.subTest(stages=stages), self.assertRaises(Exception) as caught:
                self.config({"extra_moves": {"x": {**extra, "stages": stages}}}, burn_in=True)
            self.assertIn(message, str(caught.exception))

    def test_extra_moves(self):
        from lisatools.globalfit.moves.gbspecialmove import GBFStatSettings

        self.assertEqual(self.config().blocks["gb"].extra_moves, {})
        fstat = {"class": "GBFStatRJMove", "weight": 0.1, "stage_weights": {"burn-in": 0.3},
                 "kwargs": {"fstat_settings": {"nsteps_1": 100}}}
        block = self.config({"extra_moves": {"fstat": fstat}}, burn_in=True).blocks["gb"]
        spec = block.extra_moves["fstat"]
        self.assertEqual((spec.class_name, spec.weight, spec.share("burn-in"), spec.share("pe")),
                         ("GBFStatRJMove", 0.1, 0.3, 0.1))
        # the mapping becomes the move's settings dataclass, its other fields at their defaults
        self.assertEqual(gb_move_kwargs(block, spec.kwargs)["fstat_settings"], GBFStatSettings(nsteps_1=100))
        # a stage without stage_weights takes weight; a share of one stage only is allowed
        block = self.config({"extra_moves": {
            "fstat": {"class": "GBFStatRJMove", "weight": 0.2},
            "second": {"class": "GBFStatRJMove", "weight": 0.0, "stage_weights": {"burn-in": 0.5}},
        }}, burn_in=True).blocks["gb"]
        self.assertEqual([spec.share("burn-in") for spec in block.extra_moves.values()], [0.2, 0.5])
        self.assertEqual([spec.share("pe") for spec in block.extra_moves.values()], [0.2, 0.0])

        def extra(**fields):
            return {"extra_moves": {"x": {"class": "GBFStatRJMove", "weight": 0.5, **fields}}}

        for changes, message in (
            ({"extra_moves": {"x": {"class": "GBFStatRJMove"}}}, "Field required"),
            (extra(weight=1.0), "less than 1"),
            (extra(weight=-0.1), "greater than or equal to 0"),
            (extra(stage_weights={"pe": 1.0}), "less than 1"),
            (extra(weight=0.0), "would never run"),
            (extra(weight=0.0, stage_weights={"pe": 0.0}), "would never run"),
            ({"extra_moves": {"a": {"class": "GBFStatRJMove", "weight": 0.6},
                              "b": {"class": "GBFStatRJMove", "weight": 0.4}}}, "of a stage without stage_weights"),
            ({"extra_moves": {"a": {"class": "GBFStatRJMove", "weight": 0.1, "stage_weights": {"pe": 0.5}},
                              "b": {"class": "GBFStatRJMove", "weight": 0.1, "stage_weights": {"pe": 0.5}}}},
             "of stage 'pe'"),
            # a stage_weights key must be a recipe stage
            (extra(stage_weights={"burn-in": 0.2}), "extra_moves x stage_weights ['burn-in'] are not recipe"),
            ({"extra_moves": {"pe": {"class": "GBFStatRJMove", "weight": 0.5}}}, "the name pe"),
            ({"extra_moves": {"x": {"class": "GBSpecialRJPriorMove", "weight": 0.5}}}, "is not one of"),
            (extra(seed=1), "Extra inputs are not permitted"),
            (extra(kwargs={"acs": None}), "filled in by the builder"),
            (extra(kwargs={"fstat_search": {}}), "does not accept"),
            (extra(kwargs={"fstat_settings": {"nsteps": 10}}), "GBFStatSettings does not accept"),
            (extra(kwargs={"fstat_settings": True}), "must be a mapping"),
            # * the settings' own value rules, at load (GBFStatSettings.__post_init__ through gb_move_kwargs)
            (extra(kwargs={"fstat_settings": {"search_interval": 0}}), "search_interval must be a positive integer"),
            (extra(kwargs={"fstat_settings": {"search_interval": 1.5}}), "search_interval must be a positive integer"),
            (extra(kwargs={"fstat_settings": {"save_search_records": "fulll"}}), "save_search_records must be one of"),
            (extra(kwargs={"fstat_settings": {"shutoff_low_frequency_threshold": 1e-2}}), "must lie below"),
            (extra(kwargs={"debug_settings": True}), "must be a mapping"),
            ({**extra(), "stft": {"response": "tdi_on_the_fly"}}, "stft response dffr only"),
        ):
            with self.subTest(changes=changes):
                self.assertConfigError(message, changes)

    def test_extra_move_takes_the_pe_move_knobs_under_its_own(self):
        kwargs = {"stretch_probability": 0.25, "debug_settings": {"mem_probe": True}}
        block = self.config({"extra_moves": {"fstat": {"class": "GBFStatRJMove", "weight": 0.5,
                                                       "kwargs": kwargs}}}).blocks["gb"]
        kwargs = gb_move_kwargs(block, {**block.pe_move.kwargs, **block.extra_moves["fstat"].kwargs})
        self.assertEqual(kwargs["stretch_probability"], 0.25)
        self.assertEqual(kwargs["num_stationary_fim_steps"], DEFAULT_PE_MOVE_KWARGS["num_stationary_fim_steps"])
        self.assertEqual(kwargs["debug_settings"].mem_probe, True)

    def test_waveform_and_stft_knobs(self):
        block = self.config(
            {"waveform": {"class": "GBGPU", "runtime_kwargs": {"oversample": 2}}, "stft": {"n_side_bins": 12}}
        ).blocks["gb"]
        self.assertEqual((block.waveform.runtime_kwargs, block.stft), ({"oversample": 2}, {"n_side_bins": 12}))
        for block_changes, message in (
            ({"waveform": {"class": "GBGPU", "kwargs": {"t0": 0.0}}}, "fills GBGPU's constructor arguments"),
            ({"waveform": {"class": "GBGPU", "runtime_kwargs": {"dt": 5.0}}}, "filled in by the builder"),
            ({"stft": {"side_bins": 12}}, "does not accept"),
            ({"stft": {"band_alpha": 0.1}}, "filled in by the builder"),
        ):
            with self.subTest(block_changes=block_changes):
                self.assertConfigError(message, block_changes)

    def test_search(self):
        search = self.config(
            {"search": gb_search(max_resample_tries=2000, kwargs={"evolve_to_data_start": False})}
        ).blocks["gb"].search
        self.assertEqual((search.max_resample_tries, search.kwargs), (2000, {"evolve_to_data_start": False}))
        self.assertEqual(search.search_path, self.run_dir / CANDIDATES_FILE)
        for search_spec, message in (
            # * the injection catalogue holds the GB population as one entry of arrays: GBs seed from a candidates file
            ({"search_type": "catalog", "spread": SPREAD}, "is not available for the 'gb' block"),
            ({"search_type": "point_estimate", "spread": SPREAD}, "search_path"),
            ({"search_type": "prior"}, "is not available for the 'gb' block"),
            (gb_search(kwargs={"evolve_to_data_star": False}), "does not accept"),
            (gb_search(kwargs={"spread": 1.0}), "are search fields"),
        ):
            with self.subTest(search=search_spec):
                self.assertConfigError(message, {"search": search_spec})

    def test_the_data_holds_the_galaxy(self):
        self.assertConfigError("needs 'gb' in data.source_types", source_types=["noise"])

    def test_fstat_move_needs_an_stft_domain(self):
        raw = gb_raw({"extra_moves": {"fstat": {"class": "GBFStatRJMove", "weight": 0.1}}})
        raw["domain"] = {"type": "fd", "min_freq": 1e-4, "max_freq": 2.9e-2}
        with self.assertRaises(ValidationError) as caught, warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            RunConfig.model_validate(raw, context={"run_dir": self.run_dir})
        self.assertIn("runs on an stft domain only, not fd", str(caught.exception))

    def test_stages_are_rejected_at_load(self):
        # * The GB moves have no apply_settings: per-stage settings would crash at recipe setup, after the bands.
        self.assertConfigError(
            "extra_moves.<name>.stage_weights", {"stages": {"pe": {"num_prop_repeats": 10}}}
        )

    def test_direct_betas_span_every_temperature(self):
        from lisatools.globalfit.stock.l2d.blocks.base import make_betas

        ntemps = self.config().sampler.ntemps
        betas = list(0.4 ** np.arange(ntemps))
        # * Given in the YAML, the ladder replaces the block's default (Tmax 1e4) and reaches make_betas as is.
        tempering = self.config({"tempering": {"betas": betas}}).blocks["gb"].tempering
        np.testing.assert_array_equal(make_betas(tempering, ntemps), betas)
        self.assertConfigError("must equal sampler.ntemps", {"tempering": {"betas": betas[:-1]}})

    def test_tmax_must_stay_above_the_second_hottest_rung(self):
        ntemps = self.config().sampler.ntemps
        second_hottest = 1.2 ** (ntemps - 2)
        self.assertConfigError(
            "above the second-hottest rung's temperature", {"tempering": {"ratio": 1.2, "Tmax": second_hottest}}
        )


class SubtractGBBranchesTest(_GBConfig):
    """``build_recipe.subtract_gb_branches``: the subtraction of the state's GB sources outside a run."""

    def calls(self, cfg):
        from lisatools.globalfit import recipe
        from lisatools.globalfit.stock.l2d import build_recipe

        made = []

        def setup(curr, acs, waveform_class=None):
            made.append(("waveform", curr, acs, waveform_class.__name__))
            return "the waveform"

        def subtract(curr, acs, state, gb, gb_prior=None):
            made.append(("subtract", curr, acs, state, gb, gb_prior))

        with mock.patch.object(recipe, "setup_gb_waveform", setup), mock.patch.object(
            recipe, "subtract_gb_state_sources", subtract
        ):
            build_recipe.subtract_gb_branches(cfg, "curr", "acs", "state")
        return made

    def test_a_seeded_block_is_subtracted_with_its_own_waveform_and_no_prior_check(self):
        self.assertEqual(
            self.calls(self.config({"search": gb_search()})),
            [("waveform", "curr", "acs", "GBGPU"), ("subtract", "curr", "acs", "state", "the waveform", None)],
        )

    def test_an_unseeded_block_has_no_source_to_subtract(self):
        self.assertEqual(self.calls(self.config()), [])


class GBBuildTest(_GBConfig):
    """A real CPU GeneralSetup on the STFT grid (only the mojito file I/O is faked) and the gb block's build."""

    def build(self, block_changes):
        cfg = self.config(block_changes)
        with mock.patch.dict(load_settings.LOADERS, {"mojito_l1": FakeL1}):
            general = load_general_setup(cfg)
        return cfg, load_blocks(cfg, general)["gb"]

    def test_setup_takes_the_block(self):
        from gbgpu.gbgpu import GBGPU

        from lisatools.globalfit.searches import GBSearchInterface
        from lisatools.globalfit.stock.erebor import GBSetup

        _, build = self.build({
            "num_prop_repeats": 30,
            "waveform": {"class": "GBGPU", "runtime_kwargs": {"oversample": 2}},
            "stft": {"n_side_bins": 12},
            "pe_move": {"class": "GBSpecialRJPriorMove", "kwargs": {"stretch_probability": 0.25}},
            "search": gb_search(max_resample_tries=2000, kwargs={"evolve_to_data_start": False}),
        })
        setup = build.setup
        self.assertIsInstance(setup, GBSetup)
        self.assertIs(build.waveform_class, GBGPU)
        self.assertEqual((setup.nleaves_max, setup.nleaves_min), (8000, 0))
        self.assertEqual((setup.waveform.oversample, setup.stft.n_side_bins), (2, 12))
        # * The moves group records the pe_move knobs it has fields for.
        self.assertEqual((setup.moves.num_repeat_proposals, setup.moves.stretch_probability), (30, 0.25))
        self.assertEqual(build.metadata.source_type, "gb")

        interface = setup.search_interface
        self.assertIsInstance(interface, GBSearchInterface)
        self.assertEqual((interface.evolve_to_data_start, interface.max_resample_tries), (False, 2000))
        self.assertEqual(interface.search_path, str(self.run_dir / CANDIDATES_FILE))
        # * The block seeds at the four copies of the phases unless its search kwargs turn it off.
        self.assertTrue(interface.seed_phase_copies)
        _, build_off = self.build({"search": gb_search(kwargs={"seed_phase_copies": False})})
        self.assertFalse(build_off.setup.search_interface.seed_phase_copies)
        # * The candidates reach the sampling basis inside the setup's prior over the proposed bands.
        seed = interface.read_samples_from_file(curr=None)  # the candidates file: one point per source
        self.assertEqual(seed.shape, (2, 1, 8))
        self.assertTrue(np.isfinite(setup.priors["gb"].logpdf(seed[:, 0])).all())

    def test_time_nodes_reach_the_stft_computation(self):
        # * The stft block's time-node keys reach the arguments of STFTGBComputations; off unless given.
        _, build = self.build({"stft": {"time_node_degree": "auto", "time_node_panel_days": 128.0},
                               "search": gb_search()})
        arguments = build.setup.stft.computation_kwargs
        self.assertEqual((arguments["time_node_degree"], arguments["time_node_panel_days"]), ("auto", 128.0))
        _, build_off = self.build({"search": gb_search()})
        self.assertIsNone(build_off.setup.stft.computation_kwargs["time_node_degree"])

    def test_t_ref_reaches_the_stft_computation_and_the_metadata(self):
        # * The epoch of the sampled parameters: the mojito reference time unless the block's t_ref sets another.
        from lisatools.globalfit import recipe

        for runtime_kwargs, expected_t_ref in (({}, MOJITO_REFERENCE_TIME_S), ({"t_ref": 9.8e7}, 9.8e7)):
            with self.subTest(runtime_kwargs=runtime_kwargs):
                cfg = self.config({
                    "waveform": {"class": "GBGPU", "runtime_kwargs": runtime_kwargs}, "search": gb_search(),
                })
                with mock.patch.dict(load_settings.LOADERS, {"mojito_l1": FakeL1}):
                    general = load_general_setup(cfg)
                build = load_blocks(cfg, general)["gb"]
                self.assertEqual(build.setup.waveform.t_ref, expected_t_ref)
                # * t_0 and GBGPU's own t0 stay the data start.
                self.assertEqual((build.metadata.t_0, build.metadata.t_init), (general.data_t0, expected_t_ref))
                self.assertEqual(build.setup.waveform.initialize_kwargs["t0"], general.data_t0)

                general_info = mock.Mock(wraps=general, gpus=None, force_backend="cpu",
                                         domain_settings=general.domain_settings, window_alpha=general.window_alpha)
                curr = mock.Mock(source_info={"gb": build.setup}, general_info=general_info)
                container = mock.Mock(domain_group_kwargs={"tdi_type": "XYZ"}, cpp_splits=[None])
                with mock.patch("gbgpu.gbcomps.STFTGBComputations") as computation:
                    recipe.setup_gb_waveform(curr, container, waveform_class=mock.Mock())
                self.assertEqual(computation.call_args.kwargs["t_ref"], expected_t_ref)

    def test_ladder(self):
        cfg, build = self.build({"search": gb_search()})
        ntemps = cfg.sampler.ntemps
        # * Without tempering: the setup's reference ladder, ratio 1.2 with the hottest rung at 1e-4.
        reference_betas = 1.0 / 1.2 ** np.arange(ntemps)
        reference_betas[-1] = 1.0e-4
        np.testing.assert_allclose(build.setup.betas, reference_betas, rtol=1e-12)

        _, build = self.build({"search": gb_search(), "tempering": {"ratio": 1.5}})
        np.testing.assert_allclose(build.setup.betas, 1.0 / 1.5 ** np.arange(ntemps), rtol=1e-12)

        # * Tmax replaces only the hottest rung.
        _, build = self.build({"search": gb_search(), "tempering": {"ratio": 1.2, "Tmax": 10.0}})
        np.testing.assert_allclose(build.setup.betas[:-1], 1.0 / 1.2 ** np.arange(ntemps - 1), rtol=1e-12)
        self.assertEqual(build.setup.betas[-1], 0.1)

        # * The ladder as given (replacing the block's default Tmax); the bands span every temperature.
        betas = list(0.4 ** np.arange(ntemps))
        _, build = self.build({"search": gb_search(), "tempering": {"betas": betas}})
        np.testing.assert_array_equal(build.setup.betas, betas)


class GBRunFolderTest(_GBConfig):
    """The gb run folders load as written, in CPU copies with the test's own candidates file."""

    def load(self, name: str) -> RunConfig:
        from tests.test_l2d_ports import on_cpu

        run = on_cpu(RUN_FOLDERS[name], self.run_dir)
        gb_yaml = run / "blocks" / "gb.yaml"
        raw = yaml.safe_load(gb_yaml.read_text())
        raw["search"]["search_path"] = str(self.run_dir / CANDIDATES_FILE)
        gb_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
        return load_run(run)

    def test_filter_response_folder_loads_as_written(self):
        from lisatools.globalfit.stock.l2d.blocks.base import make_betas

        cfg = self.load("galaxy_psd_filter_response")
        self.assertEqual(sorted(cfg.blocks), ["galfor", "gb", "psd"])
        self.assertEqual(cfg.domain.max_freq, 0.09999)
        self.assertEqual(
            load_settings._preprocess_kwargs(cfg)["upstream_aafilter_kwargs"],
            dict(attenuation=186.2, freq1=0.09432, freq2=0.20585, fs=4.0),
        )
        # * The gb ladder ends at T = 10; psd keeps the reference ladder of the Quentin run (Tmax 1e6).
        gb_betas = make_betas(cfg.blocks["gb"].tempering, cfg.sampler.ntemps)
        self.assertEqual(len(gb_betas), 12)
        np.testing.assert_allclose(gb_betas[-1], 0.1, rtol=1e-12)
        self.assertIsNone(cfg.blocks["psd"].tempering)

    def test_run_folder_loads_as_written(self):
        cfg = self.load("gb_psd_galfor_dffr")
        self.assertEqual(sorted(cfg.blocks), ["galfor", "gb", "psd"])
        self.assertEqual((cfg.domain.type, cfg.domain.segment_duration), ("stft", 86400.0))
        gb_block = cfg.blocks["gb"]
        self.assertEqual(gb_block.pe_move.kwargs, REFERENCE_PE_MOVE_KWARGS)
        self.assertEqual(
            (gb_block.search.max_resample_tries, gb_block.search.kwargs), (2000, {"evolve_to_data_start": False})
        )
        self.assertIsNone(cfg.blocks["galfor"].search)  # the psd search fits it


if __name__ == "__main__":
    unittest.main()
