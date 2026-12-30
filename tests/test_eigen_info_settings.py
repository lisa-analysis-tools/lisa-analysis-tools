"""How the information matrix of a proposal is built is a setting, for every branch.

One refresh setting with one meaning and one default; the method as a field that resolves
explicit > environment > default; and the same for the three switches of the galactic-binary
proposal, whose method GBGPU reads from the environment.
"""

import os
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

from lisatools.globalfit.moves import gb_chol_cache as cc
from lisatools.globalfit.moves import gbspecialstretch as gb_moves
from lisatools.globalfit.moves.addremovemove import ResidualAddOneRemoveOneMove
from lisatools.globalfit.moves.eigen_refresh import eigen_info_route
from lisatools.globalfit.moves.psdmove import PSDMove
from lisatools.globalfit.stock.erebor import gb as erebor_gb
from lisatools.globalfit.stock.erebor.emri import EMRISettings
from lisatools.globalfit.stock.erebor.mbh import MBHSettings
from lisatools.globalfit.stock.erebor.noise import GalForSettings, PSDSettings
from lisatools.globalfit.stock.erebor.sobbh import SOBBHSettings
from lisatools.globalfit.stock.erebor.stochastic import SGWBSettings
from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoFgGBSettings

BRANCHES = {"mbh": MBHSettings, "emri": EMRISettings, "sobbh": SOBBHSettings,
            "psd": PSDSettings, "galfor": GalForSettings, "sgwb": SGWBSettings}
METHODS = {"mbh": "gram", "emri": "gram", "sobbh": "gram",
           "psd": "expected", "galfor": "expected", "sgwb": "ll"}


def _env(**values):
    """The environment with exactly ``values`` among the knobs of this file."""
    names = [f"{b.upper()}_EIGEN_{k}" for b in BRANCHES for k in ("INFO", "REFRESH")]
    names += ["SIGHET_INFOMAT_ENGINE", "GB_INFOMAT_PER_BLOCK", "GB_CHOL_CACHE"]
    clean = {k: v for k, v in os.environ.items() if k not in names}
    return mock.patch.dict(os.environ, {**clean, **values}, clear=True)


class EigenSettingsTest(unittest.TestCase):
    def test_one_refresh_default_for_every_branch(self):
        with _env():
            for name, cls in BRANCHES.items():
                self.assertEqual(cls().eigen_refresh_every, 10, name)

    def test_the_method_is_a_field(self):
        with _env():
            self.assertEqual({name: cls().eigen_info for name, cls in BRANCHES.items()}, METHODS)

    def test_explicit_beats_environment_beats_default(self):
        for name, cls in BRANCHES.items():
            knob = f"{name.upper()}_EIGEN_INFO"
            other = "expected" if METHODS[name] == "ll" else "ll"
            with _env(**{knob: other}):
                self.assertEqual(cls().eigen_info, other, name)
                self.assertEqual(cls(eigen_info="gram").eigen_info, "gram", name)

    def test_the_old_spelling_works_and_a_typo_does_not(self):
        with _env(PSD_EIGEN_INFO="fisher"), self.assertWarns(DeprecationWarning):
            self.assertEqual(PSDSettings().eigen_info, "expected")
        with _env(MBH_EIGEN_INFO="grma"), self.assertRaisesRegex(ValueError, "grma"):
            MBHSettings()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(eigen_info_route("Expected"), "expected")


class MoveResolutionTest(unittest.TestCase):
    """The setting beats the environment; a move built by hand without either uses "ll"."""

    def test_source_moves(self):
        move = SimpleNamespace(branch_name="mbh", eigen_info=None, eigen_refresh_every=None)
        info = lambda: ResidualAddOneRemoveOneMove._eigen_info(move)
        every = lambda: ResidualAddOneRemoveOneMove._eigen_refresh_cadence(move)
        with _env():
            self.assertEqual((info(), every()), ("ll", 10))
        with _env(MBH_EIGEN_INFO="gram", MBH_EIGEN_REFRESH="3"):
            self.assertEqual((info(), every()), ("gram", 3))
            move.eigen_info, move.eigen_refresh_every = "ll", 5
            self.assertEqual((info(), every()), ("ll", 5))

    def test_noise_move(self):
        move = SimpleNamespace(eigen_info=None)
        info = lambda branch: PSDMove._eigen_info(move, branch)
        with _env():
            self.assertEqual(info("psd"), "ll")
        with _env(PSD_EIGEN_INFO="expected"):
            self.assertEqual((info("psd"), info("galfor")), ("expected", "ll"))
            # the builder hands over one method per sampled branch
            move.eigen_info = {"psd": "ll", "galfor": "expected"}
            self.assertEqual((info("psd"), info("galfor")), ("ll", "expected"))


class GalacticBinarySettingsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, cc, "_INFOMAT_ENGINE_FAILED", cc._INFOMAT_ENGINE_FAILED)
        cc._INFOMAT_ENGINE_FAILED = False

    def test_fields_resolve_from_the_old_knobs(self):
        with _env(SIGHET_INFOMAT_ENGINE="lookup", GB_INFOMAT_PER_BLOCK="1", GB_CHOL_CACHE="1"):
            s = GBNoFgGBSettings()
            self.assertEqual((s.sighet_infomat_engine, s.infomat_per_block, s.chol_cache),
                             ("lookup", True, True))
            s = GBNoFgGBSettings(sighet_infomat_engine="default", infomat_per_block=False,
                                 chol_cache=False)
            self.assertEqual((s.sighet_infomat_engine, s.infomat_per_block, s.chol_cache),
                             ("default", False, False))

    def test_the_lookup_method_needs_the_lookup_reference(self):
        ask = lambda **kw: erebor_gb.sighet_infomat_engine(SimpleNamespace(**kw))
        self.assertEqual(ask(), "default")
        self.assertEqual(ask(sighet_infomat_engine="lookup", sighet_ref_build="lookup"), "lookup")
        with self.assertRaisesRegex(ValueError, "SIGHET_REF_BUILD=lookup"):
            ask(sighet_infomat_engine="lookup", sighet_ref_build="fd")
        with self.assertRaisesRegex(ValueError, "'default' or 'lookup'"):
            ask(sighet_infomat_engine="grma")

    def test_the_method_is_shown_to_gbgpu_for_one_call(self):
        key = "SIGHET_INFOMAT_ENGINE"
        comp = SimpleNamespace(infomat_engine="lookup")
        with _env():
            with cc.infomat_engine_env(comp):
                self.assertEqual(os.environ[key], "lookup")
            self.assertNotIn(key, os.environ)
            with self.assertRaises(RuntimeError), cc.infomat_engine_env(comp):
                raise RuntimeError
            self.assertNotIn(key, os.environ)
        with _env(**{key: "lookup"}):
            with cc.infomat_engine_env(SimpleNamespace(infomat_engine="default")):
                self.assertEqual(os.environ[key], "default")     # the setting wins
            self.assertEqual(os.environ[key], "lookup")
            with cc.infomat_engine_env(SimpleNamespace()):       # a comp built by hand
                self.assertEqual(os.environ[key], "lookup")

    def test_a_failed_cache_switches_the_method_off_for_good(self):
        move = SimpleNamespace(name="gb", gb_wdm_comp=SimpleNamespace(infomat_engine="lookup"))
        cache = cc._CholCache(("gb", "off", False))
        with _env(), self.assertLogs(cc.logger, "WARNING") as log:
            cache._fail(move, "take", RuntimeError("x"))
            self.assertIn("unset SIGHET_INFOMAT_ENGINE='lookup'", "\n".join(log.output))
            with cc.infomat_engine_env(move.gb_wdm_comp):
                self.assertEqual(os.environ["SIGHET_INFOMAT_ENGINE"], "default")

    def test_the_cache_switch_of_the_move_beats_the_environment(self):
        for env, setting, want in (("1", None, True), ("0", None, False), ("1", False, False),
                                   ("0", True, True)):
            with _env(GB_CHOL_CACHE=env):
                self.assertIs(cc.chol_cache_enabled(SimpleNamespace(chol_cache=setting)), want)

    def test_every_gb_move_class_takes_the_settings(self):
        self.assertIsNone(gb_moves.GBSpecialBase.infomat_per_block)
        self.assertIsNone(gb_moves.GBSpecialBase.chol_cache)
        self.assertIs(gb_moves.VGBSpecialStretchMove.infomat_per_block, True)


if __name__ == "__main__":
    unittest.main()
