"""full_pe declares its moves' in-model repeat counts, per branch, on entry.

User ruling 2026-10-02: "let's export in-model repeats of 25 for all sources
except emris for right now for PE. This includes VGBs and GBs." The built
moves are shared with the search stages, so this is a per-STAGE declaration
applied by the PE step on entry, not a process-global knob: sobbh / mbh keep
their search-stage counts until full_pe starts, emri and the noise moves are
never touched, and a move of a listed branch that carries neither repeat
attribute is reported rather than silently skipped.

The noise moves are checked with the real class, as ``build_noise_moves``
makes it: it has ``sampled_branches`` and no ``branch_name``, and a stand-in
with a ``branch_name`` once hid that the declaration never reached it.
"""

import contextlib
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                    "scripts", "fstat_proposal"))


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _clear_peak_floor_override():
    """The PE step's entry sets a PROCESS-GLOBAL F-stat peak floor; clear it so
    later test modules (the per-walker floor tests expect SNR 8) are not fed 6.25."""
    from lisatools.sampling.fstat_proposal import set_peak_min_F_override

    set_peak_min_F_override(None)


def _tree():
    """A PE move tree: one move per family, with each family's own attribute."""
    sobbh = SimpleNamespace(name="sobbh_pe", branch_name="sobbh", num_repeats=10)
    mbh = SimpleNamespace(name="mbh_pe", branch_name="mbh", num_repeats=2)
    emri = SimpleNamespace(name="emri_pe", branch_name="emri", num_repeats=2)
    gb = SimpleNamespace(name="rj_fstat_pe", branch_name="gb", num_repeat_proposals=25,
                         opt_snr_rej_samp_limit=5.0)
    vgb = SimpleNamespace(name="vgb_pe", branch_name="vgb", num_repeat_proposals=1,
                          opt_snr_rej_samp_limit=0.0)
    # a noise move names its branches in ``sampled_branches`` (see RealNoiseMoveTest)
    psd = SimpleNamespace(name="psd_pe", sampled_branches=["psd"], num_repeats=10)
    combine = SimpleNamespace(moves=[psd, sobbh, mbh, emri, gb, vgb])
    return [combine], dict(sobbh=sobbh, mbh=mbh, emri=emri, gb=gb, vgb=vgb, psd=psd)


class ApplyInModelRepeatsTest(unittest.TestCase):

    def test_sets_each_familys_attribute_for_listed_branches_only(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        tree, m = _tree()
        # psd (a PSDMove-style num_repeats) included when listed, left when not
        changed = apply_inmodel_repeats(tree, {"psd": 25})
        self.assertEqual((m["psd"].num_repeats, changed), (25, {"psd_pe": (10, 25)}))
        m["psd"].num_repeats = 10
        changed = apply_inmodel_repeats(tree, {"gb": 25, "vgb": 25, "sobbh": 25, "mbh": 25})
        self.assertEqual(m["sobbh"].num_repeats, 25)
        self.assertEqual(m["mbh"].num_repeats, 25)
        self.assertEqual(m["vgb"].num_repeat_proposals, 25)
        self.assertEqual(m["gb"].num_repeat_proposals, 25)        # already 25: unchanged
        self.assertEqual(m["emri"].num_repeats, 2)                 # not listed
        self.assertEqual(m["psd"].num_repeats, 10)                 # not listed
        self.assertEqual(changed, {"sobbh_pe": (10, 25), "mbh_pe": (2, 25), "vgb_pe": (1, 25)})
        # idempotent
        self.assertEqual(apply_inmodel_repeats(tree, {"gb": 25, "vgb": 25, "sobbh": 25, "mbh": 25}), {})

    def test_gb_rj_moves_get_newborn_and_survivor_budgets_too(self):
        """User ruling 2026-10-04: "make all the pe repeats 25 (for both
        newborns and survivors)". The RJ band move polishes from its
        per-class budgets, not num_repeat_proposals; the 6mo replica_pe ran
        them at 100 / 50 while the declaration reported nothing."""
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        rj = SimpleNamespace(name="rj_prior_pe", branch_name="gb",
                             num_repeat_proposals=25, inmodel_repeats_newborn=100,
                             inmodel_repeats_survivor=50)
        sob = SimpleNamespace(name="sobbh_pe", branch_name="sobbh", num_repeats=25)
        tree = [SimpleNamespace(moves=[rj, sob])]
        changed = apply_inmodel_repeats(tree, {"gb": 25, "sobbh": 25})
        self.assertEqual((rj.num_repeat_proposals, rj.inmodel_repeats_newborn,
                          rj.inmodel_repeats_survivor), (25, 25, 25))
        self.assertEqual(changed, {"rj_prior_pe.newborn": (100, 25),
                                   "rj_prior_pe.survivor": (50, 25)})
        self.assertEqual(apply_inmodel_repeats(tree, {"gb": 25, "sobbh": 25}), {})

    def test_the_per_class_budgets_ride_to_the_compute_ranks(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            GB_RANK_LIVE_ATTRS, gb_rank_live_attrs)

        self.assertIn("inmodel_repeats_newborn", GB_RANK_LIVE_ATTRS)
        self.assertIn("inmodel_repeats_survivor", GB_RANK_LIVE_ATTRS)
        mv = SimpleNamespace(name="rj_fstat_pe", inmodel_repeats_newborn=25,
                             inmodel_repeats_survivor=25, num_repeat_proposals=25)
        got = gb_rank_live_attrs(mv)
        self.assertEqual((got["inmodel_repeats_newborn"],
                          got["inmodel_repeats_survivor"]), (25, 25))

    def test_a_listed_move_without_a_repeat_attribute_is_reported_not_skipped_silently(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        odd = SimpleNamespace(name="odd_pe", branch_name="sobbh")
        with self.assertLogs("lisatools.globalfit.recipe", level="WARNING") as cm:
            changed = apply_inmodel_repeats([SimpleNamespace(moves=[odd])], {"sobbh": 25})
        self.assertEqual(changed, {})
        self.assertTrue(any("odd_pe" in line for line in cm.output))

    def test_refuses_a_zero_or_negative_count(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        tree, _ = _tree()
        with self.assertRaises(ValueError):
            apply_inmodel_repeats(tree, {"gb": 0})


class _FakeACS:
    """The few attributes ``PSDMove.__init__`` reads of the containers."""

    gpus = None
    xp = np

    def __init__(self, nwalkers):
        self._acs = [SimpleNamespace(sens_mat=None) for _ in range(nwalkers)]
        self.linear_data_arr = [np.zeros(8, dtype=complex)]
        self.linear_psd_arr = [np.ones(8)]

    def __len__(self):
        return len(self._acs)

    def __getitem__(self, i):
        return self._acs[i]


def _noise_pe_move(*branches, num_repeats=10):
    """The estimation move ``build_noise_moves`` makes for ``branches``."""
    from eryn.prior import ProbDistContainer, uniform_dist

    from lisatools.globalfit.recipe import build_noise_moves

    ndims = {"psd": 2, "galfor": 5}
    curr = SimpleNamespace(
        general_info=SimpleNamespace(
            nwalkers=4, ntemps=3, gpus=None, sensitivity_backend=None),
        source_info={b: SimpleNamespace(betas=np.array([1.0, 0.5, 0.1]), ntemps=3,
                                        transform=None, num_prop_repeats=num_repeats)
                     for b in ndims})
    priors = {b: ProbDistContainer({i: uniform_dist(0.0, 1.0) for i in range(n)})
              for b, n in ndims.items()}
    _, pe = build_noise_moves(SimpleNamespace(ndims=ndims), curr, _FakeACS(4), priors,
                              sampled_branches=list(branches))
    return pe


class RealNoiseMoveTest(unittest.TestCase):
    """The declaration reaches the noise moves the stock fit builds."""

    PRODUCTION = {b: 25 for b in ("gb", "vgb", "sobbh", "mbh", "emri", "psd", "galfor")}
    LOG = "lisatools.globalfit.recipe"

    def tearDown(self):
        _clear_peak_floor_override()

    def test_both_noise_moves_get_the_declared_count(self):
        from lisatools.globalfit.recipe import PERecipeStep

        tree, m = _tree()
        psd, galfor = _noise_pe_move("psd"), _noise_pe_move("galfor")
        self.assertFalse(hasattr(psd, "branch_name"))
        self.assertEqual((psd.num_repeats, galfor.num_repeats), (10, 10))
        tree[0].moves = [psd, galfor] + [x for k, x in m.items() if k != "psd"]
        step = PERecipeStep(moves=tree, stage_name="full_pe", pe_repeats=self.PRODUCTION)
        self.assertEqual((psd.num_repeats, galfor.num_repeats), (10, 10))   # not before entry
        with self.assertLogs(self.LOG, level="INFO") as cm:
            step.note_recipe_step(7)
        self.assertEqual((psd.num_repeats, galfor.num_repeats), (25, 25))
        text = "\n".join(cm.output)
        self.assertIn("psd pe move 10 -> 25", text)
        self.assertIn("galfor pe move 10 -> 25", text)
        self.assertFalse([r for r in cm.records if r.levelname == "WARNING"], text)

    def test_only_the_listed_noise_branch_changes(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        psd, galfor = _noise_pe_move("psd"), _noise_pe_move("galfor")
        changed = apply_inmodel_repeats([SimpleNamespace(moves=[psd, galfor])], {"galfor": 25})
        self.assertEqual((psd.num_repeats, galfor.num_repeats), (10, 25))
        self.assertEqual(changed, {"galfor pe move": (10, 25)})

    def test_the_count_is_used_by_the_body_on_every_compute_rank(self):
        """The step runs on the head only; a rank's own move object still has
        the built count and must follow the head's for the propose it serves."""
        from lisatools.globalfit.moves import walkerfanout as WF
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        head, rank = _noise_pe_move("psd"), _noise_pe_move("psd")
        apply_inmodel_repeats([head], {"psd": 25})
        live = head.fanout_live_payload()
        self.assertEqual(live, {"num_repeats": 25})
        seen = []
        rank.fanout_branches = ()
        rank._begin_propose = lambda model, state, resolve_inner=True: SimpleNamespace(
            tmp_state=state, tmp_model=model, tm=None)
        rank.run_move_for_loop = lambda model, state, n: (seen.append(n) or state, None)
        rank._finish_propose = lambda state, ctx, tmp, accepted: (
            state, np.zeros((1, 1), dtype=bool))
        payload = {"state": SimpleNamespace(sub_states={}),
                   "extra": {**head.fanout_payload_extra(), "_live_attrs": live}}
        rank.gf_serve(WF.PROPOSE_OP, payload, {"seq": 1}, None)
        self.assertEqual(seen, [25])
        self.assertEqual(rank.num_repeats, 10)               # its own value is restored

    def test_a_joint_move_with_one_count_for_its_branches(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        joint = _noise_pe_move("psd", "galfor")
        self.assertEqual(apply_inmodel_repeats([joint], {"psd": 25, "galfor": 25}),
                         {"psd+galfor pe move": (10, 25)})
        self.assertEqual(joint.num_repeats, 25)

    def test_a_joint_move_with_different_counts_is_refused_at_set_up(self):
        from lisatools.globalfit.recipe import PERecipeStep, apply_inmodel_repeats

        joint, (sobbh,) = _noise_pe_move("psd", "galfor"), [_tree()[1]["sobbh"]]
        want = {"sobbh": 25, "psd": 25, "galfor": 15}
        with self.assertRaisesRegex(ValueError, "psd.*galfor.*differ"):
            apply_inmodel_repeats([sobbh, joint], want)
        self.assertEqual((sobbh.num_repeats, joint.num_repeats), (10, 10))   # nothing changed
        with self.assertRaisesRegex(ValueError, "psd.*galfor.*differ"):
            PERecipeStep(moves=[sobbh, joint], stage_name="full_pe", pe_repeats=want)

    def test_a_joint_move_with_one_listed_branch_is_reported(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        joint = _noise_pe_move("psd", "galfor")
        with self.assertLogs(self.LOG, level="WARNING") as cm:
            apply_inmodel_repeats([joint], {"psd": 25})
        self.assertEqual(joint.num_repeats, 25)
        self.assertTrue(any("also samples galfor" in line for line in cm.output))

    def test_a_listed_branch_without_a_move_is_reported(self):
        from lisatools.globalfit.recipe import apply_inmodel_repeats

        psd = _noise_pe_move("psd")
        with self.assertLogs(self.LOG, level="WARNING") as cm:
            apply_inmodel_repeats([psd], {"psd": 25, "galfor": 25, "emri": 25})
        self.assertEqual(psd.num_repeats, 25)
        self.assertEqual(len(cm.output), 1)
        self.assertIn("no move of this stage samples: galfor, emri", cm.output[0])


class PEStepAppliesRepeatsTest(unittest.TestCase):

    def tearDown(self):
        _clear_peak_floor_override()

    def test_pe_step_applies_its_declaration_on_entry_once_per_step(self):
        from lisatools.globalfit.recipe import PERecipeStep

        tree, m = _tree()
        st = PERecipeStep(moves=tree, peak_min_snr=6.25, stage_name="full_pe",
                          pe_repeats={"gb": 25, "vgb": 25, "sobbh": 25, "mbh": 25})
        st.note_recipe_step(7)
        self.assertEqual((m["sobbh"].num_repeats, m["mbh"].num_repeats,
                          m["vgb"].num_repeat_proposals, m["emri"].num_repeats), (25, 25, 25, 2))
        # a later change by hand survives a repeat announce of the SAME step
        m["sobbh"].num_repeats = 3
        st.note_recipe_step(7)
        self.assertEqual(m["sobbh"].num_repeats, 3)
        # a new step re-applies
        st.note_recipe_step(8)
        self.assertEqual(m["sobbh"].num_repeats, 25)

    def test_pe_step_without_a_declaration_touches_nothing(self):
        from lisatools.globalfit.recipe import PERecipeStep

        tree, m = _tree()
        st = PERecipeStep(moves=tree, peak_min_snr=6.25, stage_name="full_pe")
        st.note_recipe_step(7)
        self.assertEqual((m["sobbh"].num_repeats, m["vgb"].num_repeat_proposals), (10, 1))


class CompositionTest(unittest.TestCase):

    def tearDown(self):
        _clear_peak_floor_override()

    _BASE = dict(
        GB_SEARCH_IN_MODEL="1", GB_SEARCH_RJ_REPLACE="0", GB_SEARCH_IN_MODEL_REPLACE="0",
        GB_WARM_START_COMPONENTS="/nonexistent/warm.npz",
        STAGE_V9_SEARCH="1", GB_SEARCH_3_WARM_EVERY="5",
        MBHB_IDS="2,5", EMRI_IDS="0,1", SOBHB_IDS="0,1", STAGE_SKIP_SOURCE_SEARCH="1",
        VGB_CHIRP_MASS_BASIS="1", PSD_START_PARAMS=None, GALFOR_START_PARAMS=None,
    )

    def _full_pe(self, **ov):
        import run_combined_staged as R

        with env(**{**self._BASE, **ov}):
            fit = R.build_fit()
        return {s.name: s for s in fit.recipe.stages}["full_pe"]

    def test_knob_reaches_full_pe_and_only_full_pe(self):
        pe = self._full_pe(PE_INMODEL_REPEATS="25", PE_INMODEL_REPEATS_BRANCHES=None)
        # the general thinning factor: every branch full_pe samples except emri
        self.assertEqual(pe.step_kwargs["pe_repeats"],
                         {"gb": 25, "vgb": 25, "sobbh": 25, "mbh": 25, "psd": 25, "galfor": 25})
        self.assertEqual(pe.step_kwargs["peak_min_snr"], 6.25)
        pe = self._full_pe(PE_INMODEL_REPEATS="25", PE_INMODEL_REPEATS_BRANCHES="vgb, sobbh")
        self.assertEqual(pe.step_kwargs["pe_repeats"], {"vgb": 25, "sobbh": 25})
        pe = self._full_pe(PE_INMODEL_REPEATS=None)
        self.assertIsNone(pe.step_kwargs["pe_repeats"])
        with self.assertRaises(ValueError):
            self._full_pe(PE_INMODEL_REPEATS="0")

    def test_search_stages_carry_no_declaration(self):
        import run_combined_staged as R

        with env(**{**self._BASE, "PE_INMODEL_REPEATS": "25"}):
            fit = R.build_fit()
        for s in fit.recipe.stages:
            # replica_pe (2026-10-03) is full_pe's twin and carries the same declarations
            if s.name not in ("full_pe", "replica_pe"):
                self.assertNotIn("pe_repeats", s.step_kwargs or {})


class RJFlipFractionTest(unittest.TestCase):

    def tearDown(self):
        _clear_peak_floor_override()
    """User ruling 2026-10-02: "make sure for GBs, during full PE all RJ moves
    sample 0.1 of the available slots. This is the FRAC env variable." In a
    search-mode run the recipe BUILDS the PE RJ moves with the search fraction
    (1.0), so full_pe declares the PE value and applies it on entry."""

    @staticmethod
    def _tree():
        warm = SimpleNamespace(name="rj_warm_pe", branch_name="gb", is_rj_prop=True,
                               rj_flip_fraction=1.0, opt_snr_rej_samp_limit=5.0)
        fstat = SimpleNamespace(name="rj_fstat_pe", branch_name="gb", is_rj_prop=True,
                                rj_flip_fraction=1.0, opt_snr_rej_samp_limit=5.0)
        prior = SimpleNamespace(name="rj_prior_pe", branch_name="gb", is_rj_prop=True,
                                rj_flip_fraction=1.0, opt_snr_rej_samp_limit=5.0)
        inmodel = SimpleNamespace(name="gb_ridge_gibbs", branch_name="gb", is_rj_prop=False,
                                  rj_flip_fraction=1.0, opt_snr_rej_samp_limit=5.0)
        vgb = SimpleNamespace(name="vgb_pe", branch_name="vgb", is_rj_prop=False,
                              rj_flip_fraction=1.0, opt_snr_rej_samp_limit=0.0)
        return [SimpleNamespace(moves=[warm, fstat, prior, inmodel, vgb])], dict(
            warm=warm, fstat=fstat, prior=prior, inmodel=inmodel, vgb=vgb)

    def test_every_gb_rj_move_gets_the_fraction_and_nothing_else_does(self):
        from lisatools.globalfit.recipe import apply_rj_flip_fraction

        tree, m = self._tree()
        changed = apply_rj_flip_fraction(tree, 0.1)
        self.assertEqual((m["warm"].rj_flip_fraction, m["fstat"].rj_flip_fraction,
                          m["prior"].rj_flip_fraction), (0.1, 0.1, 0.1))
        self.assertEqual(m["inmodel"].rj_flip_fraction, 1.0)       # not an RJ move
        self.assertEqual(m["vgb"].rj_flip_fraction, 1.0)           # fixed-leaf branch
        self.assertEqual(set(changed), {"rj_warm_pe", "rj_fstat_pe", "rj_prior_pe"})
        self.assertEqual(apply_rj_flip_fraction(tree, 0.1), {})    # idempotent
        with self.assertRaises(ValueError):
            apply_rj_flip_fraction(tree, 0.0)

    def test_pe_step_applies_it_on_entry(self):
        from lisatools.globalfit.recipe import PERecipeStep

        tree, m = self._tree()
        st = PERecipeStep(moves=tree, peak_min_snr=6.25, stage_name="full_pe",
                          pe_rj_flip_fraction=0.1)
        st.note_recipe_step(3)
        self.assertEqual(m["fstat"].rj_flip_fraction, 0.1)
        with self.assertRaises(ValueError):
            PERecipeStep(moves=tree, stage_name="full_pe", pe_rj_flip_fraction=1.5)

    def test_the_launcher_knob_reaches_full_pe(self):
        import run_combined_staged as R

        base = dict(CompositionTest._BASE)
        with env(**{**base, "GB_PE_RJ_FLIP_FRACTION": "0.1", "GB_SEARCH_RJ_FLIP_FRACTION": "1.0"}):
            fit = R.build_fit()
        pe = {s.name: s for s in fit.recipe.stages}["full_pe"]
        self.assertEqual(pe.step_kwargs["pe_rj_flip_fraction"], 0.1)
        with env(**{**base, "GB_PE_RJ_FLIP_FRACTION": None}):
            fit = R.build_fit()
        pe = {s.name: s for s in fit.recipe.stages}["full_pe"]
        self.assertEqual(pe.step_kwargs["pe_rj_flip_fraction"], 0.2)     # the code default


if __name__ == "__main__":
    unittest.main()
