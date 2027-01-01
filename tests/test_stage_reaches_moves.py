"""Every move of a stage is told which stage runs it.

One move object can serve a search stage and an estimation stage. What it may do
in the one is wrong in the other, so ``GFCombineMove`` writes the kind and the
name of the stage and the iteration on each move before it proposes. This has to
happen whichever way the moves are run, also with every option at its default.
"""

import os
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit.moves.globalfitmove import GFCombineMove


class _Move:
    """Notes what it knows about the stage at each proposal."""

    temperature_control = None
    periodic = None

    def __init__(self):
        self.accepted = np.zeros((2, 4))
        self.seen = []

    def propose(self, model, state):
        self.seen.append(tuple(getattr(self, "gf_" + name, None) for name in (
            "stage_kind", "stage_name", "iteration")))
        return state, np.ones((2, 4))


class _State:
    sub_states = None


class StageReachesMovesTest(unittest.TestCase):

    def _run(self, **options):
        moves = [_Move(), _Move()]
        model = mock.Mock(random=np.random.RandomState(1))
        stages = []
        for kind, name in (("search", "gb_search"), ("pe", "full_pe")):
            stage = GFCombineMove(moves=moves, share_temperature_control=False, **options)
            stage.gf_stage_kind, stage.gf_stage_name = kind, name
            stage.gf_is_stage_combine = True
            stages.append(stage)
        for stage in stages:                       # the same two moves in both stages
            for _ in range(2):
                _, accepted = stage.propose(model, _State())
        return moves, accepted

    def _check(self, moves):
        seen = {s for move in moves for s in move.seen}
        self.assertEqual(seen, {("search", "gb_search", 0), ("search", "gb_search", 1),
                                ("pe", "full_pe", 0), ("pe", "full_pe", 1)})

    def test_with_every_option_at_its_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("GF_MOVE_TIMING", None)
            moves, accepted = self._run()
        self._check(moves)
        self.assertEqual([len(m.seen) for m in moves], [4, 4])
        np.testing.assert_array_equal(accepted, 2 * np.ones((2, 4)))

    def test_with_the_time_of_each_move(self):
        with mock.patch.dict(os.environ, GF_MOVE_TIMING="1"), mock.patch("builtins.print"):
            moves, _ = self._run()
        self._check(moves)

    def test_with_drawn_moves(self):
        for option in ("weighted_cycle", "random_choice"):
            with self.subTest(option=option):
                moves, _ = self._run(**{option: True})
                for move in moves:
                    for kind, name, _ in move.seen:
                        self.assertIn((kind, name), (("search", "gb_search"), ("pe", "full_pe")))


if __name__ == "__main__":
    unittest.main()
