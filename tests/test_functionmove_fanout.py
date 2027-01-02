"""What a function operator does with the fan-out of a run, without a run."""

import pickle
import types
import unittest

import numpy as np

from lisatools.globalfit.moves import GlobalFitOperator
from lisatools.globalfit.moves.functionmove import FunctionMove
from lisatools.globalfit.moves.walkerfanout import WalkerFanoutMixin


class _Acs:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def likelihood(self, complex=False):
        return self.values


def _fn(model, state):
    return state, None


def _ctx(single, replicas=False):
    layout = types.SimpleNamespace(is_single=lambda: single, replica_mode=replicas)
    fanout = types.SimpleNamespace(single=single, layout=layout, is_head=True)
    return types.SimpleNamespace(
        acs=_Acs([0.0]), ntemps=2, nwalkers=4, layout=layout, fanout=fanout,
        state=types.SimpleNamespace(sub_states={}), curr=types.SimpleNamespace(fanout=fanout, rank=0))


class FunctionMoveFanoutTest(unittest.TestCase):
    def test_in_one_process_the_log_likelihood_comes_from_its_containers(self):
        move = FunctionMove(_fn, name="f")
        move.setup(_ctx(single=True))
        model = types.SimpleNamespace(analysis_container_arr=_Acs([1.0, 2.0, 3.0, 4.0]))
        new_state, accepted = move.propose(model, types.SimpleNamespace(log_like=np.zeros((2, 4)), branches={}))
        np.testing.assert_array_equal(new_state.log_like, [[1.0, 2.0, 3.0, 4.0]] * 2)
        self.assertEqual(accepted.shape, (2, 4))

    def test_it_uses_the_fan_out_of_the_other_operators(self):
        move = FunctionMove(_fn, name="f")
        self.assertIs(type(move).propose, WalkerFanoutMixin.propose)
        self.assertIsNot(type(move).gf_serve, GlobalFitOperator.gf_serve)
        for single, active in ((True, False), (False, True)):
            ctx = _ctx(single)
            self.assertIsNone(move.setup(ctx))
            self.assertEqual((move.fanout_active, move.gf_head_only), (active, False))
            self.assertEqual(move.accepted.shape, (2, 4))
        back = pickle.loads(pickle.dumps(move))
        self.assertIsNone(back.fanout)
        self.assertIsNone(back.acs)

    def test_on_the_head(self):
        for single in (True, False):
            move = FunctionMove(_fn, name="f", on="head")
            move.setup(_ctx(single))
            self.assertEqual((move.fanout_active, move.gf_head_only), (False, not single))
        with self.assertRaisesRegex(RuntimeError, "several ranks share a walker"):
            FunctionMove(_fn, name="f").setup(_ctx(False, replicas=True))
        FunctionMove(_fn, name="f", on="head").setup(_ctx(False, replicas=True))


if __name__ == "__main__":
    unittest.main()
