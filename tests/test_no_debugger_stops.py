"""The package never stops in the debugger: it raises, and says what is wrong.

Under MPI a debugger prompt on one rank leaves the others waiting for ever.
"""

import ast
import os
import unittest
from types import SimpleNamespace

import numpy as np

import lisatools


def _stops(tree):
    """Line numbers of ``breakpoint()`` and ``set_trace()`` calls."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name in ("breakpoint", "set_trace"):
                yield node.lineno


class NoDebuggerStopTest(unittest.TestCase):
    def test_the_package_has_none(self):
        root = os.path.dirname(lisatools.__file__)
        found = []
        for folder, _dirs, files in os.walk(root):
            for name in files:
                if name.endswith(".py"):
                    path = os.path.join(folder, name)
                    with open(path) as fh:
                        found += [f"{os.path.relpath(path, root)}:{n}"
                                  for n in _stops(ast.parse(fh.read()))]
        self.assertEqual(found, [])

    def test_the_scan_sees_them(self):
        self.assertEqual(list(_stops(ast.parse("x = 1\nbreakpoint()\npdb.set_trace()"))), [2, 3])


class StartOutsideThePriorTest(unittest.TestCase):
    """The start of a run with galactic binaries (``build_gb_moves``)."""

    def _prior(self):
        from eryn.priors import ProbDistContainer, UniformDistribution

        class Joint:
            """A joint prior: it has no single range to print."""

            use_cupy = return_gpu = False

            def logpdf(self, x, **kwargs):
                return np.where(np.all((x > 0) & (x < 1), axis=-1), 0.0, -np.inf)

            def rvs(self, size=(1,), **kwargs):
                return np.random.rand(*np.atleast_1d(size), 2)

        return ProbDistContainer({0: UniformDistribution(0.0, 1.0), (1, 2): Joint()})

    def test_the_error_names_rank_and_walkers(self):
        from lisatools.globalfit.recipe import _check_start_in_prior

        coords = np.full((5, 3), 0.5)
        _check_start_in_prior(coords, self._prior(), 2, 4, 6)       # inside: nothing
        coords[1, 0] = coords[3, 2] = 7.0
        with self.assertLogs("lisatools.globalfit.recipe", level="INFO") as logs, \
                self.assertRaises(ValueError) as cm:
            _check_start_in_prior(coords, self._prior(), 2, 4, 6)
        self.assertIn("Rank 2, walkers 4 to 5: 2 of 5 starting binaries", str(cm.exception))
        text = "\n".join(logs.output)
        self.assertRegex(text, r"0: \[0\.0, ?1\.0\]")
        self.assertIn("Joint", text)


class SamplingHelpersTest(unittest.TestCase):
    def test_a_stopping_check_without_new_steps(self):
        from lisatools.sampling.stopping import SearchConvergeStopping2

        stop = SearchConvergeStopping2(iter_back_check=2)
        sampler = SimpleNamespace(iteration=3, get_log_like=lambda discard: np.zeros((3, 1, 2)))
        self.assertFalse(stop(0, None, sampler))
        with self.assertRaises(ValueError) as cm:
            stop(1, None, sampler)
        self.assertIn("No step was stored since the last check", str(cm.exception))

    def test_the_legacy_likelihood_names_what_is_not_a_number(self):
        from lisatools.sampling.likelihood import GlobalLikelihood

        like = GlobalLikelihood.__new__(GlobalLikelihood)
        like.parameter_transforms = None
        params = np.ones((2, 3))
        params[1, 1] = np.nan
        with self.assertRaises(ValueError) as cm:
            like(params, np.arange(2))
        self.assertIn("parameters of model 0 contain NaN", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
