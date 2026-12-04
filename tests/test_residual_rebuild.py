"""The residual rebuild from a state (``run.build_acs``, ``run.subtract_state_templates``) on the first walkers
only, as the offline post-processing builds them. CPU, on stand-ins for the containers."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit import run


class _Residual:
    def __init__(self):
        self.subtracted = []

    def add_signal(self, template, sign=1):
        self.subtracted.append((float(template), sign))


def _walker_array(nwalkers):
    containers = [SimpleNamespace(data=_Residual()) for _ in range(nwalkers)]
    return SimpleNamespace(flatten=lambda: containers, xp=np, gpus=None, free_gpu_memory=lambda: None)


def _state(nwalkers, nleaves=2, ntemps=3):
    """One sampled parameter per leaf, worth ``10 * walker + leaf`` on the cold chain; every leaf active."""
    coords = np.zeros((ntemps, nwalkers, nleaves, 1))
    coords[0] = 10 * np.arange(nwalkers)[:, None, None] + np.arange(nleaves)[None, :, None]
    inds = np.ones((ntemps, nwalkers, nleaves), dtype=bool)
    return SimpleNamespace(branches_coords={"mbh": coords}, branches_inds={"mbh": inds})


def _subtracted(acs):
    return [container.data.subtracted for container in acs.flatten()]


class SubtractStateTemplatesTest(unittest.TestCase):
    def test_every_walker_of_a_full_array(self):
        acs = _walker_array(3)
        run.subtract_state_templates(acs, _state(3), {"mbh": lambda value: value})
        self.assertEqual(_subtracted(acs), [[(0, -1), (1, -1)], [(10, -1), (11, -1)], [(20, -1), (21, -1)]])

    def test_only_the_walkers_the_array_holds(self):
        acs = _walker_array(2)
        run.subtract_state_templates(acs, _state(4), {"mbh": lambda value: value})
        self.assertEqual(_subtracted(acs), [[(0, -1), (1, -1)], [(10, -1), (11, -1)]])

    def test_only_the_walkers_the_array_holds_with_a_batched_generator(self):
        def batched(values):  # one call per leaf, a template per walker
            return list(values)

        batched.supports_batch = True
        acs = _walker_array(2)
        run.subtract_state_templates(acs, _state(4), {"mbh": batched})
        self.assertEqual(_subtracted(acs), [[(0, -1), (1, -1)], [(10, -1), (11, -1)]])


class BuildAcsSubsetTest(unittest.TestCase):
    def _curr(self, source_info=None):
        general = SimpleNamespace(
            gpus=None,
            nwalkers=4,
            input_data_residual_array=object(),
            sensitivity_backend=lambda name, **kwargs: SimpleNamespace(name=name),
            fixed_psd_kwargs={},
        )
        source_info = source_info or {}
        return SimpleNamespace(
            general_info=general, engine_info=SimpleNamespace(branch_names=list(source_info)), source_info=source_info
        )

    def _build(self, curr, **kwargs):
        def container(data, sens, signal_gen=None):
            return SimpleNamespace(data=SimpleNamespace(settings=None), sens=sens)

        def array(containers, gpus=None, complex_psd=True):
            return SimpleNamespace(
                acs=containers, flatten=lambda: containers, xp=np, gpus=None, free_gpu_memory=lambda: None
            )

        state = SimpleNamespace(branches_coords={}, branches_inds={})
        with mock.patch.object(run, "AnalysisContainer", container), mock.patch.object(
            run, "AnalysisContainerArray", array
        ):
            return run.build_acs(curr, state, **kwargs)

    def test_every_walker_by_default(self):
        acs = self._build(self._curr())
        self.assertEqual([c.sens.name for c in acs.acs], ["walker_0", "walker_1", "walker_2", "walker_3"])

    def test_the_first_walkers_asked_for(self):
        acs = self._build(self._curr(), nwalkers=2)
        self.assertEqual([c.sens.name for c in acs.acs], ["walker_0", "walker_1"])

    def test_a_get_templates_branch_cannot_be_rebuilt_on_a_subset(self):
        # the legacy hook returns templates for every walker of the state
        curr = self._curr({"old": {"get_templates": lambda state, info, general: np.zeros(4)}})
        with self.assertRaisesRegex(ValueError, "get_templates"):
            self._build(curr, rebuild_residuals=True, nwalkers=2)


if __name__ == "__main__":
    unittest.main()
