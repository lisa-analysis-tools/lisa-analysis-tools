"""Starting a frequency-domain run that already holds galactic binaries.

``build_gb_moves`` subtracts the binaries of the starting state from the
residuals. The FD branch used a name that did not exist in the function.
"""

import builtins
import dis
import inspect
import types
import unittest
from types import SimpleNamespace

import numpy as np
from gbgpu.gbgpu import GBGPU

from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings
from lisatools.globalfit import recipe
from lisatools.sensitivity import SensitivityMatrixBase

DT, NFFT = 10.0, 2 ** 18                 # 30 days
T, N_FREQ = NFFT * DT, NFFT // 2 + 1
PARAMS = np.array([[1e-22, f0, 1e-17, 0.0, 0.3, 0.7, 0.4, 1.0, 0.2]
                   for f0 in (2.95e-3, 3.0e-3, 3.05e-3)])
#: as ``GBSetup`` makes them, plus a template length that must not be used
KWARGS = dict(T=T, dt=DT, tdi_channel_setup="XYZ", tdi2=True, start_freq_ind=0,
              oversample=1, use_c_implementation=True, N=7)


def _containers(n_walkers):
    settings = FDSettings(N=N_FREQ, df=1.0 / T, force_backend="cpu")
    acs = []
    for _ in range(n_walkers):
        data = settings.associated_class(np.zeros((3, N_FREQ), dtype=complex), settings)
        sens = SensitivityMatrixBase(settings, skip_inv_det=True)
        sens.sens_mat = sens.invC = np.ones((3, N_FREQ))
        sens.channel_shape = (3,)
        acs.append(AnalysisContainer(data, sens))
    return AnalysisContainerArray(acs, gpus=None)


def _subtract(gb, acs):
    recipe._subtract_fd_templates(
        gb, acs, PARAMS.copy(), np.array([0, 1, 1], dtype=np.int32), -np.ones(3),
        np.full(3, 256), KWARGS)


class SubtractTemplatesTest(unittest.TestCase):
    def test_the_call_fits_gbgpu(self):
        calls = []
        acs = _containers(2)
        _subtract(SimpleNamespace(
            generate_global_template=lambda *a, **k: calls.append((a, k))), acs)
        (args, kwargs), = calls
        bound = inspect.signature(GBGPU.generate_global_template).bind(None, *args, **kwargs)
        self.assertNotIn("kwargs", bound.arguments)              # nothing is ignored
        self.assertIs(bound.arguments["templates"], acs.linear_data_arr)
        self.assertEqual(bound.arguments["data_length"], N_FREQ)
        self.assertEqual(bound.arguments["T"], T)
        self.assertTrue(bound.arguments["tdi2"])
        np.testing.assert_array_equal(bound.arguments["N"], np.full(3, 256))
        self.assertIsNone(bound.arguments["num_per_gpu"])

    def test_each_walker_loses_its_own_binaries(self):
        gb = GBGPU(orbits=EqualArmlengthOrbits(
            force_backend="cpu", dt=600.0, linear_interp_setup=False), force_backend="cpu")
        want = np.zeros((2, 3 * N_FREQ), dtype=complex)
        for walker, rows in enumerate(([0], [1, 2])):
            for row in rows:
                try:
                    gb.generate_global_template(
                        PARAMS[[row]].copy(), np.zeros(1, dtype=np.int32), want[walker],
                        N=256, T=T, dt=DT, tdi_channel_setup="XYZ", tdi2=True,
                        data_length=N_FREQ)
                except RuntimeError as exc:
                    if "SHAREDMEM" in str(exc):
                        self.skipTest("GBGPU was built without its shared-memory kernels")
                    raise
        acs = _containers(2)
        _subtract(gb, acs)
        self.assertGreater(np.abs(want).max(axis=1).min(), 0.0)
        for walker in range(2):
            np.testing.assert_allclose(np.asarray(acs[walker].data_res_arr.arr).ravel(),
                                       -want[walker], rtol=1e-12)


class NamesTest(unittest.TestCase):
    def test_the_builders_use_no_undefined_name(self):
        """Every global name that ``build_{gb,vgb}_moves`` load exists."""
        def loaded(code):
            for ins in dis.get_instructions(code):
                if ins.opname == "LOAD_GLOBAL":
                    yield ins.argval
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    yield from loaded(const)

        for fn in (recipe.build_gb_moves, recipe.build_vgb_moves):
            with self.subTest(fn.__name__):
                self.assertEqual(sorted({n for n in loaded(fn.__code__) if not
                                         (hasattr(recipe, n) or hasattr(builtins, n))}), [])


if __name__ == "__main__":
    unittest.main()
