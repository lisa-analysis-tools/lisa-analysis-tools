"""Synthetic galactic binaries minus the template of the fit at the injected parameters.

The data come from the frequency-domain kernel (``SyntheticGBProcessingStep``), the template
from the kernels that score a binary (``GB_LIKELIHOOD`` lookup or chunked). Until August 2026
the data came from another code, and 0.7 per cent of the signal was left. Now it is a millionth,
much of it near the ends of the data (the fits leave out the first and last 20 time layers).

The other sources, measured the same way in December 2026 (90 days, one source each): massive
black hole binaries 0, stellar-mass binaries 1e-7, EMRIs 1e-6 of the power. Their data come from
the generators that ``test_stock_waveform_alignment.py`` compares with the templates.
"""

import types
import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings, TDSignal, WDMSettings

NF, DT, NT, CROP, T_START = 180, 20.0, 720, 20, 10_000.0  # 30 days


class SyntheticBinariesNullTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lisatools.globalfit.stock.erebor.injections import (
            GB_INJECTION_PARAMS, SyntheticGBProcessingStep,
        )

        cls.rows = GB_INJECTION_PARAMS
        cls.orbits = EqualArmlengthOrbits(force_backend="cpu", frame="icrs")
        cls.wdm = WDMSettings(NF, NT, DT, min_freq=1e-4, max_freq=2.4e-2, min_time=CROP * NF * DT,
                              max_time=(NT - CROP) * NF * DT, force_backend="cpu")
        step = SyntheticGBProcessingStep(NF * NT * DT, DT, T_START, injection_params=cls.rows,
                                         orbits=cls.orbits, verbose=False)
        grid = TDSettings(NF * NT, DT, t0=T_START, force_backend="cpu")
        cls.data = np.asarray(TDSignal(step.data, grid).transform(cls.wdm).arr)

    def left_over(self, likelihood, rows):
        """What is left of the data, as a fraction of its power."""
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp

        info = types.SimpleNamespace(
            likelihood=likelihood, t0=T_START, nt_sub=256, n_pad=32, n_sparse=256, n_cp_sig=48,
            n_cp_orbit=32, use_tdi2=True, lookup_fill=True)
        general = types.SimpleNamespace(domain_settings=self.wdm, data_t0=T_START,
                                        gpu_orbits=self.orbits, force_backend="cpu")
        template = np.zeros_like(self.data)
        build_gb_wdm_comp(info, general, branch="gb").fill_global_wdm(np.array(rows), template)
        return np.sum((self.data - template) ** 2) / np.sum(self.data**2)

    def test_almost_nothing_is_left(self):
        for likelihood in ("chunked", "lookup"):
            with self.subTest(likelihood):
                left = self.left_over(likelihood, self.rows)
                print(f"[{likelihood}] left over: {left:.2e} of the power")
                self.assertLess(left, 5e-6)

    def test_a_small_error_would_show(self):
        """A phase of 5 mrad leaves 2.5e-5."""
        rows = np.array(self.rows)
        rows[:, 4] += 5e-3
        self.assertGreater(self.left_over("chunked", rows), 2e-5)


if __name__ == "__main__":
    unittest.main()
