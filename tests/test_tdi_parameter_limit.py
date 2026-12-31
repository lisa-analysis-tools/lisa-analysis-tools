"""TDI on the fly refuses more parameters per binary than its kernels hold.

The kernel copies them into a buffer of fixed size. The CPU build checked the
number there; the CUDA build cannot, and wrote past the buffer. The check is in
the host code of both now.
"""

import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.tdionfly import TDTDIonTheFly


class ParameterLimitTest(unittest.TestCase):
    def test_twenty_one_parameters(self):
        t_in = np.linspace(1e5, 1.1e5, 101)
        t = np.linspace(1.03e5, 1.07e5, 16)
        gen = TDTDIonTheFly(
            t, np.full((1, 101), 1e-21), 0.01 * t_in[None], 0.1, 1, t_input=t_in,
            tdi_config="2nd generation", force_backend="cpu",
            orbits=EqualArmlengthOrbits(force_backend="cpu", dt=600.0, linear_interp_setup=False))
        td = gen.wave_gen
        fd = gen.backend.FDSplineTDIWaveformWrap(
            gen.cpp_orbits, gen.cpp_tdi_config, gen.cpp_amp, gen.cpp_phase)

        def run(wrap, n_params):
            amp = np.zeros(3 * 16)
            wrap.run_wave_tdi_wrap(
                np.zeros(3 * 16, dtype=complex), amp, np.zeros(3 * 16), np.zeros(16),
                np.r_[0.3, 0.2, 1.0, 0.4, np.zeros(n_params - 4)], gen.t_arr.flatten().copy(),
                16, 1, n_params, 3)
            return amp

        self.assertGreater(run(td, 20).max(), 0.0)
        np.testing.assert_array_equal(run(td, 20), run(td, 4))
        for name, wrap in (("td", td), ("fd", fd)):
            with self.subTest(name):
                with self.assertRaises(ValueError) as cm:
                    run(wrap, 21)
                self.assertIn("21 parameters per binary, but this build takes at most 20",
                              str(cm.exception))


if __name__ == "__main__":
    unittest.main()
