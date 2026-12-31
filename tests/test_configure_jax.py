"""lisatools sets JAX up in one place, when JAX is first used."""

import unittest

from tests.test_light_import import BLOCK, run_child

try:
    import jax  # noqa: F401
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

# Each of these is the first use of JAX in a process and has to give 64-bit numbers.
START = """
import os, sys
import numpy as np
import jax, lisatools
jax.config.update("jax_enable_x64", False)       # whatever another package did before
assert not jax.config.jax_enable_x64
def is_64_bit(array):
    assert str(array.dtype) in ("float64", "complex128"), array.dtype
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
"""

FIRST_USES = {
    "configure_jax": """
        from lisatools.jax import configure_jax
        is_64_bit(configure_jax().numpy.ones(2))
    """,
    "waveform mixin": """
        from lisatools.jax.jaxbase import JaxBase
        is_64_bit(JaxBase()._to_jax(np.ones(2)))
    """,
    "SOBBH series": """
        from lisatools.sources.sobbh import phase
        is_64_bit(phase(np.array([0.01, 0.02]), 0.1, 0.1, 0.24, 0.0))
    """,
    "SOBBH waveform": """
        from lisatools.sources.sobbh import SOBBHWaveform
        is_64_bit(SOBBHWaveform(Tobs=1000.0, dt=10.0)._times)
    """,
    "orbits": """
        from lisatools.jax.orbits import OrbitsWrapJAX
        orbits = OrbitsWrapJAX(0.0, 10.0, 4, 0.0, 10.0, 4, np.ones(72), np.ones(24), np.ones(36),
                               [12, 23, 31, 13, 32, 21], [1, 2, 3, 1, 3, 2], [2, 3, 1, 3, 2, 1], 2.5e9)
        is_64_bit(orbits.get_pos(np.array([5.0]), 1))
    """,
    "WDM domain": """
        from lisatools.jax.wdm import WDMDomainWrapJAX
        wrap = WDMDomainWrapJAX(np.ones(4), np.ones(4), 1.0, 1.0, 2, 2, 1, 0, 1, 0, 1, 1, 1)
        is_64_bit(wrap.wdm_data)
    """,
    "phase unwrapping": """
        from lisatools.jax.response import extract_and_unwrap
        amp, phase = extract_and_unwrap(np.exp(1j * np.linspace(0, 9, 40))[None], np.zeros(40))
        is_64_bit(amp), is_64_bit(phase)
    """,
    "device context": """
        from lisatools.utils.device import jax_device_context
        with jax_device_context(9999):
            is_64_bit(jax.numpy.ones(2))
    """,
}


@unittest.skipUnless(HAVE_JAX, "needs jax")
class ConfigureJaxTest(unittest.TestCase):
    def test_every_first_use_is_64_bit(self):
        for name, code in FIRST_USES.items():
            with self.subTest(name):
                run_child(code, before=START)

    def test_the_users_settings_stay(self):
        run_child("""
            import os
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            from lisatools.jax import configure_jax
            jax = configure_jax(memory_fraction=0.25, platform="cpu", cache_dir="folder")
            assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
            assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.25"
            assert jax.config.jax_compilation_cache_dir == "folder"
            assert configure_jax() is jax
            assert jax.config.jax_compilation_cache_dir == "folder"
        """, before="")

    def test_the_log_says_what_jax_runs_on_once(self):
        out = run_child("""
            import logging, sys
            logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(message)s")
            from lisatools.jax import configure_jax
            from lisatools.sources.sobbh import phase
            from lisatools.utils.device import jax_device_context
            for _ in range(2):
                phase(0.01, 0.1, 0.1, 0.24, 0.0)
                with jax_device_context(9999):
                    pass
            configure_jax(platform="cpu")
        """, before="").splitlines()
        lines = [line for line in out if "JAX" in line]
        self.assertEqual([line.split()[0] for line in lines], ["INFO", "WARNING", "WARNING"], out)
        self.assertIn("64-bit", lines[0])
        self.assertIn("does not see gpu 9999", lines[1])
        self.assertIn("in use already", lines[2])


class WithoutJaxTest(unittest.TestCase):
    def test_what_works_and_what_says_that_jax_is_missing(self):
        run_child("""
            import numpy as np
            from lisatools.jax import configure_jax
            from lisatools.sources.bbh.waveform import PhenomTHMWaveformBase
            from lisatools.sources.sobbh import phase
            from lisatools.utils.device import jax_device_context
            assert isinstance(phase(np.array([0.01]), 0.1, 0.1, 0.24, 0.0), np.ndarray)
            with jax_device_context(0):
                pass
            for call in (configure_jax, lambda: PhenomTHMWaveformBase({}, 1000.0)):
                try:
                    call()
                except ImportError:
                    pass
                else:
                    raise AssertionError(call)
        """, before=BLOCK.format(packages=("jax", "phentax")))


if __name__ == "__main__":
    unittest.main()
