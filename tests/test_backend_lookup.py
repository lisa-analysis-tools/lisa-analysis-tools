"""Finding a backend by name, and the public names of the package."""

import unittest

import lisatools
from tests.test_light_import import run_child


class BackendLookupTest(unittest.TestCase):
    def test_every_public_name_exists(self):
        self.assertEqual([n for n in lisatools.__all__ if not hasattr(lisatools, n)], [])
        self.assertEqual(len(set(lisatools.__all__)), len(lisatools.__all__))

    def test_has_backend_takes_the_names_of_get_backend(self):
        self.assertIs(lisatools.has_backend("cpu"), True)
        self.assertIs(lisatools.has_backend("lisatools_cpu"), True)
        any_cuda = any(lisatools.has_backend(f"cuda{n}x") for n in (11, 12, 13))
        for name in ("cuda", "gpu", "lisatools_cuda", "lisatools_gpu"):
            self.assertIs(lisatools.has_backend(name), any_cuda)
        with self.assertRaises(ValueError):
            lisatools.has_backend("no_such_backend")

    def test_first_backend_of_a_list(self):
        for names in ("cpu", ["cpu"], ["lisatools_cpu", "jax"], ("cpu", "cuda")):
            self.assertEqual(lisatools.get_first_backend(names).name, "lisatools_cpu")

    def test_a_backend_that_does_not_load_is_unavailable(self):
        """The registry has to recognise the exception that the loader raises."""
        run_child("""
            import sys
            import lisatools
            from gpubackendtools import Globals
            from gpubackendtools.gpubackendtools import BackendAccessException
            sys.modules["gbt_backend_cpu.interp"] = None    # its import fails from here on
            Globals().backends_manager.add_backends({})     # forgets the loaded backends
            assert lisatools.has_backend("cpu") is False
            try:
                lisatools.get_backend("cpu")
            except BackendAccessException as exc:
                assert "'cpu' backend could not be imported" in str(exc.__cause__)
            else:
                raise AssertionError("no error")
        """, before="")


if __name__ == "__main__":
    unittest.main()
