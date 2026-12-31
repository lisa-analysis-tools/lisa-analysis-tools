"""The heterodyne kernels have arrays of fixed size: a larger setting is refused, not written past the end."""
import re
import unittest
from pathlib import Path

from lisatools import chunked_het
from lisatools.chunked_het import KERNEL_LIMITS, WDMComputationsBase, check_kernel_limits
from lisatools.domains import WDMSettings


class KernelLimitsTest(unittest.TestCase):
    def test_the_numbers_are_those_of_the_kernels(self):
        text = (Path(chunked_het.__file__).parent / "cutils" / "lat_chunked_het_kernels.hh").read_text()
        for name, macro in (("N_sparse", "N_SPARSE"), ("Nt_sub", "NT_SUB"), ("N_cp_sig", "N_CP_SIG")):
            gpu, cpu = re.findall(rf"#define FAST_WDM_{macro}_MAX +(\d+)", text)
            self.assertEqual((int(gpu), int(cpu)), (KERNEL_LIMITS["GPU"][name], KERNEL_LIMITS["CPU"][name]))

    def test_a_size_that_does_not_fit_is_refused(self):
        check_kernel_limits(True, N_sparse=512, Nt_sub=1024, N_cp_sig=48)
        for sizes in (dict(N_sparse=1024), dict(Nt_sub=2048), dict(N_cp_sig=96)):
            check_kernel_limits(False, **sizes)
            with self.assertRaisesRegex(ValueError, next(iter(sizes))):
                check_kernel_limits(True, **sizes)

    def test_the_computations_ask(self):
        settings = WDMSettings(16, 64, 20.0, force_backend="cpu")
        with self.assertRaisesRegex(ValueError, "N_sparse=8192"):
            WDMComputationsBase(settings, t_ref=0.0, N_sparse=8192, force_backend="cpu")


if __name__ == "__main__":
    unittest.main()
