"""The defaults of the stock fits: linked settings agree, and the laptop presets stay small."""

import unittest
from types import SimpleNamespace

from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.gb import check_one_gpu_per_process


class LinkedDefaultsTest(unittest.TestCase):
    """Settings that only work together have defaults that belong together."""

    def setUp(self):
        self.fit = erebor.get_stock("all_sources")

    def test_noise(self):
        gs = self.fit.general
        self.assertEqual((gs.coarse_Q, gs.coarse_gpu_mode), (1, "off"))
        self.assertEqual((gs.unequal_arm, gs.wdm_psd_method), (True, "layer_calibrated"))

    def test_binaries(self):
        gb, vgb = self.fit.gb, self.fit.vgb
        for block in (gb, vgb):
            self.assertEqual((block.subband_divisor, block.band_unit_stride,
                              block.wdm_band_slab_layers), (8, 9, 5))
            self.assertEqual({block.sighet_ref_build, block.sighet_anchor_engine,
                              block.sighet_infomat_engine}, {"lookup"})
        self.assertEqual(vgb.band_layers, gb.subband_divisor)      # one layer per VGB band
        self.assertEqual((gb.cap_divisor, gb.cap_stagger), (1, True))
        self.assertTrue(gb.infomat_per_block and gb.chol_cache)
        self.assertEqual((vgb.chirp_mass_basis, vgb.ndim), (True, 6))
        self.assertEqual(gb.mode, "pe")

    def test_every_variant_can_be_made(self):
        for name, _ in erebor.get_stock_options():
            with self.subTest(variant=name):
                self.assertIsNotNone(erebor.get_stock(name))


class LaptopPresetTest(unittest.TestCase):
    def test_two_temperatures_are_close_enough_to_exchange(self):
        for name in ("all_sources_lite", "full_year_combined_lite"):
            fit = erebor.get_stock(name)
            for branch in sorted({"mbh", "emri", "sobbh"} & set(fit.branches)):
                with self.subTest(variant=name, branch=branch):
                    block = getattr(fit, branch)
                    self.assertEqual((block.ntemps, block.ladder_tmax), (2, None))
                    self.assertEqual(block.num_prop_repeats, 2)


class SeveralGPUsTest(unittest.TestCase):
    """The copy of the engine for a second GPU has no lookup table: say so at build."""

    def test_the_default_needs_one_process_per_gpu(self):
        gb = erebor.get_stock("all_sources").gb
        check_one_gpu_per_process(gb, None, branch="gb")
        check_one_gpu_per_process(gb, [0], branch="gb")
        with self.assertRaisesRegex(ValueError, "one GPU per process.*one MPI rank per GPU"
                                    ".*SIGHET_REF_BUILD=fd"):
            check_one_gpu_per_process(gb, [0, 1], branch="gb")

    def test_the_settings_it_names_are_accepted(self):
        info = SimpleNamespace(sighet_ref_build="fd", sighet_anchor_engine="chunked",
                               sighet_infomat_engine="default")
        check_one_gpu_per_process(info, [0, 1], branch="gb")


if __name__ == "__main__":
    unittest.main()
