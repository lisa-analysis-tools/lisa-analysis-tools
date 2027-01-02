"""``inner_product`` looks the frequency layers and the backend up once, not once per channel."""

import pickle
import subprocess
import sys
import types
import unittest
from unittest import mock

import numpy as np

from lisatools.diagnostic import inner_product
from lisatools.domains import WDMSettings, WDMSignal
from lisatools.sensitivity import SensitivityMatrix

NF, NT, DT = 32, 16, 10.0
BAND = dict(min_freq=5e-3, max_freq=3e-2, force_backend="cpu")


def grid(**kwargs):
    return WDMSettings(NF, NT, DT, **{**BAND, **kwargs})


def example(settings, seed=1):
    """Two signals and a full 3 x 3 noise matrix."""
    rng = np.random.default_rng(seed)
    shape = settings.basis_shape_active
    a, b = (WDMSignal(rng.normal(size=(3, *shape)), settings) for _ in range(2))
    level = 1.0 + rng.random(shape)
    return a, b, SensitivityMatrix(settings, (np.eye(3) + 0.3)[..., None, None] * level)


class LookupsTest(unittest.TestCase):
    def test_the_value(self):
        a, b, noise = example(grid())
        want = np.einsum("imn,ijmn,jmn->", a.arr, noise.invC, b.arr)
        self.assertAlmostEqual(inner_product(a, b, psd=noise) / want, 1.0, places=12)

    def test_a_signal_with_itself(self):
        """<h|h> takes each pair of channels once; a copy of h takes all nine."""
        a, _, noise = example(grid())
        copy = WDMSignal(a.arr.copy(), a.settings)
        nine, six = (inner_product(a, x, psd=noise) for x in (copy, a))
        self.assertAlmostEqual(six / nine, 1.0, places=13)
        self.assertEqual(inner_product(a, a, psd=noise, complex=True),
                         inner_product(a, copy, psd=noise, complex=True))

    def test_the_mask_is_read_once_per_signal(self):
        a, b, noise = example(grid())
        inner_product(a, b, psd=noise)
        mask, reads = WDMSettings.frequency_layer_mask, []

        def count(self):
            reads.append(self)
            return mask.fget(self)

        with mock.patch.object(WDMSettings, "frequency_layer_mask", property(count)):
            inner_product(a, b, psd=noise)
        self.assertEqual([id(x) for x in reads], [id(a), id(b)])

    def test_two_bands_of_the_same_size_do_not_mix(self):
        layer = 1 / (2 * NF * DT)
        low, high = (grid(min_freq=(k - 0.5) * layer, max_freq=(k + 4.5) * layer) for k in (4, 5))
        self.assertEqual(low.basis_shape_active, high.basis_shape_active)
        a, _, noise = example(low)
        b, _, _ = example(high)
        with self.assertRaisesRegex(ValueError, "min_freq at layer = 4.*min_freq at layer = 5"):
            inner_product(a, b, psd=noise)

    def test_the_mask_keeps_the_active_layers(self):
        settings = grid()
        full = np.arange(NF * NT, dtype=float).reshape(NF, NT)
        active = settings.apply_frequency_layer_mask(full)
        np.testing.assert_array_equal(active, full[settings.active_slice_f])
        self.assertIs(settings.apply_frequency_layer_mask(active), active)

    def test_the_device_of_the_cached_mask(self):
        """The registry is asked only on a GPU, where the mask belongs to the current device."""
        settings = grid()
        with mock.patch.object(WDMSettings, "xp", property(lambda self: self.fail)):
            self.assertIsNone(settings._mask_cache_device_tag())
        device = types.SimpleNamespace(now=1)
        stub = types.SimpleNamespace(
            zeros=np.zeros, cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: device.now)))
        settings._backend_name = "lisatools_cuda12x"
        with mock.patch.object(WDMSettings, "xp", property(lambda self: stub)):
            first = settings.frequency_layer_mask
            self.assertIs(settings.frequency_layer_mask, first)
            device.now = 2
            self.assertIsNot(settings.frequency_layer_mask, first)

    def test_used_objects_pickle_and_work_in_another_process(self):
        objects = example(grid())
        value = inner_product(*objects[:2], psd=objects[2])
        self.assertIn("_freq_layer_mask_cache", vars(objects[0]))
        packed = pickle.dumps(objects)
        again = pickle.loads(packed)
        self.assertNotIn("_freq_layer_mask_cache", vars(again[0]))
        self.assertEqual(inner_product(*again[:2], psd=again[2]), value)
        code = ("import pickle, sys\n"
                "from lisatools.diagnostic import inner_product\n"
                "a, b, noise = pickle.load(sys.stdin.buffer)\n"
                "print('value', inner_product(a, b, psd=noise).hex())\n")
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], input=packed, capture_output=True)
        self.assertEqual(out.returncode, 0, out.stderr.decode()[-2000:])
        self.assertIn(f"value {value.hex()}", out.stdout.decode())


if __name__ == "__main__":
    unittest.main()
