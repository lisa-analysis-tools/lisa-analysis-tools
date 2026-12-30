"""The files a submission consists of: posteriors of clustered sources, residuals."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import h5py
import numpy as np

from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
from lisatools.datacontainer import DataResidualArray
from lisatools.domains import FDSettings, WDMSettings
from lisatools.globalfit import postprocessing as pp
from lisatools.sensitivity import SensitivityMatrixBase

N_F0 = list(pp.PARAMETER_INFO_REGISTRY["gb"]).index("f0")


def _writer(folder, samples, inds, n_steps=6):
    writer = pp.SubmissionWriter.__new__(pp.SubmissionWriter)
    writer.samples, writer.inds = {"gb": samples}, {"gb": inds}
    writer.log_prior = np.arange(n_steps, dtype=float)
    writer.log_likelihood = 10.0 + writer.log_prior
    writer.detection_criteria = pp.OccupancyDetectionCriteria()
    writer.run_metadata = SimpleNamespace(
        run_type="P", global_fit_codename="C", run_id="0", submission_timestamp="T",
        submission_folder=folder)
    writer._relative_folders = {"gb": "gb_posteriordir"}
    os.makedirs(os.path.join(folder, "gb_posteriordir"))
    writer._curr = SimpleNamespace(source_metadata={"gb": pp.SourceMetadata(
        source_type="GB", frequency_ranges=[(1e-4, 1e-2)], waveform_model="w",
        waveform_model_code_link="", waveform_model_config={})})
    return writer


def _groups(sizes, frequencies):
    """``(largest size, n groups, ndim)``, padded with NaN, and the mask."""
    ndim = len(pp.PARAMETER_INFO_REGISTRY["gb"])
    out = np.full((max(sizes), len(sizes), ndim), np.nan)
    for i, (size, f0) in enumerate(zip(sizes, frequencies)):
        out[:size, i] = 0.5
        out[:size, i, N_F0] = f0
    return out, np.isfinite(out[..., 0])


class ClusteredSourcesTest(unittest.TestCase):
    def test_sources_with_different_numbers_of_samples(self):
        samples, inds = _groups([4, 9, 6], [2e-3, 3e-3, 4e-3])
        with tempfile.TemporaryDirectory() as folder:
            writer = _writer(folder, samples, inds)
            writer._save_source_posterior("gb")
            name, = os.listdir(os.path.join(folder, "gb_posteriordir"))
            with h5py.File(os.path.join(folder, "gb_posteriordir", name)) as f:
                self.assertEqual([len(f[k]) for k in sorted(f)], [4, 9, 6])
                data = f[min(f)][:]
            np.testing.assert_array_equal(data["frequency"], 2e-3)
            # which stored step a clustered sample comes from is not known
            self.assertTrue(np.isnan(data["loglikelihood"]).all())
            with open(os.path.join(folder, "P_C_0_GB_T.json")) as f:
                stat = json.load(f)["detection_statistic"]
            np.testing.assert_allclose(stat, [4 / 9, 1.0, 6 / 9])

    def test_samples_of_the_chain_keep_their_likelihood(self):
        samples, inds = _groups([6, 6], [2e-3, 3e-3])
        inds[1, 0] = False                                  # not present in one step
        with tempfile.TemporaryDirectory() as folder:
            writer = _writer(folder, samples, inds)
            writer._save_source_posterior("gb")
            name, = os.listdir(os.path.join(folder, "gb_posteriordir"))
            with h5py.File(os.path.join(folder, "gb_posteriordir", name)) as f:
                first, second = (f[k] for k in sorted(f))
                np.testing.assert_array_equal(first["loglikelihood"], [10, 12, 13, 14, 15])
                np.testing.assert_array_equal(second["logprior"], np.arange(6))


class SaveResidualsTest(unittest.TestCase):
    def _signal(self, settings, seed, dtype):
        rng = np.random.default_rng(seed)
        shape = (3, *np.atleast_1d(settings.basis_shape))
        arr = rng.normal(size=shape).astype(dtype)
        return settings.associated_class(arr, settings), arr

    def _saved(self, data):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "r.h5")
            pp.save_residuals(data, path)
            with h5py.File(path) as f:
                return {k: f[k][:] for k in f}

    def test_the_signal_of_a_domain(self):
        for settings, dtype in ((FDSettings(N=17, df=1e-4, force_backend="cpu"), complex),
                                (WDMSettings(8, 16, 10.0, force_backend="cpu"), float)):
            with self.subTest(type(settings).__name__):
                signal, arr = self._signal(settings, 1, dtype)
                saved = self._saved(signal)
                self.assertEqual(list(saved), ["data"])
                np.testing.assert_array_equal(saved["data"], arr)
                np.testing.assert_array_equal(
                    self._saved(DataResidualArray(signal))["data"], arr)

    def test_the_containers_of_a_run(self):
        settings = FDSettings(N=17, df=1e-4, force_backend="cpu")
        acs, arrays = [], []
        for w in range(2):
            signal, arr = self._signal(settings, w, complex)
            sens = SensitivityMatrixBase(settings, skip_inv_det=True)
            sens.sens_mat = sens.invC = np.ones((3, 17))
            sens.channel_shape = (3,)
            acs.append(AnalysisContainer(signal, sens))
            arrays.append(arr)
        saved = self._saved(AnalysisContainerArray(acs, gpus=None))
        self.assertEqual(sorted(saved), ["residual_0", "residual_1"])
        for w in range(2):
            np.testing.assert_array_equal(saved[f"residual_{w}"], arrays[w])

    def test_anything_else_is_refused(self):
        with self.assertRaises(TypeError):
            self._saved(np.zeros(3))


if __name__ == "__main__":
    unittest.main()
