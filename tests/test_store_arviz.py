"""The output of a run for xarray and ArviZ, and R-hat compared with ArviZ."""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import warnings
from unittest import mock

import numpy as np

import lisatools
from lisatools.globalfit import store as store_module
from lisatools.globalfit.compare import effective_draws, r_hat
from tests import _stores
from tests._stores import NAMES, NLEAVES, NWALKERS, make_store
from tests.test_compare_walkers import slow

try:
    import xarray
except ImportError:
    xarray = None
try:
    import arviz
except ImportError:
    arviz = None

ROWS = 9
needs_xarray = unittest.skipIf(xarray is None, "xarray is not installed: lisaanalysistools[arviz]")
needs_arviz = unittest.skipIf(arviz is None, "arviz is not installed: lisaanalysistools[arviz]")


class StoreCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        patch = mock.patch.object(store_module, "QUIET", 0.0)
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.folder)
        cls.path = os.path.join(cls.folder, "fit_testing.h5")
        make_store(cls.path, ROWS)
        cls.run_ = lisatools.open_store(cls.path)


@needs_xarray
class XarrayTest(StoreCase):
    def check(self, data, table, leaf="leaf", prefix=""):
        """The numbers of ``table`` are where they belong, and everywhere else there is NaN."""
        names = [name for name in table if name not in ("iteration", "walker", "leaf")]
        self.assertGreater(len(table), 0)
        for name in names:
            values = data[prefix + name]
            self.assertEqual(values.dims, ("walker", "iteration", leaf))
            picked = values.sel({"walker": xarray.DataArray(table.walker.to_numpy()),
                                 "iteration": xarray.DataArray(table.iteration.to_numpy()),
                                 leaf: xarray.DataArray(table.leaf.to_numpy())})
            np.testing.assert_array_equal(picked, table[name])
            self.assertEqual(int(values.notnull().sum()), len(table))

    def test_a_branch_equals_its_samples(self):
        selections = [{}, {"walker": 2}, {"discard": 2, "thin": 3}, {"basis": "physical"},
                      {"temperature": 1}, {"walker": 1, "discard": 1, "thin": 2, "basis": "physical"}]
        for name in NAMES:
            for selection in selections:
                if name == "line" and "temperature" in selection:
                    continue
                with self.subTest(name, **selection):
                    data = self.run_[name].to_xarray(**selection)
                    table = self.run_[name].samples(**selection)
                    self.check(data, table)
                    self.assertEqual(list(data.data_vars), list(table)[3:])
                    self.assertEqual(data.sizes["leaf"], NLEAVES[name])
                    self.assertEqual(data.sizes["walker"], 1 if "walker" in selection else NWALKERS)
                    self.assertEqual(data.attrs["basis"], selection.get("basis", "sampling"))
        self.assertTrue(self.run_["gb"].to_xarray().f0.isnull().any())      # there are empty slots
        self.check(self.run_["mbh"].to_xarray(inner_products=True),
                   self.run_["mbh"].samples(inner_products=True))

    def test_the_units(self):
        for basis in ("sampling", "physical"):
            data, units = self.run_["mbh"].to_xarray(basis=basis), self.run_["mbh"].units(basis)
            self.assertEqual({name: data[name].attrs.get("units", "") for name in data}, units)
        self.assertEqual(data.m1.attrs["units"], units["m1"])
        self.assertTrue(units["m1"])

    def test_nothing_selected(self):
        data = self.run_["gb"].to_xarray(discard=ROWS)
        self.assertEqual(dict(data.sizes), {"walker": NWALKERS, "iteration": 0, "leaf": NLEAVES["gb"]})
        with self.assertRaisesRegex(IndexError, "the walkers are 0 to 2"):
            self.run_["gb"].to_xarray(walker=3)

    def test_the_whole_run(self):
        selection = {"discard": 2, "thin": 2}
        data = self.run_.to_xarray(basis="physical", **selection)
        for name in NAMES:
            self.check(data, self.run_[name].samples(basis="physical", **selection), f"{name}_leaf",
                       f"{name}_")
            np.testing.assert_array_equal(
                data.n_sources.sel(branch=name).T, self.run_.n_sources(**selection)[name])
        for name in ("log_like", "log_prior"):
            table = getattr(self.run_, name)(**selection)
            np.testing.assert_array_equal(data[name].T, table)
            self.assertEqual(list(data.iteration), list(table.index))

    def test_a_part_of_the_run(self):
        data = self.run_.to_xarray("mbh", walker=1)
        self.assertEqual({name.split("_")[0] for name in data} - {"log", "n"}, {"mbh"})
        self.assertEqual(list(data.walker), [1])
        self.assertEqual(list(data.branch), NAMES)
        np.testing.assert_array_equal(data.log_like[0], self.run_.log_like()[1])
        self.check(data, self.run_["mbh"].samples(walker=1), "mbh_leaf", "mbh_")
        with self.assertRaisesRegex(KeyError, "the branches are gb, vgb"):
            self.run_.to_xarray(["bbh"])


@needs_arviz
class ArvizTest(StoreCase):
    def tree(self, *args, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.run_.to_arviz(*args, **options)

    def test_the_groups(self):
        with self.assertWarnsRegex(UserWarning, "^gb left out: the sources come and go") as caught:
            data = self.run_.to_arviz(discard=1, thin=2)
        self.assertEqual(caught.filename, __file__)
        self.assertEqual(set(data.children), {"posterior", "sample_stats"})
        whole = self.run_.to_xarray(discard=1, thin=2)
        posterior = data["posterior"]
        self.assertEqual(set(posterior.data_vars), {
            name for name in whole if name.split("_")[0] in set(NAMES) - {"gb"}})
        for name in posterior.data_vars:
            self.assertEqual(posterior[name].dims[:2], ("chain", "draw"))
            np.testing.assert_array_equal(posterior[name], whole[name])
            self.assertEqual(posterior[name].attrs, whole[name].attrs)
        stats = data["sample_stats"]
        np.testing.assert_array_equal(stats["lp"], whole.log_like + whole.log_prior)
        np.testing.assert_array_equal(stats["n_sources"], whole.n_sources)

    def test_the_binaries_on_request(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data = self.run_.to_arviz(["gb"], basis="physical")
        self.assertIn("gb_f0", data["posterior"].data_vars)
        self.assertTrue(np.isnan(data["posterior"]["gb_f0"]).any())

    def test_slots_that_are_always_empty(self):
        path = os.path.join(self.folder, "empty_testing.h5")
        real = _stores.state

        def state(row, names):
            out = real(row, names)
            out.branches["line"].inds[:, :, 1] = False
            return out

        with mock.patch.object(_stores, "state", state):
            make_store(path, 5, ["line"])
        data = lisatools.open_store(path).to_arviz()
        self.assertEqual(data["posterior"]["line_leaf"].values.tolist(), [0])

    def test_what_arviz_makes_of_it(self):
        import matplotlib

        matplotlib.use("Agg")
        data = self.tree()
        names = ["mbh_logM", "psd_logSa_a"]
        summary = arviz.summary(data, var_names=names, round_to="none")
        self.assertEqual(list(summary.index), ["mbh_logM[0]", "mbh_logM[1]", "psd_logSa_a[0]"])
        table = self.run_["mbh"].samples()
        self.assertAlmostEqual(summary["mean"]["mbh_logM[1]"], table[table.leaf == 1].logM.mean())
        self.assertEqual(arviz.rhat(data)["mbh_logM"].shape, (NLEAVES["mbh"],))
        self.assertTrue(np.isfinite(arviz.ess(data)["psd_logSa_a"]).all())
        arviz.plot_trace(data, var_names=names)
        arviz.summary(data, group="sample_stats")

    def test_an_old_arviz(self):
        with mock.patch.object(arviz, "__version__", "0.23.4"):
            with self.assertRaisesRegex(ImportError, r"ArviZ 1 or newer, and this is 0\.23\.4"):
                self.run_.to_arviz()


@needs_arviz
class AgainstArvizTest(unittest.TestCase):
    def test_r_hat_and_the_effective_draws(self):
        rng = np.random.default_rng(1)
        for draws in (4, 5, 11, 50, 51, 300):
            for walkers in (1, 2, 4):
                for time in (1, 5, 40):
                    chains = slow(rng, (draws, walkers, 5), time).swapaxes(0, 1)
                    chains[..., 1] += 2 * np.arange(walkers)[:, None]       # they disagree
                    chains[..., 2] *= 1 + np.arange(walkers)[:, None]       # about the width only
                    chains[..., 3] = np.exp(3 * chains[..., 3])             # long tail
                    chains[..., 4] = np.round(5 * chains[..., 4])           # equal numbers
                    with self.subTest(draws=draws, walkers=walkers, time=time):
                        np.testing.assert_allclose(
                            effective_draws(list(chains)),
                            arviz.ess(chains, chain_axis=0, draw_axis=1), rtol=1e-9)
                        if walkers > 1:
                            np.testing.assert_allclose(
                                r_hat(list(chains)),
                                arviz.rhat(chains, chain_axis=0, draw_axis=1), rtol=1e-9)


class WithoutThemTest(StoreCase):
    def test_the_error_names_the_extra(self):
        code = textwrap.dedent(f"""
            import sys

            class Blocked:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] in ("xarray", "arviz"):
                        raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

            sys.meta_path.insert(0, Blocked())
            import lisatools
            run = lisatools.open_store({self.path!r})
            print(run.convergence(discard=0))           # needs neither
            for call in (run.to_xarray, run["mbh"].to_xarray, run.to_arviz):
                try:
                    call()
                except ImportError as exc:
                    assert "lisaanalysistools[arviz]" in str(exc), exc
                else:
                    raise AssertionError(call)
        """)
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True,
                             text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn("independent", out.stdout)


if __name__ == "__main__":
    unittest.main()
