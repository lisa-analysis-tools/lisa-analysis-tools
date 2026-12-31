"""Two sets of walkers: what the comparison must report, and what it must not."""

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from lisatools.cmd.store import main
from lisatools.globalfit import compare
from lisatools.globalfit import store as store_module
from lisatools.globalfit.compare import compare_walkers, independent_draws
from tests import _stores

NAMES = ["gb", "mbh", "emri", "sobbh", "vgb", "psd", "galfor"]
WALKERS, ROWS = 4, 120
#: Frequencies (mHz) of the galactic binaries; one bin of 1 / Tobs is 0.0122 mHz here.
F0 = (2.0, 3.1, 4.7, 6.3, 7.9)


def setUpModule():
    for patch in (
            mock.patch.object(store_module, "QUIET", 0.0),
            mock.patch.multiple(_stores, NWALKERS=WALKERS, NLEAVES={**_stores.NLEAVES, "gb": 8}),
            mock.patch.dict(_stores.GRID, Nt=1024, min_freq=0.0004)):
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def slow(rng, shape, time):
    """Chains ``[row, ...]`` with mean 0, scatter 1 and this autocorrelation time."""
    step = (time - 1) / (time + 1)
    out = np.empty(shape)
    out[0] = rng.normal(size=shape[1:])
    for row in range(1, shape[0]):
        out[row] = step * out[row - 1] + np.sqrt(1 - step**2) * rng.normal(size=shape[1:])
    return out


class Chains:
    """The cold chains of a run whose walkers all sample one posterior. The tests plant changes."""

    def __init__(self, seed=1, time=1.0, names=NAMES):
        rng = np.random.default_rng(seed)
        self.names, self.coords, self.inds, self.log_like = names, {}, {}, slow(
            rng, (ROWS, WALKERS), time) * 3 - 1e4
        truth = np.random.default_rng(0)            # the sky is the same for every run
        for name in names:
            low, high = np.array(_stores.RANGES[name], dtype=float).T
            leaves = _stores.NLEAVES[name]
            middle = truth.uniform(low + 0.2 * (high - low), high - 0.2 * (high - low),
                                   (leaves, len(low)))
            width = 0.02 * (high - low)
            if name == "gb":
                middle[: len(F0), 1], width[1] = F0, 0.001
            self.coords[name] = middle + width * slow(
                rng, (ROWS, WALKERS, leaves, len(low)), time)
            self.inds[name] = np.ones((ROWS, WALKERS, leaves), dtype=bool)
            if name == "gb":
                self.inds[name][:, :, len(F0):] = False
                for row in range(ROWS):             # the slots of the binaries mean nothing
                    for walker in range(WALKERS):
                        order = rng.permutation(leaves)
                        for part in (self.coords, self.inds):
                            part[name][row, walker] = part[name][row, walker][order]
        self.width = {name: 0.02 * np.ptp(np.array(_stores.RANGES[name], dtype=float), axis=1)
                      for name in names}

    def column(self, branch, name):
        order = _stores.transforms()[branch].input_basis
        return list(order).index(name)

    def store(self, path, **run):
        """Write them into a new store, all rows at once."""
        _stores.make_store(path, 0, self.names, **run).grow(ROWS, None)
        with h5py.File(path, "a") as f:
            root = f["global_fit"]
            root["log_like"][:, 0, 0] = self.log_like
            for name in self.names:
                branch = root["sub_backend"][name]
                branch["d_h"][...], branch["h_h"][...] = 25.0, 25.0
                for part, values in (("chain", self.coords), ("inds", self.inds)):
                    root[part][name][:, 0, 0] = branch[part][:, 0] = values[name]
            root.attrs["iteration"] = ROWS
        return path


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = os.path.join(self.folder, "fit_testing.h5")

    def compare(self, chains, *sets, **options):
        sets = sets or ([0, 1], [2, 3])
        return compare_walkers(chains.store(self.path), sets[0], walkers_b=sets[1], **options)

    # -- what must not be reported ----------------------------------------

    def test_sets_that_agree(self):
        for time in (1.0, 6.0):
            with self.subTest(time):
                found = self.compare(Chains(time=time), discard=0)
                os.remove(self.path)
                self.assertEqual(found.differences, [], str(found))
                self.assertEqual(len(found.only_one), 0)
                self.assertIn("No difference found", str(found))
                table = found.parameters
                self.assertEqual(set(table.branch), set(NAMES))
                self.assertEqual(table[table.branch == "gb"].source.nunique(), len(F0))
                # The stated errors are right: shifts of about one error.
                known = table[table.verdict == "same"]
                self.assertAlmostEqual(np.sqrt(np.mean((known["shift"] / known.error) ** 2)), 0.95,
                                       delta=0.2)

    def test_angles_across_the_boundary(self):
        """A posterior around 0 is in two pieces, near 0 and near a full turn."""
        chains = Chains()
        for branch, name, period in (("gb", "alpha", 2 * np.pi), ("mbh", "alpha", 2 * np.pi),
                                     ("mbh", "psi", np.pi), ("emri", "phiS", 2 * np.pi)):
            column = chains.column(branch, name)
            values = chains.coords[branch][..., column]
            offset = np.random.default_rng(5).normal(scale=0.1, size=values.shape)
            chains.coords[branch][..., column] = offset % period
        found = self.compare(chains)
        self.assertEqual(found.differences, [], str(found))
        table = found.parameters.set_index(["branch", "source", "parameter"])
        for key in (("mbh", 0, "alpha"), ("mbh", 0, "psi"), ("emri", 1, "phiS")):
            self.assertAlmostEqual(table.width[key], 0.1, delta=0.02)   # and not half a turn

        # A real shift across the boundary has the right size and sign.
        os.remove(self.path)
        column = chains.column("mbh", "alpha")
        chains.coords["mbh"][:, 2:, 0, column] = (
            chains.coords["mbh"][:, 2:, 0, column] - 0.3) % (2 * np.pi)
        (row,) = (lambda t: t[t.verdict == "differs"])(self.compare(chains).parameters).itertuples()
        self.assertEqual((row.branch, row.source, row.parameter), ("mbh", 0, "alpha"))
        self.assertAlmostEqual(row.shift, 3, delta=0.5)

    def test_the_two_halves_of_polarisation_and_phase(self):
        """They give the same signal, so it means nothing in which half a walker is."""
        chains = Chains()
        for branch, phase, turn in (("gb", "phi0", np.pi), ("vgb", "phi0", np.pi),
                                    ("sobbh", "phi0", np.pi / 2), ("mbh", "phi_ref", np.pi / 2)):
            psi, phi = (chains.column(branch, name) for name in ("psi", phase))
            values = chains.coords[branch][:, 2:]
            values[..., psi] = (values[..., psi] + np.pi / 2) % np.pi
            values[..., phi] = (values[..., phi] + turn) % (2 * np.pi)
        self.assertEqual(self.compare(chains).differences, [])

    def test_a_chain_that_is_too_slow(self):
        chains = Chains(names=["mbh", "psd"])
        chains.coords["mbh"][:, :, 0] += chains.width["mbh"] * 5 * slow(
            np.random.default_rng(3), (ROWS, WALKERS, 11), 80)
        found = self.compare(chains)
        table = found.parameters
        table = table[(table.branch == "mbh") & (table.source == 0)]
        self.assertGreater((table.verdict == "too slow").sum(), 8)
        self.assertIn("Too slow to compare, below 10 independent draws per walker: mbh 0", str(found))
        self.assertFalse([line for line in found.differences if "different values" in line])

    # -- what must be reported --------------------------------------------

    def test_a_walker_on_a_wrong_island(self):
        chains = Chains()
        name = chains.column("emri", "logm1")
        chains.coords["emri"][:, 3, 1, name] += 8 * chains.width["emri"][name]
        found = self.compare(chains)
        self.assertEqual(found.differences,
                         ["1 sources whose parameters are at different values (emri 1)"])
        (row,) = found.parameters[found.parameters.verdict == "differs"].itertuples()
        self.assertEqual((row.parameter, row.walker), ("logm1", "B3"))
        self.assertAlmostEqual(row.shift, -4, delta=0.5)        # half of the set, 8 widths away
        self.assertIn("emri", str(found).split("Parameters at different values")[1])

    def test_a_binary_at_another_frequency(self):
        """One source in two places: each set has one that the other lacks, close by."""
        chains = Chains()
        moved = np.abs(chains.coords["gb"][:, 2:, :, 1] - F0[2]) < 0.1
        chains.coords["gb"][:, 2:, :, 1] += np.where(moved, 0.04, 0.0)
        found = self.compare(chains)
        self.assertEqual(sorted(found.only_one.only_in), ["A", "B"])
        np.testing.assert_allclose(found.only_one.moved_to, 0.04 * 1e-3 * 81920, atol=0.3)

    def test_a_source_that_one_set_lacks(self):
        chains = Chains()
        for walkers, f0 in ((slice(2, 4), F0[3]), (slice(0, 2), F0[0])):
            gone = np.abs(chains.coords["gb"][:, walkers, :, 1] - f0) < 0.1
            chains.inds["gb"][:, walkers] &= ~gone
        found = self.compare(chains)
        other, row = found.only_one.itertuples()
        self.assertEqual((other.only_in, round(float(other.source), 2)), ("B", F0[0]))
        self.assertEqual((row.branch, row.only_in, row.held_a, row.held_b), ("gb", "A", 1.0, 0.0))
        self.assertAlmostEqual(float(row.source), F0[3], places=2)
        self.assertTrue(np.isnan(row.moved_to) and np.isnan(other.moved_to))    # far from each other
        self.assertEqual(row.snr, 5)
        self.assertIn("2 sources that only one set has", found.differences)
        counts = found.counts[(found.counts.branch == "gb") & (found.counts.mhz == "6 to 8")]
        self.assertEqual((counts.mean_a.item(), counts.mean_b.item()), (2.0, 1.0))
        self.assertTrue(any(line.startswith("number of sources") for line in found.differences))

    def test_a_source_that_is_sometimes_fitted_by_two(self):
        """The second one next to it does not change what is compared, but it is counted."""
        chains, rng = Chains(names=["gb", "psd"]), np.random.default_rng(6)
        for row in range(ROWS):
            for walker in (2, 3):
                if rng.random() < 0.4:
                    coords, inds = (part["gb"][row, walker] for part in (chains.coords, chains.inds))
                    source = np.abs(coords[:, 1] - F0[1]).argmin()
                    empty = np.flatnonzero(~inds)[0]
                    coords[empty], inds[empty] = coords[source], True
                    coords[empty, 1] += 0.004           # four widths, a third of a bin
        found = self.compare(chains)
        self.assertEqual(len(found.only_one), 0)
        self.assertEqual(set(found.parameters.verdict), {"same"}, str(found))
        self.assertRegex(found.differences[0], r"number of sources: gb .*5\.0 and 5\.4")
        counts = found.counts.set_index("mhz").loc["3 to 4"]
        self.assertEqual((counts.mean_a, counts.verdict), (1.0, "differs"))
        self.assertAlmostEqual(counts.mean_b, 1.4, delta=0.1)

    def test_the_noise(self):
        chains = Chains(names=["psd"])
        chains.coords["psd"][:, 2:, 0, 1] += np.log(1.2)        # ln of the acceleration noise
        found = self.compare(chains)
        table = found.noise.set_index(found.noise.mhz.round(3))
        self.assertAlmostEqual(table.ratio.iloc[0], 1 / 1.2**2, delta=0.02)      # at low frequencies
        self.assertAlmostEqual(table.ratio.iloc[-1], 1, delta=0.03)
        self.assertEqual(table.verdict.iloc[0], "differs")
        self.assertTrue(any(line.startswith("noise") for line in found.differences))

        os.remove(self.path)                    # a foreground that is a factor 10**0.1 louder
        chains = Chains(names=["psd", "galfor"])
        chains.coords["galfor"][:, 2:, 0, 0] += 0.1
        table = self.compare(chains).noise
        self.assertLess(table.ratio.min(), 0.9)
        self.assertAlmostEqual(table.ratio.iloc[-1], 1, delta=0.03)

    def test_the_likelihood_and_the_widths(self):
        chains = Chains(names=["mbh", "psd"])
        chains.log_like[:, 2:] -= 12
        name = chains.column("mbh", "dist")
        middle = chains.coords["mbh"][:, 2:, 0, name].mean()
        chains.coords["mbh"][:, 2:, 0, name] += 2 * (chains.coords["mbh"][:, 2:, 0, name] - middle)
        found = self.compare(chains)
        self.assertEqual(found.log_like.verdict.item(), "differs")
        self.assertAlmostEqual(found.log_like["shift"].item(), 4, delta=0.7)
        (row,) = found.parameters[found.parameters.verdict == "wider"].itertuples()
        self.assertEqual((row.branch, row.source, row.parameter), ("mbh", 0, "dist"))
        self.assertAlmostEqual(row.wider, 1 / 3, delta=0.05)

    def test_a_walker_that_never_moved(self):
        chains = Chains(names=["vgb", "psd"])
        chains.coords["vgb"][:, 1, 1, 0] = 5.1          # its mean over 60 rows is not exactly 5.1
        self.assertGreater(np.full(60, 5.1).var(), 0)
        found = self.compare(chains)
        (row,) = found.parameters[found.parameters.verdict == "stuck"].itertuples()
        self.assertEqual((row.branch, row.source, row.parameter), ("vgb", 1, "dist"))
        self.assertIn("A walker never moved in these: vgb 1", str(found))

    # -- two stores, and the rest -----------------------------------------

    def test_two_runs(self):
        other = os.path.join(self.folder, "other_testing.h5")
        Chains(1).store(self.path, random_seed=1)
        swapped = Chains(2)
        for part in (swapped.coords, swapped.inds):         # the sources are in another order
            part["mbh"] = part["mbh"][:, :, ::-1]
        swapped.store(other, random_seed=2)
        found = compare_walkers(self.path, run_b=other)
        self.assertEqual(found.differences, [], str(found))
        self.assertIn("different random seeds: an independent check", found.independence)
        self.assertIn("agreement proves little", compare_walkers(self.path).independence)
        for path, seed, words in ((other, 1, "the same random seed"), (other, None, "does not say")):
            os.remove(path)
            Chains(2, names=["psd"]).store(path, random_seed=seed)
            found = compare_walkers(self.path, run_b=path)
            self.assertIn(words, found.independence)
        self.assertIn("only one run has the branches gb, mbh", found.notes[0])

    def test_runs_on_other_data(self):
        other = os.path.join(self.folder, "other_testing.h5")
        Chains(1, names=["mbh", "psd"]).store(self.path)
        Chains(2, names=["mbh", "psd"]).store(other, data={"factor": 1.1})
        found = compare_walkers(self.path, run_b=other)
        self.assertIsNone(found.log_like)
        self.assertIn("different data", found.notes[0])
        self.assertEqual(found.differences, [])

    def test_what_it_refuses(self):
        path = Chains(names=["psd"]).store(self.path)
        for error, sets in ((ValueError, ([0, 1], [1, 2])), (ValueError, ([0, 0], [1])),
                            (IndexError, ([0], [7])), (ValueError, ([], [1]))):
            with self.assertRaises(error):
                compare_walkers(path, sets[0], walkers_b=sets[1])
        with self.assertRaisesRegex(ValueError, "fewer than four"):
            compare_walkers(path, discard=ROWS - 2)

    def test_large_stores_are_read_in_pieces(self):
        chains = Chains(names=["gb", "psd"])
        path, asked, read = chains.store(self.path), [], store_module.Branch._chain

        def noted(branch, rows, temperature):
            asked.append((len(rows) * WALKERS * branch.nleaves_max * branch.ndim, temperature))
            return read(branch, rows, temperature)

        block = 4 * 8 * 9 * 2                           # two iterations of gb, 72 of psd
        with mock.patch.object(store_module.Branch, "_chain", noted), \
                mock.patch.object(compare, "_BLOCK", block), \
                mock.patch.object(compare, "_MOST", 2 * 20 * 20):
            found = compare_walkers(path, [0, 1], walkers_b=[2, 3], discard=0)
        self.assertEqual({temperature for _, temperature in asked}, {0})
        self.assertLessEqual(max(numbers for numbers, _ in asked), block)
        self.assertLessEqual(found.parameters[found.parameters.branch == "gb"].draws.max(), 40)
        self.assertEqual(found.differences, [])

    def test_the_command(self):
        chains = Chains(names=["mbh", "psd"])
        chains.log_like[:, 2:] -= 12
        chains.store(self.path)

        def run(*arguments):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main([self.path, *arguments])
            return code, out.getvalue(), err.getvalue()

        code, text, _ = run("--compare", "0,1", "2,3")
        self.assertEqual(code, 0)
        self.assertRegex(text, r"A: .*walkers 0, 1, iterations 60 to 119")
        self.assertIn("log-likelihood: +", text)
        self.assertRegex(run("--compare", "0", "1", "--discard", "10")[1], "iterations 10 to 119")
        other = os.path.join(self.folder, "other_testing.h5")
        shutil.copy(self.path, other)
        self.assertIn("other_testing.h5, walkers 0, 1, 2, 3", run("--compare-with", other)[1])
        self.assertRegex(run("--compare-with", other, "--compare", "0,1", "2")[1],
                         r"other_testing.h5, walkers 2,")
        self.assertEqual(run("--compare", "0,1", "1,2")[::2],
                         (1, "lisatools_store: Walkers [1] are in both sets.\n"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main([self.path, "--compare", "0;1", "2"])


class DrawsTest(unittest.TestCase):
    def test_the_number_of_independent_draws(self):
        rng = np.random.default_rng(4)
        for time in (1, 4, 12):
            chains = [slow(rng, (600, 400), time) for _ in range(4)]
            self.assertAlmostEqual(np.median(independent_draws(chains)) * time / 600, 1, delta=0.1)

    def test_a_shift_is_measured_with_the_right_error(self):
        rng = np.random.default_rng(4)
        for time, low, high in ((1, 0.9, 1.0), (8, 0.8, 1.0), (130, 0.5, 1.0)):
            sets = [[slow(rng, (200, 3000), time) for _ in range(2)] for _ in range(2)]
            found = compare._shifts(*sets)
            size = np.sqrt(np.mean((found["shift"] / found["error"]) ** 2))
            self.assertTrue(low < size < high, (time, size))
            self.assertLess((found["verdict"] == "differs").mean(), 1e-2 if time > 100 else 1e-3)

    def test_a_rare_second_mode_is_no_difference_in_width(self):
        """One set has visited it once. That may be chance."""
        rng = np.random.default_rng(4)
        sets = [[rng.normal(size=(300, 1)) for _ in range(2)] for _ in range(2)]
        sets[0][0][100:130] += 12
        found = compare._shifts(*sets)
        self.assertGreater(found["wider"][0], 2)
        self.assertNotEqual(found["verdict"][0], "wider")


if __name__ == "__main__":
    unittest.main()
