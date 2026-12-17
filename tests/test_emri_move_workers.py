"""``parallel="workers"`` of the EMRI move against its threaded path, on CPU with a stand-in generator.

The move's likelihood paths (serial and threads in the main process, one worker process per split) are
driven through ``_compute_like_chunk`` over the stub container of
``test_aca_cpp_likelihood_backend`` and the real C++ STFT kernel. The generator is a deterministic
stand-in for the EMRI waveform (one source per call, scalar floats in), so no waveform package is needed.
"""

import unittest

import numpy as np

from lisatools.analysiscontainer import AnalysisContainerArray
from lisatools.detector import EqualArmlengthOrbits, Orbits
from lisatools.domains import STFTSettings
from lisatools.globalfit.moves.emrispecialmove import EMRISpecialMove
from lisatools.globalfit.moves.multigpumove import MultiGPUMoveBase, resolve_parallel
from lisatools.utils.cardsnapshot import CardSnapshot
from lisatools.utils.cardworkers import Rebuild, as_recipe, build_from_recipe, from_recipe
from tests import test_aca_cpp_likelihood_backend as aca_tests

NCH, NT, NF = 3, 4, 8


def op_has(ctx, name):
    """Whether a worker holds ``ctx.objects[name]``."""
    return name in ctx.objects


class FakeGenerator:
    """One source per call from scalar floats, like the EMRI generator's single-source path."""

    xp = np

    def __init__(self, scale: float = 1.0, settings=None):
        self.scale = scale
        self.settings = settings

    @property
    def kwargs(self):
        return {"scale": self.scale, "settings": self.settings}

    def get_signals_for_residuals(self, a, b, c, shift=0.0):
        """The residual-side signal of one source: a domain signal on the generator's own grid."""
        from lisatools.domains import STFTSignal

        signal, _, _ = self(float(a), float(b), float(c), shift=shift)
        return STFTSignal(signal[0], self.settings)

    def __call__(self, a, b, c, shift=0.0):
        assert all(isinstance(x, float) for x in (a, b, c))
        grid = np.arange(NCH * NT * NF, dtype=float).reshape(1, NCH, NT, NF)
        signal = self.scale * (a * np.cos(b * grid) + 1j * c * np.sin(grid + shift))
        return signal, np.full(1, aca_tests.TestSTFTForwarderRealKernel.DF), np.zeros(1)


class FakeBatchedGenerator(FakeGenerator):
    """The same signals for a whole split in one call, from one array per parameter (the MBH way)."""

    def __call__(self, a, b, c, shift=0.0):
        a, b, c = (
            np.atleast_1d(np.asarray(x, dtype=float))[:, None, None, None] for x in (a, b, c)
        )
        grid = np.arange(NCH * NT * NF, dtype=float).reshape(1, NCH, NT, NF)
        signal = self.scale * (a * np.cos(b * grid) + 1j * c * np.sin(grid + shift))
        n = signal.shape[0]
        return signal, np.full(n, aca_tests.TestSTFTForwarderRealKernel.DF), np.zeros(n)

    def get_signals_for_residuals(self, a, b, c, shift=0.0):
        from lisatools.domains import STFTSignal

        signal, _, _ = self(a, b, c, shift=shift)
        return STFTSignal(signal[0], self.settings)


class _Host(aca_tests._ACSHost):
    worker_pool = AnalysisContainerArray.worker_pool
    _worker_pool = None

    def signal_operation(self, sign, templates, data_index=None):
        """Record what the move applies to the residuals (the stub containers hold no real data)."""
        if not hasattr(self, "applied"):
            self.applied = {}
        (signal,) = templates
        (walker,) = data_index
        self.applied[int(walker)] = (
            sign,
            type(signal).__name__,
            np.array(signal.arr),
            tuple(signal.settings.args),
        )


def make_move(parallel: str, host, move_class=EMRISpecialMove, generator_class=FakeGenerator):
    """The parts of a move its likelihood path reads, without the sampler around it."""
    move = move_class.__new__(move_class)
    MultiGPUMoveBase.__init__(move, acs=host, run_async=False, parallel=parallel)
    move.branch_name = "emri"
    move.waveform_like_method = "__call__"
    move.waveform_like_kwargs = {"shift": 0.25}
    move.waveform_gen_method = "get_signals_for_residuals"
    move.waveform_gen_kwargs = {"shift": 0.5}
    settings = host.settings
    move._waveform_generators = [generator_class(2.0, settings) for _ in range(host.num_splits)]
    if parallel == "workers":
        move._start_workers()
    return move


class ParallelKeyTest(unittest.TestCase):
    def test_resolution(self):
        self.assertEqual(resolve_parallel(None, False), "serial")
        self.assertEqual(resolve_parallel(None, True), "threads")
        self.assertEqual(resolve_parallel("workers", False), "workers")
        self.assertEqual(resolve_parallel("serial", True), "serial")
        with self.assertRaises(ValueError):
            resolve_parallel("processes", True)

    def test_run_threaded_follows_parallel(self):
        for parallel, threaded in (("serial", False), ("threads", True), ("workers", True)):
            base = MultiGPUMoveBase(parallel=parallel)
            self.assertEqual((base.parallel, base.run_threaded), (parallel, threaded))
        self.assertEqual(MultiGPUMoveBase(run_threaded=True).parallel, "threads")


class YamlKeyTest(unittest.TestCase):
    def test_block_accepts_parallel_next_to_run_threaded(self):
        from lisatools.globalfit.stock.l2d.blocks import base
        from lisatools.globalfit.stock.l2d.blocks.emri import EMRIBlock

        def spec(**kwargs):
            return base.ClassSpec(**{"class": "EMRISpecialMove", "kwargs": kwargs})

        checked = base.check_pe_move(
            spec(run_threaded=True, parallel="workers"), EMRIBlock.PE_MOVES
        )
        self.assertIs(checked, EMRISpecialMove)
        with self.assertRaises(Exception):
            base.check_pe_move(spec(paralel="workers"), EMRIBlock.PE_MOVES)


class RecipeTest(unittest.TestCase):
    def test_settings_and_orbits_are_rebuilt(self):
        settings = STFTSettings(
            t0=0.0, dt=10.0, df=1e-3, NT=4, NF=9, min_freq=1e-3, max_freq=8e-3, force_backend="cpu"
        )
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        recipe = as_recipe({"settings": settings, "nested": {"orbits": orbits}, "plain": [1, "a"]})
        self.assertIsInstance(recipe["settings"], Rebuild)
        self.assertIsInstance(recipe["nested"]["orbits"], Rebuild)
        self.assertEqual(recipe["plain"], [1, "a"])
        built = from_recipe(recipe)
        self.assertIsNot(built["settings"], settings)
        self.assertEqual(
            (built["settings"].NT, built["settings"].NF_active), (settings.NT, settings.NF_active)
        )
        self.assertIsInstance(built["nested"]["orbits"], Orbits)
        self.assertTrue(built["nested"]["orbits"].configured)
        gen = build_from_recipe(FakeGenerator, as_recipe(FakeGenerator(3.0, settings).kwargs))
        self.assertEqual((gen.scale, gen.settings.NT), (3.0, settings.NT))


class EMRIMoveWorkersTest(unittest.TestCase):
    NUM_ACS, NUM_SPLITS = 6, 2

    def setUp(self):
        maker = aca_tests.TestSTFTForwarderRealKernel()
        base = maker._make_host(num_acs=self.NUM_ACS, num_splits=self.NUM_SPLITS)
        data, invC, d_d = base._raw
        self.host = _Host(
            base.settings,
            data,
            invC,
            d_d,
            nchannels=NCH,
            num_splits=self.NUM_SPLITS,
            data_dtype=complex,
        )
        self.host._ensure_cpp_splits()
        self.addCleanup(
            lambda: self.host._worker_pool is not None and self.host._worker_pool.close()
        )
        rng = np.random.default_rng(11)
        self.coords = rng.uniform(0.5, 1.5, size=(10, 3))
        self.data_index = rng.integers(0, self.NUM_ACS, size=10).astype(np.int32)

    def test_workers_match_threads_and_serial(self):
        reference = make_move("serial", self.host)._compute_like_chunk(self.coords, self.data_index)
        threads = make_move("threads", self.host)._compute_like_chunk(self.coords, self.data_index)
        np.testing.assert_array_equal(threads, reference)

        move = make_move("workers", self.host)
        self.assertIsInstance(move._snapshot, CardSnapshot)
        with self.assertRaises(RuntimeError):
            move._compute_like_chunk(self.coords, self.data_index)  # nothing loaded yet
        move._snapshot.load_noise()  # as propose does before the first leaf
        move.setup_likelihood_here(None)  # as before each leaf
        workers = move._compute_like_chunk(self.coords, self.data_index)
        np.testing.assert_array_equal(workers, reference)
        self.assertEqual(workers.shape, (10,))
        self.assertGreater(np.ptp(workers), 0.0)

        # a batch that leaves one split without rows
        on_first = self.data_index[self.data_index < self.NUM_ACS // 2]
        coords = self.coords[: len(on_first)]
        np.testing.assert_array_equal(
            move._compute_like_chunk(coords, on_first),
            make_move("serial", self.host)._compute_like_chunk(coords, on_first),
        )

        # the next leaf: the main process changes its residuals, the setup sends them again
        for split in range(self.NUM_SPLITS):
            self.host.linear_data_arr[split] *= 0.5
            self.host.cpp_split(split).d_d = self.host.cpp_split(split).d_d * 0.25
        move._snapshot.mark_stale()  # what the move does when it adds or removes sources
        with self.assertRaises(RuntimeError) as raised:
            move._compute_like_chunk(
                self.coords, self.data_index
            )  # never score against old residuals
        self.assertIn("out of date", str(raised.exception))
        move.setup_likelihood_here(None)
        np.testing.assert_array_equal(
            move._compute_like_chunk(self.coords, self.data_index),
            make_move("serial", self.host)._compute_like_chunk(self.coords, self.data_index),
        )
        self.assertEqual(move._snapshot.release(), [0, 0])

    def test_propose_serves_the_leaves_and_releases_the_workers(self):
        """``propose`` around the parent's: the leaves score current residuals, the workers end empty."""
        from unittest import mock

        from lisatools.globalfit.moves.addremovemove import ResidualAddOneRemoveOneMove

        reference = make_move("serial", self.host).compute_like(self.coords, self.data_index)
        move = make_move("workers", self.host)
        coords, data_index = self.coords, self.data_index
        test = self

        class LeafFailed(Exception):
            pass

        def held_by_workers():
            return move.worker_pool.run(op_has, [(move.branch_name,)] * self.NUM_SPLITS)

        def one_leaf(fail):
            """The parent's ``propose`` reduced to what one leaf does with the likelihood."""

            def propose(self, model, state):
                self.setup_likelihood_here(None)
                test.assertEqual(held_by_workers(), [True] * test.NUM_SPLITS)
                np.testing.assert_array_equal(self.compute_like(coords, data_index), reference)
                if fail:
                    raise LeafFailed()
                return "proposed"

            return propose

        for fail in (False, True):
            with self.subTest(fail=fail):
                with mock.patch.object(ResidualAddOneRemoveOneMove, "propose", one_leaf(fail)):
                    if fail:
                        with self.assertRaises(LeafFailed):
                            move.propose(None, None)
                    else:
                        self.assertEqual(move.propose(None, None), "proposed")
                self.assertEqual(held_by_workers(), [False] * self.NUM_SPLITS)
                with self.assertRaises(RuntimeError) as raised:
                    move.compute_like(coords, data_index)
                self.assertIn("out of date", str(raised.exception))

    def test_bookkeeping_templates_come_from_the_workers(self):
        coords = np.random.default_rng(3).uniform(
            0.5, 1.5, size=(self.NUM_ACS, 3)
        )  # one source per walker
        applied = {}
        for parallel in ("threads", "workers"):
            move = make_move(parallel, self.host)
            if parallel == "workers":
                move._waveform_generators = move._waveform_generators[
                    :1
                ]  # the main process keeps one
                move._snapshot.load_noise()
                move.setup_likelihood_here(None)
                self.assertTrue(move._snapshot.current)
            self.host.applied = {}
            move._apply_cold_chain_sources(coords, sign=-1)
            applied[parallel] = self.host.applied
            if parallel == "workers":
                self.assertFalse(
                    move._snapshot.current
                )  # the residuals changed: reload before scoring
                self.assertEqual(move._snapshot.release(), [0, 0])
        self.assertEqual(sorted(applied["workers"]), list(range(self.NUM_ACS)))
        for walker, (sign, kind, arr, args) in applied["threads"].items():
            w_sign, w_kind, w_arr, w_args = applied["workers"][walker]
            self.assertEqual((w_sign, w_kind, w_args), (sign, kind, args))
            np.testing.assert_array_equal(w_arr, arr)
        self.assertGreater(np.abs(applied["workers"][0][2]).max(), 0.0)

    def test_main_process_keeps_one_replica_with_workers(self):
        from lisatools.globalfit.moves.addremovemove import MultiGPUResidualAddRemoveMove

        for parallel, expected in (("threads", self.NUM_SPLITS), ("workers", 1)):
            move = EMRISpecialMove.__new__(EMRISpecialMove)
            MultiGPUMoveBase.__init__(move, acs=self.host, parallel=parallel)
            move.waveform_gen = FakeGenerator(1.0, self.host.settings)
            self.host.cpp_split = lambda i: type("S", (), {"orbits": None})()
            MultiGPUResidualAddRemoveMove.create_waveform_gen_replicas(move)
            self.assertEqual(len(move.waveform_generators), expected)

    def test_moves_declare_their_support(self):
        from lisatools.globalfit.moves.addremovemove import (
            MultiGPUResidualAddRemoveMove,
            batched_templates,
        )
        from lisatools.globalfit.moves.emrispecialmove import single_source_templates
        from lisatools.globalfit.moves.mbhspecialmove import TDMBHSpecialMove
        from lisatools.globalfit.moves.sobbhspecialmove import SOBBHSpecialMove

        self.assertTrue(EMRISpecialMove.SUPPORTS_WORKERS)
        self.assertTrue(TDMBHSpecialMove.SUPPORTS_WORKERS)
        self.assertIs(EMRISpecialMove.templates_for_split, single_source_templates)
        self.assertIs(TDMBHSpecialMove.templates_for_split, batched_templates)
        for unsupported in (
            MultiGPUResidualAddRemoveMove,
            SOBBHSpecialMove,
        ):  # opt-in, after a check
            move = unsupported.__new__(unsupported)
            MultiGPUMoveBase.__init__(move, acs=self.host, parallel="workers")
            with self.assertRaises(NotImplementedError):
                move._start_workers()

    def test_batched_move_matches_the_kernel_and_the_per_source_move(self):
        """The base class's batched templates (one generator call per split), as the MBH move uses them."""
        from lisatools.globalfit.moves.mbhspecialmove import TDMBHSpecialMove

        move = make_move("workers", self.host, TDMBHSpecialMove, FakeBatchedGenerator)
        move._snapshot.load_noise()
        move.setup_likelihood_here(None)
        workers = move._compute_like_chunk(self.coords, self.data_index)

        # reference: the same batched templates scored by the container's own per-split kernel objects
        positions, intra, _ = self.host.unpack_indices(self.data_index)
        generator = FakeBatchedGenerator(2.0, self.host.settings)
        reference = np.full(len(self.data_index), np.nan)
        for split, rows in enumerate(positions):
            if len(rows) == 0:
                continue
            templates = generator(*self.coords[rows].T, **move.waveform_like_kwargs)
            index = np.asarray(intra[split], dtype=np.int32)
            reference[rows] = self.host.cpp_split(split).compute_signal_likelihood(
                index, index, *templates
            )
        np.testing.assert_array_equal(workers, reference)
        self.assertGreater(np.ptp(workers), 0.0)
        for parallel in ("serial", "threads"):  # the same templates function in the main process
            batched = make_move(parallel, self.host, TDMBHSpecialMove, FakeBatchedGenerator)
            np.testing.assert_array_equal(batched._compute_like_chunk(self.coords, self.data_index), reference)

        # and the per-source move on the same rows: one source per call, stacked, gives the same numbers
        per_source = make_move("serial", self.host)._compute_like_chunk(
            self.coords, self.data_index
        )
        np.testing.assert_array_equal(workers, per_source)

        # batch_size_per_gpu: several chunks per split through the same workers
        move.batch_size_per_gpu = 2
        np.testing.assert_array_equal(move.compute_like(self.coords, self.data_index), reference)
        self.assertEqual(move._snapshot.release(), [0, 0])


if __name__ == "__main__":
    unittest.main()
