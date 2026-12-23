"""``lisatools.utils.cardsnapshot``: the container's residuals and noise in worker processes.

Without cards (two workers, copies through shared memory), and on one card with
``CARDWORKERS_TEST_GPU=<device id>`` (one worker that reads the main process's arrays in place). The real C++
STFT kernel (``STFTDomainWrap``) runs on both sides; the container is the stub of
``test_aca_cpp_likelihood_backend`` (genuine ``AnalysisContainerArray`` methods over plain arrays).
"""

import os
import unittest
from multiprocessing import shared_memory

import numpy as np

from lisatools.domains import STFTSettings
from lisatools.utils.cardsnapshot import CardSnapshot, _card_spec
from lisatools.utils.cardworkers import CardWorkerError, CardWorkerPool
from tests import test_aca_cpp_likelihood_backend as aca_tests


def op_likelihood(ctx, name, data_index, template, start_freqs, start_times):
    group = ctx.objects[name].group
    return np.asarray(
        group.compute_signal_likelihood(data_index, data_index, template, start_freqs, start_times)
    )


def op_has(ctx, name):
    return name in ctx.objects


class CardSnapshotTest(unittest.TestCase):
    NUM_ACS, NUM_SPLITS = 4, 2

    @classmethod
    def setUpClass(cls):
        cls.pool = CardWorkerPool(num_workers=cls.NUM_SPLITS, initializer=None)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def setUp(self):
        self.maker = aca_tests.TestSTFTForwarderRealKernel()
        self.host = self.maker._make_host(num_acs=self.NUM_ACS, num_splits=self.NUM_SPLITS)
        self.host._ensure_cpp_splits()  # as a move's likelihood setup: per-split objects and their data terms
        self.snapshot = CardSnapshot(self.pool, self.host)
        self.addCleanup(self.snapshot.release)

    def _batch_per_split(self, seed=7):
        """Per split: intra-split data index, templates, start frequencies and times (two rows per container)."""
        per = self.NUM_ACS // self.NUM_SPLITS
        out = []
        for split in range(self.NUM_SPLITS):
            _, templ, sf, st = self.maker._batch(per, nb=2 * per, seed=seed + split)
            index = np.tile(np.arange(per, dtype=np.int32), 2)
            out.append((index, templ, sf, st))
        return out

    def _main(self, batches):
        return [
            np.asarray(self.host.cpp_split(s).compute_signal_likelihood(i, i, t, sf, st))
            for s, (i, t, sf, st) in enumerate(batches)
        ]

    def _workers(self, batches):
        return self.pool.run(op_likelihood, [(self.snapshot.name, *b) for b in batches])

    def test_workers_match_the_container(self):
        self.snapshot.load_noise()
        self.snapshot.load_residuals()
        batches = self._batch_per_split()
        for ours, theirs in zip(self._main(batches), self._workers(batches)):
            np.testing.assert_array_equal(theirs, ours)
        self.assertGreater(np.ptp(np.concatenate(self._main(batches))), 0.0)

    def test_reload_follows_the_residuals(self):
        self.snapshot.load_noise()
        self.snapshot.load_residuals()
        batches = self._batch_per_split()
        before = self._workers(batches)
        # the main process changes its residuals in place and recomputes its data terms, as between leaves
        for split in range(self.NUM_SPLITS):
            self.host.linear_data_arr[split] *= 1.5
            self.host.cpp_split(split).d_d = self.host.cpp_split(split).d_d * 2.25
        stale = self._workers(batches)
        for a, b in zip(before, stale):
            np.testing.assert_array_equal(a, b)  # without cards a snapshot: untouched until reloaded
        self.snapshot.load_residuals()
        for ours, theirs, old in zip(self._main(batches), self._workers(batches), before):
            np.testing.assert_array_equal(theirs, ours)
            self.assertFalse(np.array_equal(theirs, old))

    def test_given_data_terms_are_used(self):
        self.snapshot.load_noise()
        shifted = [np.asarray(self.host.cpp_split(s).d_d) + 10.0 for s in range(self.NUM_SPLITS)]
        self.snapshot.load_residuals(d_d=shifted)
        batches = self._batch_per_split()
        for ours, theirs in zip(self._main(batches), self._workers(batches)):
            np.testing.assert_allclose(theirs, ours - 5.0, rtol=0, atol=1e-9)

    def test_release_removes_workspace_and_segments(self):
        self.snapshot.load_noise()
        self.snapshot.load_residuals()
        names = [segment.name for segment in self.snapshot._segments.values()]
        self.assertEqual(len(names), self.NUM_SPLITS)
        self.assertEqual(
            self.pool.run(op_has, [(self.snapshot.name,)] * self.NUM_SPLITS), [True, True]
        )
        self.assertEqual(self.snapshot.release(), [0, 0])
        self.assertEqual(
            self.pool.run(op_has, [(self.snapshot.name,)] * self.NUM_SPLITS), [False, False]
        )
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name)
        self.assertEqual(self.snapshot.release(), [])  # idempotent
        with self.assertRaises(RuntimeError):
            self.snapshot.load_residuals()  # a new block starts with its noise

    def test_order_and_matching_are_checked(self):
        with self.assertRaises(RuntimeError):
            self.snapshot.load_residuals()
        with self.assertRaises(ValueError):
            CardSnapshot(self.pool, self.maker._make_host(num_acs=4, num_splits=1))
        self.host.external_noise_rows = True
        with self.assertRaises(NotImplementedError):
            CardSnapshot(self.pool, self.host)
        with self.assertRaises(NotImplementedError):
            self.snapshot.load_noise()  # also when the container is switched after the snapshot was made
        self.host.external_noise_rows = False

    def test_two_snapshots_share_the_pool(self):
        other_host = self.maker._make_host(num_acs=self.NUM_ACS, num_splits=self.NUM_SPLITS, seed=5)
        other_host._ensure_cpp_splits()
        other = CardSnapshot(self.pool, other_host, name="other-block")
        self.addCleanup(other.release)
        for snapshot in (self.snapshot, other):
            snapshot.load_noise()
            snapshot.load_residuals()
        batches = self._batch_per_split()
        theirs_other = self.pool.run(op_likelihood, [("other-block", *b) for b in batches])
        ours_other = [
            np.asarray(other_host.cpp_split(s).compute_signal_likelihood(i, i, t, sf, st))
            for s, (i, t, sf, st) in enumerate(batches)
        ]
        for a, b in zip(ours_other, theirs_other):
            np.testing.assert_array_equal(b, a)
        for a, b in zip(self._main(batches), self._workers(batches)):
            np.testing.assert_array_equal(b, a)
        other.release()
        self.assertEqual(self.pool.run(op_has, [("likelihood",)] * 2), [True, True])

    def test_worker_error_names_the_missing_noise(self):
        self.snapshot.load_noise()
        # the main side still believes it; the workers have nothing
        self.pool.drop(self.snapshot.name)
        with self.assertRaises(CardWorkerError) as raised:
            self.snapshot.load_residuals()
        self.assertIn("call load_noise first", str(raised.exception))


def op_likelihood_on_card(ctx, name, data_index, template, start_freqs, start_times):
    import cupy

    group = ctx.objects[name].group
    args = [cupy.asarray(a) for a in (data_index, data_index, template, start_freqs, start_times)]
    return cupy.asnumpy(group.compute_signal_likelihood(*args))


@unittest.skipUnless(
    os.environ.get("CARDWORKERS_TEST_GPU"),
    "set CARDWORKERS_TEST_GPU=<device id> to run on that card",
)
class CardSnapshotGPUTest(unittest.TestCase):
    """One card: the worker maps the main process's arrays (CUDA IPC) instead of copying them."""

    NUM_ACS = 4

    @classmethod
    def setUpClass(cls):
        cls.gpu = int(os.environ["CARDWORKERS_TEST_GPU"])
        cls.pool = CardWorkerPool(gpus=[cls.gpu], initializer=None)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def setUp(self):
        import cupy

        self.cupy = cupy
        self.maker = aca_tests.TestSTFTForwarderRealKernel()
        self.host = self._host_on_card()
        self.snapshot = CardSnapshot(self.pool, self.host)
        self.addCleanup(self.snapshot.release)

    def _host_on_card(self, seed=1):
        """The stub container of the tests above with its arrays on the card, carved out of one allocation."""
        cupy, m = self.cupy, self.maker
        data, invC, d_d = m._make_host(num_acs=self.NUM_ACS, num_splits=1, seed=seed)._raw
        settings = STFTSettings(
            t0=0.0, dt=m.DT, df=m.DF, NT=m.NT, NF=m.NFREQ + 1,
            min_freq=m.DF, max_freq=m.NFREQ * m.DF, force_backend="cuda12x",
        )
        host = aca_tests._ACSHost(
            settings, data, invC, d_d, nchannels=m.NCH, num_splits=1, data_dtype=complex
        )
        host.gpus, host.xp = [self.gpu], cupy
        with cupy.cuda.Device(self.gpu):
            cupy.empty(1 << 20, dtype=cupy.uint8)  # freed at once: the pool cuts the two arrays from it
            host.linear_data_arr = [cupy.asarray(host.linear_data_arr[0])]
            host.linear_psd_arr = [cupy.asarray(host.linear_psd_arr[0])]
        host._ensure_cpp_splits()
        return host

    def _batch(self, seed=7):
        _, template, start_freqs, start_times = self.maker._batch(self.NUM_ACS, nb=2 * self.NUM_ACS, seed=seed)
        index = np.tile(np.arange(self.NUM_ACS, dtype=np.int32), 2)
        return index, template, start_freqs, start_times

    def _main(self, host, batch):
        cupy = self.cupy
        index, template, start_freqs, start_times = batch
        with cupy.cuda.Device(self.gpu):
            args = [cupy.asarray(a) for a in (index, index, template, start_freqs, start_times)]
            return cupy.asnumpy(host.cpp_split(0).compute_signal_likelihood(*args))

    def _worker(self, name, batch):
        return self.pool.run(op_likelihood_on_card, [(name, *batch)])[0]

    def _host_arrays(self, host):
        return [self.cupy.asnumpy(a) for a in (host.linear_data_arr[0], host.linear_psd_arr[0])]

    def test_worker_reads_the_main_arrays_and_never_writes_them(self):
        data_spec, noise_spec = (
            _card_spec(a) for a in (self.host.linear_data_arr[0], self.host.linear_psd_arr[0])
        )
        # the case to cover: both arrays in one allocation, at least one away from its start
        self.assertEqual(data_spec[1], noise_spec[1])
        self.assertGreater(max(data_spec[2], noise_spec[2]), 0)
        before = self._host_arrays(self.host)
        self.snapshot.load_noise()
        self.snapshot.load_residuals()
        batch = self._batch()
        ours = self._main(self.host, batch)
        for _ in range(3):
            np.testing.assert_array_equal(self._worker(self.snapshot.name, batch), ours)
        self.assertGreater(np.ptp(ours), 0.0)
        for a, b in zip(before, self._host_arrays(self.host)):
            np.testing.assert_array_equal(b, a)

    def test_reload_follows_the_residuals(self):
        self.snapshot.load_noise()
        self.snapshot.load_residuals()
        batch = self._batch()
        before = self._worker(self.snapshot.name, batch)
        # the main process changes its residuals in place and recomputes its data terms, as between leaves
        self.host.linear_data_arr[0] *= 1.5
        self.host.cpp_split(0).d_d = self.host.cpp_split(0).d_d * 2.25
        self.snapshot.load_residuals()
        theirs = self._worker(self.snapshot.name, batch)
        np.testing.assert_array_equal(theirs, self._main(self.host, batch))
        self.assertFalse(np.array_equal(theirs, before))

    def test_two_snapshots_of_one_container_open_and_close_their_own(self):
        """The MBH and EMRI blocks map the same container: a release must not unmap the other's arrays."""
        other = CardSnapshot(self.pool, self.host, name="other-block")
        self.addCleanup(other.release)
        batch = self._batch()
        ours = self._main(self.host, batch)
        held = []
        for _ in range(3):
            for snapshot in (self.snapshot, other):
                snapshot.load_noise()
                snapshot.load_residuals()
                snapshot.load_residuals()  # every leaf maps the residuals again
            other_held = other.release()
            np.testing.assert_array_equal(self._worker(self.snapshot.name, batch), ours)
            held.append((other_held, self.snapshot.release()))
        self.assertEqual(held[1], held[0])  # nothing piles up from one block to the next
        self.assertEqual(held[2], held[0])


if __name__ == "__main__":
    unittest.main()
