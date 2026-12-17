"""``lisatools.utils.cardworkers``: the per-card worker processes.

The CPU tests hide every card from their workers. The one GPU test runs only with
``CARDWORKERS_TEST_GPU=<device id>`` and touches that card alone.
"""

import os
import pickle
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

import numpy as np

import lisatools
from lisatools.utils.cardworkers import CardWorkerError, CardWorkerPool, visible_device_for

# ---- operations (module level: a worker imports them by name) ----


def op_identity(ctx, *args, **kwargs):
    return ctx.index, ctx.gpu, args, kwargs


def op_environment(ctx):
    return os.environ.get("CUDA_VISIBLE_DEVICES"), os.path.dirname(lisatools.__file__), os.getpid()


def op_scaled(ctx, values):
    return ctx.objects["scale"] * np.asarray(values)


def op_fail_on(ctx, index):
    if ctx.index == index:
        raise ValueError(f"deliberate failure in worker {ctx.index}")
    return ctx.index


def op_unpicklable_error(ctx):
    class Local(Exception):
        pass

    raise Local("not importable in the main process")


def op_unpicklable_result(ctx):
    return lambda: None


def op_die(ctx):
    os._exit(3)


def op_sleep(ctx, seconds):
    time.sleep(seconds)
    return ctx.index


def op_pci(ctx):
    import cupy

    return (
        cupy.cuda.Device(0).pci_bus_id,
        int(cupy.cuda.runtime.getDeviceCount()),
        float(cupy.arange(4).sum()),
    )


def make_scale(value):
    return float(value)


def init_mark(ctx):
    ctx.objects["initialized"] = True


def op_has(ctx, name):
    return name in ctx.objects


def init_without_proc(ctx):
    """Start-up as on a system without ``/proc`` (macOS): the worker cannot read its resident memory."""
    from lisatools.utils import cardworkers

    def no_proc(path, *args, **kwargs):
        raise FileNotFoundError(path)

    cardworkers.open = no_proc  # found before the built-in by the module's own functions


class VisibleDeviceTest(unittest.TestCase):
    def test_plain_id_when_parent_unset(self):
        self.assertEqual(visible_device_for(5, None), "5")

    def test_index_into_parent_list(self):
        self.assertEqual(visible_device_for(1, "3, 6,7"), "6")
        self.assertEqual(visible_device_for(0, "GPU-74a1c114"), "GPU-74a1c114")

    def test_cpu_path_hides_every_card(self):
        self.assertEqual(visible_device_for(None, None), "")
        self.assertEqual(visible_device_for(None, "0,1"), "")

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            visible_device_for(2, "3,6")
        with self.assertRaises(ValueError):
            visible_device_for(0, "")
        with self.assertRaises(ValueError):
            visible_device_for(-1, None)


class CardWorkerPoolCPUTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = CardWorkerPool(num_workers=3, initializer=init_mark)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_workers_see_no_card_and_this_source_tree(self):
        before = os.environ.get("CUDA_VISIBLE_DEVICES")
        out = self.pool.run(op_environment)
        self.assertEqual([o[0] for o in out], ["", "", ""])
        self.assertEqual({o[1] for o in out}, {os.path.dirname(lisatools.__file__)})
        self.assertEqual(len({o[2] for o in out} | {os.getpid()}), 4)
        self.assertEqual(
            os.environ.get("CUDA_VISIBLE_DEVICES"), before
        )  # the parent's own value is restored

    def test_results_aligned_and_arguments_per_worker(self):
        out = self.pool.run(op_identity, [(10,), (20,), (30,)], {"k": 1})
        self.assertEqual(
            out,
            [(0, None, (10,), {"k": 1}), (1, None, (20,), {"k": 1}), (2, None, (30,), {"k": 1})],
        )
        out = self.pool.run([op_identity] * 3, None, [{"k": i} for i in range(3)])
        self.assertEqual([o[3]["k"] for o in out], [0, 1, 2])

    def test_empty_split_is_skipped(self):
        out = self.pool.run(op_identity, [(1,), (2,), (3,)], positions_per_split=[[0], [], [4, 5]])
        self.assertIsNone(out[1])
        self.assertEqual([out[0][0], out[2][0]], [0, 2])

    def test_wrong_lengths(self):
        with self.assertRaises(ValueError):
            self.pool.run(op_identity, [(1,), (2,)])
        with self.assertRaises(ValueError):
            self.pool.run([op_identity], None)

    def test_initializer_ran_and_objects_persist(self):
        self.assertEqual(self.pool.run(op_has, [("initialized",)] * 3), [True] * 3)
        self.pool.build("scale", make_scale, [(1,), (2,), (3,)])
        out = self.pool.run(op_scaled, [(np.arange(3),)] * 3)
        for i, o in enumerate(out):
            np.testing.assert_array_equal(o, (i + 1) * np.arange(3.0))
        self.assertEqual(self.pool.drop("scale"), [True] * 3)
        self.assertEqual(self.pool.drop("scale"), [False] * 3)

    def test_workers_run_at_the_same_time(self):
        t0 = time.perf_counter()
        self.assertEqual(self.pool.run(op_sleep, [(0.5,)] * 3), [0, 1, 2])
        self.assertLess(time.perf_counter() - t0, 1.2)

    def test_operation_error_is_raised_and_pool_stays_usable(self):
        with self.assertRaises(CardWorkerError) as raised:
            self.pool.run(op_fail_on, [(1,)] * 3)
        self.assertIn("worker 1", str(raised.exception))
        self.assertIn("deliberate failure in worker 1", raised.exception.remote_traceback)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertFalse(self.pool.broken)
        self.assertEqual(self.pool.run(op_fail_on, [(-1,)] * 3), [0, 1, 2])

    def test_errors_and_results_that_do_not_pickle(self):
        with self.assertRaises(CardWorkerError) as raised:
            self.pool.run(op_unpicklable_error)
        self.assertIn("not importable in the main process", str(raised.exception))
        self.assertIsNone(raised.exception.__cause__)
        with self.assertRaises(CardWorkerError):
            self.pool.run(op_unpicklable_result)
        self.assertEqual(self.pool.run(op_fail_on, [(-1,)] * 3), [0, 1, 2])

    def test_pool_is_not_picklable(self):
        with self.assertRaises(TypeError):
            pickle.dumps(self.pool)


class CardWorkerPoolFailureTest(unittest.TestCase):
    def test_dead_worker_breaks_the_pool(self):
        pool = CardWorkerPool(num_workers=2, initializer=None)
        try:
            start = time.perf_counter()
            with self.assertRaises(CardWorkerError) as raised:
                pool.run([op_sleep, op_die], [(5.0,), ()])
            # reported at once, not when the worker that is still computing answers
            self.assertLess(time.perf_counter() - start, 2.5)
            self.assertIn("died (exit code 3)", str(raised.exception))
            self.assertTrue(pool.broken)
            with self.assertRaises(CardWorkerError):
                pool.run(op_identity)
        finally:
            pool.close(timeout=0.5)

    def test_workers_do_not_outlive_a_killed_main_process(self):
        """A main process killed hard (no clean-up runs) while its workers are in the middle of an operation."""
        script = textwrap.dedent("""
            import os, time
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            from lisatools.utils.cardworkers import CardWorkerPool

            def op_pid(ctx):
                return os.getpid()

            def op_sleep(ctx, seconds):
                time.sleep(seconds)

            if __name__ == "__main__":
                pool = CardWorkerPool(num_workers=2, initializer=None)
                print("READY", os.getpid(), *pool.run(op_pid), flush=True)
                pool.run(op_sleep, [(120.0,), (120.0,)])
            """)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "main_with_workers.py")
            with open(path, "w") as f:
                f.write(script)
            child = subprocess.Popen([sys.executable, path], stdout=subprocess.PIPE, text=True)
            try:
                line = child.stdout.readline().split()
                self.assertEqual(line[:1], ["READY"])
                main_pid, workers = int(line[1]), [int(x) for x in line[2:]]
                self.assertEqual(len(workers), 2)
                os.kill(main_pid, signal.SIGKILL)
                child.wait()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and any(
                    os.path.exists(f"/proc/{p}") for p in workers
                ):
                    time.sleep(0.05)
                self.assertFalse([p for p in workers if os.path.exists(f"/proc/{p}")])
            finally:
                child.stdout.close()
                if child.poll() is None:
                    child.kill()

    def test_timeout_breaks_the_pool(self):
        pool = CardWorkerPool(num_workers=2, initializer=None)
        try:
            with self.assertRaises(CardWorkerError):
                pool.run(op_sleep, [(0.1,), (5.0,)], timeout=0.5)
            self.assertTrue(pool.broken)  # the late reply must never be read as a later answer
            with self.assertRaises(CardWorkerError):
                pool.run(op_identity)
        finally:
            pool.close(timeout=0.5)
        self.assertFalse(any(p.is_alive() for p in pool._processes))

    def test_failing_initializer_stops_the_start(self):
        with self.assertRaises(CardWorkerError) as raised:
            CardWorkerPool(num_workers=2, initializer=op_die)
        self.assertIn("before its start-up", str(raised.exception))

    def test_worker_starts_without_proc(self):
        with self.assertLogs("lisatools.utils.cardworkers", "INFO") as logs:
            pool = CardWorkerPool(num_workers=1, initializer=init_without_proc)
        try:
            self.assertIsNone(pool.worker_info[0]["resident_bytes"])
            self.assertIn("resident memory unknown", "\n".join(logs.output))
            self.assertEqual(pool.run(op_identity, [(3,)]), [(0, None, (3,), {})])
        finally:
            pool.close()

    def test_close_is_idempotent_and_refuses_work(self):
        pool = CardWorkerPool(num_workers=1, initializer=None)
        pool.close()
        pool.close()
        with self.assertRaises(CardWorkerError):
            pool.run(op_identity)

    def test_arguments(self):
        with self.assertRaises(ValueError):
            CardWorkerPool()
        with self.assertRaises(ValueError):
            CardWorkerPool(gpus=[1, 1])


@unittest.skipUnless(
    os.environ.get("CARDWORKERS_TEST_GPU"),
    "set CARDWORKERS_TEST_GPU=<device id> to run on that card",
)
class CardWorkerPoolGPUTest(unittest.TestCase):
    def test_worker_is_on_the_requested_card_only(self):
        import cupy

        gpu = int(os.environ["CARDWORKERS_TEST_GPU"])
        pool = CardWorkerPool(
            gpus=[gpu]
        )  # default initializer (plan cache) and the PCI check both run
        try:
            ((pci, count, total),) = pool.run(op_pci)
            self.assertEqual(pci, cupy.cuda.Device(gpu).pci_bus_id)
            self.assertEqual(count, 1)
            self.assertEqual(total, 6.0)
            self.assertEqual(
                pool.worker_info[0]["visible"],
                visible_device_for(gpu, os.environ.get("CUDA_VISIBLE_DEVICES")),
            )
        finally:
            pool.close()


if __name__ == "__main__":
    unittest.main()
