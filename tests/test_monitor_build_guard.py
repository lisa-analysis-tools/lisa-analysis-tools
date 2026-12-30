"""THE MONITOR BUILD GUARD (2026-10-20, after the 9mo job-795 OOM on node B).

Mike: "My guess it is the monitor. Can you implement a guard against that".
The kernel OOM killer takes the LARGEST process (a ~70 GB compute rank), and a
dead monitor rank tears the whole job down -- so a monitor build must never
be able to take either with it. Pinned here:

* the child's own limits (``_memprobe.apply_child_limits``): ``oom_score_adj``
  1000 and ``RLIMIT_DATA`` (``RLIMIT_AS`` + the current VmSize before Linux
  4.7), no-ops off Linux -- tested on a fake ``/proc`` everywhere and for real
  on Linux;
* the parent's watchdog (``buildguard.run_build_child``): a real child that
  allocates past a small limit is SIGKILLed (RSS through ``ps`` on macOS,
  ``/proc`` on Linux) and never finishes; the kill goes to the CHILD's pid,
  never this process; a node-available floor and a wall limit abort too; a
  MemoryError / an exception / "nothing built" come back as statuses; a normal
  build reports its peak RSS;
* the monitor rank's loop: an ABORTED build is a warning and the next build
  still runs; a completed one logs ``peak RSS``;
* the child's environment carries no PMI / hydra handles.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

from lisatools.globalfit.monitor import _memprobe as mp
from lisatools.globalfit.monitor import buildguard as bg
from lisatools.globalfit.monitor import rank as mr

LINUX = sys.platform.startswith("linux")

#: The fake builds the child runs. A file of its own (stdlib only) so the
#: child's baseline RSS is the interpreter + lisatools import, nothing else.
FAKES = textwrap.dedent('''
    import os, time

    def ok(run_dir):
        open(os.path.join(run_dir, "built"), "w").write(str(os.getpid()))
        return 1.0

    def nothing(run_dir):
        return None

    def oom(run_dir):
        raise MemoryError("Unable to allocate 900. GiB")

    def boom(run_dir):
        raise RuntimeError("page broke")

    def sleepy(run_dir):
        time.sleep(float(os.environ.get("FAKE_SLEEP", "5")))
        open(os.path.join(run_dir, "finished"), "w").write("1")
        return 1.0

    def grow(run_dir):
        """Touch FAKE_STEP_MB more every FAKE_DT s up to FAKE_MAX_MB, then mark
        the run finished -- a watchdog that works never lets it get there."""
        step = int(os.environ.get("FAKE_STEP_MB", "40")) << 20
        top = int(os.environ.get("FAKE_MAX_MB", "1200")) << 20
        dt = float(os.environ.get("FAKE_DT", "0.05"))
        held, n = [], 0
        while n < top:
            held.append(b"\\x01" * step)          # written, so resident
            n += step
            time.sleep(dt)
        open(os.path.join(run_dir, "finished"), "w").write("1")
        return 1.0

    def report_limits(run_dir):
        """What the child's own process carries (Linux): oom_score_adj and
        the data rlimit, written for the parent to read."""
        import resource
        with open("/proc/self/oom_score_adj") as fh:
            adj = fh.read().strip()
        soft = resource.getrlimit(resource.RLIMIT_DATA)[0]
        open(os.path.join(run_dir, "limits"), "w").write(f"{adj} {soft}")
        return 1.0
''')


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fakes = os.path.join(self.tmp, "fake_builds.py")
        with open(self.fakes, "w") as fh:
            fh.write(FAKES)
        self.run_dir = os.path.join(self.tmp, "run")
        os.makedirs(self.run_dir)
        self.log = open(os.path.join(self.tmp, "child.log"), "w")
        self.addCleanup(self.log.close)

    def popen(self, *a, **k):
        # keep the child's own lines out of the test output (they are in
        # child.log if a test fails)
        return subprocess.Popen(*a, stdout=self.log, stderr=subprocess.STDOUT, **k)

    def target(self, fn):
        return f"{self.fakes}:{fn}"

    def env(self, **kw):
        e = dict(os.environ)
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def run_child(self, fn, *, env=None, **kw):
        kw.setdefault("poll_s", 0.05)
        return bg.run_build_child(self.run_dir, environ=env or self.env(),
                                  target=self.target(fn), popen=self.popen, **kw)

    def child_log(self):
        self.log.flush()
        with open(self.log.name) as fh:
            return fh.read()


# ---------------------------------------------------------------------------
# _memprobe: the probes and the child's own limits
# ---------------------------------------------------------------------------
class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _proc(self, pid, rss_kb=None, vms_kb=None):
        d = os.path.join(self.tmp, str(pid))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "status"), "w") as fh:
            fh.write("Name:\tpython\n")
            if vms_kb is not None:
                fh.write(f"VmSize:\t{vms_kb} kB\n")
            if rss_kb is not None:
                fh.write(f"VmRSS:\t{rss_kb} kB\n")
        return d

    def test_mem_available_reads_meminfo(self):
        p = os.path.join(self.tmp, "meminfo")
        with open(p, "w") as fh:
            fh.write("MemTotal:  1000 kB\nMemFree: 10 kB\nMemAvailable:   2048 kB\n")
        self.assertEqual(mp.mem_available_bytes(meminfo=p), 2048 * 1024)
        self.assertIsNone(mp.mem_available_bytes(meminfo=p + "_absent"))

    def test_rss_reads_proc_status(self):
        self._proc(4242, rss_kb=1536)
        self.assertEqual(mp.rss_bytes(4242, proc_root=self.tmp, allow_ps=False), 1536 * 1024)

    def test_rss_of_this_process_is_positive(self):
        self.assertGreater(mp.rss_bytes() or 0, 10 * 1024 * 1024)

    def test_default_limit_is_min_of_48gb_and_a_quarter_of_available(self):
        self.assertEqual(mp.default_mem_limit_bytes({}, avail=400 * mp.GB), 48 * mp.GB)
        self.assertEqual(mp.default_mem_limit_bytes({}, avail=100 * mp.GB), 25 * mp.GB)
        self.assertEqual(mp.default_mem_limit_bytes({"GF_MONITOR_MEM_LIMIT_GB": "6"},
                                                    avail=400 * mp.GB), 6 * mp.GB)
        with mock.patch.object(mp, "mem_available_bytes", return_value=None):
            self.assertEqual(mp.default_mem_limit_bytes({}), 48 * mp.GB)

    def _limits(self, release="5.15.0-1050-azure", platform="linux"):
        os.makedirs(os.path.join(self.tmp, "self"), exist_ok=True)
        self._proc("self", vms_kb=3 * 1024 * 1024)          # VmSize 3 GiB
        calls = []
        import resource
        out = mp.apply_child_limits(
            5 * mp.GB, platform=platform, proc_root=self.tmp, release=release,
            setrlimit=lambda res, lim: calls.append((res, lim)),
            getrlimit=lambda res: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        return out, calls

    def test_apply_child_limits_linux_writes_oom_score_adj(self):
        out, _ = self._limits()
        with open(os.path.join(self.tmp, "self", "oom_score_adj")) as fh:
            self.assertEqual(fh.read(), "1000")
        self.assertEqual(out["oom_score_adj"], 1000)

    def test_apply_child_limits_sets_rlimit_data_on_a_modern_kernel(self):
        import resource
        out, calls = self._limits()
        self.assertEqual(calls, [(resource.RLIMIT_DATA, (5 * mp.GB, resource.RLIM_INFINITY))])
        self.assertEqual(out["rlimit"], ("RLIMIT_DATA", 5 * mp.GB))

    def test_apply_child_limits_falls_back_to_rlimit_as_plus_vmsize_before_4_7(self):
        import resource
        out, calls = self._limits(release="4.4.0-210-generic")
        self.assertEqual(calls, [(resource.RLIMIT_AS, (8 * mp.GB, resource.RLIM_INFINITY))])
        self.assertEqual(out["rlimit"][0], "RLIMIT_AS")

    def test_apply_child_limits_is_a_noop_off_linux(self):
        out, calls = self._limits(platform="darwin")
        self.assertEqual(calls, [])
        self.assertIsNone(out["oom_score_adj"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "self", "oom_score_adj")))
        self.assertIn("not Linux", out["notes"][0])

    def test_apply_child_limits_survives_an_unwritable_proc(self):
        out = mp.apply_child_limits(mp.GB, platform="linux",
                                    proc_root=os.path.join(self.tmp, "absent"),
                                    setrlimit=lambda *a: None,
                                    getrlimit=lambda r: (-1, -1), release="6.1")
        self.assertIsNone(out["oom_score_adj"])
        self.assertTrue(any("oom_score_adj not raised" in n for n in out["notes"]))


class MemTelemetryTest(unittest.TestCase):
    def test_thresholds_and_format(self):
        st = {"r": 70 * mp.GB, "a": 250 * mp.GB, "t": 0.0}
        tel = mp.MemTelemetry(rss=lambda: st["r"], avail=lambda: st["a"],
                              clock=lambda: st["t"])
        self.assertEqual(tel.maybe_line("r1"),
                         "[GF_MEM] r1 rss 70.0 GB node_avail 250.0 GB")
        st["t"] = 5.0
        st["a"] -= int(2.5 * mp.GB)                       # moved > 2 GB, but 5 s after a line
        self.assertIsNone(tel.maybe_line("r1"))
        st["a"] += int(2.5 * mp.GB)
        st["t"] = 30.0
        st["r"] += int(1.5 * mp.GB)                       # < 2 GB: quiet
        self.assertIsNone(tel.maybe_line("r1"))
        st["a"] -= int(2.5 * mp.GB)                       # node moved > 2 GB
        self.assertIn("node_avail 247.5 GB", tel.maybe_line("r1"))
        st["t"] = 600.0
        self.assertIsNone(tel.maybe_line("r1"))           # 570 s since the last line
        st["t"] = 631.0
        self.assertIsNotNone(tel.maybe_line("r1"))        # the 10-min heartbeat

    def test_nothing_to_say_off_linux(self):
        tel = mp.MemTelemetry(rss=lambda: None, avail=lambda: None)
        self.assertIsNone(tel.maybe_line("r0"))

    def test_the_fanout_serve_path_logs_it(self):
        import inspect

        from lisatools.globalfit.moves import walkerfanout as wf
        src = inspect.getsource(wf.WalkerFanoutMixin.gf_serve)
        self.assertIn("_mem_telemetry(self)", src.split("\n")[1])
        fake = mock.Mock()
        fake.maybe_line.return_value = "[GF_MEM] r3 rss 1.0 GB node_avail 2.0 GB"
        move = mock.Mock()
        move.fanout.rank = 3
        with mock.patch.object(wf, "_MEMTEL", fake), \
                self.assertLogs(wf.logger, level="INFO") as cm:
            wf._mem_telemetry(move)
        fake.maybe_line.assert_called_once_with("r3")
        self.assertIn("[GF_MEM] r3 rss", cm.output[0])

    def test_telemetry_never_raises_into_the_move(self):
        from lisatools.globalfit.moves import walkerfanout as wf
        fake = mock.Mock()
        fake.maybe_line.side_effect = OSError("no /proc")
        with mock.patch.object(wf, "_MEMTEL", fake):
            wf._mem_telemetry(mock.Mock())               # no raise


@unittest.skipUnless(LINUX, "real oom_score_adj / RLIMIT_DATA: Linux only")
class RealLinuxLimitsTest(_Base):
    def test_the_child_raises_its_oom_score_and_caps_its_data(self):
        r = self.run_child("report_limits", limit_bytes=6 * mp.GB)
        self.assertEqual(r.status, "ok", self.child_log())
        with open(os.path.join(self.run_dir, "limits")) as fh:
            adj, soft = fh.read().split()
        self.assertEqual(adj, "1000")
        self.assertEqual(int(soft), 6 * mp.GB)


# ---------------------------------------------------------------------------
# buildguard: the child and its watchdog
# ---------------------------------------------------------------------------
class ChildEnvTest(unittest.TestCase):
    def test_process_manager_handles_are_scrubbed(self):
        env = {"PMI_FD": "7", "PMI_RANK": "5", "PMI_SIZE": "6", "HYDI_CONTROL_FD": "9",
               "PMIX_RANK": "5", "OMPI_COMM_WORLD_RANK": "5", "MPI_LOCALRANKID": "2",
               "GF_MONITOR_ITER": "10", "MOJITO_INFO_PATH": "/x", "PATH": "/bin",
               "CUDA_VISIBLE_DEVICES": ""}
        out = bg.child_env(env)
        self.assertEqual(sorted(out), ["CUDA_VISIBLE_DEVICES", "GF_MONITOR_ITER",
                                       "MOJITO_INFO_PATH", "PATH", "PYTHONUNBUFFERED"])
        self.assertEqual(out["PYTHONUNBUFFERED"], "1")      # a killed child keeps its last lines

    def test_settings_defaults(self):
        s = bg.guard_settings({"GF_MONITOR_TIMEOUT": "1800"}, avail=400 * mp.GB)
        self.assertEqual(s["limit"], 48 * mp.GB)
        self.assertEqual(s["min_avail"], 32 * mp.GB)
        self.assertEqual(s["timeout"], 3600.0)
        self.assertEqual(s["poll_s"], 1.0)
        s = bg.guard_settings({"GF_MONITOR_MIN_AVAIL_GB": "8", "GF_MONITOR_BUILD_TIMEOUT": "0",
                               "GF_MONITOR_MEM_LIMIT_GB": "2"})
        self.assertEqual((s["limit"], s["min_avail"], s["timeout"]), (2 * mp.GB, 8 * mp.GB, 0.0))

    def test_build_child_is_on_by_default(self):
        self.assertTrue(bg.build_child_enabled({}))
        self.assertFalse(bg.build_child_enabled({"GF_MONITOR_BUILD_CHILD": "0"}))


class RunBuildChildTest(_Base):
    def test_a_normal_build_completes_and_reports_its_peak(self):
        r = self.run_child("ok")
        self.assertEqual(r.status, "ok", self.child_log())
        self.assertEqual(r.returncode, 0)
        self.assertGreater(r.peak_rss or 0, 10 * 1024 * 1024)
        with open(os.path.join(self.run_dir, "built")) as fh:
            self.assertEqual(int(fh.read()), r.pid)          # it ran in the CHILD
        self.assertNotEqual(r.pid, os.getpid())

    def test_nothing_built(self):
        self.assertEqual(self.run_child("nothing").status, "nothing")

    def test_a_memory_error_in_the_child_is_a_status(self):
        r = self.run_child("oom")
        self.assertEqual(r.status, "memory")
        self.assertEqual(r.returncode, bg.CHILD_EXIT_MEMORY)

    def test_an_exception_in_the_child_is_a_status(self):
        r = self.run_child("boom")
        self.assertEqual(r.status, "failed")
        self.assertIn("exited 1", r.reason)
        self.assertIn("page broke", self.child_log())

    def test_a_spawn_failure_is_a_status(self):
        def bad(*a, **k):
            raise OSError("fork failed")
        r = bg.run_build_child(self.run_dir, environ=self.env(), popen=bad)
        self.assertEqual(r.status, "spawn_failed")

    def test_the_watchdog_kills_the_child_not_this_process(self):
        killed = []

        def rec(pid):
            killed.append(pid)
            if pid != os.getpid():                         # never kill the test runner
                os.kill(pid, signal.SIGKILL)

        r = self.run_child("sleepy", env=self.env(FAKE_SLEEP=5),
                           rss=lambda pid: 10 * mp.GB, avail=lambda: None,
                           kill=rec, limit_bytes=mp.GB)
        self.assertEqual(killed, [r.pid])
        self.assertNotEqual(r.pid, os.getpid())
        self.assertEqual(r.status, "aborted")
        self.assertEqual(r.abort_rss, 10 * mp.GB)
        self.assertIn("over the 1.0 GB limit", r.reason)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "finished")))
        self.assertEqual(r.returncode, -signal.SIGKILL)

    def test_a_real_child_growing_past_its_limit_is_killed(self):
        """No fakes on the watchdog side: the child's RSS is read from /proc
        (Linux) or ps (macOS) and the default SIGKILL stops it."""
        base = self.run_child("ok").peak_rss or (200 << 20)
        limit = int(base) + (150 << 20)
        st = time.monotonic()
        r = self.run_child("grow", env=self.env(FAKE_STEP_MB=40, FAKE_MAX_MB=1200,
                                                FAKE_DT=0.05),
                           limit_bytes=limit, avail=lambda: None)
        self.assertEqual(r.status, "aborted", (r, self.child_log()))
        self.assertGreater(r.abort_rss, limit)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "finished")))
        self.assertEqual(r.returncode, -signal.SIGKILL)
        self.assertLess(time.monotonic() - st, 60)
        with self.assertRaises(ProcessLookupError):
            os.kill(r.pid, 0)                              # gone, and reaped

    def test_the_node_available_floor_aborts(self):
        r = self.run_child("sleepy", env=self.env(FAKE_SLEEP=5),
                           avail=lambda: 10 * mp.GB, min_avail_bytes=32 * mp.GB)
        self.assertEqual(r.status, "aborted")
        self.assertEqual(r.abort_avail, 10 * mp.GB)
        self.assertIn("below the 32.0 GB floor", r.reason)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "finished")))

    def test_the_wall_limit_stops_a_wedged_build(self):
        r = self.run_child("sleepy", env=self.env(FAKE_SLEEP=30), timeout=1.0,
                           avail=lambda: None)
        self.assertEqual(r.status, "timeout")
        self.assertLess(r.elapsed, 20)

    def test_a_failing_probe_kills_the_child_rather_than_leave_it_unwatched(self):
        def bad_rss(pid):
            raise OSError("/proc went away")

        r = self.run_child("sleepy", env=self.env(FAKE_SLEEP=30), rss=bad_rss,
                           avail=lambda: None)
        self.assertEqual(r.status, "failed")
        self.assertIn("probe failed", r.reason)
        self.assertEqual(r.returncode, -signal.SIGKILL)
        self.assertLess(r.elapsed, 20)

    def test_on_poll_runs_while_the_child_builds(self):
        n = []
        self.run_child("sleepy", env=self.env(FAKE_SLEEP=0.5), on_poll=lambda: n.append(1))
        self.assertGreater(len(n), 2)


# ---------------------------------------------------------------------------
# the monitor rank's loop with the guard
# ---------------------------------------------------------------------------
class _World:
    """One rank's scripted world (same shape as test_monitor_rank's double)."""

    def __init__(self, inbox, barrier_after):
        self.inbox, self.barrier_after, self._tests = list(inbox), barrier_after, 0

    def Get_rank(self):
        return 5

    def iprobe(self, source=None, tag=None):
        return bool(self.inbox) and self.inbox[0] is not None

    def recv(self, source=None, tag=None):
        return self.inbox.pop(0)

    def Ibarrier(self):
        world = self

        class _B:
            def Test(self_inner):
                world._tests += 1
                if world.inbox and world.inbox[0] is None:
                    world.inbox.pop(0)
                    return False
                return world._tests > world.barrier_after
        return _B()


class RankLoopTest(_Base):
    def _notice(self, i):
        return {"saved": i, "store": os.path.join(self.run_dir, "gf.h5"), "dropped": 0}

    def _loop(self, target_seq, env):
        """Two builds (after saves 1 and 2), the child running ``target_seq``
        in order."""
        seq = list(target_seq)

        def run_child(run_dir, **kw):
            return bg.run_build_child(run_dir, target=self.target(seq.pop(0)),
                                      popen=self.popen, poll_s=0.05,
                                      **{k: v for k, v in kw.items() if k != "target"})

        w = _World([self._notice(1), None, self._notice(2), None], barrier_after=3)
        with self.assertLogs(mr.logger, level="INFO") as cm:
            n = mr.run_monitor_rank(w, environ=env, sleep=lambda s: None,
                                    hide_gpus=False, run_child=run_child)
        return n, "\n".join(cm.output)

    def test_an_aborted_build_is_a_warning_and_the_next_build_runs(self):
        env = self.env(GF_MONITOR_AFTER_SAVE=1, GF_MONITOR_ITER=1,
                       GF_MONITOR_MEM_LIMIT_GB=0.0001,     # ~100 kB: any child is over it
                       GF_MONITOR_MIN_AVAIL_GB=0)
        n, out = self._loop(["sleepy", "sleepy"], env)
        self.assertEqual(n, 0)
        self.assertEqual(out.count("ABORTED"), 2, out)
        self.assertIn("build after save 1 ABORTED: child RSS", out)
        self.assertIn("-- the run is unaffected", out)
        self.assertIn("node MemAvailable", out)

    def test_a_completed_build_logs_its_peak_rss_and_counts(self):
        env = self.env(GF_MONITOR_AFTER_SAVE=1, GF_MONITOR_ITER=1, GF_MONITOR_MIN_AVAIL_GB=0)
        n, out = self._loop(["ok", "boom"], env)
        self.assertEqual(n, 1)
        self.assertRegex(out, r"page\+snapshot after save 1 in [\d.]+ s, peak RSS [\d.]+ GB")
        self.assertIn("build after save 2 failed in the child", out)

    def test_the_rank_uses_the_child_unless_told_not_to(self):
        calls = []

        def run_child(run_dir, **kw):
            calls.append(run_dir)
            return bg.BuildResult(status="ok", elapsed=1.0, peak_rss=mp.GB)

        w = _World([self._notice(1), None], barrier_after=2)
        env = {"GF_MONITOR_AFTER_SAVE": "1", "GF_MONITOR_ITER": "1"}
        self.assertEqual(mr.run_monitor_rank(w, environ=env, sleep=lambda s: None,
                                             hide_gpus=False, run_child=run_child), 1)
        self.assertEqual(calls, [self.run_dir])
        # GF_MONITOR_BUILD_CHILD=0: the in-process builder, never the child
        w = _World([self._notice(1), None], barrier_after=2)
        env["GF_MONITOR_BUILD_CHILD"] = "0"
        with mock.patch("lisatools.globalfit.monitor.hooks.build_products",
                        return_value=1.0) as bp:
            mr.run_monitor_rank(w, environ=env, sleep=lambda s: None, hide_gpus=False,
                                run_child=run_child)
        bp.assert_called_once_with(self.run_dir)
        self.assertEqual(calls, [self.run_dir])

    def test_a_guard_that_raises_never_escapes(self):
        def run_child(run_dir, **kw):
            raise RuntimeError("guard broke")

        w = _World([self._notice(1), None], barrier_after=2)
        env = {"GF_MONITOR_AFTER_SAVE": "1", "GF_MONITOR_ITER": "1"}
        with self.assertLogs(mr.logger, level="WARNING") as cm:
            n = mr.run_monitor_rank(w, environ=env, sleep=lambda s: None,
                                    hide_gpus=False, run_child=run_child)
        self.assertEqual(n, 0)
        self.assertIn("guard broke", "\n".join(cm.output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
