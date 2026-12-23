"""The worker pool over many calls and under hard failures, on CPU (no card is touched).

1. Endurance: many small round trips and a few thousand with a 1 MB array each way; host memory of the main
   process and of the workers before and after (a leak in the pipes or the worker loop would show).
2. A worker killed from outside in the middle of an operation: the call fails at once and the pool is broken.
3. The main process killed hard (SIGKILL) while its workers hold a shared-memory segment: the workers and
   the segment must be gone a few seconds later.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/pool_endurance.py
"""

import os
import signal
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only

import numpy as np

from lisatools.utils.cardworkers import CardWorkerError, CardWorkerPool, _resident_bytes

M = 2**20


def op_echo(ctx, x):
    return x


def op_resident(ctx):
    from lisatools.utils.cardworkers import _resident_bytes

    return _resident_bytes()


def op_sleep(ctx, seconds):
    time.sleep(seconds)
    return os.getpid()


def op_pid(ctx):
    return os.getpid()


def op_segment(ctx, nbytes):
    """Make the worker own a shared-memory segment, as it does for bookkeeping templates."""
    from lisatools.utils.cardsnapshot import WorkerSegment

    segment = ctx.objects.setdefault("segment", WorkerSegment())
    name, _ = segment.write([np.ones(nbytes, dtype=np.uint8)])
    return name


def endurance():
    pool = CardWorkerPool(num_workers=2, initializer=None)
    try:
        for _ in range(200):
            pool.run(op_echo, [(1,), (2,)])
        main0, workers0 = _resident_bytes(), pool.run(op_resident)
        t0 = time.perf_counter()
        n_small = 200_000
        for k in range(n_small):
            out = pool.run(op_echo, [(k,), (k,)])
        t_small = (time.perf_counter() - t0) / n_small
        assert out == [n_small - 1, n_small - 1]
        big = np.arange(M // 8, dtype=np.float64)  # 1 MB
        t0 = time.perf_counter()
        n_big = 3_000
        for _ in range(n_big):
            out = pool.run(op_echo, [(big,), (big,)])
        t_big = (time.perf_counter() - t0) / n_big
        assert np.array_equal(out[1], big)
        main1, workers1 = _resident_bytes(), pool.run(op_resident)
        print(f"endurance: {n_small} round trips to 2 workers at {t_small * 1e6:.0f} microseconds each, then {n_big} "
              f"with 1 MB each way at {t_big * 1e3:.2f} ms each", flush=True)
        print(f"  main process resident: {main0 / M:.0f} -> {main1 / M:.0f} MiB; workers: "
              f"{[round(w / M) for w in workers0]} -> {[round(w / M) for w in workers1]} MiB", flush=True)
    finally:
        pool.close()


def killed_worker():
    pool = CardWorkerPool(num_workers=2, initializer=None)
    try:
        pids = pool.run(op_pid)
        import threading

        threading.Timer(0.5, lambda: os.kill(pids[1], signal.SIGKILL)).start()
        t0 = time.perf_counter()
        try:
            pool.run(op_sleep, [(5.0,), (5.0,)])
            print("worker killed: NO error raised", flush=True)
        except CardWorkerError as error:
            print(f"worker killed from outside mid-operation: error after {time.perf_counter() - t0:.2f} s "
                  f"({str(error).splitlines()[0]}); pool broken: {pool.broken}", flush=True)
    finally:
        pool.close(timeout=1.0)
    alive = [p for p in pids if os.path.exists(f"/proc/{p}")]
    print(f"  workers left after close: {len(alive)}", flush=True)


CHILD = '''
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, {here!r})
import pool_endurance as pe
from lisatools.utils.cardworkers import CardWorkerPool
if __name__ == "__main__":
    pool = CardWorkerPool(num_workers=2, initializer=None)
    names = [r for r in pool.run(pe.op_segment, [(4 * 2**20,), (4 * 2**20,)])]
    pids = pool.run(pe.op_pid)
    print("READY", os.getpid(), *pids, *names, flush=True)
    pool.run(pe.op_sleep, [(60.0,), (60.0,)])
'''


def killed_main():
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "_killed_main_child.py")
    with open(script, "w") as f:
        f.write(CHILD.format(here=here))
    try:
        child = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE, text=True)
        line = child.stdout.readline().split()
        assert line and line[0] == "READY", line
        main_pid, workers, names = int(line[1]), [int(x) for x in line[2:4]], line[4:6]
        exist = [os.path.exists(f"/dev/shm/{n.lstrip('/')}") for n in names]
        os.kill(main_pid, signal.SIGKILL)
        child.wait()
        gone_after = None
        for k in range(100):
            time.sleep(0.1)
            if not any(os.path.exists(f"/proc/{p}") for p in workers):
                gone_after = (k + 1) * 0.1
                break
        time.sleep(1.5)  # the resource tracker removes what the dead processes registered
        left = [os.path.exists(f"/dev/shm/{n.lstrip('/')}") for n in names]
        print(f"main process killed hard while its workers were busy: segments existed {exist}; workers gone after "
              f"{gone_after} s; segments left {left}", flush=True)
    finally:
        os.remove(script)


if __name__ == "__main__":
    endurance()
    killed_worker()
    killed_main()
