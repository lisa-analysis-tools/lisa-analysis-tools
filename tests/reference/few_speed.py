"""Speed and memory of the EMRI templates, with the FastEMRIWaveforms (FEW) that is installed.

FEW 3 and the branch of FEW 2 write their results to a file each, and the third command compares
them::

    python -m tests.reference.few_speed --write few2.pkl --backend cuda12x --table table.h5
    python -m tests.reference.few_speed --write few3.pkl --backend cuda12x --table table.h5
    python -m tests.reference.few_speed --verdict few2.pkl few3.pkl

- *S1:* orbits per second, in the process itself and with 8 worker processes.
- *S2:* direct templates from the parameters to the wavelet grid, 1, 8 and 32 in a call, for 9
  months of data, and the part of FEW alone, up to the modes. The orbits of 8 and more are
  integrated by the workers, as in the long runs; and for comparison without them.
- *S3:* one visit of the EMRI move of the global fit to one source, with a small ensemble.
- *S4:* from the start of a process to its first template. ``--start NAME`` adds it to the file
  under that name; whether the caches are cold is up to the caller.
- The highest use of the GPU's memory.

The sources are drawn as in ``few_versions.py``, the settings are those of ``test_emri.py``. It
needs the file of mode amplitudes. ``--small`` is a quick try on a CPU, whose numbers mean little.
"""

import time

START = time.time()

import argparse     # noqa: E402 - the clock comes first
import contextlib   # noqa: E402
import multiprocessing  # noqa: E402
import os           # noqa: E402
import pickle       # noqa: E402
import resource     # noqa: E402
import signal       # noqa: E402
import sys          # noqa: E402
import threading    # noqa: E402
import traceback    # noqa: E402

import numpy as np  # noqa: E402

from tests.reference.few_versions import (      # noqa: E402
    DT,
    SIZES,
    best,
    end_with_parent,
    lookup_table,
    print_verdicts,
    random_sources,
)
from tests.reference.test_emri_orbit import DAY, SOURCES   # noqa: E402

#: One GB in the unit of ``getrusage``.
GB = 2**30 if sys.platform == "darwin" else 2**20
#: Hours of data, templates in a call, worker processes, and the ensemble of the visit.
LONG = dict(hours=6576, batches=(1, 8, 32), workers=8, rungs=4, walkers=2, repeats=25)
SMALL = dict(hours=720, batches=(1, 2), workers=1, rungs=1, walkers=2, repeats=1)


#: Seconds after which a measurement is given up.
LIMIT = 900


@contextlib.contextmanager
def no_worker_left():
    """Every worker process that is started in this block ends with it, however it ends.

    An error, the end of the time and the signals that can be caught leave the block, and the
    workers are ended and waited for. If this process is killed, they notice it and end themselves.
    """
    from lisatools.sources.emri import direct_signal_gen

    executor = direct_signal_gen.ProcessPoolExecutor

    def watched(*args, **options):
        return executor(*args, initializer=end_with_parent, initargs=(os.getpid(),), **options)

    def leave(number, frame):
        for name in caught:
            signal.signal(name, signal.SIG_IGN)     # once is enough
        raise SystemExit(128 + number)

    caught = {name: signal.getsignal(name) for name in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for name in caught:
        signal.signal(name, leave)
    direct_signal_gen.ProcessPoolExecutor = watched
    try:
        yield
    finally:
        direct_signal_gen.ProcessPoolExecutor = executor
        end_workers()
        for name, handler in caught.items():
            signal.signal(name, handler)


def end_workers():
    """End all worker processes and wait until they are gone."""
    workers = multiprocessing.active_children()
    for worker in workers:
        worker.kill()
    for worker in workers:
        worker.join(30)


class OutOfTime(BaseException):
    """Not an ``Exception``: lisatools would take one for a failure of the workers and go on."""


@contextlib.contextmanager
def time_limit(seconds):
    """Leave the block with :class:`OutOfTime` after ``seconds``."""
    def stop(number, frame):
        raise OutOfTime(f"given up after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


class Device:
    """The clock and the memory of a GPU; on the CPU there is nothing to wait for."""

    def __init__(self, backend):
        self.cupy = None
        if backend != "cpu":
            import cupy

            self.cupy = cupy
            self.start = self.used()

    def used(self):
        free, total = self.cupy.cuda.runtime.memGetInfo()
        return (total - free) / 2**30

    def wait(self):
        if self.cupy is not None:
            self.cupy.cuda.Device().synchronize()

    def time(self, call):
        """Seconds of ``call``, with the work on the GPU."""
        return best(lambda: (call(), self.wait()))

    def highest(self, call):
        """The most memory in use during ``call`` [GB], above that at the start of the process.

        It is that of the whole GPU, so another process on it counts as well.
        """
        if self.cupy is None:
            call()
            return float("nan")
        self.cupy.get_default_memory_pool().free_all_blocks()
        most, done = [self.used()], threading.Event()

        def watch():
            while not done.wait(0.002):
                most[0] = max(most[0], self.used())

        thread = threading.Thread(target=watch)
        thread.start()
        try:
            call()
            self.wait()
        finally:
            done.set()
            thread.join()
        return max(most[0], self.used()) - self.start


def sources(seconds, n, plunging, seed=11):
    """``n`` sources that last longer than ``seconds``, and ``plunging`` that do not."""
    from tests.reference.test_emri_orbit import solve

    last, end = [], []
    for row in random_sources(1000, seed=seed):
        steps = solve(row, seconds)[1]
        (last if steps[-1] >= seconds - 1.0 else end).append(row)
        if len(last) >= n and len(end) >= plunging:
            break
    return np.array(last[:n]), np.array(end[:plunging])


def orbits_here(rows, seconds):
    """S1: seconds for an orbit in this process."""
    from tests.reference.test_emri_orbit import solve

    return best(lambda: [solve(row, seconds) for row in rows]) / len(rows)


def orbits_with(model, rows, seconds, workers):
    """S1: seconds for an orbit when ``workers`` other processes integrate them, as in the long runs."""
    from lisatools.sources.emri.direct_signal_gen import _kill_executor, spawn_executor_without_main
    from lisatools.sources.emri.few_interface import (
        mode_data,
        remove_trajectory_cache,
        trajectory_cache,
        trajectory_worker,
    )

    executor = spawn_executor_without_main(workers, *trajectory_worker(model))
    pool, cache = trajectory_cache(model, workers, executor)

    def together():
        done = cache.precompute(
            lambda *row: mode_data(model, row, T=seconds, dt=DT, mode_selection_threshold=1e-3), rows, pool)
        cache.clear()
        if done["computed"] != len(rows):
            raise RuntimeError(f"the workers integrated {done['computed']} of {len(rows)} orbits")

    try:
        return best(together) / len(rows)
    finally:
        remove_trajectory_cache(model)
        _kill_executor(executor)
        end_workers()


def visit(s, device, rungs, walkers, repeats):
    """S3: seconds and templates of one visit of the EMRI move to source 1.

    The data are the source alone, without noise. The visit makes the eigen table and ``repeats``
    steps for ``rungs * walkers`` chains, in calls of 8 templates, as the long runs do.
    """
    from eryn.moves import EigenAxisMove
    from eryn.prior import ProbDistContainer, uniform_dist

    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.domains import WDMSignal
    from lisatools.globalfit.engine import GlobalFitInfo
    from lisatools.globalfit.moves import EMRIDirectLikeMove
    from lisatools.globalfit.state import EMRIState, GFState
    from lisatools.globalfit.stock.erebor.source_runtime import SourceSignalGen
    from lisatools.globalfit.stock.erebor.transforms import make_emri_transform_container
    from lisatools.sensitivity import XYZ2SensitivityMatrix

    row = SOURCES[1]
    transform = make_emri_transform_container(row[[5, 12]])
    truth = np.atleast_2d(transform.both_inverse_transforms(row.copy()))[0]
    # logm1, m2, a, p0, e0, distance, two pairs of angles, two phases
    half = np.array([1e-3, 1e-2, 1e-3, 1e-3, 1e-3, 0.3, 0.1, 0.1, 0.1, 0.1, 0.3, 0.3])
    rng = np.random.default_rng(4)
    coords = truth + 1e-5 * half * rng.standard_normal((rungs, walkers, 1, truth.size))
    domain = s.general.domain_settings
    engine = SourceSignalGen("emri", transform, s.general, s.config)
    data = s.fast(*row).arr
    containers = []
    for w in range(walkers):
        cold = np.atleast_2d(transform.both_transforms(coords[0, w, 0].copy()))[0]
        container = AnalysisContainer(WDMSignal(data - s.fast(*cold).arr, domain),
                                      XYZ2SensitivityMatrix(domain, model="scirdv1"))
        container.signal_gen = {"emri": engine}
        containers.append(container)
    acs = AnalysisContainerArray(containers)
    betas = 1.5 ** -np.arange(rungs, dtype=float)
    os.environ["EMRI_CHECK_LL"] = "0"       # as in the long runs
    move = EMRIDirectLikeMove(
        "emri", (rungs, walkers, 1, truth.size), s.slow, {}, {}, acs, repeats, transform,
        {"emri": ProbDistContainer({i: uniform_dist(x - h, x + h) for i, (x, h) in enumerate(zip(truth, half))})},
        [(EigenAxisMove(mode="axis"), 1.0)], betas_all=betas[None].copy(), permute_every=0,
        direct_gen=s.fast, batch_max_size=8, name="emri_pe", eigen_refresh_every=1, eigen_table_scope="walker_max")
    state = GFState({"emri": coords[:1].copy()}, inds={"emri": np.ones((1, walkers, 1), dtype=bool)},
                    log_like=np.zeros((1, walkers)), log_prior=np.zeros((1, walkers)), betas=np.ones(1),
                    sub_state_bases={"emri": EMRIState})
    state.sub_states["emri"].betas_all = betas[None].copy()
    state.sub_states["emri"].initialize_tempered(rungs, walkers, 1, truth.size, coords=coords)
    model = GlobalFitInfo(acs, map, np.random.RandomState(1))

    rows, make = [0], s.fast.templates

    def counted(batch, **options):
        rows[0] += len(np.atleast_2d(batch))
        return make(batch, **options)

    s.fast.templates = counted
    seconds = []
    try:
        for _ in range(2):      # the first one compiles and fills the caches
            rows[0] = 0
            start = time.perf_counter()
            state, _ = move.propose(model, state)
            device.wait()
            seconds.append(time.perf_counter() - start)
    finally:
        del s.fast.templates
    sub = state.sub_states["emri"]
    return dict(seconds=seconds[-1], templates=rows[0], fallbacks=int(move.n_batch_fallbacks),
                accepted=float(np.sum(sub.in_model_accepted) / max(1, np.sum(sub.in_model_proposed))))


def write(path, backend, table, small):
    from lisatools.globalfit.recipe import MOJITO_REFERENCE_TIME
    from lisatools.sources.emri.few_interface import import_few, mode_data, mode_model
    from tests.reference.fixed_inputs import DATA_T0
    from tests.reference.test_emri import generators
    from tests.reference.test_emri_orbit import inspiral

    inspiral()      # before the generators: FEW 2 writes into the options that they share
    size = SMALL if small else LONG
    device = Device(backend)
    results = dict(version=import_few("few").__version__, backend=backend, times={}, memory={}, failed={})

    def measure(kind, name, call):
        """One number. A measurement that fails is noted, and the others still count."""
        if kind == "memory" and s is not None and device.cupy is None:
            return
        try:
            with time_limit(LIMIT):
                value = call()
        except (Exception, OutOfTime) as error:     # noqa: BLE001
            traceback.print_exc()
            results["failed"][name] = repr(error)
            if s is not None:           # the next one gets new workers
                s.fast.close_pool()
                s.fast.traj_workers = size["workers"]
            end_workers()
            return
        results[kind][name] = value
        print(f"  {name}: " + (f"{1e3 * value:.4g} ms" if kind == "times" else f"{value:.4g} GB")
              + f" [{time.time() - START:.0f} s]", flush=True)

    s = None

    def load():
        nonlocal s
        with lookup_table(table):
            s = generators(size["hours"], backend)
        s.fast.templates(SOURCES[1:2])

    try:
        measure("memory", "loaded, after one template", lambda: device.highest(load))
        s.fast.traj_workers = size["workers"]
        model = mode_model(s.slow.wave_gen.waveform_gen)
        span = s.general.Tobs + DATA_T0 - MOJITO_REFERENCE_TIME     # the phases start before the data
        rows, plunging = sources(span + 2 * DAY, max(size["batches"]), 1 if small else 4)
        print(f"  {len(rows)} sources that last, {len(plunging)} that plunge in the data", flush=True)

        def templates(batches):
            for batch in batches:
                workers = s.fast.traj_workers
                ok = s.fast.templates(batch)[1]
                if not ok.all():
                    raise RuntimeError(f"{(~ok).sum()} of {len(ok)} sources were refused")
                if s.fast.traj_workers != workers:
                    raise RuntimeError("the workers failed, and the orbits were integrated without them")

        def without_workers(call):
            s.fast.traj_workers = 0
            try:
                return call()
            finally:
                s.fast.traj_workers = size["workers"]

        for n in size["batches"]:
            batches = [rows[i:i + n] for i in range(0, min(len(rows), max(n, 8)), n)]
            measure("memory", f"templates, {n} in a call", lambda: device.highest(lambda: templates(batches[:1])))
            measure("times", f"S2 a template, {n} in a call",
                    lambda: device.time(lambda: templates(batches)) / sum(map(len, batches)))
            if n >= max(2, size["workers"]):
                measure("times", f"S2 a template, {n} in a call, no workers", lambda: without_workers(
                    lambda: device.time(lambda: templates(batches)) / sum(map(len, batches))))
        if len(plunging):
            measure("times", "S2 a template of a source that plunges, 1 in a call",
                    lambda: device.time(lambda: templates(plunging[:, None])) / len(plunging))
        measure("times", "S2 the modes alone", lambda: device.time(
            lambda: [mode_data(model, row, T=span, dt=DT, mode_selection_threshold=1e-3) for row in rows[:8]])
            / len(rows[:8]))
        results["kernel"] = not s.fast.direct._kernel_fallback_warned
        s.fast.close_pool()     # it starts again for the visit
        end_workers()
        measure("times", "S1 an orbit over the data", lambda: orbits_here(rows[:8], span))
        measure("times", f"S1 the same, {len(rows)} orbits with {size['workers']} workers",
                lambda: orbits_with(model, rows, span, size["workers"]))

        def one_visit():
            results["visit"] = done = visit(s, device, size["rungs"], size["walkers"], size["repeats"])
            print("  visit:", done, flush=True)
            return done["seconds"] / done["templates"]

        measure("times", "S3 a visit of the EMRI move, for one template", one_visit)
        measure("memory", "a visit", lambda: device.highest(lambda: visit(s, device, size["rungs"], size["walkers"], 1)))
        s.fast.close_pool()
    finally:
        end_workers()
        update(path, results)       # what there is, also when the process has to end
    print(f"  highest use of the computer's memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB:.1f} GB")
    if results["failed"]:
        sys.exit("failed: " + "; ".join(f"{name}: {error}" for name, error in results["failed"].items()))


def start(path, name, backend, table):
    """S4: the time from the start of this process to the first template."""
    from tests.reference.test_emri import NT, generators

    device = Device(backend)
    with lookup_table(table):
        s = generators(NT, backend)
    loaded = time.time() - START
    s.fast.templates(SOURCES[1:2])
    device.wait()
    print(f"  first template after {time.time() - START:.1f} s, {loaded:.1f} s of them to load")
    update(path, {"start": {name: time.time() - START}})


def update(path, new):
    """Add ``new`` to the results in the file."""
    old = {}
    if os.path.exists(path):
        with open(path, "rb") as fh:
            old = pickle.load(fh)
    if "start" in new:
        new = {"start": {**old.get("start", {}), **new["start"]}}
    with open(path, "wb") as fh:
        pickle.dump({**old, **new}, fh)
    print("wrote", path)


def verdicts(old, new, slower=1.05):
    """``(test, what, value, limit, ok)``: nothing may be more than 5 % above the old version."""
    def ratios(kind, names, unit, factor):
        a, b = old.get(kind, {}), new.get(kind, {})
        for name in dict.fromkeys([*a, *b]):
            test, what = names(name)
            if name not in a or name not in b:
                yield test, what, f"not measured with the {'old' if name not in a else 'new'} one", f"{slower:g}", False
                continue
            value = f"{factor * a[name]:.4g} -> {factor * b[name]:.4g} {unit}, {b[name] / a[name]:.2f} of the old one"
            if test == "S1":
                value += f" ({1 / a[name]:.0f} -> {1 / b[name]:.0f} per second)"
            yield test, what, value, f"{slower:g}", bool(b[name] <= slower * a[name])

    yield from ratios("times", lambda name: (name[:2], name[3:]), "ms", 1e3)
    yield from ratios("start", lambda name: ("S4", f"first template of a process, {name}"), "s", 1)
    if new.get("backend") != "cpu":
        yield from ratios("memory", lambda name: ("mem", f"highest use of the GPU, {name}"), "GB", 1)
    for which, few in (("old", old), ("new", new)):
        if "visit" in few:
            n = few["visit"]["fallbacks"]
            yield "S3", f"calls of the visit that the slow waveform had to make, {which}", str(n), "0", n == 0
        if "kernel" in few:
            yield ("S2", f"the compiled kernel made the templates, {which}", "yes" if few["kernel"] else "no", "yes",
                   few["kernel"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", metavar="FILE")
    parser.add_argument("--start", metavar="NAME", help="only the time to the first template, under this name")
    parser.add_argument("--backend", default="cpu", help="for example cuda12x")
    parser.add_argument("--table", metavar="FILE", help="lookup table, built there when it is missing")
    parser.add_argument("--small", action="store_true", help="a quick try")
    parser.add_argument("--verdict", nargs=2, metavar=("OLD", "NEW"))
    options = parser.parse_args()
    if options.small:
        SIZES.update(seconds=0.1, repeats=1)
    if options.verdict:
        print_verdicts(verdicts(*(pickle.load(open(path, "rb")) for path in options.verdict)))
    else:
        with no_worker_left():
            if options.start:
                start(options.write, options.start, options.backend, options.table)
            else:
                write(options.write, options.backend, options.table, options.small)
