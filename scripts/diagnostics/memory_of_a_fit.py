"""How much memory a global fit takes, step by step.

    python scripts/diagnostics/memory_of_a_fit.py gb_no_fg_lite
    python scripts/diagnostics/memory_of_a_fit.py vgb_lite blank --iterations 2 --out memory.md
    python scripts/diagnostics/memory_of_a_fit.py vgb_lite --lines 15      # which code holds it
    python scripts/diagnostics/memory_of_a_fit.py vgb_lite --set general.nwalkers=2
    python scripts/diagnostics/memory_of_a_fit.py all_sources_lite --without emri --without mbh

Every fit runs in a process of its own, on synthetic data, in one process without MPI. The table has a
row for each step: the memory after it, and the highest value during it. That is the resident memory
of the process, as the system counts it, compiled code included.

``--lines N`` also lists the N lines of Python code that hold the most memory after each step. This
sees the arrays of NumPy, not what compiled code allocates by itself, and it makes the fit slower.

``--limit GB`` stops a fit that takes more, and prints where it was. Without it, a fit that is too large
for the machine can take the whole machine down.

On Linux the highest value is exact. Elsewhere it is read every 20 ms, so a short peak can be missed.
"""

import argparse
import contextlib
import faulthandler
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

FITS = ["blank", "noise_only_lite", "gb_no_fg_lite", "vgb_lite", "all_sources_lite"]
GB = 1e9


def _status(field):
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith(field):
                return int(line.split()[1]) * 1024 / GB


def resident():
    """Resident memory of this process now (GB)."""
    if sys.platform.startswith("linux"):
        return _status("VmRSS:")
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024 / GB


class Peak:
    """The highest resident memory since the last ``reset``."""

    def __init__(self):
        self.exact = sys.platform.startswith("linux")
        self.highest = 0.0
        if not self.exact:
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            self.highest = max(self.highest, resident())
            time.sleep(0.02)

    def reset(self):
        if self.exact:
            with open("/proc/self/clear_refs", "w") as handle:
                handle.write("5")           # sets VmHWM back to the present value
        self.highest = resident()

    def value(self):
        return _status("VmHWM:") if self.exact else max(self.highest, resident())


class Recorder:
    def __init__(self, lines):
        self.rows, self.top, self.lines = [], [], lines
        self.peak = Peak()
        self.start, self.depth = time.time(), 0
        if lines:
            import tracemalloc

            tracemalloc.start(1)

    @contextlib.contextmanager
    def step(self, name):
        """Record what happens inside. Of nested steps, the inner ones are recorded."""
        self.close("")
        try:
            yield
        finally:
            self.close(name)

    def close(self, name):
        now = time.time()
        if name:
            self.rows.append((name, now - self.start, resident(), self.peak.value()))
            print("%-34s %7.1f s   after %5.2f GB   highest %5.2f GB" % self.rows[-1], flush=True)
            if self.lines:
                self.list_lines(name)
        elif self.peak.value() - (self.rows[-1][2] if self.rows else 0) > 0.05 and now - self.start > 0.2:
            self.rows.append(("(in between)", now - self.start, resident(), self.peak.value()))
        self.peak.reset()
        self.start = time.time()

    def list_lines(self, name):
        import tracemalloc

        shot = tracemalloc.take_snapshot()
        found = shot.statistics("lineno")[: self.lines]
        total = sum(s.size for s in shot.statistics("filename"))
        print(f"  {name}: {total / GB:.2f} GB held by Python objects", flush=True)
        for s in found:
            where = s.traceback[0]
            path = "/".join(where.filename.split("/")[-3:])
            print(f"    {s.size / 1e6:8.0f} MB in {s.count:6d}  {path}:{where.lineno}", flush=True)


def stop_above(limit):
    """End this process when it takes more than ``limit`` GB, and print the Python stack."""

    def watch():
        while resident() < limit:
            time.sleep(0.05)
        print(f"STOPPED: more than {limit:g} GB. It was here:", flush=True)
        faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
        sys.stdout.flush()
        os._exit(9)

    threading.Thread(target=watch, daemon=True).start()


def measure(name, iterations, settings, lines, limit=None, without=()):
    """Build and run one fit in this process, and return the rows of its table."""
    if limit:
        stop_above(limit)
    record = Recorder(lines)
    with record.step("import"):
        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.base import StockGlobalFit

    original = StockGlobalFit.make_source_setup, StockGlobalFit.attach_runtime_objects

    knobs = dict(file_store_dir=os.path.join(os.getcwd(), "output"), make_diagnostic_plots=False,
                 data_mode="synthetic")
    with record.step("make the fit"):
        fit = erebor.get_stock(name, **knobs)
        for branch in without:
            fit.remove_branch(branch)
        for path, value in settings.items():
            block, _, field = path.partition(".")
            setattr(getattr(fit, block), field, value)
    with record.step("data and noise"):
        fit.build_general()

    def make_source_setup(self, branch, *args, **kwargs):
        try:
            return original[0](self, branch, *args, **kwargs)
        finally:
            record.close(f"branch {branch}")

    StockGlobalFit.make_source_setup = make_source_setup
    record.close("")
    fit.build()
    record.close("the rest of the build")
    with record.step("residuals and moves"):
        run = fit.prepare()
    loop = run.sample(iterations=iterations, progress=False)
    for i in range(iterations):
        with record.step(f"iteration {i + 1}"):
            next(loop)
    return record.rows


def table(name, rows):
    out = [f"### {name}", "", "| Step | Seconds | After (GB) | Highest (GB) |", "|---|---|---|---|"]
    out += [f"| {step} | {s:.1f} | {after:.2f} | {high:.2f} |" for step, s, after, high in rows]
    out.append(f"| **whole fit** | {sum(r[1] for r in rows):.0f} | | **{max(r[3] for r in rows):.2f}** |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fits", nargs="*", default=FITS, help="Names of stock fits of erebor.")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--lines", type=int, default=0, metavar="N")
    parser.add_argument("--limit", type=float, metavar="GB", help="Stop a fit that takes more.")
    parser.add_argument("--without", action="append", default=[], metavar="BRANCH")
    parser.add_argument("--set", action="append", default=[], metavar="BRANCH.NAME=VALUE",
                        help="A setting, with a value in JSON.")
    parser.add_argument("--out", help="Write the tables to this Markdown file.")
    parser.add_argument("--here", metavar="FILE", help=argparse.SUPPRESS)
    args = parser.parse_args()
    settings = {}
    for item in args.set:
        path, _, value = item.partition("=")
        settings[path] = json.loads(value)

    if args.here:
        rows = measure(args.fits[0], args.iterations, settings, args.lines, args.limit, args.without)
        with open(args.here, "w") as handle:
            json.dump(rows, handle)
        return 0

    tables, failed = [], []
    for name in args.fits:
        print(f"=== {name}", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            result = os.path.join(folder, "rows.json")
            command = [sys.executable, os.path.abspath(__file__), name, "--here", result,
                       "--iterations", str(args.iterations), "--lines", str(args.lines)]
            if args.limit:
                command += ["--limit", str(args.limit)]
            for branch in args.without:
                command += ["--without", branch]
            for item in args.set:
                command += ["--set", item]
            code = subprocess.run(command, cwd=folder).returncode
            if code:
                failed.append(name)
                tables.append(f"### {name}\n\nstopped with code {code}\n")
            else:
                with open(result) as handle:
                    tables.append(table(name, json.load(handle)))
    text = "\n".join(tables)
    print("\n" + text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
