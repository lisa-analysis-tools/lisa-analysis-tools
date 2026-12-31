"""Run every test file in a process of its own, a few at a time, and report time and memory.

    python tests/run_each.py                        # all files, one at a time
    python tests/run_each.py -j 3 tests/test_a*.py  # these files, three at a time

A test file cannot change the environment or the memory of the next one this way. A file that
takes too long or too much memory is stopped, and counts as failed; the others go on. The
report (``--out``) holds the output of every file that failed, a table of all of them, and the
tests that were skipped, with the reason: a test that did not run is not one that passed.
"""

import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time


def group_rss(pgid):
    """Resident memory (GB) of a process group."""
    out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout
    rows = (line.split() for line in out.splitlines())
    return sum(int(r[1]) for r in rows if len(r) == 2 and int(r[0]) == pgid) / 1024**2


class Run:
    def __init__(self, path, out):
        folder, name = os.path.split(path[:-3])
        folder = os.path.basename(folder)
        self.path, self.name = path, name if folder in ("", "tests") else f"{folder}/{name}"
        self.log = os.path.join(out, self.name.replace("/", ".") + ".log")
        self.start, self.peak, self.stopped = time.time(), 0.0, None
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", path],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def stop(self, reason):
        self.stopped = reason
        os.killpg(self.process.pid, signal.SIGKILL)

    def result(self):
        self.seconds = time.time() - self.start
        with open(self.log, errors="replace") as log:
            text = log.read()
        self.failed = list(dict.fromkeys(re.findall(
            r"^(?:FAILED|ERROR|SUBFAILED.*?) (\S+\.py\S*)", text, flags=re.M)))
        # SKIPPED [2] tests/test_x.py:12: reason
        self.skipped = [(int(n), " ".join(reason.split())) for n, reason in re.findall(
            r"^SKIPPED \[(\d+)\] \S+?(?::\d+)?: (.*)$", text, flags=re.M)]
        summary = [x for x in text.splitlines() if re.search(r"\d+ (passed|failed|skipped|error)", x)
                   and not x.startswith("SKIPPED")]
        self.summary = self.stopped or (summary[-1].strip("= ") if summary else f"exit {self.process.returncode}")
        self.ok = self.stopped is None and self.process.returncode in (0, 5)  # 5: no tests in the file
        return self


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("-j", type=int, default=1, help="files at a time")
    parser.add_argument("--timeout", type=float, default=1200, help="seconds per file")
    parser.add_argument("--memory", type=float, default=8, help="GB per file")
    parser.add_argument("--skip", nargs="*", default=[], help="file names to leave out")
    parser.add_argument("--alone", nargs="*", default=[], help="file names to run last, one at a time")
    parser.add_argument("--memory-alone", type=float, default=12, help="GB for each of those")
    parser.add_argument("--out", default="test_report", help="folder for the report")
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    files = args.files or sorted(glob.glob(os.path.join(here, "test_*.py")) +
                                 glob.glob(os.path.join(here, "reference", "test_*.py")))
    waiting = [f for f in files if os.path.basename(f) not in args.skip + args.alone]
    alone = [f for f in files if os.path.basename(f) in args.alone]
    out = os.path.abspath(args.out)
    if not args.files:
        os.chdir(os.path.dirname(here))
    os.makedirs(out, exist_ok=True)
    running, done = [], []
    limit = args.memory
    while waiting or alone or running:
        while waiting and len(running) < args.j:
            running.append(Run(waiting.pop(0), out))
        if alone and not waiting and not running:
            limit = args.memory_alone
            running.append(Run(alone.pop(0), out))
            print(f"     {running[-1].name} starts, alone", flush=True)
        time.sleep(0.5)
        for run in list(running):
            if run.process.poll() is None:
                run.peak = max(run.peak, group_rss(run.process.pid))
                if run.stopped is None and run.peak > limit:
                    run.stop(f"stopped at {run.peak:.1f} GB")
                elif run.stopped is None and time.time() - run.start > args.timeout:
                    run.stop(f"stopped after {args.timeout:.0f} s")
                continue
            running.remove(run)
            done.append(run.result())
            print(f"{'ok  ' if run.ok else 'FAIL'} {run.name}: {run.summary} [{run.peak:.1f} GB]", flush=True)
            for name in [] if run.ok else run.failed[:20]:
                print(f"       {name.split('::', 1)[-1]}", flush=True)
            write_report(done, out)
    print(open(os.path.join(out, "summary.md")).read())
    return any(not r.ok for r in done)


def write_report(done, out):
    """Write the summary and the table. Called after every file, so that a run cut short has one."""
    bad = [r for r in done if not r.ok]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"{len(done)} files, {len(bad)} with failures\n\n")
        if bad:
            f.write("| File | Result | Failed |\n|---|---|---|\n")
            for r in sorted(bad, key=lambda r: r.name):
                names = "<br>".join(x.split("::", 1)[-1] for x in r.failed[:12]) + (" ..." if len(r.failed) > 12 else "")
                f.write(f"| {r.name} | {r.summary} | {names} |\n")
        f.write("\n| Slowest or largest files | s | GB |\n|---|---|---|\n")
        for r in sorted(done, key=lambda r: -max(r.seconds / 60, r.peak))[:25]:
            f.write(f"| {r.name} | {r.seconds:.0f} | {r.peak:.1f} |\n")
        why = {}
        for r in done:
            for n, reason in r.skipped:
                count, names = why.setdefault(reason, [0, []])
                why[reason][0] = count + n
                if r.name not in names:
                    names.append(r.name)
        if why:
            f.write(f"\n{sum(n for n, _ in why.values())} tests skipped\n\n| Tests | Reason | Files |\n|---|---|---|\n")
            for reason, (n, names) in sorted(why.items(), key=lambda x: -x[1][0]):
                text = reason.replace("|", "/")
                f.write(f"| {n} | {text[:160]} | {', '.join(sorted(names)[:4])}{' ...' if len(names) > 4 else ''} |\n")
    with open(os.path.join(out, "all.tsv"), "w") as f:
        f.writelines(f"{r.name}\t{int(r.ok)}\t{r.seconds:.1f}\t{r.peak:.2f}\t{r.summary}\n" for r in sorted(done, key=lambda r: r.name))


if __name__ == "__main__":
    sys.exit(main())
