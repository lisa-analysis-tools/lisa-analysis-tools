#!/usr/bin/env python
"""Start the long runs of the global fit.

    python scripts/runs/launch.py check                  # is everything there for the 3-month run? Nothing is submitted
    python scripts/runs/launch.py run 3mo                # 3 months, from nothing
    python scripts/runs/launch.py check 12mo
    python scripts/runs/launch.py run 12mo --gpus 4      # 1 year, from the 9-month run
    python scripts/runs/launch.py continue --steps 6     # a copy of the 9-month run, a few steps: memory and time
    python scripts/runs/launch.py versions dev           # write the newest commits of the other packages into versions.txt

    --walkers N    4 is the default; 16 and 32 are possible
    --gpus 4       two nodes with two GPUs each; the default is 2, on one node
    --dry          write the launcher and show what would be submitted
    --set K=V      one more setting (repeatable)
    --changed      continue a run although its settings are others than at its start

Fill in site.cfg first. The launchers are those of scripts/flagship, with the paths of site.cfg and the
settings of settings.py. ``changes.txt`` in the folder of a run lists every line that differs from the
original. Calling ``run`` again continues a run that has stopped.
"""
from __future__ import annotations

import argparse
import configparser
import difflib
import getpass
import glob
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts", "flagship")]
import build  # noqa: E402
from settings import settings_for  # noqa: E402

#: per run: the job name in its launcher, how many lines name the output folder, and the parent
RUNS = {
    "3mo": dict(job="gf3mo_flagship", lines=3),
    "9mo": dict(job="gf9mo_v9", lines=6, parent="gf_prod_6mo_v9_4gpu", site="six_month", store="gf_prod_6mo_testing.h5"),
    "12mo": dict(job="gf12mo_flagship", lines=6, parent="gf_prod_9mo_v9_copy", site="nine_month",
                 store="gf_prod_9mo_testing.h5"),
}
STORE = "gf_prod_9mo_testing.h5"
#: entries of site.cfg that may stay empty
MAY_BE_EMPTY = ("before", "sbatch")
VERSIONS = os.path.join(HERE, "versions.txt")
#: every environment variable that lisatools reads; tests/reference keeps the list current
KNOWN = os.path.join(ROOT, "tests", "data", "reference", "knobs.json")
#: names that are put together at run time, as GB_PERMUTE_EVERY, are not in that list
OF_A_BRANCH = re.compile(r"^(GB|VGB|MBH|EMRI|SOBBH|PSD|GALFOR|SGWB)_")
#: of these, the ones that describe the machine and not the run, and some that only the launcher reads
MACHINE = re.compile(r"^(CUDA|SLURM|OMP|OPENBLAS|VECLIB|XLA|LISATOOLS)_|^TMPDIR$")
OF_THE_LAUNCHER = ("NODES", "NGPUS", "PARTITION", "STORE_DIR")
#: what has to be compiled again when it changes
NATIVE = ["*.cu", "*.cxx", "*.cc", "*.cpp", "*.c", "*.hpp", "*.hh", "*.h", "*CMakeLists.txt"]
#: run in the environment of the runs: where every package is, its commit, and the commit it was compiled from
LOOK = """
import importlib.util, os, re, subprocess, sys
for name in sys.argv[1:]:
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        spec = None
    folder = os.path.dirname(os.path.abspath(spec.origin)) if spec and spec.origin else ""
    git = subprocess.run(["git", "-C", folder or "/", "rev-parse", "HEAD"], capture_output=True, text=True)
    path, made = os.path.join(folder, "_version.py"), None
    if folder and os.path.exists(path):
        made = re.search(r"commit_id = '?g?([0-9a-f]{7,})", open(path).read())
    print("LOOK", name, folder or "-", git.stdout.strip()[:8] or "-", made.group(1) if made else "-")
"""


def replace(text: str, old: str, new: str, times: int) -> str:
    """Replace the pattern ``old`` in lines that bash executes; stop if their number is not ``times``."""
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines)
            if re.search(old, line) and (not line.lstrip().startswith("#") or line.startswith("#SBATCH"))]
    if len(hits) != times:
        sys.exit(f"the launcher has {len(hits)} lines with {old!r}, not {times}: launch.py is out of date")
    for i in hits:
        lines[i] = re.sub(old, lambda found: new, lines[i])
    return "\n".join(lines)


def exports(text: str) -> set:
    """The names of the settings that a launcher exports."""
    return {m.group(2) for m in map(build._EXPORT.match, text.split("\n")) if m}


def launcher(site: dict, run: str, name: str, sets: dict) -> tuple[str, str]:
    """The launcher of ``run`` for this machine, and the lines that changed."""
    info, text = RUNS[run], build.build(run)
    original, exported = text, exports(text)
    text = replace(text, r"^source /\S+/bin/activate$",
                   (site["before"] + "\n" if site["before"] else "") + f"source {site['activate']}", 1)
    text = replace(text, "exec sbatch ", f"exec sbatch {site['sbatch']} ".replace("  ", " "), 1)
    text = replace(text, r"^cd /\S+$", f"cd {ROOT}", 1)
    text = replace(text, build._runs.OUTPUT_ROOT, site["output"], info["lines"])
    for key in ("MOJITO_DATA_PATH", "MOJITO_INFO_PATH"):
        text = build.set_export(text, key, site["mojito"])
    text = replace(text, info["job"], name, 3)
    text = replace(text, r"2\) _NGPU_PART=[\w-]+;", f"2) _NGPU_PART={site['partition']};", 1)
    text = replace(text, r"\$\{PARTITION:-[\w-]+\}", site["partition_two_nodes"], 2)
    if "parent" in info:
        text = replace(text, info["parent"], site[info["site"]], 4)
    for key in exported.intersection(sets):    # the others reach the run with the environment of the job
        text = build.set_export(text, key, sets[key])
    # stop at once on a smaller GPU than the settings are made for
    text = replace(text, r"^mkdir -p \$\{STORE_DIR\}$", "mkdir -p ${STORE_DIR}\n"
                   "_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)\n"
                   f"[ \"${{_MEM}}\" -ge {int(site['gpu_memory']) * 1000} ] || {{ echo \"a GPU has ${{_MEM}} MiB, "
                   f"the settings are for {site['gpu_memory']} GB\"; exit 3; }}", 1)
    diff = [line for line in difflib.unified_diff(original.split("\n"), text.split("\n"), lineterm="", n=0)
            if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    return text, "\n".join(diff) + "\n"


def copy_run(source: str, target: str) -> None:
    """Copy a stored run without its pages, archives and logs."""
    def skip(folder, names):
        return [n for n in names if re.search(r"\.(html|tar\.gz|log|csv)$|backup_copy", n)]
    print(f"copying {source} to {target}", flush=True)
    shutil.copytree(source, target, ignore=skip, dirs_exist_ok=True)


def clean_environment(text: str) -> dict:
    """The environment of this shell without settings of lisatools.

    A job inherits the environment. A setting that somebody exported for another fit would reach the run
    without a message, because the launchers leave out what is the default of lisatools.
    """
    with open(KNOWN) as f:
        known = (set(json.load(f)) | exports(text)).union(OF_THE_LAUNCHER)
    left_out = sorted(k for k in os.environ if (k in known or OF_A_BRANCH.match(k)) and not MACHINE.match(k))
    if left_out:
        print("  set in this shell, and not passed on (use --set for a setting of the run): " + " ".join(left_out))
    return {k: v for k, v in os.environ.items() if k not in left_out}


def same_settings(folder: str, now: dict, changed: bool, dry: bool) -> None:
    """Stop if a run would go on with other settings than it was started with."""
    path = os.path.join(folder, "settings.json")
    if os.path.exists(path) and glob.glob(os.path.join(folder, "*_testing.h5")):
        with open(path) as f:
            old = json.load(f)
        found = [f"{k}: {old.get(k, '-')} -> {now.get(k, '-')}" for k in sorted({*old, *now}) if old.get(k) != now.get(k)]
        if found and not changed:
            sys.exit(f"{folder} was started with other settings (then -> now): {'; '.join(found)}. "
                     "Give the same options again, or --changed if it is meant.")
    if not dry:
        with open(path, "w") as f:
            json.dump(now, f, indent=1)


def not_in_the_queue(name: str) -> None:
    """Stop if this run has a job already: two would write into one store."""
    if shutil.which("squeue"):
        jobs = subprocess.run(["squeue", "--noheader", "--user", getpass.getuser(), "--name", name, "--format", "%i %T"],
                              capture_output=True, text=True).stdout.split("\n")[0]
        if jobs.strip():
            sys.exit(f"{name} has a job already ({jobs.strip()}). Wait until it has ended, or cancel it")


def submit(site: dict, run: str, name: str, folder: str, walkers: int, gpus: int, sets: dict, dry: bool,
           changed: bool = False) -> None:
    sets = {**settings_for(run, int(site["gpu_memory"]), walkers, gpus), **sets}
    text, changes = launcher(site, run, name, sets)
    print(f"\n{name}: {walkers} walkers on {gpus} GPUs, {walkers // gpus} on each, in {folder}")
    print("  " + " ".join(f"{k}={v}" for k, v in sets.items()))
    if not dry:
        not_in_the_queue(name)
    os.makedirs(folder, exist_ok=True)
    same_settings(folder, {**sets, "walkers": str(walkers), "gpus": str(gpus)}, changed, dry)
    path = os.path.join(folder, "launcher.sh")
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)
    with open(os.path.join(folder, "changes.txt"), "w") as f:
        f.write(changes + "\nSettings given with the job: "
                + " ".join(f"{k}={v}" for k, v in sets.items()) + "\n")
    env = {**clean_environment(text), **sets, "STORE_DIR": folder.rstrip("/") + "/", "NWALKERS": str(walkers),
           "NGPUS": str(gpus)}
    if dry:
        print(f"  not submitted (--dry); the launcher is {path}")
        return
    subprocess.run([path], cwd=ROOT, env=env, check=True)


def versions() -> dict:
    """``{package: (repository, branch, commit)}`` from versions.txt."""
    with open(VERSIONS) as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    return {name: tuple(rest) for name, *rest in rows}


def write_versions(branch: str) -> None:
    """Write the newest commits of ``branch`` into versions.txt. FastEMRIWaveforms keeps its branch."""
    with open(VERSIONS) as f:
        head = [line for line in f if line.startswith("#")]
    for name, (repository, old, commit) in versions().items():
        # the trunk of GPUBackendTools is called spline
        new = old if name == "few" else "spline" if (name, branch) == ("gpubackendtools", "dev") else branch
        out = subprocess.run(["git", "ls-remote", f"https://github.com/{repository}.git", f"refs/heads/{new}"],
                             capture_output=True, text=True, check=True).stdout.split()
        if not out:
            sys.exit(f"{repository} has no branch {new!r}; versions.txt is as it was")
        head.append(f"{name:<16} {repository:<48} {new:<12} {out[0][:8]}\n")
        print(f"{name}: {old} {commit} -> {new} {out[0][:8]}")
    with open(VERSIONS, "w") as f:
        f.writelines(head)


def check_packages(site: dict, say) -> None:
    """Every package: is it there, is it the right commit, and was it compiled from this code?"""
    wanted = versions()
    names = ["lisatools", *wanted, "phentax", "cupy", "jax", "mpi4py", "mojito"]
    out = subprocess.run(["bash", "-c", f"{site['before'] or ':'}; source {site['activate']} && python - {' '.join(names)}"],
                         input=LOOK, capture_output=True, text=True, cwd=HERE)
    found = [line.split()[1:] for line in out.stdout.split("\n") if line.startswith("LOOK ")]
    if not found:
        say(False, f"Python does not start in the environment: {(out.stderr or out.stdout)[-300:]}")
    for name, folder, commit, made in found:
        if name == "lisatools":
            good = folder == os.path.join(ROOT, "src", "lisatools")
            say(good, f"lisatools is taken from {folder}" + ("" if good else f", not from {ROOT}"))
        elif name in wanted:
            good = commit == wanted[name][2]
            say(good, f"{name} at {commit}" + ("" if good else f", versions.txt has {wanted[name][2]} ({wanted[name][1]})"))
        else:
            say(folder != "-", f"{name} is installed" if folder != "-" else f"{name} is missing")
        if commit != "-" and made != "-":
            change = subprocess.run(["git", "-C", folder, "diff", "--quiet", made, "--", *(f":/{p}" for p in NATIVE)],
                                    capture_output=True)
            if change.returncode:
                say(False, f"{name} was compiled from {made}, and its C++ or CUDA code is another one now: install it again")


def check(site: dict, run: str) -> bool:
    """Everything that can be looked at before a job is submitted."""
    good = True

    def say(ok, what):
        nonlocal good
        good &= bool(ok)
        print(("ok      " if ok else "NOT OK  ") + what)

    empty = [k for k, v in site.items() if not v and k not in MAY_BE_EMPTY]
    if empty:
        say(False, f"site.cfg: fill in {', '.join(empty)}")
        return good
    say(shutil.which("sbatch"), "the command sbatch (Slurm)")
    for key in ("output", "mojito"):
        say(os.path.isdir(site[key]), f"folder {site[key]}")
    for what in ("COMBINED/L1/*.h5", "INSTRUMENT/L1/NOISE_*"):
        say(glob.glob(os.path.join(site["mojito"], "data", what)), f"mojito file data/{what}")
    if os.path.isdir(site["output"]):
        free = shutil.disk_usage(site["output"]).free / 2**30
        say(free > 500, f"{free:.0f} GB free in {site['output']} (500 GB wanted)")
    if "parent" in RUNS[run]:
        path = os.path.join(site["output"], site[RUNS[run]["site"]], RUNS[run]["store"])
        say(os.path.exists(path), f"the run it starts from: {path}")
    launcher(site, run, "check", settings_for(run, int(site["gpu_memory"]), 4, 2))    # stops if it does not fit
    say(os.path.exists(site["activate"]), f"environment {site['activate']}")
    if os.path.exists(site["activate"]):
        check_packages(site, say)
    branch = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    print("        code: " + branch.stdout.strip())
    print(f"everything is there for the {run} run" if good else "see the lines with NOT OK")
    return good


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("check", "run", "continue", "versions"))
    ap.add_argument("which", nargs="?", help="3mo, 9mo or 12mo for `run` and `check`; a branch for `versions`")
    ap.add_argument("--walkers", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=2, choices=(2, 4))
    ap.add_argument("--steps", type=int, default=6, help="for `continue`")
    ap.add_argument("--set", action="append", default=[], metavar="K=V")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--site", default=os.path.join(HERE, "site.cfg"))
    a = ap.parse_args()
    if a.what == "versions":
        return write_versions(a.which or "dev")
    if a.what == "check" and a.which is None:
        a.which = "3mo"
    if (a.what == "continue") != (a.which is None) or a.which not in (None, *RUNS):
        ap.error("`run` needs 3mo, 9mo or 12mo, and `continue` nothing")
    if a.walkers % a.gpus:
        ap.error(f"{a.walkers} walkers cannot be shared equally by {a.gpus} GPUs")
    cfg = configparser.ConfigParser()
    cfg.read(a.site)
    site = dict(cfg["site"])
    if a.what == "check":
        sys.exit(not check(site, a.which))
    empty = [k for k, v in site.items() if not v and k not in MAY_BE_EMPTY]
    if empty:
        sys.exit(f"{a.site}: fill in {', '.join(empty)}")
    more = dict(s.split("=", 1) for s in a.set)
    out, tag = site["output"], f"walkers{a.walkers}" + ("" if a.gpus == 2 else f"_{a.gpus}gpu")
    if a.what == "run":
        info = RUNS[a.which]
        if "parent" in info and not a.dry and not os.path.exists(os.path.join(out, site[info["site"]], info["store"])):
            sys.exit(f"{a.which} starts from {os.path.join(out, site[info['site']], info['store'])}, which is not there")
        submit(site, a.which, f"r{a.which}_{tag}", os.path.join(out, f"gf_prod_{a.which}_{tag}"), a.walkers, a.gpus,
               more, a.dry, a.changed)
    else:
        stored, folder = os.path.join(out, site["nine_month"]), os.path.join(out, f"gf_prod_9mo_memory_{tag}")
        if not os.path.exists(os.path.join(folder, STORE)) and not a.dry:
            if a.walkers == 4:
                copy_run(stored, folder)
            else:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts/fstat_proposal/rescale_store_walkers.py"),
                                stored, folder, "--nwalkers", str(a.walkers), "--base-name", "gf_prod_9mo",
                                "--apply"], check=True)
        # The start of the noise comes from the copy itself. Without one, the recipe would begin with two
        # stages that the run does not have, and the store would refuse it.
        site["six_month"] = RUNS["9mo"]["parent"]    # the copy has its warm start under this name
        submit(site, "9mo", f"memory_{tag}", folder, a.walkers, a.gpus,
               {"NUM_ITERATIONS": str(a.steps), "GF_MONITOR_AFTER_SAVE": "0",
                "GF_SEED_STORE": os.path.join(folder, STORE), **more}, a.dry, a.changed)


if __name__ == "__main__":
    main()
