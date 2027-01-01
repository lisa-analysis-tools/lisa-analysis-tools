#!/usr/bin/env python
"""The runs of October again, with the repairs.

    python scripts/repaired_runs/launch.py check               # nothing is submitted
    python scripts/repaired_runs/launch.py run 3mo             # 3 months, from nothing
    python scripts/repaired_runs/launch.py run 12mo --gpus 4   # 1 year, from the 9-month run
    python scripts/repaired_runs/launch.py density             # two short jobs: old and new density
    python scripts/repaired_runs/launch.py continue --steps 6  # a copy of the 9-month run: memory and time

    --walkers N    4 is the default; 16 and 32 are possible
    --gpus 4       two nodes with two GPUs each; the default is 2, on one node
    --dry          write the launcher and show what would be submitted
    --set K=V      one more setting (repeatable)

Fill in site.cfg first. The launchers are those of scripts/flagship, with the paths of site.cfg and the
settings of settings.py. ``changes.txt`` in the folder of a run lists every line that differs from the
original. Calling ``run`` again continues a run that has stopped.
"""
from __future__ import annotations

import argparse
import configparser
import difflib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "flagship"))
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
#: steps of a short continuation, and how often the warm start is fitted again in it
DENSITY = {"NUM_ITERATIONS": "40", "GB_WARM_SELF_EVERY_PE": "8", "GB_WARM_SELF_ADOPT_LAG": "0"}


#: the commits of the other packages in October (tag milestone/aspen)
COMMITS = {"eryn": "5d2f24c4", "gbgpu": "53c21b18", "gpubackendtools": "7221c7d4", "bbhx": "3673c2cd", "few": "cc640509"}
#: run in the environment of the runs: where every package is, and its commit
LOOK = """
import importlib.util, os, subprocess
for name in ("lisatools", "eryn", "gbgpu", "gpubackendtools", "bbhx", "few", "phentax", "cupy", "jax", "mpi4py"):
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        spec = None
    folder = os.path.dirname(os.path.abspath(spec.origin)) if spec and spec.origin else ""
    git = subprocess.run(["git", "-C", folder or "/", "rev-parse", "HEAD"], capture_output=True, text=True)
    print("LOOK", name, folder or "-", git.stdout.strip()[:8] or "-")
"""


def replace(text: str, old: str, new: str, times: int) -> str:
    """Replace ``old`` in lines that bash executes; stop if their number is not ``times``."""
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines)
            if old in line and (not line.lstrip().startswith("#") or line.startswith("#SBATCH"))]
    if len(hits) != times:
        sys.exit(f"the launcher has {len(hits)} lines with {old!r}, not {times}: launch.py is out of date")
    for i in hits:
        lines[i] = lines[i].replace(old, new)
    return "\n".join(lines)


def launcher(site: dict, run: str, name: str, sets: dict) -> tuple[str, str]:
    """The launcher of ``run`` for this machine, and the lines that changed."""
    info, original = RUNS[run], build.build(run)
    exports = {m.group(2) for m in map(build._EXPORT.match, original.split("\n")) if m}
    text = build.build(run, {k: v for k, v in sets.items() if k in exports})
    text = replace(text, "source /shared/home/mlkatz1/envs/gf_env/bin/activate", 
                   (site["before"] + "\n" if site["before"] else "") + f"source {site['activate']}", 1)
    text = replace(text, "exec sbatch ", f"exec sbatch {site['sbatch']} ".replace("  ", " "), 1)
    text = replace(text, "cd /shared/home/mlkatz1/lisa-analysis-tools", f"cd {ROOT}", 1)
    text = replace(text, "/shared/data/global_fit_output", site["output"], info["lines"])
    text = replace(text, "/shared/data/mojito_cache", site["mojito"], 2)
    text = replace(text, info["job"], name, 3)
    text = replace(text, "_NGPU_PART=gpu-80-spot;", f"_NGPU_PART={site['partition']};", 1)
    text = replace(text, "${PARTITION:-gpu-80-ondemand}", site["partition_two_nodes"], 2)
    if "parent" in info:
        text = replace(text, info["parent"], site[info["site"]], 4)
    # stop at once on a smaller GPU than the settings are made for
    text = replace(text, "mkdir -p ${STORE_DIR}", "mkdir -p ${STORE_DIR}\n"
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
    shutil.copytree(source, target, ignore=skip)


def submit(site: dict, run: str, name: str, folder: str, walkers: int, gpus: int, sets: dict, dry: bool) -> None:
    sets = {**settings_for(run, int(site["gpu_memory"]), walkers, gpus), **sets}
    text, changes = launcher(site, run, name, sets)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "launcher.sh")
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)
    with open(os.path.join(folder, "changes.txt"), "w") as f:
        f.write(changes + "\nSettings given with the job: "
                + " ".join(f"{k}={v}" for k, v in sets.items()) + "\n")
    env = {**os.environ, **sets, "STORE_DIR": folder.rstrip("/") + "/", "NWALKERS": str(walkers), "NGPUS": str(gpus)}
    print(f"\n{name}: {walkers} walkers on {gpus} GPUs, {walkers // gpus} on each, in {folder}")
    print("  " + " ".join(f"{k}={v}" for k, v in sets.items()))
    if dry:
        print(f"  not submitted (--dry); the launcher is {path}")
        return
    subprocess.run([path], cwd=ROOT, env=env, check=True)


def check(site: dict) -> bool:
    """Everything that can be looked at before a job is submitted."""
    good = True

    def say(ok, what):
        nonlocal good
        good &= bool(ok)
        print(("ok      " if ok else "NOT OK  ") + what)

    say(os.path.exists(site["activate"]), f"environment {site['activate']}")
    for key in ("output", "mojito"):
        say(os.path.isdir(site[key]), f"folder {site[key]}")
    path = os.path.join(site["output"], site["nine_month"], STORE)
    size = os.path.getsize(path) / 2**30 if os.path.exists(path) else 0
    say(size, f"9-month run {path} ({size:.0f} GB); the 3-month run does not need it")
    if os.path.isdir(site["output"]):
        free = shutil.disk_usage(site["output"]).free / 2**30
        say(free > 500, f"{free:.0f} GB free in {site['output']} (500 GB wanted)")
    if os.path.exists(site["activate"]):
        out = subprocess.run(["bash", "-c", f"{site['before'] or ':'}; source {site['activate']} && python -"],
                             input=LOOK, capture_output=True, text=True, cwd=HERE)
        found = {n: (folder, commit) for _, n, folder, commit in
                 (line.split() for line in out.stdout.split("\n") if line.startswith("LOOK "))}
        if not found:
            say(False, f"the environment does not start: {out.stderr[-300:]}")
        for name, (folder, commit) in found.items():
            if name == "lisatools":
                say(folder == os.path.join(ROOT, "src", "lisatools"), f"lisatools is taken from {folder}")
            elif name in COMMITS:
                say(folder != "-" and commit == COMMITS[name], f"{name} at {commit}, in October {COMMITS[name]}")
            else:
                say(folder != "-", f"{name} is installed")
    branch = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    print("        code: " + branch.stdout.strip())
    return good


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("check", "run", "density", "continue"))
    ap.add_argument("which", nargs="?", choices=tuple(RUNS), help="for `run`")
    ap.add_argument("--walkers", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=2, choices=(2, 4))
    ap.add_argument("--steps", type=int, default=6, help="for `continue`")
    ap.add_argument("--set", action="append", default=[], metavar="K=V")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--site", default=os.path.join(HERE, "site.cfg"))
    a = ap.parse_args()
    cfg = configparser.ConfigParser()
    cfg.read(a.site)
    site = dict(cfg["site"])
    if a.walkers % a.gpus:
        ap.error(f"{a.walkers} walkers cannot be shared equally by {a.gpus} GPUs")
    if (a.what == "run") != (a.which is not None):
        ap.error("`run` needs 3mo, 9mo or 12mo, and only `run` does")
    more = dict(s.split("=", 1) for s in a.set)
    out, tag = site["output"], f"walkers{a.walkers}" + ("" if a.gpus == 2 else f"_{a.gpus}gpu")
    stored = os.path.join(out, site["nine_month"])
    short = {"GF_MONITOR_AFTER_SAVE": "0"}

    if a.what == "check":
        sys.exit(not check(site))
    if a.what == "run":
        info = RUNS[a.which]
        if "parent" in info and not a.dry and not os.path.exists(os.path.join(out, site[info["site"]], info["store"])):
            sys.exit(f"{a.which} starts from {os.path.join(out, site[info['site']], info['store'])}, which is not there")
        submit(site, a.which, f"r{a.which}_{tag}", os.path.join(out, f"gf_prod_{a.which}_{tag}"), a.walkers, a.gpus,
               more, a.dry)
    elif a.what == "density":
        for arm, old in (("old", "1"), ("new", "0")):
            folder = os.path.join(out, f"gf_prod_9mo_density_{arm}")
            if not os.path.exists(os.path.join(folder, STORE)) and not a.dry:
                copy_run(stored, folder)
            submit(site, "9mo", f"density_{arm}", folder, 4, a.gpus,
                   {**DENSITY, "GB_WARM_OLD_DENSITY": old, **short, **more}, a.dry)
    else:
        folder = os.path.join(out, f"gf_prod_9mo_memory_{tag}")
        if not os.path.exists(folder) and not a.dry:
            if a.walkers == 4:
                copy_run(stored, folder)
            else:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts/fstat_proposal/rescale_store_walkers.py"),
                                stored, folder, "--nwalkers", str(a.walkers), "--base-name", "gf_prod_9mo",
                                "--apply"], check=True)
        submit(site, "9mo", f"memory_{tag}", folder, a.walkers, a.gpus,
               {"NUM_ITERATIONS": str(a.steps), **short, **more}, a.dry)


if __name__ == "__main__":
    main()
