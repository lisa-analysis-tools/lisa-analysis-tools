#!/usr/bin/env python
"""The 9-month run again, with the repairs, and with 4, 16 or 32 walkers.

    python scripts/walker_test/launch.py check          # nothing is submitted
    python scripts/walker_test/launch.py density        # two short jobs: old and new density
    python scripts/walker_test/launch.py memory 16      # a short job: memory and time
    python scripts/walker_test/launch.py run 16         # the 9-month run from its start

    --gpus 4       two nodes with two GPUs each; the default is 2, on one node
    --dry          write the launcher and show what would be submitted
    --set K=V      one more setting (repeatable)

Fill in site.cfg first. The launcher is the one of the 9-month run (scripts/flagship), with the
paths of site.cfg and the memory settings of this file. ``changes.txt`` in the folder of a run lists
every line that differs from the original. Calling ``run`` again continues a run that has stopped.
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
from memory import settings_for  # noqa: E402

STORE = "gf_prod_9mo_testing.h5"
#: steps of a short continuation, and how often the warm start is fitted again in it
DENSITY = {"NUM_ITERATIONS": "40", "GB_WARM_SELF_EVERY_PE": "8", "GB_WARM_SELF_ADOPT_LAG": "0"}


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


def launcher(site: dict, name: str, sets: dict) -> tuple[str, str]:
    """The launcher of the 9-month run for this machine, and the lines that changed."""
    original = build.build("9mo")
    exports = {m.group(2) for m in map(build._EXPORT.match, original.split("\n")) if m}
    text = build.build("9mo", {k: v for k, v in sets.items() if k in exports})
    text = replace(text, "source /shared/home/mlkatz1/envs/gf_env/bin/activate", f"source {site['activate']}", 1)
    text = replace(text, "cd /shared/home/mlkatz1/lisa-analysis-tools", f"cd {ROOT}", 1)
    text = replace(text, "/shared/data/global_fit_output", site["output"], 6)
    text = replace(text, "/shared/data/mojito_cache", site["mojito"], 2)
    text = replace(text, "gf9mo_v9", name, 3)
    text = replace(text, "_NGPU_PART=gpu-80-spot;", f"_NGPU_PART={site['partition']};", 1)
    text = replace(text, "${PARTITION:-gpu-80-ondemand}", site["partition_two_nodes"], 2)
    text = replace(text, "gf_prod_6mo_v9_4gpu", site["parent"], text_count(text, "gf_prod_6mo_v9_4gpu"))
    diff = [line for line in difflib.unified_diff(original.split("\n"), text.split("\n"), lineterm="", n=0)
            if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    return text, "\n".join(diff) + "\n"


def text_count(text: str, old: str) -> int:
    return sum(old in line and (not line.lstrip().startswith("#") or line.startswith("#SBATCH"))
               for line in text.split("\n"))


def copy_run(source: str, target: str) -> None:
    """Copy a stored run without its pages, archives and logs."""
    def skip(folder, names):
        return [n for n in names if re.search(r"\.(html|tar\.gz|log|csv)$|backup_copy", n)]
    print(f"copying {source} to {target}", flush=True)
    shutil.copytree(source, target, ignore=skip)


def submit(site: dict, name: str, folder: str, walkers: int, gpus: int, sets: dict, dry: bool) -> None:
    sets = {**settings_for(int(site["gpu_memory"]), walkers // gpus), **sets}
    text, changes = launcher(site, name, sets)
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
    for key, store in (("parent", "gf_prod_6mo_testing.h5"), ("baseline", STORE)):
        path = os.path.join(site["output"], site[key], store)
        size = os.path.getsize(path) / 2**30 if os.path.exists(path) else 0
        say(size, f"{key} {path} ({size:.0f} GB)")
    if os.path.isdir(site["output"]):
        free = shutil.disk_usage(site["output"]).free / 2**30
        say(free > 500, f"{free:.0f} GB free in {site['output']} (500 GB wanted)")
    if os.path.exists(site["activate"]):
        code = "import lisatools, os; print(os.path.dirname(os.path.abspath(lisatools.__file__)))"
        out = subprocess.run(["bash", "-c", f"source {site['activate']} && python -c '{code}'"],
                             capture_output=True, text=True, cwd=HERE)
        where = (out.stdout.strip().split("\n") or [""])[-1]
        say(where == os.path.join(ROOT, "src", "lisatools"),
            f"the environment uses lisatools from {where or out.stderr[-200:]}")
    branch = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    print("        code: " + branch.stdout.strip())
    return good


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("check", "density", "memory", "run"))
    ap.add_argument("walkers", nargs="?", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=2, choices=(2, 4))
    ap.add_argument("--set", action="append", default=[], metavar="K=V")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--site", default=os.path.join(HERE, "site.cfg"))
    a = ap.parse_args()
    cfg = configparser.ConfigParser()
    cfg.read(a.site)
    site = dict(cfg["site"])
    if a.walkers % a.gpus:
        ap.error(f"{a.walkers} walkers cannot be shared equally by {a.gpus} GPUs")
    more = dict(s.split("=", 1) for s in a.set)
    out = site["output"]
    baseline, tag = os.path.join(out, site["baseline"]), "" if a.gpus == 2 else f"_{a.gpus}gpu"

    if a.what == "check":
        sys.exit(not check(site))
    if a.what == "density":
        for arm, old in (("old", "1"), ("new", "0")):
            folder = os.path.join(out, f"gf_prod_9mo_density_{arm}")
            if not os.path.exists(os.path.join(folder, STORE)) and not a.dry:
                copy_run(baseline, folder)
            submit(site, f"density_{arm}", folder, 4, a.gpus,
                   {**DENSITY, "GB_WARM_OLD_DENSITY": old, "GF_MONITOR_AFTER_SAVE": "0", **more}, a.dry)
    elif a.what == "memory":
        folder = os.path.join(out, f"gf_prod_9mo_memory_w{a.walkers}{tag}")
        if not os.path.exists(folder) and not a.dry:
            if a.walkers == 4:
                copy_run(baseline, folder)
            else:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts/fstat_proposal/rescale_store_walkers.py"),
                                baseline, folder, "--nwalkers", str(a.walkers), "--base-name", "gf_prod_9mo",
                                "--apply"], check=True)
        submit(site, f"memory_w{a.walkers}{tag}", folder, a.walkers, a.gpus,
               {"NUM_ITERATIONS": "6", "GF_MONITOR_AFTER_SAVE": "0", **more}, a.dry)
    else:
        folder = os.path.join(out, f"gf_prod_9mo_walkers{a.walkers}{tag}")
        # the mixture fitted to the 6-month run: the file of the first 9-month run, so that both start alike
        npz = os.path.join("warmstart", f"{site['parent']}_refereed.npz")
        if os.path.exists(os.path.join(baseline, npz)) and not os.path.exists(os.path.join(folder, npz)) and not a.dry:
            os.makedirs(os.path.join(folder, "warmstart"), exist_ok=True)
            shutil.copy2(os.path.join(baseline, npz), os.path.join(folder, npz))
        submit(site, f"walkers{a.walkers}{tag}", folder, a.walkers, a.gpus, more, a.dry)


if __name__ == "__main__":
    main()
