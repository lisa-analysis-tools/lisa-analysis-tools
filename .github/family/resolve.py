"""Which versions do pip and uv choose? Only looks, installs nothing.

    python resolve.py pip DIST        python resolve.py uv DIST

DIST is the folder with the files of the family, as they will be on PyPI after the release.
Every request goes to an empty environment of this Python, with DIST and PyPI to choose from.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

NEW = {"lisaanalysistools": "2.0.0b1", "eryn": "1.3.0b1", "gpubackendtools": "0.2.0b1",
       "gbgpu": "2.0.0b1", "bbhx": "2.0.0b1"}
ALSO = ["phentax", "jax", "numpy", "mpi4py"]
B = ">=2.0.0b1"
PIP = [
    # what a user types: arguments
    ["lisaanalysistools"],
    ["lisaanalysistools[gb,globalfit,plot]"],
    ["lisaanalysistools==2.0.0b1"],
    ["lisaanalysistools[globalfit,gb,plot]==2.0.0b1"],
    ["lisaanalysistools[mbhb]==2.0.0b1"],
    ["lisaanalysistools[mojito]==2.0.0b1"],
    ["lisaanalysistools[sampling]==2.0.0b1"],
    ["lisaanalysistools[testing]==2.0.0b1"],
    ["lisaanalysistools[all]==2.0.0b1"],
    ["--pre", "lisaanalysistools[all]"],
    ["gbgpu"], ["gbgpu==2.0.0b1"], ["bbhx"], ["bbhx[phentax]==2.0.0b1"], ["eryn"], ["eryn==1.3.0b1"],
    ["eryn[gpu]==1.3.0b1"], ["gpubackendtools"],
]
UV = [
    ["lisaanalysistools"],
    ["lisaanalysistools[globalfit,gb,plot]==2.0.0b1"],
    ["--prerelease", "allow", "lisaanalysistools[globalfit,gb,plot]==2.0.0b1"],
    ["--prerelease", "allow", "lisaanalysistools[all]==2.0.0b1"],
    ["--prerelease", "allow", "lisaanalysistools[testing]==2.0.0b1"],
    ["lisaanalysistools[globalfit,gb,plot]==2.0.0b1", "gbgpu>=2.0.0b1", "eryn>=1.3.0b1", "gpubackendtools>=0.2.0b1"],
    ["lisaanalysistools[all]==2.0.0b1", "gbgpu==2.0.0b1", "bbhx==2.0.0b1", "eryn==1.3.0b1", "gpubackendtools==0.2.0b1"],
    ["--prerelease", "allow", "gbgpu==2.0.0b1"], ["--prerelease", "allow", "bbhx[phentax]==2.0.0b1"],
    ["eryn==1.3.0b1"], ["gbgpu"], ["eryn"],
]
CUDA_PIP = [
    ["lisaanalysistools-cuda12x"],
    ["lisaanalysistools-cuda12x==2.0.0b1"], ["lisaanalysistools-cuda13x==2.0.0b1"],
    ["lisaanalysistools-cuda12x[globalfit,gb,plot]==2.0.0b1", "gbgpu-cuda12x==2.0.0b1"],
    ["lisaanalysistools[all]==2.0.0b1", "lisaanalysistools-cuda13x==2.0.0b1", "gbgpu-cuda13x==2.0.0b1", "bbhx-cuda13x==2.0.0b1"],
]
CUDA_UV = [["--prerelease", "allow", *r] for r in CUDA_PIP[1:]]


def without_limits(dist, folder):
    """Copy DIST, and take the limits of the family out of lisaanalysistools."""
    folder.mkdir()
    for file in dist.iterdir():
        if not file.name.startswith("lisaanalysistools"):
            (folder / file.name).symlink_to(file)
        elif file.name.startswith("lisaanalysistools-") and file.suffix == ".whl":
            with zipfile.ZipFile(file) as old, zipfile.ZipFile(folder / file.name, "w") as new:
                for item in old.infolist():
                    data = old.read(item)
                    if item.filename.endswith("/METADATA"):
                        data = re.sub(rb"^(Requires-Dist: (?:eryn|gpubackendtools|gbgpu|bbhx))>=[\w.]+",
                                      rb"\1", data, flags=re.M)
                    new.writestr(item, data)
    return folder


def ask(tool, request, dist, python):
    links = ["--find-links", str(dist)]
    if tool == "pip":
        done = subprocess.run([python, "-m", "pip", "install", "--dry-run", "--quiet", "--disable-pip-version-check",
                               "--report", "-", *links, *request], capture_output=True, text=True)
        if done.returncode:
            return None, done.stderr
        items = json.loads(done.stdout)["install"]
        found = {}
        for i in items:
            name = re.sub(r"[-_.]+", "-", i["metadata"]["name"]).lower()
            found[name] = i["metadata"]["version"], i["download_info"]["url"].endswith(".whl")
        return found, ""
    done = subprocess.run(["uv", "pip", "install", "--no-config", "--dry-run", "--python", python, *links, *request],
                          capture_output=True, text=True)
    if done.returncode:
        return None, done.stderr
    found = {n: (v, True) for n, v in re.findall(r"^ \+ ([\w.-]+)==(\S+)", done.stderr, flags=re.M)}
    return found, ""


def row(request, found, error):
    text = "`" + " ".join(request) + "`"
    if found is None:
        lines = [x.strip() for x in error.splitlines() if re.search(r"error|ERROR|×|╰|because|Because|hint", x)]
        print("\n".join(["", text, *error.splitlines()[-25:]]))
        return f"| {text} | {'no solution: ' + ' '.join(lines)[:230].replace('|', '/')} |" + " |" * 7
    cells, old = [], []
    for name, version in NEW.items():
        have, wheel = found.get(name, ("", True))
        good = have.split("+")[0] == version
        if have and not good:
            old.append(name)
        cells.append(f"**{have}**" + ("" if wheel else " (source)") if have and not good
                     else have.split("+")[0] + ("" if wheel else " (source)"))
    cells[0:0] = ["OLD: " + ", ".join(old) if old else "ok"]
    plug = [n for n in found if "-cuda" in n and n.split("-cuda")[0] in NEW]
    pre = [f"{n} {v}" for n, (v, _) in found.items()
           if n not in NEW and n not in plug and re.search(r"\d(a|b|rc|\.dev)\d", v)]
    also = [f"{n} {found[n][0]}" for n in ALSO if n in found]
    also += [f"{n} {found[n][0].split('+')[0]}" for n in plug]
    source = [n for n, (_, wheel) in found.items() if not wheel and n not in NEW]
    cells.append(", ".join(also) + (f"; compiled here: {', '.join(source)}" if source else ""))
    cells.append(", ".join(pre))
    return f"| {text} | " + " | ".join(cells) + " |"


def main(tool, dist):
    dist = pathlib.Path(dist).resolve()
    print(f"python {sys.version.split()[0]} on {sys.platform}")
    out = [f"### {tool}, Python {sys.version_info[0]}.{sys.version_info[1]}, {sys.platform}", "",
           "| Request | | lisaanalysistools | eryn | gpubackendtools | gbgpu | bbhx | others | other pre-releases |",
           "|---|---|---|---|---|---|---|---|---|"]
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        subprocess.run([sys.executable, "-m", "venv", folder / "env"], check=True)
        python = str(folder / "env/bin/python")
        subprocess.run([python, "-m", "pip", "install", "-q", "-U", "pip"], check=True)
        print(subprocess.run([python, "-m", "pip", "--version"], capture_output=True, text=True).stdout)
        requests = [*(PIP if tool == "pip" else UV)]
        if sys.platform == "linux":
            requests += CUDA_PIP if tool == "pip" else CUDA_UV
        for request in requests:
            out.append(row(request, *ask(tool, request, dist, python)))
        bare = without_limits(dist, folder / "bare")
        out += ["", "The same without the lower limits in lisaanalysistools:", "", *out[2:4]]
        for request in [["lisaanalysistools==2.0.0b1"], ["lisaanalysistools[all]==2.0.0b1"]]:
            if tool == "uv":
                request = ["--prerelease", "allow", *request]
            out.append(row(request, *ask(tool, request, bare, python)))
    text = "\n".join(out) + "\n"
    print(text)
    pathlib.Path(f"resolve-{tool}-{sys.version_info[1]}-{sys.platform}.md").write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
