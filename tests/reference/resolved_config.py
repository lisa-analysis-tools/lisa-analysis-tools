"""Record what a flagship launcher resolves to, without data, MPI or a GPU.

Two records:

* one per run (``resolve_run``): the launcher's exports, every settings field of the
  fit the driver composes from them, and the recipe. The fields are those before the
  build, which replaces some of them. ``general.dt`` is one: the record has the class
  default 5.0, and the build sets 2.5 s for the mojito data (``adjust_general``);
* one for the code (``scan_knobs``): every environment variable the package and the
  script of the launchers read, with the default written at each place it is read. Many defaults are
  plain ``os.environ.get(NAME, default)`` calls and appear in no settings field.

Regenerate the committed records, after a reviewed change of configuration::

    python -m tests.reference.resolved_config --write
"""

import argparse
import ast
import dataclasses
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tests", "data", "reference")
DRIVER = os.path.join(ROOT, "scripts", "fstat_proposal", "run_combined_staged.py")
FLAGSHIP = os.path.join(ROOT, "scripts", "flagship")
RUNS = ("9mo", "24mo")

#: On the cluster the parent store supplies this pin before the driver starts. Without
#: it the driver composes noise stages that the real run does not have.
PSD_START_PARAMS = "1.500004011496e-11,3.000107254658e-15"
STORE_DIR = "/tmp/reference_store/"
MARK = "@@RESOLVED@@"


# ---- one run ---------------------------------------------------------------

def canonical(value, depth=0, seen=()):
    """Turn a settings value into plain JSON that is the same in every process."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        value = value.replace(ROOT, "<ROOT>").replace(os.path.expanduser("~"), "<HOME>")
        # a default in the code may hold the home folder of another computer
        return re.sub(r"^/(?:Users|home)/[^/]+", "<HOME>", value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, complex):
        return repr(value)
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        import numpy as np

        arr = np.asarray(value)
        if arr.shape == ():
            return canonical(arr.item(), depth, seen)
        if arr.dtype == object:
            return {"array": list(arr.shape),
                    "values": [canonical(v, depth + 1, seen) for v in arr.ravel()]}
        out = {"array": list(arr.shape), "dtype": str(arr.dtype)}
        if arr.size <= 64:
            out["values"] = [repr(v) for v in arr.ravel().tolist()]
        else:
            out["sha1"] = hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()
        return out
    if isinstance(value, type):
        return f"class {value.__module__}.{value.__qualname__}"
    if id(value) in seen:
        return "<cycle>"
    seen = seen + (id(value),)
    if isinstance(value, dict):
        return {str(k): canonical(v, depth + 1, seen)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(v, depth + 1, seen) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((canonical(v, depth + 1, seen) for v in value), key=repr)
    if isinstance(value, functools.partial):
        return {"partial": canonical(value.func, depth + 1, seen),
                "args": canonical(value.args, depth + 1, seen),
                "kwargs": canonical(value.keywords, depth + 1, seen)}
    if hasattr(value, "__qualname__"):
        return f"function {value.__module__}.{value.__qualname__}"
    name = f"{type(value).__module__}.{type(value).__qualname__}"
    if depth > 8:
        return f"<{name}>"
    if dataclasses.is_dataclass(value):
        fields = {f.name: getattr(value, f.name, "<unset>") for f in dataclasses.fields(value)}
    else:
        fields = getattr(value, "__dict__", {})
    return {"object": name, **canonical(dict(fields), depth + 1, seen)}


def _emit():
    """Runs in a fresh interpreter, under one launcher's exports."""
    spec = importlib.util.spec_from_file_location("combined_driver", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    sys.modules["combined_driver"] = driver
    spec.loader.exec_module(driver)
    fit = driver.build_fit()
    import lisatools

    record = {"package": os.path.dirname(os.path.abspath(lisatools.__file__)),
              "settings": canonical(fit.all_settings()),
              "recipe_text": canonical(driver.describe_recipe(fit)).split("\n")}
    print(MARK + json.dumps(record))


def launcher_exports(run):
    """The launcher's ``export`` lines, in order, as text for bash."""
    with open(os.path.join(FLAGSHIP, f"submit_gf_{run}.sh")) as fh:
        return [line for line in fh.read().split("\n")
                if re.match(r"^export [A-Z0-9_]+=", line)]


def resolve_run(run):
    """Resolve one launcher in a fresh interpreter and return its record."""
    head = "set -a\nSTORE_DIR=%s\n%s\nPSD_START_PARAMS=%s\n" % (
        STORE_DIR, "\n".join(launcher_exports(run)), PSD_START_PARAMS)
    base = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
    names = sorted({re.match(r"^export ([A-Z0-9_]+)=", line).group(1)
                    for line in launcher_exports(run)} | {"PSD_START_PARAMS"})
    probe = head + "".join(f'printf "%s\\0%s\\0" {n} "${n}"\n' for n in names)
    raw = subprocess.run(["bash", "-c", probe], capture_output=True, text=True,
                         env=base, check=True).stdout.split("\0")
    exports = {k: canonical(v) for k, v in zip(raw[0::2], raw[1::2])}

    extra = {"PYTHONPATH": ROOT, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"}
    done = subprocess.run(
        ["bash", "-c", head + f'exec "{sys.executable}" -m tests.reference.resolved_config --emit'],
        capture_output=True, text=True, env={**base, **extra}, cwd=ROOT, timeout=600)
    lines = [line for line in done.stdout.split("\n") if line.startswith(MARK)]
    if done.returncode or len(lines) != 1:
        raise RuntimeError(f"{run}: could not resolve the launcher (exit {done.returncode})\n"
                           f"{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
    record = json.loads(lines[0][len(MARK):])
    check_package(record.pop("package"))
    return {"run": run, "exports": exports, **record}


def check_package(folder):
    """Raise when the new process used the lisatools of another checkout.

    An editable install of another clone wins over ``PYTHONPATH``, and its defaults would
    be compared with the records of this one.
    """
    source = os.path.join("src", "lisatools")
    if folder.endswith(source) and not os.path.samefile(folder, os.path.join(ROOT, source)):
        raise RuntimeError(f"These tests belong to {ROOT}, but Python imports lisatools from "
                           f"{folder}. Install this checkout (pip install -e .) to run them.")


# ---- the code's own defaults -----------------------------------------------

_KNOB = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")


def _reads_environment(call):
    """The knob name if ``call`` looks like an environment read, else ``None``."""
    if not call.args or not isinstance(call.args[0], ast.Constant):
        return None
    name = call.args[0].value
    if not (isinstance(name, str) and _KNOB.match(name)):
        return None
    func = ast.unparse(call.func)
    last = func.rsplit(".", 1)[-1]
    if last in ("get", "setdefault", "pop"):
        return name if "environ" in func else None
    return name if "env" in last.lower() else None


def scan_knobs():
    """``{knob: ["file: call", ...]}`` for every literal environment read."""
    files = [DRIVER]
    for folder, _, names in os.walk(os.path.join(ROOT, "src", "lisatools")):
        files += [os.path.join(folder, n) for n in names if n.endswith(".py")]
    found = {}
    for path in sorted(files):
        with open(path) as fh:
            tree = ast.parse(fh.read())
        where = os.path.relpath(path, ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _reads_environment(node)
                if name:
                    found.setdefault(name, []).append(f"{where}: {ast.unparse(node)}")
            elif (isinstance(node, ast.Subscript) and "environ" in ast.unparse(node.value)
                  and isinstance(node.slice, ast.Constant)):
                found.setdefault(str(node.slice.value), []).append(
                    f"{where}: {ast.unparse(node)}")
    return {k: sorted(v) for k, v in sorted(found.items())}


# ---- compare and write -------------------------------------------------------

def differences(old, new, path=""):
    """Readable list of the differences between two records."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(old) | set(new)):
            here = f"{path}.{key}" if path else key
            if key not in new:
                out.append(f"{here}: removed (was {old[key]!r})")
            elif key not in old:
                out.append(f"{here}: added ({new[key]!r})")
            else:
                out += differences(old[key], new[key], here)
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new))
                for d in differences(a, b, f"{path}[{i}]")]
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


def record_path(name):
    return os.path.join(DATA, f"{name}.json")


def load(name):
    with open(record_path(name)) as fh:
        return json.load(fh)


def _write(name, record):
    os.makedirs(DATA, exist_ok=True)
    with open(record_path(name), "w") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("wrote", os.path.relpath(record_path(name), ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="regenerate the committed records")
    parser.add_argument("--emit", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.emit:
        _emit()
    elif options.write:
        _write("knobs", scan_knobs())
        for run in RUNS:
            _write(f"resolved_{run}", resolve_run(run))
    else:
        parser.print_help()
