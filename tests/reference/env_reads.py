"""Where lisatools reads environment variables, with which default, found by reading the code.

:func:`scan` makes the record ``tests/data/reference/knobs.json`` from it. A default is written
there in one form, so ``"5.0"`` and ``5`` are the same, and a default that comes from the register
(:mod:`lisatools.utils.env_register`) is written like one that stands at the place of reading.

Write the record, and the page of the documentation, after a reviewed change::

    python -m tests.reference.env_reads
"""

import ast
import json
import os
import re
from typing import NamedTuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: The script of the launchers, which the scan reads as well
DRIVER = os.path.join("scripts", "fstat_proposal", "run_combined_staged.py")
#: This folder is made from another branch until the first beta is merged. Its reads stay as they are.
GENERATED = os.path.join("src", "lisatools", "globalfit", "moves", "gb") + os.sep

#: A name, or a family of names as "{BRANCH}_DEBUG"
NAME = re.compile(r"^(?=.*[A-Z]{2})[A-Z{][A-Z0-9_{}]*[A-Z0-9}]$")
#: Functions that read the variable they are given. Besides these, all with "env" in their names.
READERS = {"_branch_knob", "_eigen_float_knob", "_eigen_switch", "_flag", "_num", "_observable_knob", "_stage_knob",
           "_stage_rj_flip_default", "default_of", "find_stream_file", "fstat_knob", "fstat_n_axis", "infomat_knob"}
#: The second argument of these is not the default: it is how to convert the value, or the allowed values
CASTS = {"fstat_knob"}
CHOICES = {"_proposal_kind_from_env"}
#: These have a default of their own, for every variable
SAME_DEFAULT = {"_eigen_switch": "0"}
_BRANCH = "{BRANCH}"


def matches(name: str):
    """A pattern for the full names that ``name`` can stand for."""
    return re.compile(re.sub(r"\\{\w+\\}", r"\\w+", re.escape(name)) + "$")


class Read(NamedTuple):
    name: str
    file: str
    line: int
    default: object  # as text. None: that of the register
    call: str


def _full_name(node):
    """The name in ``node``, with braces for a part that is only known when the code runs. ``None``: no name."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if NAME.match(node.value) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and isinstance(node.right, ast.Constant):
        return f"{_BRANCH}{node.right.value}" if NAME.match(str(node.right.value).strip("_")) else None
    if isinstance(node, ast.JoinedStr):
        parts = [part.value if isinstance(part, ast.Constant) else None for part in node.values]
        text = "".join(_BRANCH if part is None else part for part in parts)
        return text if NAME.match(text) and text.strip("{}") != "BRANCH" else None
    return None


def as_text(value) -> str:
    """One form for every way to write the same default."""
    if value is None:
        return "not set"
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, tuple):
        return " | ".join(sorted(as_text(v) for v in value))
    text = str(value).strip().replace(os.path.expanduser("~"), "~")
    if text == "":
        return "empty"
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number == int(number) else repr(number)


def _value(node, constants) -> str:
    """The default that ``node`` stands for, or its text when it is not a number or a word."""
    import numpy as np

    try:
        return as_text(eval(compile(ast.Expression(node), "", "eval"), {"np": np, "os": os, "str": str, **constants}))
    except Exception:  # noqa: BLE001 -- a name that only exists when the code runs
        return f"<{ast.unparse(node)}>"


def _constants(tree, known) -> dict:
    """The numbers and words that a file defines at its beginning."""
    found = dict(known)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "default_of" and known:
                    found[node.targets[0].id] = known["default_of"](*map(ast.literal_eval, node.value.args))
                else:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return found


def reads(root=ROOT, register=None):
    """Every read of an environment variable in the package and in the script of the launchers."""
    known = {} if register is None else {
        "default_of": register.default_of,
        "read_env": lambda name, default=None: register.default_of(name) if default is None else default}
    files = [os.path.join(root, DRIVER)]
    for folder, _, names in os.walk(os.path.join(root, "src", "lisatools")):
        files += [os.path.join(folder, n) for n in names if n.endswith(".py") and n != "env_register.py"]
    for path in sorted(files):
        with open(path) as fh:
            tree = ast.parse(fh.read())
        where, constants = os.path.relpath(path, root), _constants(tree, known)
        for node in ast.walk(tree):
            read = _read(node, constants)
            if read:
                yield Read(read[0], where, node.lineno, read[1], ast.unparse(node))


def _read(node, constants):
    """``(name, default)`` if ``node`` reads a variable, else ``None``."""
    if isinstance(node, ast.Subscript) and "environ" in ast.unparse(node.value):
        name = _full_name(constants.get(getattr(node.slice, "id", None)) or node.slice)
        return name and (name, as_text(None))
    if not isinstance(node, ast.Call) or not node.args:
        return None
    function = ast.unparse(node.func)
    last = function.rsplit(".", 1)[-1]
    if last == "_resolve_converge_knob":  # (branch, end of the name, value, kwargs.get(..., default), ...)
        family = next((k.value.value for k in node.keywords if k.arg == "family"), "INMODEL_CONVERGE")
        end = f"_{node.args[1].value.upper()}" if node.args[1].value else ""
        return f"{_BRANCH}_{family}{end}", _value(node.args[3].args[1], constants)
    args = [ast.Constant(constants[a.id]) if isinstance(a, ast.Name) and isinstance(constants.get(a.id), str) else a
            for a in node.args]
    if last in READERS:  # the name need not be the first argument
        args = args[next((i for i, a in enumerate(args) if "_" in (_full_name(a) or "")), 0):]
    name = _full_name(args[0])
    if name is None:
        return None
    given = next((k.value for k in node.keywords if k.arg == "default"), args[1] if len(args) > 1 else None)
    if last in ("get", "setdefault", "pop"):
        if "env" not in function.lower():
            return None
        return name, as_text(None) if given is None or last == "pop" else _value(given, constants)
    if last not in READERS and "env" not in last.lower():
        return None
    if last in CHOICES:
        given = args[2]
    if last in SAME_DEFAULT:
        return name, SAME_DEFAULT[last]
    return name, None if given is None or last in CASTS else _value(given, constants)


def scan(root=ROOT, register=None) -> dict:
    """``{name: {file: default}}`` for every read. ``register``: the module with the defaults."""
    found = {}
    for read in reads(root, register):
        default = read.default
        if default is None:
            default = as_text(_registered(register, read.name)) if register else "?"
        found.setdefault(read.name, {}).setdefault(read.file, set()).add(default)
    return {name: {file: " | ".join(sorted(values)) for file, values in sorted(files.items())}
            for name, files in sorted(found.items())}


def _registered(register, name):
    entry = register.REGISTER.get(name)
    if entry is None:
        return register.default_of(name)
    values = list(dict.fromkeys(entry.names().values()))
    return values[0] if len(values) == 1 else tuple(values)


def write() -> None:
    """Write the record and the page of the documentation."""
    from lisatools.utils import env_register
    from tests.reference.env_page import PAGE, page

    record = os.path.join(ROOT, "tests", "data", "reference", "knobs.json")
    for path, text in ((record, json.dumps(scan(register=env_register), indent=1, sort_keys=True) + "\n"),
                       (PAGE, page(env_register))):
        with open(path, "w") as fh:
            fh.write(text)
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    write()
