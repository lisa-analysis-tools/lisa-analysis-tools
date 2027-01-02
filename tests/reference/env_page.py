"""The page "Environment variables" of the documentation, made from the register.

``python -m tests.reference.env_reads`` writes it.
"""

import os

from tests.reference.env_reads import ROOT, as_text, reads

PAGE = os.path.join(ROOT, "docs", "source", "user", "environment_variables.md")

HEAD = """\
<!-- Made from src/lisatools/utils/env_register.py. Change that file, and then run: python -m tests.reference.env_reads -->

# Environment variables

All {n} variables that change something in lisatools, from one list, the *register*
(`src/lisatools/utils/env_register.py`).

**In a notebook or a script you do not need them.** A setting is an attribute of a fit there,
`fit.gb.ntemps = 12`; see [Configure a run](../howto/configure_a_run.md). Variables are for a job script on a
cluster, where the same fit is started with other numbers:

```bash
export GB_NTEMPS=12
```

- **What wins:** an attribute that you set in Python, then the variable, then the default of a `_lite` fit, then the
  default here. A variable has to be set before the fit is made, and the best place is before Python starts.
- **A misspelt name** has no effect. The first fit that you make warns about it, and names the nearest ones.
- **Values:** *yes or no* understands 1/0, true/false, yes/no and on/off. Where *1 or 0* stands, write only these. An empty
  value counts as not set for the variables that have an attribute in Python.
- **Other defaults in some fits** stand behind the first one, with the name of the fit.
- **The last column** says what a variable is for. *fit*: it changes what is sampled, or how. *cluster*: memory, devices, files, and
  the watching of a run. *debugging*: checks, and ways back to older code. *job script*: only the scripts in `scripts/flagship` read it.

Variables without an attribute in Python work only as variables so far.

"""

KINDS = {int: "whole number", float: "number", str: "text", bool: "yes or no"}
USES = {"user": "fit", "cluster": "cluster", "debug": "debugging", "launcher": "job script"}
#: names of files in which the staged run is put together
STAGED = ("compose", "settings")
#: and the files of the moves, which the ready-made fits give their settings
MOVES = ("addremovemove", "chol_cache", "move", "psdmove", "steps")


def _default(value, kind) -> str:
    if value is None:
        return "not set"
    if isinstance(value, tuple):
        return " or ".join(_default(v, kind) for v in value)
    if kind is bool:
        return "yes" if value else "no"
    text = as_text(value)
    return "empty" if text == "empty" else f"`{text}`"


def _place(place) -> str:
    name, _, when = place.partition(", ")
    if when:
        return when
    if name in STAGED:
        return "in the staged run"
    return "in a move that you make yourself" if name in MOVES else f"in `{name}`"


def _row(entry) -> str:
    names = entry.names()
    values = set(map(as_text, names.values()))
    if len(values) == 1:
        default = _default(next(iter(names.values())), entry.kind)
    else:
        default = ", ".join(f"{part} {_default(value, entry.kind)}" for part, value in zip(entry.of, names.values()))
    other = dict.fromkeys(f"; {_place(place)} {_default(value, entry.kind)}" for place, value in entry.elsewhere.items())
    default += "".join(other)
    field = ""
    if entry.field:
        block, attribute = entry.field.split(".")
        field = f"`fit.{entry.field}`"
        if block == "{branch}":
            field = f"`{attribute}` of the branch"
        elif "|" in block:
            field = f"`{attribute}` of {', '.join(f'`{name}`' for name in block.split('|'))}"
    return " | ".join(["| " + "<br>".join(f"`{name}`" for name in names), f"{KINDS.get(entry.kind, entry.kind)}: {default}",
                       entry.text.replace("|", "\\|") + (f" Read by {entry.package}." if entry.package else ""), field,
                       USES[entry.use] + " |"])


def page(register) -> str:
    """The text of the page."""
    files = {}
    for read in reads(register=register):
        for name in {read.name} | {name for name in register.REGISTER if name == read.name}:
            files.setdefault(name, set()).add(read.file)
    sections = {}
    for entry in register.REGISTER.values():
        sections.setdefault(entry.section, []).append(entry)
    count = sum(len(entry.names()) for entry in register.REGISTER.values())
    out = [HEAD.format(n=count)]
    for title, entries in sections.items():
        read_in = {file for entry in entries for name in (entry.name, *entry.names()) for file in files.get(name, ())}
        out.append(f"## {title}\n")
        if read_in:
            short = sorted(file.replace("src/lisatools/", "") for file in read_in)
            out.append("Read in " + ", ".join(f"`{file}`" for file in short) + ".\n")
        out.append("| Variable | Value: default | What it does | In Python | For |\n|---|---|---|---|---|")
        out += [_row(entry) for entry in entries]
        out.append("")
    out.append("## Older names\n\nThey still work, with a warning.\n\n| Older name | Now |\n|---|---|")
    out += [f"| `{old}` | `{new}` |" for new, names in register.ENV_ALIASES.items() for old in names]
    out.append("\n## Removed\n\nThey have no effect, and the first fit says so.\n\n| Variable | Why |\n|---|---|")
    out += [f"| `{name}` | {why[0].upper()}{why[1:]}. |" for name, why in register.REMOVED_ENV.items()]
    return "\n".join(out) + "\n"
