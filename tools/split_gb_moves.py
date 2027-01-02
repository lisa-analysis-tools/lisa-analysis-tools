"""Turn ``moves/gbspecialstretch.py`` into the package ``moves/gb``, by a table of names.

    python tools/split_gb_moves.py                    split the files of this checkout
    python tools/split_gb_moves.py --check            only say what would be done
    python tools/split_gb_moves.py --compare COMMIT   compare the package with the files of COMMIT,
                                                      from before the split

The file is changed on many branches at once. So the split is not a change of its own but this
program: run it again on whatever the file has become after a merge. It moves whole statements,
with the comments above them, to the files that ``split_gb_moves.toml`` names, and writes the import
lines. It changes no statement. It stops when a name is not in the table, when two files would need
each other at import time, and when a name cannot be resolved.

WHAT COMES OUT

* One file per section of the table. Methods and class attributes of the big class go into a mixin
  class of their file. The big class itself keeps its name; its bases are the mixins and then the old
  bases. No name is defined twice, so the same function runs as before for every call.
* ``gbbands.py`` and ``gb_chol_cache.py`` move as they are, except for the names that another section
  takes from them. The old paths give the same modules.
* ``gbspecialstretch.py`` keeps its docstring and imports, and every name it ever had. A name that is
  SET on it (``mock.patch`` in the tests, a script that swaps a function) is set in every part that
  uses it, so that a replacement at the old path still reaches the code (:class:`_OldPath` there).
* A relative import inside a function gets the dots of its new folder. That is the only text that
  changes; the program lists every one.

Afterwards write the record of the settings again, which names the file of each one (the program
prints the command). No setting and no default may change in it.

A BRANCH THAT STILL HAS THE OLD FILE can be brought over the split, which is the commit SPLIT of dev:

    git merge SPLIT^1                              the last version before the split
    git checkout SPLIT -- tools/split_gb_moves.py tools/split_gb_moves.toml
    python tools/split_gb_moves.py                 and commit what it has written
    git merge -X ours SPLIT                        only the changes of the branch are left as a difference

THE PROOF is ``--compare``: every function, method and statement is there exactly once with the same
text, and every code object has the same bytecode, constants and names. Relative imports count as the
same when they lead to the same module.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import collections
import dis
import pathlib
import re
import subprocess
import sys
import textwrap
import tomllib
import types

HERE = pathlib.Path(__file__).resolve().parent
MOVES = HERE.parent / "src" / "lisatools" / "globalfit" / "moves"
OLD, BIG = "gbspecialstretch", "GBSpecialBase"
ROOT = "lisatools.globalfit.moves"


def stop(*lines):
    sys.exit("split_gb_moves: " + "\n  ".join(str(x) for x in lines))


# ------------------------------------------------------------------ paths and relative imports


def module_of(path):
    """``"gb/optional/caps.py"`` -> ``"lisatools.globalfit.moves.gb.optional.caps"``"""
    return f"{ROOT}." + path.removesuffix("/__init__.py").removesuffix(".py").replace("/", ".")


def package_of(path):
    return ".".join([ROOT, *path.split("/")[:-1]])


def relative(module, path):
    """How a file at ``path`` names ``module``: ``"..common"``."""
    at, to = package_of(path).split("."), module.split(".")
    same = 0
    while same < min(len(at), len(to)) and at[same] == to[same]:
        same += 1
    return "." * (len(at) - same + 1) + ".".join(to[same:])


class Paths:
    """Which module a relative import leads to, when some modules have moved."""

    def __init__(self, table):
        self.new = {f"{ROOT}.{e['whole']}": module_of(p) for p, e in table.items() if "whole" in e}

    def target(self, node, path):
        at = package_of(path).split(".")
        module = ".".join(at[: len(at) - node.level + 1] + ([node.module] if node.module else []))
        if module == ROOT and any(f"{ROOT}.{a.name}" in self.new for a in node.names):
            stop(f"line {node.lineno}: 'from . import' of a module that moves")
        return self.new.get(module, module)

    def rewrite(self, text, path, write):
        """``text``, a part of the file ``path``, with ``write(module)`` in its relative imports."""
        lead = 0
        try:
            tree = ast.parse(text)
        except IndentationError:                            # methods of a class
            tree, lead = ast.parse("class _:\n" + text), 1
        lines = text.splitlines(keepends=True)
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level:
                k, was = n.lineno - 1 - lead, f"from {'.' * n.level}{n.module or ''} import"
                if was not in lines[k]:
                    stop(f"cannot read this import: {lines[k].strip()}")
                lines[k] = lines[k].replace(was, f"from {write(self.target(n, path))} import", 1)
        return "".join(lines)

    def move(self, text, before, after):
        """``text`` of the file ``before`` as it stands in the file ``after``."""
        return self.rewrite(text, before, lambda module: relative(module, after))

    def full(self, text, path):
        """``text`` with the full names of the modules, to compare two places."""
        return self.rewrite(text, path, lambda module: module)


# ------------------------------------------------------------------ reading


class Unit:
    """One statement with the comments above it. Functions of one name (a property and its
    setter) are one unit."""

    def __init__(self, name, node, text, member):
        self.name, self.nodes, self.text, self.member = name, [node], text, member

    def __repr__(self):
        return f"{BIG}.{self.name}" if self.member else self.name


def name_of(node):
    """The name a statement defines; ``None`` for one that defines nothing."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        return next((n.id for n in ast.walk(target) if isinstance(n, ast.Name)), None)
    return None


def pieces(body, lines, first):
    """``[(node, text)]``: every statement with what stands between it and the one before."""
    out, at = [], first
    for node in body:
        out.append((node, "".join(lines[at:node.end_lineno])))
        at = node.end_lineno
    return out


def is_docstring(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


# ``__all__`` stays at the old path. ``logger`` is made in every file that logs: a name made in the
# module and a name imported into it are compiled a little differently. The log lines keep their name.
EVERYWHERE = ("__all__", "logger")
special = {}


def same_logger(text, old):
    before, after = "logging.getLogger(__name__)", f'logging.getLogger("{ROOT}.{old}")'
    if text.count(before) != 1:
        stop(f"the logger of {old} is not made the way this program expects")
    return text.replace(before, after)


def logger_line():
    return same_logger(special["logger"], OLD)


def read(text):
    """``(head, units, class_text, class_node)`` of the old file."""
    lines, tree = text.splitlines(keepends=True), ast.parse(text)
    head, units, big = [], [], None
    special.clear()
    for node, piece in pieces(tree.body, lines, 0):
        name = name_of(node)
        if name is None:
            head.append((node, piece))                      # docstring, imports, the blocks around cupy
        elif name == BIG:
            big = node, piece
        elif name in EVERYWHERE:
            special[name] = piece.strip("\n")
        else:
            add(units, name, node, piece, False)
    node, piece = big
    begin = node.lineno if not node.decorator_list else node.decorator_list[0].lineno
    doc = node.body[0]
    if not is_docstring(doc):
        stop(f"{BIG} has no docstring")
    lead = piece[: piece.index("".join(lines[begin - 1:doc.end_lineno]))]
    header = "".join(lines[begin - 1:doc.end_lineno])
    for member, text_ in pieces(node.body[1:], lines, doc.end_lineno):
        name = name_of(member)
        if name is None:
            stop(f"line {member.lineno}: a statement of {BIG} that defines no name")
        add(units, name, member, text_, True)
    return head, units, (lead, header), node


def add(units, name, node, text, member):
    before = [u for u in units if u.name == name and u.member == member]
    if before and isinstance(node, ast.FunctionDef) and before[0] is [u for u in units if u.member == member][-1]:
        before[0].nodes.append(node)
        before[0].text += text
    elif before:
        stop(f"{name} is defined twice, line {node.lineno}")
    else:
        units.append(Unit(name, node, text, member))


# ------------------------------------------------------------------ who needs what


def code_objects(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from code_objects(const)


def globals_used(unit):
    """The names a unit looks up in its module when it runs, and those only in annotations."""
    text = unit.text if not unit.member else "class _:\n" + unit.text
    code = compile("from __future__ import annotations\n" + text, repr(unit), "exec", dont_inherit=True)
    run = {i.argval for c in code_objects(code) for i in dis.get_instructions(c)
           if i.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
    notes = set()
    for node in unit.nodes:
        for n in ast.walk(node):
            for a in (getattr(n, "annotation", None), getattr(n, "returns", None)):
                if a is not None and not isinstance(a, str):
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        a = ast.parse(a.value, mode="eval")
                    notes |= {m.id for m in ast.walk(a) if isinstance(m, ast.Name)}
    return run, notes - run


def read_plain(text):
    """``(head, units)`` of a file that has no big class."""
    lines, head, units = text.splitlines(keepends=True), [], []
    for node, piece in pieces(ast.parse(text).body, lines, 0):
        if name_of(node) is None:
            head.append((node, piece))
        else:
            add(units, name_of(node), node, piece, False)
    return head, units


def star_names(node):
    """What ``from module import *`` brings in."""
    path = MOVES
    for _ in range(node.level - 1):
        path = path.parent
    path = path.joinpath(*node.module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text())
    names = [name_of(n) for n in tree.body] + [
        (a.asname or a.name) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
    return {n for n in names if n and not n.startswith("_")}


class Imports:
    """The import statements at the head of an old file, by the names they bring in."""

    def __init__(self, head, text, paths):
        self.of, self.blocks, self.typing, self.source, self.paths = {}, {}, {}, text, paths
        for k, (node, text) in enumerate(head):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._add(self.of, k, node)
            elif isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
                for n in node.body:
                    self._add(self.typing, k, n)
            elif isinstance(node, ast.Try):                 # taken over as a whole
                bound = {a.asname or a.name for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))
                         for a in n.names} | {name_of(n) for n in ast.walk(node) if name_of(n)}
                for name in bound:
                    self.blocks[name] = k, ast.get_source_segment(self.source, node)
            elif not is_docstring(node):
                stop(f"line {node.lineno}: a statement at the head of the file that this program does not know")

    def add(self, other, names):
        """Takes over the imports of ``names`` from another file."""
        for n in names:
            k, node, real, alias = other.of[n]
            _, mine, name, _ = self.of.setdefault(n, (k + 1000, node, real, alias))
            if (getattr(mine, "module", None), name) != (getattr(node, "module", None), real):
                stop(f"{n} is not the same in the two files")

    @staticmethod
    def _add(where, k, node):
        for a in node.names:
            if a.name == "*":
                for name in star_names(node):
                    where.setdefault(name, (k, node, name, name))
            else:
                where[a.asname or a.name.split(".")[0]] = k, node, a.name, a.asname

    def lines(self, names, path, where=None):
        """Import statements for ``names`` in the file ``path``, in the order of the old file."""
        found, first = collections.defaultdict(set), {}
        for name in names:
            k, node, real, alias = (where or self.of)[name]
            module = None
            if isinstance(node, ast.ImportFrom):
                module = relative(self.paths.target(node, OLD + ".py"), path) if node.level else node.module
            key = module or (k, node.lineno)
            order = {a.name: i for i, a in enumerate(node.names)}.get(real, 0)
            first[key] = min(first.get(key, (k, node.lineno)), (k, node.lineno))
            found[key].add(((k, order), real, "" if alias in (None, real) else alias))
        out = []
        for key in sorted(found, key=first.get):
            what = [f"{real} as {alias}" if alias else real for _, real, alias in sorted(found[key])]
            out += [from_import(key, what)] if isinstance(key, str) else [f"import {w}" for w in what]
        return out


def from_import(module, names):
    line = f"from {module} import {', '.join(names)}"
    return line if len(line) <= 100 else f"from {module} import (\n    " + ",\n    ".join(names) + ",\n)"


# ------------------------------------------------------------------ writing


def split(old, table):
    """``{path: text}`` of the new files, from ``{module: text}`` of the old ones."""
    text, paths = old[OLD], Paths(table)
    head, units, (class_lead, class_head), big = read(text)
    imports = Imports(head, text, paths)
    pages = {p: e for p, e in table.items() if p.endswith("__init__.py")}
    files = {p: e for p, e in table.items() if "whole" in e}
    table = {p: e for p, e in table.items() if p not in pages and p not in files}
    where, listed = {}, collections.Counter()
    for part, entry in table.items():
        for key, member in (("names", False), ("members", True)):
            for name in entry.get(key, "").split():
                where[name, member] = part
                listed[name, member] += 1
    if twice := [k[0] for k, n in listed.items() if n > 1]:
        stop("twice in the table:", *twice)
    if unknown := [repr(u) for u in units if (u.name, u.member) not in where]:
        stop("not in the table (split_gb_moves.toml):", *unknown)
    have = {(u.name, u.member) for u in units}
    inner = collections.defaultdict(set)
    for u in units:
        if u.member:
            inner[where[u.name, True]] |= {n.id for node in u.nodes if not isinstance(node, ast.FunctionDef)
                                           for n in ast.walk(node) if isinstance(n, ast.Name)} | {u.name}
    if gone := [n for n in where if n not in have]:
        print("in the table, but no longer in the file:", ", ".join(n for n, _ in gone))
    home = [p for p, e in table.items() if e.get("home")]
    if len(home) != 1:
        stop("exactly one section of the table needs home = true")
    home = home[0]
    parts = {p: [u for u in units if where[u.name, u.member] == p] for p in table}
    defined = {u.name: where[u.name, False] for u in units if not u.member} | {BIG: home}
    new = {}
    for path, entry in files.items():
        taken = {n: p for p, e in table.items() for n in e.get("from_" + entry["whole"], "").split()}
        if twice := [n for n in taken if n in defined]:
            stop(f"{entry['whole']} and {OLD} both define:", *twice)
        new[path] = whole(old[entry["whole"]], entry["whole"], path, taken, parts, imports, paths)
        new[entry["whole"] + ".py"] = same_module(entry["whole"], path)
    for p, entry in table.items():
        if p != home and any(u.member for u in parts[p]):
            defined[entry["mixin"]] = p

    # what each part imports from the others when it is loaded
    needs, texts = {}, {}
    for p, own in parts.items():
        run, notes = set(), set()
        for u in own:
            a, b = globals_used(u)
            if missing := [n for n in a if n not in defined and n not in imports.of and n not in imports.blocks
                           and n not in EVERYWHERE and not hasattr(builtins, n) and n not in local_names(u)
                           and not (u.member and n in inner[p])]:
                if u.member and any(n in names for names in inner.values() for n in missing):
                    stop(f"{u!r}, in {p}, needs {missing} of the class when it is defined; put them into one file")
                print(f"note: {u!r} uses {missing}, which the old file does not define either")
            run, notes = run | a | {n for n in b if n in imports.blocks}, notes | b
        if p == home:
            run |= {n.id for b in big.bases for n in ast.walk(b) if isinstance(n, ast.Name)}
            run |= {e["mixin"] for q, e in table.items() if q != home and any(u.member for u in parts[q])}
        late = set(table[p].get("late", "").split())           # set by the home file, see its last lines
        if late and any(defined.get(n) != home for n in late):
            stop(f"{p}: only names of {home} can come late")
        needs[p] = {n for n in run if n in defined and defined[n] != p} - late, run, (notes | late) - run | late
    order_of(needs, defined, parts)
    for p in needs:
        for n in needs[p][0]:
            if p != home and defined[n].count("/") > p.count("/"):
                print(f"note: {p} takes {n} from {defined[n]}")
                if p.count("/") == 0:
                    stop(f"{p} is for all moves and must not need the galactic binaries")

    for p, own in parts.items():
        cross, run, notes = needs[p]
        entry = table[p]
        texts[p] = "\n".join([
            '"""' + entry["doc"].strip() + '\n"""', "", "from __future__ import annotations", "",
            *header(imports, cross, run, notes, defined, p), ""])
        texts[p] += paths.move(
            body(own, entry, p == home, class_lead, class_head, big,
                 [e["mixin"] for q, e in table.items() if q != home and any(u.member for u in parts[q])]),
            OLD + ".py", p)
        if p == home:
            later = {q: e["late"].split() for q, e in table.items() if "late" in e}
            for q, names in later.items():
                name = module_of(q).rpartition(".")[2]
                texts[p] += (f"\n\n# The methods in {name}.py use these classes by name; that file is loaded first.\n"
                             f"from . import {name} as _{name}  # noqa: E402\n\n"
                             + "".join(f"_{name}.{n} = {n}\n" for n in names))
    for p, entry in pages.items():
        folder = p.removesuffix("__init__.py")
        inside = sorted({q.removeprefix(folder).split("/")[0] for q in [*table, *files] if q.startswith(folder)})
        if silent := [q for q in inside if q not in entry["doc"]]:
            stop(f"the page of {p} says nothing about:", *silent)
        texts[p] = '"""' + entry["doc"].strip() + '\n"""\n'
    texts[OLD + ".py"] = old_path(head, units, table, parts)
    return texts | new


def whole(text, name, path, taken, parts, imports, paths):
    """A file that moves as it is; ``taken`` are the names that go elsewhere, and are imported back."""
    head, units = read_plain(text)
    if gone := [n for n in taken if n not in {u.name for u in units}]:
        stop(f"no longer in {name}:", *gone)
    out = same_logger(paths.move(text, name + ".py", path), name)
    for u in units:
        if u.name in taken:
            if out.count(u.text) != 1:
                stop(f"{u.name} of {name} cannot be moved")
            out = out.replace(u.text, "")
            run, notes = globals_used(u)
            here = Imports([(n, t) for n, t in head if isinstance(n, (ast.Import, ast.ImportFrom))], text, paths)
            if missing := [n for n in run | notes if n not in here.of and not hasattr(builtins, n) and n != u.name]:
                stop(f"{u.name} of {name} needs more of that file:", *missing)
            imports.add(here, [n for n in run | notes if n in here.of])
            parts[taken[u.name]].append(u)
    if taken:
        last = [t for n, t in head if isinstance(n, (ast.Import, ast.ImportFrom))][-1]
        last = paths.move(last, name + ".py", path)
        by_file = collections.defaultdict(list)
        for n, p in taken.items():
            by_file[p].append(n)
        more = "".join(from_import(relative(module_of(p), path), sorted(by_file[p])) + "\n" for p in sorted(by_file))
        if out.count(last) != 1:
            stop(f"the imports of {name} are not what this program expects")
        out = out.replace(last, last + more)
    return out


def same_module(name, path):
    folder, _, module = relative(module_of(path), name + ".py").rpartition(".")
    return (f'"""The former path of :mod:`{module_of(path)}`: both names give the same module."""\n\n'
            f"import sys\nfrom typing import TYPE_CHECKING\n\nfrom {folder or '.'} import {module}\n\n"
            f"if TYPE_CHECKING:\n    from {folder}.{module} import *  # noqa: F401,F403\n\n"
            f"sys.modules[__name__] = {module}\n")


def local_names(unit):
    """Names that a class body of a unit binds itself (LOAD_NAME finds them there)."""
    return {n for node in unit.nodes for m in ast.walk(node) if isinstance(m, ast.ClassDef)
            for n in map(name_of, m.body) if n} | {unit.name, "__name__", "__module__", "__qualname__"}


def order_of(needs, defined, parts):
    """Stops when two parts need each other at import time."""
    after = {p: {defined[n] for n in cross} for p, (cross, _, _) in needs.items()}
    done = []
    while len(done) < len(after):
        ready = [p for p in after if p not in done and after[p] <= set(done)]
        if not ready:
            lines = []
            for p in after:
                if p not in done:
                    for q in after[p] - set(done):
                        for u in parts[p]:
                            if n := sorted(x for x in globals_used(u)[0] if defined.get(x) == q):
                                lines.append(f"{p} -> {q}: {u!r} uses {', '.join(n)}")
            stop("these files need each other:", *lines)
        done += ready
    return done


def header(imports, cross, run, notes, defined, part):
    if "logger" in run:
        run = run | {"logging"}
    out = imports.lines([n for n in run if n in imports.of and n not in defined], part)
    for text in dict.fromkeys(imports.blocks[n][1] for n in sorted(run) if n in imports.blocks):
        out += ["", *text.splitlines()]
    by_file = collections.defaultdict(list)
    for n in cross:
        by_file[defined[n]].append(n)
    here = lambda q: relative(module_of(q), part)      # noqa: E731
    out += [""] + [from_import(here(q), sorted(by_file[q])) for q in sorted(by_file)] if by_file else []
    typing = {n for n in notes if n in imports.typing or n in imports.of or defined.get(n, part) != part}
    typing -= {n for n in typing if hasattr(builtins, n)}
    if typing:
        lines = imports.lines([n for n in typing if n in imports.of], part, imports.of)
        lines += imports.lines([n for n in typing if n in imports.typing and n not in imports.of], part,
                               imports.typing)
        late = collections.defaultdict(list)
        for n in typing:
            if n not in imports.of and n not in imports.typing:
                late[defined[n]].append(n)
        lines += [from_import(here(q), sorted(late[q])) for q in sorted(late)]
        if "TYPE_CHECKING" not in run:
            out.insert(0, "from typing import TYPE_CHECKING")
        out += ["", "if TYPE_CHECKING:", *textwrap.indent("\n".join(lines), "    ").splitlines()]
    if "logger" in run:
        out += ["", logger_line()]
    return out


def body(own, entry, is_home, class_lead, class_head, big, mixins):
    """The statements of one file: first those of the module, then the class."""
    out = ""
    for u in own:
        if u.member:
            continue
        out += u.text if u.text.startswith("\n") else "\n" + u.text
    members = [u for u in own if u.member]
    if is_home:
        bases = [ast.unparse(b) for b in big.bases]
        first, rest = class_head.split(":\n", 1)
        if ast.unparse(ast.parse(first + ": pass").body[0].bases[0]) != bases[0]:
            stop("the head of the big class is not what this program expects")
        klass = class_lead + f"class {BIG}(\n    " + ",\n    ".join(mixins + bases) + ",\n):\n" + rest
        klass += "".join(u.text for u in members)
        # classes that inherit from the big one come after it
        early, late = [], []
        for u in own:
            if not u.member:
                (late if BIG in globals_used(u)[0] or any(
                    isinstance(n, ast.ClassDef) and any(ast.unparse(b) == BIG or b_in(late, b) for b in n.bases)
                    for n in u.nodes) else early).append(u)
        out = "".join(t if t.startswith("\n") else "\n" + t for t in (
            u.text for u in early)) + klass + "".join(u.text for u in late)
    elif members:
        doc = textwrap.indent('"""' + entry["mixin_doc"].strip() + '"""', "    ")
        out += f"\n\nclass {entry['mixin']}:\n{doc}\n" + "".join(u.text for u in members)
    return "\n\n" + out.strip("\n") + "\n"


def b_in(units, base):
    return ast.unparse(base) in {u.name for u in units}


def old_path(head, units, table, parts):
    """What is left at the old path: the docstring, the imports, all names, and :class:`_OldPath`."""
    keep = "".join(t for _, t in head)
    names = collections.defaultdict(list)
    for p, own in parts.items():
        names[p] = sorted(n for u in own if not u.member and u in units for n in bound(u))
        if table[p].get("home"):
            names[p] = sorted(names[p] + [BIG])
        elif any(u.member for u in own):
            names[p] = sorted(names[p] + [table[p]["mixin"]])
    folders = sorted({p.split("/")[0].removesuffix(".py") for p in table})
    out = keep.rstrip("\n") + "\n\n# The code itself, one file per part. tools/split_gb_moves.py has put it there.\n"
    out += from_import(".", [f"{f} as _{f}" for f in folders]) + "\n"
    out += "\n".join(from_import("." + module_of(p)[len(ROOT) + 1:], names[p]) for p in table if names[p]) + "\n"
    out += "\n" + logger_line() + "\n\n" + special["__all__"] + "\n"
    out += "\n_PARTS = (\n" + "".join(f"    _{module_of(p)[len(ROOT) + 1:]},\n" for p in table) + ")\n"
    if taken := {"_" + f for f in folders} & ({u.name for u in units} | {"_PARTS", "_OldPath"}):
        stop("the old path needs these names for itself:", *taken)
    if "\nimport sys\n" not in out:
        out = out.replace("\nimport os\n", "\nimport os\nimport sys\n", 1)
    return out + OLD_PATH_CODE


def bound(unit):
    """All names that a statement of the module binds."""
    return {unit.name} | {n.id for node in unit.nodes if isinstance(node, ast.Assign)
                          for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}


OLD_PATH_CODE = '''

class _OldPath(ModuleType):
    """This module: a name that is set here is set in every part that uses it.

    The code has moved to the files above, and each of them looks a name up in
    its own module. Tests and scripts replace names at this path
    (``mock.patch.object(gbspecialstretch, "cp", ...)``); without this class such
    a replacement would no longer reach the code.
    """

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for part in _PARTS:
                if name in vars(part):
                    setattr(part, name, value)


sys.modules[__name__].__class__ = _OldPath
'''


# ------------------------------------------------------------------ the proof


def code_key(code):
    """What a code object does, without where it stands."""
    return (code.co_code, code.co_exceptiontable, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_flags, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            tuple(code_key(c) if isinstance(c, types.CodeType) else (type(c), repr(c)) for c in code.co_consts))


def plain(code):
    """The instructions, with two differences taken out that do nothing.

    A call ``name.method()`` looks the method up in one step, except when the module imports something
    called ``name``: then it is an attribute that is called. Python 3.12 chooses by that alone. And a
    class defined inside a method knows the name of the class around it."""
    steps = [(i.opname, i.argval if not isinstance(i.argval, types.CodeType) else plain(i.argval))
             for i in dis.get_instructions(code)]
    out = []
    for k, (op, arg) in enumerate(steps):
        if op == "PUSH_NULL" and steps[k + 1][0].startswith("LOAD_") and steps[k + 2][0] == "LOAD_ATTR":
            continue
        out.append((op, None if "JUMP" in op or op == "FOR_ITER" else re.sub(r"\b\w+Mixin\.", BIG + ".", repr(arg))))
    return out, code.co_varnames, code.co_freevars, code.co_cellvars, code.co_flags


def functions(text, key=None):
    """``{name: [key of its code object]}``; methods of a mixin count as those of the big class."""
    out = collections.defaultdict(list)

    def of_body(code, prefix):
        for c in code.co_consts:
            if isinstance(c, types.CodeType):
                out[prefix + c.co_name].append((key or code_key)(c))
    tree = compile(text, "f", "exec", dont_inherit=True)
    classes = {n.name for n in ast.parse(text).body if isinstance(n, ast.ClassDef)}
    for c in tree.co_consts:
        if isinstance(c, types.CodeType):
            if c.co_name in classes:
                name = BIG if c.co_name.endswith("Mixin") or c.co_name == BIG else c.co_name
                of_body(c, name + ".")
            else:
                out[c.co_name].append((key or code_key)(c))
    return out


def compare(old, new, table):
    """Prints what is different; returns whether nothing is."""
    paths = Paths(table)
    old_text, old = old, {name: paths.full(text, name + ".py") for name, text in old.items()}
    new = {path: paths.full(text, path) for path, text in new.items()}

    def of_all(key):
        found = collections.defaultdict(list), collections.defaultdict(list)
        for k, texts in enumerate((old, new)):
            for text in texts.values():
                for name, keys in functions(text, key).items():
                    found[k][name] += keys
        found[1].pop("_OldPath.__setattr__")
        return found
    same = lambda a, b, name: sorted(map(repr, a.get(name, []))) == sorted(map(repr, b.get(name, [])))   # noqa: E731
    before, after = of_all(None)
    differ = [n for n in sorted(set(before) | set(after)) if not same(before, after, n)]
    before2, after2 = of_all(plain)
    really = [n for n in differ if not same(before2, after2, n)]
    ok = not really
    print(f"{sum(map(len, before.values()))} functions and methods before, {sum(map(len, after.values()))} after")
    print(f"  {sum(map(len, before.values())) - len(differ)} have the same bytecode, constants and names")
    if differ:
        print(f"  {len(differ) - len(really)} differ only in the way a method is looked up, or in the name of the "
              "class around a local class: " + ", ".join(n for n in differ if n not in really))
    if really:
        print("  DIFFERENT:", *really)
    # the statements themselves, with their comments
    before, pool, lost, count = "\n".join(old.values()), "\n".join(new.values()), [], 0
    for name, text in old.items():
        head, units = read(text)[:2] if name == OLD else read_plain(text)
        units = [u for u in units if u.name != "logger"]
        texts = {repr(u): "\n" + u.text.strip("\n") + "\n" for u in units}
        lost += [n for n, t in texts.items() if pool.count(t) != before.count(t)]
        at = new[OLD + ".py"].replace("import sys\n", "", 1) if name == OLD else next(
            new[p] for p, e in table.items() if e.get("whole") == name)
        lost += [ast.unparse(n)[:60] for n, t in head if t.strip("\n") not in at]
        count += len(units) + len(head)
    print(f"{count} statements with their comments; "
          + ("all there once, word for word" if not lost else "LOST OR TWICE: " + ", ".join(lost)))
    # what a relative import inside a function is called now
    for name, text in old_text.items():
        units = read(text)[1] if name == OLD else read_plain(text)[1]
        for u in units:
            changed = [n for node in u.nodes for n in ast.walk(node) if isinstance(n, ast.ImportFrom) and n.level]
            for n in changed:
                print(f"  {name}, line {n.lineno}, {u!r}: from {'.' * n.level}{n.module or ''} -> "
                      f"{paths.target(n, name + '.py')}")
    return ok and not lost


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="write nothing")
    parser.add_argument("--compare", metavar="COMMIT", help="the package against the files of this commit")
    args = parser.parse_args()
    table = tomllib.loads((HERE / "split_gb_moves.toml").read_text())
    names = [OLD] + [e["whole"] for e in table.values() if "whole" in e]
    if args.compare:
        old = {n: subprocess.run(["git", "show", f"{args.compare}:{(MOVES / n).relative_to(HERE.parent)}.py"],
                                 cwd=HERE.parent, capture_output=True, text=True, check=True).stdout for n in names}
        sys.exit(not compare(old, {p: (MOVES / p).read_text() for p in [*table, *(n + ".py" for n in names)]}, table))
    old = {n: (MOVES / (n + ".py")).read_text() for n in names}
    if "_OldPath" in old[OLD]:
        stop("the file is split already; restore the old files first (git checkout COMMIT -- FILE, of before)")
    new = split(old, table)
    good = compare(old, new, table)
    for path, t in new.items():
        print(f"{path:32s} {t.count(chr(10)):7,d} lines")
    if good and not args.check:
        for path, t in new.items():
            (MOVES / path).parent.mkdir(parents=True, exist_ok=True)
            (MOVES / path).write_text(t)
        print("written. The record of the settings names the files, so write it again:\n"
              "    python -m tests.reference.resolved_config --write")
    sys.exit(not good)


if __name__ == "__main__":
    main()
