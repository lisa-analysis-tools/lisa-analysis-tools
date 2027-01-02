"""The record of a run: everything in its store that is not a row of samples.

A store has one group ``global_fit/record`` with parts such as ``data/grid``, ``noise/model``,
``branches/gb/parameters`` or ``sessions/000/settings``. This module knows how a part is written
and read, and nothing about what is in it; :mod:`lisatools.globalfit.run_record` fills them.

Each part is a group or a dataset with four attributes:

* ``description``, one line;
* ``use``, :data:`MUST_MATCH` or :data:`INFORMATION`;
* ``format``, the version of its layout;
* ``fingerprint`` of the content. It is written last, so a part without it was cut off by a crash.
  It counts as missing and is written again.

Two parts are exceptions and have no fingerprint. The seconds of each move (:func:`write_seconds`) grow
with the rows, and are there only when the run measured them. What the operators remember for a restart
(:func:`write_restart`) is replaced with every row.

Numbers and short texts are attributes; arrays, tables and long texts are datasets (UTF-8, which
``h5dump`` and HDFView show as text). An array says its ``units`` and its ``axes``.

Example:
    >>> import h5py
    >>> from lisatools.globalfit.store_record import read_record, write_record
    >>> file = h5py.File("example", "w", driver="core", backing_store=False)
    >>> write_record(file, "data/source", {"start": 5.0, "channels": ["X", "Y", "Z"]},
    ...              "The data that were analysed", units={"start": "s"})
    >>> read_record(file, "data/source")
    {'start': 5.0, 'channels': ['X', 'Y', 'Z']}
"""

from __future__ import annotations

import hashlib
import json

import h5py
import numpy as np

#: The group with the record, inside the group of the run.
RECORD = "record"
#: The layout of a part. A reader can tell an older one by it.
FORMAT = 1
MUST_MATCH = "must match when the run is continued"
INFORMATION = "information"

_ABOUT = ("description", "use", "format", "fingerprint")
_TEXT = h5py.string_dtype("utf-8")
#: Longer texts, and all with several lines, become datasets. An attribute holds 64 kB at most.
_LONG = 200


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------


def write_record(group, path, content, description, *, must_match=False, units=None, axes=None):
    """Write one part of the record.

    Args:
        group (h5py.Group): The group of the run.
        path: Where, such as ``"noise/model"``.
        content: A number, text or array, a list of texts, a table (a list of dicts with the same
            keys), or a dict of these. ``None`` is allowed inside a dict.
        description: One line that says what this is.
        must_match: Whether a run is only continued when this is unchanged.
        units: The unit, or ``{key: unit}`` for a dict.
        axes: What the axes of an array are, such as ``"time, link"``, or ``{key: axes}``.

    Raises:
        ValueError: The part exists. The record of a run is not rewritten.
    """
    parent, name = _place(group, path)
    content = _plain(content)
    if name in parent:
        if _is_complete(parent[name]):
            raise ValueError(f"{parent.name}/{name} exists, and a record is not rewritten.")
        _remove_rest(parent, name, keep_group=isinstance(content, dict))
    if not isinstance(content, dict):
        node = _dataset(parent, name, content, units, axes)
    else:
        node = parent.require_group(name)
        for key, value in content.items():
            _store(node, str(key), value, (units or {}).get(key), (axes or {}).get(key))
    _describe(node, content, description, must_match)


def link_record(group, path, target):
    """Let the name ``path`` in the record show an object that is elsewhere in the run.

    Args:
        group (h5py.Group): The group of the run.
        path: The name in the record, such as ``"branches/gb/band_edges"``.
        target: The object, as a path in ``group``, such as ``"sub_backend/gb/band_edges"``.
    """
    parent, name = _place(group, path)
    if parent.get(name, getlink=True) is None:
        parent[name] = h5py.SoftLink(f"{group.name.rstrip('/')}/{target}")


def share_record(group, path, earlier):
    """Give the part ``earlier`` the second name ``path``, which takes no space."""
    parent, name = _place(group, path)
    if name in parent:
        del parent[name]
    parent[name] = group[f"{RECORD}/{earlier}"]


def _remove_rest(parent, name, keep_group):
    """Remove what a crash left of a part, but not the parts inside it."""
    node = parent[name]
    if not (keep_group and isinstance(node, h5py.Group)):
        del parent[name]
        return
    for key in list(node.attrs):
        del node.attrs[key]
    for key in list(node):
        if isinstance(node.get(key, getlink=True), h5py.HardLink) and not _is_complete(node[key]):
            del node[key]


def copy_record(group, new):
    """Copy the record of a run into a rebuilt store, for tools that write a store anew.

    It is copied as one object, so that parts with two names stay one. The names that only point to
    something else are made again too. Nothing is copied when ``group`` is from before the record.

    Args:
        group (h5py.Group): The group of the run in the old file.
        new (h5py.Group): The same group in the new file.
    """
    if RECORD in group:
        if RECORD in new:
            del new[RECORD]
        group.copy(RECORD, new)
    for name in group:
        link = group.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            if new.get(name, getlink=True) is not None:
                del new[name]
            new[name] = link


def _place(group, path):
    folder, _, name = f"{RECORD}/{path}".rpartition("/")
    return group.require_group(folder), name


def _describe(node, content, description, must_match):
    node.attrs["description"] = description
    node.attrs["use"] = MUST_MATCH if must_match else INFORMATION
    node.attrs["format"] = FORMAT
    node.attrs["fingerprint"] = fingerprint(content)


def _store(node, name, value, unit=None, axes=None):
    """Write ``value`` under ``name`` into a group, as an attribute if it is short."""
    if name in _ABOUT:
        raise ValueError(f"{name!r} is a name that every part uses for itself.")
    if isinstance(value, dict):
        sub = node.create_group(name)
        for key, item in value.items():
            _store(sub, str(key), item)
    elif value is None:
        node.attrs[name] = h5py.Empty("f")
    elif isinstance(value, (bool, int, float)) or (
            isinstance(value, str) and len(value) <= _LONG and "\n" not in value):
        node.attrs[name] = value
        if unit:
            node.attrs[f"{name}, unit"] = unit
    else:
        _dataset(node, name, value, unit, axes)


def _dataset(parent, name, value, unit=None, axes=None):
    """Write a text, an array, a list of texts or a table as a dataset."""
    if isinstance(value, str):
        node = parent.create_dataset(name, data=value, dtype=_TEXT)
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        node = parent.create_dataset(name, data=_table(value))
    elif isinstance(value, list):
        node = parent.create_dataset(name, data=np.array(value, dtype=object), dtype=_TEXT)
    else:
        packed = dict(compression="gzip", shuffle=True) if np.size(value) > 512 else {}
        node = parent.create_dataset(name, data=value, **packed)
    for key, text in (("units", unit), ("axes", axes)):
        if text:
            node.attrs[key] = text
    return node


def _table(rows):
    """A list of dicts with the same keys, as one array with named columns."""
    def kind(column):
        values = [row[column] for row in rows]
        if all(isinstance(v, bool) for v in values):
            return np.bool_
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return np.int64
        return np.float64 if all(isinstance(v, float) for v in values) else _TEXT

    table = np.empty(len(rows), dtype=[(column, kind(column)) for column in rows[0]])
    for i, row in enumerate(rows):
        table[i] = tuple(row.values())
    return table


# ----------------------------------------------------------------------
# The seconds of each move, the one part that grows with the rows
# ----------------------------------------------------------------------

#: One column per move and one row per stored iteration. It has no fingerprint: it is never complete.
SECONDS = f"{RECORD}/seconds"


def write_seconds(group, row, seconds):
    """Keep how long each move took in the iteration that made one row of the samples.

    What is there for this row and later ones is from before the run went back, and is removed.

    Args:
        group (h5py.Group): The group of the run.
        row: Number of the row.
        seconds (dict | None): ``{move: seconds}``. ``None``: they were not measured. A store without
            this part does not get it then.
    """
    part = group.get(SECONDS)
    if part is None:
        if not seconds:
            return
        part = group.create_group(SECONDS)
        part.attrs.update(description="Seconds that each move took, for each row of the samples",
                          use=INFORMATION, format=FORMAT)
        part.create_dataset("moves", shape=(0,), maxshape=(None,), chunks=(64,), dtype=_TEXT)
        # Not compressed: a compressed chunk moves whenever a row is added, and its old place is lost.
        table = part.create_dataset("table", shape=(0, 0), maxshape=(None, None), chunks=(64, 16),
                                    dtype="f4", fillvalue=np.nan)
        table.attrs.update(units="s", axes="row, move")
    names, table = part["moves"], part["table"]
    if not seconds:
        if row < len(table):
            table.resize(row, axis=0)
        return
    known = [_scalar(name) for name in names[()]]
    new = [name for name in seconds if name not in known]
    if new:
        names.resize((len(known) + len(new),))
        names[len(known):] = new
        known += new
    table.resize((row + 1, len(known)))
    table[row] = [seconds.get(name, np.nan) for name in known]


def read_seconds(group):
    """What :func:`write_seconds` has kept.

    Returns:
        tuple: The names of the moves, and an array ``(rows, moves)`` with NaN where a move did not
        run. It can have fewer rows than the samples, and more just after a run went back to an
        earlier row. No names, and no rows, when the times were never measured.
    """
    part = group.get(SECONDS)
    if part is None:
        return [], np.empty((0, 0), dtype="f4")
    return [_scalar(name) for name in part["moves"][()]], part["table"][()]


# ----------------------------------------------------------------------
# What the operators remember for a restart, the one part that is replaced with every row
# ----------------------------------------------------------------------

#: Only the latest is kept, with the number of the row it belongs to. See :mod:`lisatools.globalfit.restart`.
RESTART = f"{RECORD}/restart"


def write_restart(group, rows, values):
    """Keep what the operators remember after the last row, in place of what was there.

    What has the same name, shape and type is written where the one before is: the space of an object that
    is made anew for every row would be lost.

    Args:
        group (h5py.Group): The group of the run.
        rows: How many rows the run has now.
        values (dict): Names (without ``/``) and, for each, a number, a short text, ``None``, an
            array or a dict of these.
    """
    part = group.get(RESTART)
    if part is None:
        part = group.create_group(RESTART)
        part.attrs.update(description="What the operators remember after the last row, for a restart",
                          use=INFORMATION, format=FORMAT)
    part.attrs.modify("rows", -1)  # a crash in the next line leaves this
    _replace(part.require_group("values"), values)
    part.attrs.modify("rows", int(rows))


def read_restart(group, rows):
    """What :func:`write_restart` has kept, or ``None`` if that was not together with row number ``rows``."""
    part = group.get(RESTART)
    if part is None or int(part.attrs.get("rows", -1)) != int(rows):
        return None
    return _load(part["values"])


def _replace(node, content):
    """Give the group ``node`` the ``content``, and write over the arrays that have the same shape."""
    def is_node(value):
        return isinstance(value, (dict, np.ndarray))

    for key in list(node):
        if not is_node(content.get(key)):
            del node[key]
    for key in list(node.attrs):
        if key not in content or is_node(content[key]):
            del node.attrs[key]
    for key, value in content.items():
        old = node.get(key)
        if isinstance(value, dict):
            if isinstance(old, h5py.Dataset):
                del node[key]
            _replace(node.require_group(key), value)
        elif not isinstance(value, np.ndarray):
            before, value = _scalar(node.attrs[key]) if key in node.attrs else NotImplemented, _scalar(value)
            if type(before) is type(value) in (bool, int, float):
                node.attrs.modify(key, value)
            elif type(before) is not type(value) or before != value:
                node.attrs[key] = h5py.Empty("f") if value is None else value
        elif isinstance(old, h5py.Dataset) and (old.shape, old.dtype) == (value.shape, value.dtype):
            old[...] = value
        else:
            if old is not None:
                del node[key]
            node.create_dataset(key, data=value)


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


def read_record(group, path):
    """The content of one part of the record, as :func:`write_record` was given it.

    Returns:
        The content, with NumPy scalars as Python numbers and tuples as lists; ``None`` if the
        store does not have it.

    Raises:
        ValueError: It does not fit its fingerprint, so the file is damaged.
    """
    node = group.get(f"{RECORD}/{path}")
    if node is None or not _is_complete(node):
        return None
    content = _load(node)
    if fingerprint(content) != node.attrs["fingerprint"]:
        raise ValueError(f"{node.name} in {group.file.filename} is damaged.")
    return content


def records(group, below="") -> list:
    """The parts of the record, for an overview.

    Args:
        group (h5py.Group): The group of the run.
        below: Only the parts under this path.

    Returns:
        list[dict]: ``path``, ``description``, ``use``, ``format``, ``fingerprint`` and
        ``bytes`` (in the file) of each part.
    """
    found = []

    def visit(node, path):
        if _is_complete(node):
            found.append({"path": path, **{key: _scalar(node.attrs[key]) for key in _ABOUT},
                          "bytes": _bytes(node)})
        if isinstance(node, h5py.Group):
            for name in node:
                if isinstance(node.get(name, getlink=True), h5py.HardLink):
                    visit(node[name], f"{path}/{name}".lstrip("/"))

    start = group.get(f"{RECORD}/{below}" if below else RECORD)
    if start is not None:
        visit(start, below)
    return found


def is_complete(group, path) -> bool:
    """Whether the store of the run ``group`` has the part ``path``, written to its end."""
    node = group.get(f"{RECORD}/{path}")
    return node is not None and _is_complete(node)


def _is_complete(node):
    return "fingerprint" in node.attrs


def _load(node):
    if isinstance(node, h5py.Dataset):
        value = node[()]
        if node.dtype.names:
            return [{column: _scalar(cell) for column, cell in zip(node.dtype.names, row)}
                    for row in value]
        if h5py.check_string_dtype(node.dtype):
            return _scalar(value) if node.shape == () else [_scalar(text) for text in value]
        return value
    content = {key: _scalar(value) for key, value in node.attrs.items()
               if key not in _ABOUT and not key.endswith(", unit")}
    for name in node:
        # Links show something else, and a part inside a part stands for itself.
        if (isinstance(node.get(name, getlink=True), h5py.HardLink)
                and not _is_complete(node[name])):
            content[name] = _load(node[name])
    return content


def _scalar(value):
    if isinstance(value, h5py.Empty):
        return None
    if isinstance(value, bytes):
        return value.decode()
    return value.item() if isinstance(value, np.generic) else value


def _bytes(node):
    """Bytes in the file, without the parts inside this one. Texts count with their length."""
    if isinstance(node, h5py.Group):
        return sum(_bytes(node[name]) for name in node
                   if isinstance(node.get(name, getlink=True), h5py.HardLink)
                   and not _is_complete(node[name]))
    if h5py.check_string_dtype(node.dtype):
        texts = [node[()]] if node.shape == () else node[()]
        return sum(len(text) for text in texts)
    if node.dtype.names:
        return sum(len(str(cell)) for row in node[()] for cell in row)
    return node.id.get_storage_size()


# ----------------------------------------------------------------------
# Comparing
# ----------------------------------------------------------------------


def _plain(value):
    """``value`` as reading it back gives it."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, (str, dict)) for item in value):
            return [_plain(item) for item in value]
        value = np.asarray(value, dtype=None if len(value) else float)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _plain(_scalar(value.item()))
        return [_scalar(item) for item in value.tolist()] if value.dtype.kind in "OSU" else value
    return value


def fingerprint(content) -> str:
    """The first 16 characters of a SHA-256 of ``content``; the order of keys does not matter."""
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, dict):
            for key in sorted(value):
                digest.update(f"<{key}>".encode())
                add(value[key])
        elif isinstance(value, list):
            for item in value:
                digest.update(b"<item>")
                add(item)
        elif isinstance(value, np.ndarray):
            digest.update(f"{value.dtype.str}{value.shape}".encode())
            digest.update(np.ascontiguousarray(value).reshape(-1).view(np.uint8))
        else:
            digest.update(f"{type(value).__name__}:{value!r}".encode())

    add(_plain(content))
    return digest.hexdigest()[:16]


def differences(old, new, path="") -> list:
    """What differs between two contents, one line ``"name: old -> new"`` for each.

    A text that holds JSON is compared entry by entry.
    """
    old, new = _plain(old), _plain(new)
    if isinstance(old, str) and isinstance(new, str) and old[:1] == new[:1] == "{":
        old, new = json.loads(old), json.loads(new)
    if isinstance(old, dict) and isinstance(new, dict):
        lines = []
        for key in [*old, *(key for key in new if key not in old)]:
            where = f"{path}.{key}" if path else str(key)
            if key not in new:
                lines.append(f"{where}: {_short(old[key])} -> (not set)")
            elif key not in old:
                lines.append(f"{where}: (not set) -> {_short(new[key])}")
            else:
                lines += differences(old[key], new[key], where)
        return lines
    if fingerprint(old) == fingerprint(new):
        return []
    return [f"{path}: {_short(old)} -> {_short(new)}"]


def _short(value):
    if isinstance(value, np.ndarray):
        return f"array {value.shape} {fingerprint(value)}"
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= 120 else f"{text[:100]}... {fingerprint(value)}"
