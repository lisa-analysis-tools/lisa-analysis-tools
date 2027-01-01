"""How the large rows of a store are kept: one per HDF5 chunk, and the hot temperatures now and then.

Nearly all of the store of a large fit is ``sub_backend/gb/chain``, the parameters at all
temperatures: with 24 of them and 4 walkers 12 MB for each saved iteration, against 1 MB for the cold
chain. The hot temperatures are needed to continue the run, which takes the latest row, and to judge
the tempering, for which some rows are enough. With ``general.hot_rows_every = 10``, the default, the
store keeps every 10th row of them and the latest, and has about a fifth of the size.

Then the run has a group ``hot_rows/<branch>`` with

* ``kept``, one flag per row: whether its ``chain`` and ``inds`` are in ``sub_backend/<branch>``;
* ``chain``, ``inds`` and ``row``: two places for the rows that are not kept, used in turn, and which
  rows are in them (-1 while one is written).

Two places, because a row must be complete in the file before the one before it goes: the run may be
killed at any moment. Writing the row in its usual place and removing it later would save nothing,
because HDF5 loses the space of removed data when the file is closed, which a run does at every save.

The rows of all temperatures are concerned, also the cold one, which ``chain/<branch>`` holds in full.
Everything else of the branch (counters, temperatures, signal-to-noise ratios) is kept for every row.
"""

from __future__ import annotations

import numpy as np

GROUP = "hot_rows"
#: The datasets of a sub-store that are left out.
NAMES = ("chain", "inds")
#: A row is large from this many bytes on, before compression. In smaller datasets, HDF5 may put
#: several rows into one chunk, and every row is kept.
LARGE_ROW = 1 << 20


class NotKept(LookupError):
    """The store does not have this row of the hot temperatures."""


def _row_bytes(data):
    return data.dtype.itemsize * int(np.prod(data.shape[1:]))


def one_row_per_chunk(group, name):
    """Give an empty dataset with large rows chunks of one row.

    HDF5 compresses a chunk as a whole. By itself, h5py puts 32 rows into one, so that each save
    unpacks and packs 32 rows, with another size each time, and loses the old space. After 40 saves
    of a large branch, 28 % of the file was lost, and a save took 20 times longer.

    Args:
        group (h5py.Group): Where the dataset is.
        name: Its name. It is left as it is if its rows are small or if it has rows already.
    """
    data = group[name]
    if (data.chunks is None or data.chunks[0] == 1 or data.shape[0] or data.maxshape[0] is not None
            or _row_bytes(data) < LARGE_ROW):
        return
    options = dict(shape=data.shape, maxshape=data.maxshape, dtype=data.dtype,
                   chunks=(1, *data.chunks[1:]), compression=data.compression,
                   compression_opts=data.compression_opts, shuffle=data.shuffle,
                   fillvalue=data.fillvalue)
    attributes = dict(data.attrs)
    del group[name]
    group.create_dataset(name, **options).attrs.update(attributes)


# ----------------------------------------------------------------------
# The hot temperatures
# ----------------------------------------------------------------------


def save(run, branch, row, arrays, every=1):
    """Save ``chain`` and ``inds`` of one row at all temperatures.

    Args:
        run (h5py.Group): The group of the run.
        branch: The branch.
        row: The number of the row.
        arrays: ``{"chain": ..., "inds": ...}``.
        every: Keep the rows ``every - 1``, ``2 * every - 1``, ... for good, which are those that
            eryn's ``thin=every`` reads.
    """
    data, places = run[f"sub_backend/{branch}"], _places(run, branch)
    if places is None:
        if every <= 1 or _row_bytes(data["chain"]) < LARGE_ROW:
            for name in NAMES:
                data[name][row] = arrays[name]
            return
        places = _make_places(run, branch, row)
    kept = places["kept"]
    if len(kept) <= row:
        kept.resize((row + 1,))
    if every <= 1 or (row + 1) % every == 0:
        for name in NAMES:
            data[name][row] = arrays[name]
        kept[row] = True
        return
    kept[row] = False                       # it may have been kept before the run was set back
    place = row % 2                         # never where the row before is
    places["row"][place] = -1
    for name in NAMES:
        places[name][place] = arrays[name]
    places["row"][place] = row


def _make_places(run, branch, row):
    if f"{GROUP}/{branch}" in run:          # from a start that was killed right here
        del run[f"{GROUP}/{branch}"]
    places, data = run.create_group(f"{GROUP}/{branch}"), run[f"sub_backend/{branch}"]
    for name in NAMES:
        like = data[name]
        places.create_dataset(name, (2, *like.shape[1:]), dtype=like.dtype,
                              chunks=(1, *like.chunks[1:]), compression=like.compression,
                              compression_opts=like.compression_opts)
    places.create_dataset("row", data=np.array([-1, -1]))
    # Last, because it makes the group count. All rows before this one were kept.
    places.create_dataset("kept", data=np.ones(row, dtype=bool), maxshape=(None,), chunks=(4096,))
    return places


def _places(run, branch):
    places = run.get(f"{GROUP}/{branch}")
    return places if places is not None and "kept" in places else None


def _find(run, branch, row):
    """Where ``row`` is: the group with ``chain`` and ``inds``, and the number of the row in it."""
    places = _places(run, branch)
    if places is None or (row < len(places["kept"]) and places["kept"][row]):
        return run[f"sub_backend/{branch}"], row
    found = np.flatnonzero(places["row"][()] == row)
    if len(found):
        return places, int(found[0])
    every = np.flatnonzero(places["kept"][()])
    raise NotKept(
        f"Iteration {row} of {branch!r} is not in the store at all temperatures: it kept only some, "
        f"and the latest ({', '.join(map(str, every[-3:]))} are the last ones kept). The cold chain "
        "has every iteration.")


def kept_rows(run, branch, stop) -> np.ndarray:
    """The rows below ``stop`` that the store has at all temperatures."""
    places = _places(run, branch)
    if places is None:
        return np.arange(stop)
    there = np.zeros(stop, dtype=bool)
    flags = places["kept"][:stop]
    there[:len(flags)] = flags
    latest = places["row"][()]
    there[latest[(latest >= 0) & (latest < stop)]] = True
    return np.flatnonzero(there)


def read(run, branch, name, pick):
    """``sub_backend/<branch>/<name>[pick]`` of ``chain`` or ``inds``, wherever the rows are.

    Args:
        run (h5py.Group): The group of the run.
        branch: The branch.
        name: ``"chain"`` or ``"inds"``.
        pick: What to read; the first entry chooses the rows.

    Raises:
        NotKept: The store does not have one of the rows.
    """
    data = run[f"sub_backend/{branch}/{name}"]
    if _places(run, branch) is None:
        return data[pick]
    first, rest = (pick[0], tuple(pick[1:])) if isinstance(pick, tuple) else (pick, ())
    rows = np.arange(len(data))[first]
    found = [_find(run, branch, int(row)) for row in np.atleast_1d(rows)]
    if all(group.name == data.parent.name for group, _ in found):
        return data[pick]
    values = [group[name][(row, *rest)] for group, row in found]
    return values[0] if np.ndim(rows) == 0 else np.stack(values)


def require_row(run, row):
    """Check that a run can be continued after ``row``.

    Raises:
        NotKept: The store does not have it at all temperatures.
    """
    for branch in run.get(GROUP, ()):
        group, index = _find(run, branch, row)
        for name in NAMES:
            group[name][index]              # a damaged chunk fails here


def keep_for_good(run, row):
    """Keep ``row`` for good, because the run or a tool may come back to it.

    Args:
        run (h5py.Group): The group of the run.
        row: The latest row.
    """
    for branch in run.get(GROUP, ()):
        group, index = _find(run, branch, row)
        if group.name == run[f"sub_backend/{branch}"].name:
            continue
        for name in NAMES:
            run[f"sub_backend/{branch}/{name}"][row] = group[name][index]
        run[f"{GROUP}/{branch}/kept"][row] = True


def refuse(run, branch, what):
    """Stop a tool that works on ``sub_backend/<branch>/chain`` itself.

    Raises:
        NotKept: The store has not every row there.
    """
    if _places(run, branch) is not None:
        raise NotKept(f"{what}: this store keeps the hot temperatures of {branch!r} only for some "
                      f"rows ({GROUP}/{branch}), which this tool cannot handle.")
