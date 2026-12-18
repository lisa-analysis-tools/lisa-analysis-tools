"""Compare a submission folder with a reference one written from the same backend file.

    python compare_submissions.py <new submission> <reference submission>

File names differ by the run id and the timestamp of each folder, which are replaced before matching. Prints, per
file, what is missing, what differs in shape, and the largest difference of the numeric datasets.
"""
import json
import os
import sys

import h5py
import numpy as np


def tag(folder):
    with open(os.path.join(folder, "global_metadata.json")) as f:
        meta = json.load(f)
    return meta, os.path.basename(folder.rstrip("/")), meta["submission_timestamp"]


def files(folder, stamp):
    prefix = os.path.basename(folder.rstrip("/"))[: -len(stamp) - 1]  # <run type>_<codename>_<run id>
    out = {}
    for root, _, names in os.walk(folder):
        for name in names:
            rel = os.path.relpath(os.path.join(root, name), folder)
            out[rel.replace(stamp, "<stamp>").replace(prefix, "<run>")] = os.path.join(root, name)
    return out


def datasets(path):
    found = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: found.__setitem__(name, obj[()]) if isinstance(obj, h5py.Dataset) else None)
    return found


def compare_h5(new, ref):
    a, b = datasets(new), datasets(ref)
    lines = []
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            lines.append(f"    {name}: only in {'new' if name in a else 'reference'}")
            continue
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.shape != y.shape:
            lines.append(f"    {name}: shape {x.shape} vs reference {y.shape}")
        elif x.dtype.kind in "fciu" and y.dtype.kind in "fciu":
            if x.size:
                diff = np.nanmax(np.abs(x - y))
                scale = np.nanmax(np.abs(y)) or 1.0
                if not np.array_equal(x, y, equal_nan=True):
                    lines.append(f"    {name}: {x.shape} largest difference {diff:.3e} (relative {diff / scale:.3e})")
        elif not np.array_equal(x, y):
            lines.append(f"    {name}: values differ ({x.dtype})")
    return len(a), len(b), lines


def compare_json(new, ref, skip=()):
    with open(new) as f:
        a = json.load(f)
    with open(ref) as f:
        b = json.load(f)
    lines = []

    def walk(x, y, where):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if key in skip:
                    continue
                if key not in x or key not in y:
                    lines.append(f"    {where}{key}: only in {'new' if key in x else 'reference'}")
                else:
                    walk(x[key], y[key], f"{where}{key}.")
        elif x != y:
            lines.append(f"    {where[:-1]}: {str(x)[:90]!r} vs reference {str(y)[:90]!r}")

    walk(a, b, "")
    return lines


def main(new, ref):
    (_, _, new_stamp), (_, _, ref_stamp) = tag(new), tag(ref)
    a, b = files(new, new_stamp), files(ref, ref_stamp)
    for rel in sorted(set(a) | set(b)):
        if rel not in a or rel not in b:
            print(f"{rel}: only in {'new' if rel in a else 'reference'}")
            continue
        sizes = f"{os.path.getsize(a[rel])} bytes (reference {os.path.getsize(b[rel])})"
        if rel.endswith(".h5"):
            na, nb, lines = compare_h5(a[rel], b[rel])
            print(f"{rel}: {sizes}, {na} datasets (reference {nb}), {'same' if not lines and na == nb else 'DIFFERS'}")
        elif rel.endswith(".json"):
            lines = compare_json(a[rel], b[rel])
            print(f"{rel}: {sizes}, {'same' if not lines else 'DIFFERS'}")
        else:
            lines = []
            print(f"{rel}: {sizes}")
        for line in lines[:25]:
            print(line)
        if len(lines) > 25:
            print(f"    ... and {len(lines) - 25} more")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
