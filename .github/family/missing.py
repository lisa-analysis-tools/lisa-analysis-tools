"""Which installed packages of the family lack files of their own? Prints them.

A package lists its files in RECORD. If another package removed or replaced one, it shows here.
"""

import base64
import csv
import hashlib
import importlib.metadata as md
import pathlib
import sys

FAMILY = ("gpubackendtools", "eryn", "lisaanalysistools", "gbgpu", "bbhx")
broken = False
for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"] or ""):
    if not (dist.metadata["Name"] or "").lower().startswith(FAMILY):
        continue
    # not dist.files, which leaves out the files that are gone
    rows, gone, other = list(csv.reader(dist.read_text("RECORD").splitlines())), [], []
    for name, digest, _ in rows:
        path = pathlib.Path(dist.locate_file(name))
        if "__pycache__" in name:
            continue
        if not path.is_file():
            gone.append(name)
        elif digest:
            kind, value = digest.split("=", 1)
            have = base64.urlsafe_b64encode(hashlib.new(kind, path.read_bytes()).digest()).rstrip(b"=").decode()
            if have != value:
                other.append(name)
    broken |= bool(gone or other)
    print(f"{dist.metadata['Name']} {dist.version}: {len(rows)} files, {len(gone)} gone, "
          f"{len(other)} replaced  {(gone + other)[:4]}")
sys.exit(broken)
