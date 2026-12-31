"""Which installed packages of the family lack files of their own? Prints them.

A package lists its files in RECORD. If another package removed or replaced one, it shows here.
"""

import base64
import hashlib
import importlib.metadata as md
import sys

FAMILY = ("gpubackendtools", "eryn", "lisaanalysistools", "gbgpu", "bbhx")
broken = False
for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"] or ""):
    if not (dist.metadata["Name"] or "").lower().startswith(FAMILY):
        continue
    gone, other = [], []
    for f in dist.files or []:
        if "__pycache__" in f.parts:
            continue
        path = f.locate()
        if not path.is_file():
            gone.append(str(f))
        elif f.hash and base64.urlsafe_b64encode(hashlib.new(f.hash.mode, path.read_bytes()).digest()).rstrip(
                b"=").decode() != f.hash.value:
            other.append(str(f))
    broken |= bool(gone or other)
    print(f"{dist.metadata['Name']} {dist.version}: {len(dist.files or [])} files, {len(gone)} gone, "
          f"{len(other)} replaced  {(gone + other)[:4]}")
sys.exit(broken)
