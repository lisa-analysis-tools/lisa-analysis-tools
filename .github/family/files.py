"""Did an installation change the files of the packages that were there before?

    python files.py save FILE        note every file of the environment
    python files.py compare FILE     name the files that are gone or have changed since

Run it with the Python of the environment. Byte code is left out.
"""

import hashlib
import json
import pathlib
import sys
import sysconfig

SITE = pathlib.Path(sysconfig.get_paths()["purelib"])


def files():
    return {str(f.relative_to(SITE)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in SITE.rglob("*") if f.is_file() and "__pycache__" not in f.parts}


def main(what, file):
    now = files()
    if what == "save":
        pathlib.Path(file).write_text(json.dumps(now))
        print(f"{len(now)} files noted")
        return 0
    before = json.loads(pathlib.Path(file).read_text())
    gone = sorted(f for f in before if f not in now)
    changed = sorted(f for f in before if f in now and now[f] != before[f])
    print(f"{len(before)} files before, {len(now)} now: {len(gone)} gone, {len(changed)} changed, "
          f"{len(set(now) - set(before))} new")
    for title, some in (("gone", gone), ("changed", changed)):
        for f in some[:25]:
            print(f"    {title}: {f}")
    new = sorted({f.split("/")[0] for f in set(now) - set(before)})
    print("    new in:", ", ".join(new[:40]))
    return bool(gone or changed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
