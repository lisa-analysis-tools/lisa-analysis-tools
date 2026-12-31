"""Check the files of a release: tar headers, licences, sizes, and what two packages both install.

    python archives.py DIST
"""

import collections
import gzip
import io
import pathlib
import sys
import tarfile
import zipfile

LIMIT = 100 * 1024**2
FAMILY = ("gpubackendtools", "eryn", "lisaanalysistools", "gbgpu", "bbhx")


def tar_kind(path):
    """The formats of all headers in the archive. PyPI is going to refuse GNU."""
    data = gzip.decompress(path.read_bytes())
    kinds = collections.Counter()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        # The headers in front of a file, such as a long name, have a header of their own.
        at = 0
        members = archive.getmembers()
        for m in members:
            while at < m.offset_data:
                block = data[at:at + 512]
                magic, typ = block[257:265], block[156:157]
                kinds[{b"ustar  \0": "GNU", b"ustar\x0000": "POSIX"}.get(magic, "old")
                      + {b"L": " long name", b"K": " long link", b"x": " pax", b"g": " pax global"}.get(typ, "")] += 1
                size = int(block[124:136].rstrip(b"\0 ") or b"0", 8) if typ in b"LKxg" else 0
                at += 512 + -(-size // 512) * 512
            at = m.offset_data + (-(-m.size // 512) * 512 if m.isfile() else 0)
        names = [m.name for m in members]
    return kinds, names


def main(folder):
    bad = []
    files = sorted(pathlib.Path(folder).iterdir())
    print("| File | MB | Tar headers | Licence |\n|---|---|---|---|")
    installs = collections.defaultdict(lambda: collections.defaultdict(set))
    for f in files:
        kinds = ""
        if f.name.endswith(".tar.gz"):
            kinds, names = tar_kind(f)
            if any(not k.startswith("POSIX") for k in kinds):
                bad.append(f"{f.name}: tar headers {dict(kinds)}")
            kinds = ", ".join(f"{n} {k}" for k, n in kinds.items())
            top = f.name.removesuffix(".tar.gz")
            licence = [n for n in names if n == f"{top}/LICENSE"]
            if {n.split("/")[0] for n in names} != {top}:
                bad.append(f"{f.name}: the top folder is not {top}")
        else:
            with zipfile.ZipFile(f) as wheel:
                names = [n for n in wheel.namelist() if not n.endswith("/")]
                licence = [n for n in names if ".dist-info/licenses/" in n]
                metadata = wheel.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
            if "\nLicense-File: " not in metadata:
                bad.append(f"{f.name}: the metadata do not name the licence file")
            _, _, python, _, platform = f.stem.split("-")
            for n in names:
                installs[python, platform.split(".")[0].replace("macosx_15_0", "macos")][n].add(f.name.split("-")[0])
        if not licence:
            bad.append(f"{f.name}: no licence file")
        if f.stat().st_size > LIMIT:
            bad.append(f"{f.name}: larger than 100 MB")
        print(f"| {f.name} | {f.stat().st_size / 1024**2:.1f} | {kinds} | {', '.join(licence)[-60:]} |")

    # cuda12x and cuda13x may be installed together, so every pair of wheels of one Python counts
    pure = installs.pop(("py3", "any"), {})
    for (python, platform), found in sorted(installs.items()):
        for n in pure:
            found[n] |= pure[n]
        both = {n: p for n, p in found.items() if len(p) > 1}
        packages = set().union(*found.values())
        print(f"\n{python} {platform}: {len(packages)} packages, {len(found)} files, {len(both)} in more than one")
        for n, p in sorted(both.items())[:20]:
            print(f"    {n}: {sorted(p)}")
        if both:
            bad.append(f"{python} {platform}: {len(both)} files are in more than one package")
    for name in FAMILY:
        if not any(f.name.startswith(f"{name}-") and f.name.endswith(".tar.gz") for f in files):
            bad.append(f"no source archive of {name}")
    print("\n" + ("\n".join("- **" + b + "**" for b in bad) or "All archives are fine."))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
