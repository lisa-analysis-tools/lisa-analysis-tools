"""Make ``verification_binaries.csv``, the public table of verification binaries.

    python scripts/gb/make_public_vgb_table.py                 # gets the paper from arXiv
    python scripts/gb/make_public_vgb_table.py --source DIR    # its source, already unpacked
    python scripts/gb/make_public_vgb_table.py --check         # is there a newer paper or list?

The table does not change by itself: a run depends on it, and records which one it used. Run the
check before a release.

Everything in the table comes from the paper of Kupfer et al. (2024), whose text and tables are
published under CC BY 4.0. This script reads the two tables in the LaTeX source on arXiv, version 3:
Table 1 (period, position, masses, inclination, references) and Table 2 (distance). The four
positions in ``MISPRINTED`` come from the list that the authors keep up to date, which the paper
names. The header of the table says what was changed and what is assumed.
"""

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import urllib.request

import astropy.units as u
from astropy.coordinates import SkyCoord

URL = "https://arxiv.org/e-print/2302.12719v3"
SHA256 = {"sample631.tex": "de161cbbd92e949a36a8e20d8a17aca7027ce2ebb839213922ea144dfef7f90a"}
AUTHORS_LIST = "https://gitlab.in2p3.fr/LISA/lisa-verification-binaries"
AUTHORS_LIST_COMMIT = "7b50ad79"
OUTPUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "lisatools", "globalfit",
    "stock", "erebor", "verification_binaries.csv",
)

#: Right ascension and declination (deg) of the binaries whose position is misprinted in Table 1,
#: from the authors' list, and how one sees that it is misprinted.
MISPRINTED = {
    "ZTFJ1905": (286.2972, 31.5757, "latitude and longitude are swapped and in radians"),
    "SMSSJ0338": (54.5673, -81.6583, "the sign of the declination was lost; SMSS is a southern survey"),
    "SDSSJ0106": (16.7392, -10.0009, "the position is that of SDSS J0822"),
    "HD265435": (103.3512, 33.0595, "the position is that of another binary, ZTF J2055"),
}
#: Names that the two tables of the paper spell in different ways.
SPELLING = {"SDSS0634": "SDSSJ0634", "J1526m2711": "J1526-2711", "CD-3011223": "CD-30 11223"}

COLUMNS = [
    "name", "type", "group", "period_s", "period_error_s", "ra_deg", "dec_deg", "m1_msun",
    "m2_msun", "distance_pc", "distance_error_pc", "inclination_deg", "polarization_deg",
    "phase_deg", "assumed", "references",
]

HEADER = """\
Verification binaries: known binaries in the Galaxy that LISA is expected to detect.

Source: T. Kupfer, V. Korol, T. B. Littenberg, S. Shah, E. Savalle, P. J. Groot, T. R. Marsh,
  M. Le Jeune, G. Nelemans, A. F. Pala, A. Petiteau, G. Ramsay, D. Steeghs and S. Babak,
  "LISA Galactic Binaries with Astrometry from Gaia DR3", The Astrophysical Journal 963, 100 (2024),
  doi:10.3847/1538-4357/ad2068, arXiv:2302.12719v3. Tables 1 and 2.
Origin: Kupfer et al., ApJ 963, 100 (March 2024), doi:10.3847/1538-4357/ad2068, arXiv:2302.12719v3 of 25 January 2024;
  positions of ZTFJ1905, SMSSJ0338, SDSSJ0106 and HD265435 from the authors' list of 19 February 2024,
  {authors_list} (commit {commit}).
  Table made for lisatools on 30 December 2026.
Licence: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/
Please cite the paper if you use the table: lisatools_citations lisatools.globalfit.stock.erebor.vgb
Made by scripts/gb/make_public_vgb_table.py. Do not edit it by hand.

Columns: period_s is the orbital period; the gravitational-wave frequency is 2 / period_s.
  ra_deg and dec_deg are ICRS. group is "verification" (seen within 3 months of LISA data) or
  "detectable" (within 48 months). An empty error means that the paper gives none.
  references are the numbers of the paper's Table 1, listed below.

Changed from the paper:
  - The positions are converted from Galactic coordinates.
  - Four positions are misprinted in Table 1. Their right ascension and declination are those of the
    authors' own list, {authors_list} (commit {commit}):
{misprinted}
  - TIC378898110 is in both groups of Table 1 and appears once here, as detectable.

Assumed. The column "assumed" names the columns of a row that are not measured:
  - Values in brackets in the paper are assumed there, and are taken as they are.
  - Where the paper gives a range, the middle is taken; where it gives a lower limit, the limit.
  - polarization_deg and phase_deg are unknown for every binary: the middle of their range.
  - The table has no change of the frequency. lisatools uses the one that gravitational waves alone
    cause for the two masses. Binaries that exchange mass (AMCVn, UCXB) can have another one.

References:
{references}
"""


def plain(text):
    """LaTeX to plain text, as far as these tables need it."""
    text = text.replace("--", "-").replace("\\pm", "+-").replace("\\approx", "~")
    text = re.sub(r"\^\\circ", "", text)
    text = re.sub(r"\^\{\+[^}]*\}_\{-[^}]*\}|\^c", "", text)      # errors with two sides; a footnote
    return re.sub(r"[${}\\]|\bbf\b", "", text).replace("~", " ").strip()


def number(cell):
    """``(value, is it assumed)`` of a mass, an inclination or a distance."""
    cell = cell.replace(",", "").replace(" ", "")
    assumed = "[" in cell or ">" in cell
    cell = re.sub(r"\+-[\d.]+", "", cell.strip("[]>~"))
    low, dash, high = cell.partition("-")
    if dash:
        return round((float(low) + float(high)) / 2, 6), True
    return float(low), assumed


def period(cell):
    """``(value, error)`` of e.g. ``321.529129(10)``: digits without a point count from the end."""
    value, error = re.fullmatch(r"([\d.]+)(?:\(([\d.]+)\))?", cell).groups()
    if error is not None and "." not in error:
        error = f"{int(error) * 10.0 ** -len(value.partition('.')[2]):.10g}"
    return value, error or ""


def name_of(cell):
    name = re.sub(r"\$?\^\{?[\d*,]+\}?\$?", "", cell).replace("\\,", " ")
    name = plain(name)
    name = re.sub(r"\s+", " " if re.search(r"(Cnc|Vul|Cet|CVn|Lib|Boo|Cen|Dra|Eri)$", name) else "", name)
    return SPELLING.get(name, name)


def rows_of(table):
    """The cells of the rows that are printed, with the group they stand in."""
    group = None
    for line in table.replace("\\\\ ZTFJ0538", "\\\\\nZTFJ0538").splitlines():
        if line.lstrip().startswith("%"):
            continue
        if "binaries}}" in line:
            group = "verification" if "Verification" in line else "detectable"
        cells = [cell.strip() for cell in line.partition("\\\\")[0].split("&")]
        if group and len(cells) >= 8:
            yield group, cells


def read_references(tex, bbl):
    """``{number: "Strohmayer 2005, doi:..."}`` from the note under Table 1."""
    note = tex[tex.index(r"\footnotesize{[1]"):]
    note = note[:note.index("\n")]
    out = {}
    for num, key in re.findall(r"\[(\d+)\][^\[]*?\\cite[a-z]*\{(\w+)\}", note):
        entry = re.search(r"\\bibitem\[\{((?:(?!\\bibitem).)*?)\]\{" + key + r"\}(.*?)(?=\\bibitem|\Z)",
                          bbl, re.S)
        label = " ".join(entry.group(1).split())
        first = re.match(r"\{(.*?)\}(?=[\s(}~\\]|$)", label).group(1).replace("{", "").replace("}", "")
        year = re.search(r"\((\d{4})", label).group(1)
        others = " et al." if "et~al" in label else ""
        doi = re.search(r"\\dodoi\{([^}]*)\}", entry.group(2))
        out[int(num)] = f"{first}{others} {year}" + (f", doi:{doi.group(1)}" if doi else "")
    return out


def make(tex, bbl):
    first = tex[tex.index("Physical properties of the known verification and detectable"):]
    first = first[:first.index(r"\label{tab:system}")]
    second = tex[tex.rindex("Measured EM properties (parallax, distance)"):]
    second = second[:second.index(r"\label{tab:system1}")]

    distances = {}
    for _, cells in rows_of(second):
        name = re.sub("^SDSS0", "SDSSJ0", name_of(cells[0])).replace("4U 1820", "4U1820")
        distances[name] = (float(cells[1]), plain(cells[5]))

    binaries = {}
    for group, cells in rows_of(first):
        name = name_of(cells[0])
        assumed = []
        p, p_error = period(cells[2].replace(" ", ""))
        ra, dec, *_ = MISPRINTED.get(name, (None, None))
        if ra is None:
            place = SkyCoord(l=float(plain(cells[3])) * u.deg, b=float(plain(cells[4])) * u.deg,
                             frame="galactic").icrs
            ra, dec = place.ra.deg, place.dec.deg
        hours = re.search(r"(?<!4U)J(\d\d)(\d\d)", name)
        if hours:       # the name holds the right ascension: hours and minutes
            minutes = int(hours[1]) * 60 + int(hours[2])
            assert -0.6 < ra * 4 - minutes < 1.6, f"{name}: the position does not fit its name"

        m1, a1 = number(plain(cells[7]))
        m2, a2 = number(plain(cells[8]))
        inclination, a3 = number(plain(cells[9]))
        f_mhz, d_cell = distances[name]
        assert abs(2e3 / float(p) - f_mhz) < 1e-3, f"{name}: Table 2 has another frequency"
        distance, a4 = number(d_cell)
        d_error = re.search(r"\+-([\d.]+)", d_cell)
        for flag, column in ((a1, "m1_msun"), (a2, "m2_msun"), (a4, "distance_pc"),
                             (a3, "inclination_deg")):
            if flag:
                assumed.append(column)
        numbers = re.search(r"\^\{?([\d*,]+)", cells[0])
        binaries.pop(name, None)         # of two appearances the second, among the detectable ones
        binaries[name] = {
            "name": name, "type": re.sub(r"\$.*", "", cells[1]).strip(), "group": group,
            "period_s": p, "period_error_s": p_error, "ra_deg": f"{ra:.4f}", "dec_deg": f"{dec:.4f}",
            "m1_msun": f"{m1:g}", "m2_msun": f"{m2:g}", "distance_pc": f"{distance:g}",
            "distance_error_pc": d_error[1] if d_error else "", "inclination_deg": f"{inclination:g}",
            "polarization_deg": "90", "phase_deg": "180",
            "assumed": " ".join(assumed + ["polarization_deg", "phase_deg"]),
            "references": " ".join(re.findall(r"\d+", numbers[1])) if numbers else "",
        }
    used = {int(num) for row in binaries.values() for num in row["references"].split()}
    references = {k: v for k, v in read_references(tex, bbl).items() if k in used}
    header = HEADER.format(
        authors_list=AUTHORS_LIST, commit=AUTHORS_LIST_COMMIT,
        misprinted="\n".join(f"      {name}: {why}." for name, (_, _, why) in MISPRINTED.items()),
        references="\n".join(f"  [{k}] {v}" for k, v in sorted(references.items())),
    )
    lines = [("# " + line).rstrip() for line in header.rstrip("\n").splitlines()]
    lines.append(",".join(COLUMNS))
    lines += [",".join(row[column] for column in COLUMNS) for row in binaries.values()]
    return "\n".join(lines) + "\n"


def check():
    """Say whether the paper or the authors' list has changed since this table was made."""
    paper, version = re.search(r"([\d.]+)v(\d+)$", URL).groups()
    with urllib.request.urlopen(f"https://export.arxiv.org/api/query?id_list={paper}", timeout=60) as reply:
        newest = re.search(rf"{re.escape(paper)}v(\d+)", reply.read().decode()).group(1)
    host, project = re.fullmatch(r"(https://[^/]+)/(.+)", AUTHORS_LIST).groups()
    api = f"{host}/api/v4/projects/{project.replace('/', '%2F')}/repository/commits?per_page=1"
    with urllib.request.urlopen(api, timeout=60) as reply:
        last = json.load(reply)[0]
    same = newest == version and last["id"].startswith(AUTHORS_LIST_COMMIT)
    print(f"arXiv:{paper}: version {version} is used, {newest} is the newest.\n"
          f"Authors' list: {AUTHORS_LIST_COMMIT} is used, {last['id'][:8]} of "
          f"{last['committed_date'][:10]} is the newest.\n"
          + ("The table is up to date." if same else "There is a newer source. Look at what changed."))
    return 0 if same else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="Folder with sample631.tex and sample631.bbl.")
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="Only say whether there is a newer version of the sources.")
    args = parser.parse_args()
    if args.check:
        raise SystemExit(check())
    files = {}
    if args.source:
        for name in ("sample631.tex", "sample631.bbl"):
            with open(os.path.join(args.source, name), "rb") as handle:
                files[name] = handle.read()
    else:
        with urllib.request.urlopen(URL, timeout=120) as reply:
            with tarfile.open(fileobj=io.BytesIO(reply.read()), mode="r:gz") as tar:
                for name in ("sample631.tex", "sample631.bbl"):
                    files[name] = tar.extractfile(name).read()
    for name, digest in SHA256.items():
        assert hashlib.sha256(files[name]).hexdigest() == digest, f"{name} is another version"
    text = make(files["sample631.tex"].decode(), files["sample631.bbl"].decode())
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
