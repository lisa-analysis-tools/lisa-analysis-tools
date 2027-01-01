"""Run-log discovery, importable without running the generator.

``_generator.py`` is a standalone script that ``raise SystemExit(0)`` on
import, so anything it defines is unreachable to an importer. This one
helper needs to be reachable -- ``tests/test_diagnostics_multirank.py``
calls it through the ``scripts/diagnostics/gf_monitor_gen.py`` entry
point, and that file is now a shim with no body of its own.

The function itself is moved verbatim from the generator, not copied:
``gf_run_log_digest.py`` already carries a hand-synced second copy, and a
third would be worse than a shared one.
"""

from __future__ import annotations

import os
import re
import sys

__all__ = ["discover_run_logs", "LOG_KEEP_TOKENS", "LOG_KEEP_RE", "LOG_TEXT_CAP_MB",
           "read_tagged_lines"]

# ---- THE PAGE'S LOG READ, STREAMED (2026-10-20) ----------------------------
# The generator used to build ``log_text`` as
#     "".join(open(p, errors="replace").read() for p in logpaths)
# i.e. EVERY run log -- the head's cumulative globalfit_run.log, every
# globalfit_run.rank<k>.log (also cumulative across launches) and the newest
# slurm stdout -- whole, in one Python str, and then ``splitlines()`` of it
# twice. Measured on the 9mo job-773 stdout alone (317 MB): the str is 629 MB
# (2 bytes per character: the progress bars' U+2588 and a U+2713 force
# UCS-2; one emoji anywhere would make it 4), the read peaks at 1.58 GB and
# one ``splitlines()`` adds 1.03 GB more -- about 5x the bytes on disk, and
# the logs only grow with the run. Every consumer in the generator matches ONE
# line at a time ([^\n] / no DOTALL / ``re.M`` anchors), and each needs a
# literal tag on that line, so only lines carrying one of these tags are kept
# (and the two bulk families are folded, see below). Adding a consumer of
# ``log_text`` to the generator means adding its tag here
# (``tests/test_monitor_memory.py`` finds every consumer in the generator's
# AST and checks each one against the whole-file read).
LOG_KEEP_TOKENS = (
    b"[GB_BAND_SHUTOFF",            # cap panel: births-OFF bands
    b"[GB_GATE ",                   # valve settings (tol / conv_iter)
    b"[GB_ACCEPT ",                 # RJ_SPLIT_RE, ACC_RE
    b"[GB_TIMING ",                 # TIM_RE, SPLIT_RE, the rj breakdown
    b"[GF_TIMING]",                 # GFT_RE
    b"[GB_STAGE ",                  # gate panels: shutoff / live / inert
    b"[GB_CELL_LL ",                # gate panels: cell-ll unit / excess
    b"[GB_VERT ",                   # gate panels: vertical swaps
    b"ALL-RUNGS on, ",              # gate panels: dropped pairs
    b"[GB_IMCONV ",                 # gate panels: in-model convergence
    b"[V9-STAGE ",                  # stage lines / still-active series
    b"band unit complete after ",   # grouped-RJ stats
    b"grouped in-model ",
    b"direct batches ",
    b"at-cap skip -- ",
    b"GPU pool used ",              # device-memory telemetry
    b"starting async save/plot loop",   # the rewind cut's launch marker
)
#: ``_GATE_RUNGPAIR`` (``T(\d+)-T(\d+): (\d+)/(\d+)``) carries no tag of its
#: own, so its pattern joins the keep test verbatim.
LOG_KEEP_RE = re.compile(
    b"|".join(re.escape(t) for t in LOG_KEEP_TOKENS) + rb"|T\d+-T\d+: \d+/\d+")


#: The rewind cut's marker (the generator cuts ``log_text`` at its last one).
LOG_LAUNCH_MARKER = b"starting async save/plot loop"

# THE BULK FAMILIES. Measured on the 9mo job-773 stdout: of the 126 MB of
# tagged lines, 111 MB are ``[GB_VERT`` lines (190,923 of them, one per band
# unit) and 7 MB ``[GB_CELL_LL`` lines -- and the head / rank logs carry the
# same families cumulatively across every launch. Their consumers only ever
# SUM (``_g_vert`` -> total proposed / accepted, ``_g_drop``, ``_g_rung``) or
# count / list a few numbers, so:
#
# * a ``[GB_VERT`` line (no other tag on it) is folded into running sums and
#   emitted as SYNTHETIC lines ``[GB_VERT <move>] proposed P accepted A``,
#   ``ALL-RUNGS on, N pair(s) dropped`` and ``T<i>-T<j>: a/p`` -- before each
#   launch marker (so the rewind cut stays exact) and at the end of each file.
#   Every generator use of the three aggregates is a sum, so the page's
#   numbers are identical (pinned: tests/test_monitor_memory.py);
# * a ``[GB_CELL_LL`` line (no other tag) keeps only the spans its two
#   consumer regexes match, one per line -- the same matches, a tenth of the
#   bytes.
#
# The patterns are the generator's own, verbatim (the test pins them).
_VERT_RE = re.compile(r"\[GB_VERT (\w+)\][^\n]*?proposed (\d+) accepted (\d+)")
_VERT_DROP_RE = re.compile(r"ALL-RUNGS on, (\d+) pair\(s\) dropped")
_RUNGPAIR_RE = re.compile(r"T(\d+)-T(\d+): (\d+)/(\d+)")
_CELLLL_UNIT_RE = re.compile(r"\[GB_CELL_LL (\w+)\] unit:")
_CELLLL_EXC_RE = re.compile(
    r"\[GB_CELL_LL (\w+)\] per-repeat sampled-vs-actual diff ([\d.eE+-]+) "
    r"exceeds its temperature-scaled allowance ([\d.eE+-]+) \(temp (\d+)")
#: The untagged rung-pair pattern. Located through its ``-T`` and checked per
#: LINE, skipping the ``[GB_VERT`` lines the token scan already holds (a dozen
#: pairs each: matching those one by one was most of the reader's time).
_RUNG_B_RE = re.compile(rb"T\d+-T\d+: \d+/\d+")
# one bit per token (and one for the untagged rung pattern) per line
_B_VERT = 1 << LOG_KEEP_TOKENS.index(b"[GB_VERT ")
_B_DROP = 1 << LOG_KEEP_TOKENS.index(b"ALL-RUNGS on, ")
_B_CELL = 1 << LOG_KEEP_TOKENS.index(b"[GB_CELL_LL ")
_B_MARK = 1 << LOG_KEEP_TOKENS.index(LOG_LAUNCH_MARKER)
_B_RUNG = 1 << 40
_B_FOLDABLE = _B_VERT | _B_DROP | _B_RUNG

#: Read the logs in blocks of this many bytes (cut at the last line break).
LOG_BLOCK_BYTES = 16 * 1024 * 1024
#: Hard ceiling on the kept text, MB (``GF_MONITOR_LOG_TEXT_CAP_MB``): past it
#: the OLDEST kept lines go, and the page says so.
LOG_TEXT_CAP_MB = 512.0


def _segments(buf, hits, end):
    """``{line_start: [line_end, kinds]}``: the universal-newline line
    (``\\n`` / ``\\r`` delimited, within ``buf[:end]``) holding each hit offset,
    with the OR of the token-kind bits found on it. The ``\\r`` searches are
    bounded by the enclosing ``\\n`` line, so a block with no carriage return
    costs no backward scan to its start."""
    out = {}
    for i, ks in hits.items():
        nl = buf.rfind(b"\n", 0, i)
        s = max(nl, buf.rfind(b"\r", nl + 1, i)) + 1
        seg = out.get(s)
        if seg is not None:
            seg[1] |= ks
            continue
        ne = buf.find(b"\n", i, end)
        ne = end if ne < 0 else ne
        cr = buf.find(b"\r", i, ne)
        out[s] = [ne if cr < 0 else cr, ks]
    return out


class _VertSums:
    """Running sums of the ``[GB_VERT`` family between two flushes."""

    def __init__(self):
        self.vert, self.drop, self.n_drop, self.rung = {}, 0, 0, {}

    def add(self, line):
        m = _VERT_RE.search(line)
        if m:
            mv, p0, a0 = m.groups()
            p, a = self.vert.get(mv, (0, 0))
            self.vert[mv] = (p + int(p0), a + int(a0))
        for n in _VERT_DROP_RE.findall(line):
            self.drop += int(n)
            self.n_drop += 1
        rung = self.rung
        for i, j, a0, p0 in _RUNGPAIR_RE.findall(line):
            i = int(i)
            r = rung.get(i)
            if r is None:
                rung[i] = [int(j), int(a0), int(p0)]
            else:
                r[1] += int(a0)
                r[2] += int(p0)

    def flush(self):
        out = [f"[GB_VERT {mv}] proposed {p} accepted {a}\n" for mv, (p, a) in self.vert.items()]
        if self.n_drop:
            out.append(f"ALL-RUNGS on, {self.drop} pair(s) dropped\n")
        out += [f"T{i}-T{j}: {a}/{p}\n" for i, (j, a, p) in sorted(self.rung.items())]
        self.__init__()
        return out


def read_tagged_lines(paths, encoding="utf-8", cap_mb=None, block_bytes=None):
    """``(text, stats)``: what the page's log consumers need from ``paths``.

    The lines (in file order) carrying one of :data:`LOG_KEEP_TOKENS` (or the
    rung-pair pattern), each ending in a newline, decoded with ``errors="replace"`` like
    the whole-file read this replaces -- with the two bulk families folded as
    described above. Lines are universal-newline lines, as the text-mode read
    split them: ``\\r\\n`` and a lone ``\\r`` (tqdm's progress updates) end a
    line too, so a log line after a progress bar's ``\\r`` is a line of its own.

    Streams each file in ``block_bytes`` blocks (default
    :data:`LOG_BLOCK_BYTES`), so memory is one block plus the kept text, and the
    kept text is capped at ``cap_mb`` (default ``GF_MONITOR_LOG_TEXT_CAP_MB`` or
    :data:`LOG_TEXT_CAP_MB`; the oldest lines go first). ``stats``: files,
    bytes and lines scanned, lines kept, the bulk lines folded, ``capped``
    (MB dropped by the cap), unreadable files.
    """
    from collections import deque

    if cap_mb is None:
        try:
            cap_mb = float(os.environ.get("GF_MONITOR_LOG_TEXT_CAP_MB", "") or LOG_TEXT_CAP_MB)
        except ValueError:
            cap_mb = LOG_TEXT_CAP_MB
    cap = int(cap_mb * 1024 * 1024) if cap_mb and cap_mb > 0 else None
    block = int(block_bytes or LOG_BLOCK_BYTES)
    out, size = deque(), [0]
    st = {"files": 0, "bytes": 0, "lines": 0, "kept": 0, "folded": 0, "capped": 0.0,
          "unreadable": 0}

    def put(line):
        out.append(line)
        size[0] += len(line)
        while cap is not None and size[0] > cap and len(out) > 1:
            old = out.popleft()
            size[0] -= len(old)
            st["capped"] += len(old) / 1048576.0

    sums = _VertSums()

    def scan(buf, end):
        """Every kept line of ``buf[:end]`` (whole lines only), in order."""
        hits = {}
        get = hits.get
        for k, tok in enumerate(LOG_KEEP_TOKENS):
            bit, n = 1 << k, len(tok)
            i = buf.find(tok, 0, end)
            while i >= 0:
                hits[i] = get(i, 0) | bit
                i = buf.find(tok, i + n, end)
        segs = _segments(buf, hits, end)
        del hits
        # the untagged rung-pair lines (see _RUNG_B_RE)
        i = buf.find(b"-T", 0, end)
        while i >= 0:
            nl = buf.rfind(b"\n", 0, i)
            s = max(nl, buf.rfind(b"\r", nl + 1, i)) + 1
            seg = segs.get(s)
            if seg is not None:
                e = seg[0]
            else:
                ne = buf.find(b"\n", i, end)
                ne = end if ne < 0 else ne
                cr = buf.find(b"\r", i, ne)
                e = ne if cr < 0 else cr
            if (seg is None or not seg[1] & _B_VERT) and _RUNG_B_RE.search(buf, s, e):
                if seg is None:
                    segs[s] = [e, _B_RUNG]
                else:
                    seg[1] |= _B_RUNG
            i = buf.find(b"-T", e, end)
        if not segs:
            return
        for s in sorted(segs):
            e, ks = segs[s]
            line = buf[s:e].decode(encoding, "replace")
            if ks & _B_VERT and not ks & ~_B_FOLDABLE:
                sums.add(line)
                st["folded"] += 1
                continue
            if ks == _B_CELL:
                st["folded"] += 1
                for m in sorted([*_CELLLL_UNIT_RE.finditer(line),
                                 *_CELLLL_EXC_RE.finditer(line)], key=lambda m: m.start()):
                    put(m.group(0) + "\n")
                continue
            if ks & _B_MARK:
                for x in sums.flush():
                    put(x)
            put(line + "\n")

    for p in paths:
        try:
            fh = open(p, "rb")
        except OSError:
            st["unreadable"] += 1
            continue
        with fh:
            st["files"] += 1
            carry = b""
            while True:
                chunk = fh.read(block)
                data = carry + chunk if carry else chunk
                del chunk
                if len(data) == len(carry):           # end of file
                    if data:
                        st["lines"] += 1
                        scan(data, len(data))
                    break
                st["bytes"] += len(data) - len(carry)
                cut = max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
                if cut == 0:
                    carry = data          # one line longer than a block: keep reading
                    continue
                st["lines"] += data.count(b"\n", 0, cut)
                scan(data, cut)
                carry = data[cut:]
                del data
        for x in sums.flush():
            put(x)
    st["kept"] = len(out)
    return "".join(out), st


def discover_run_logs(run_dir):
    """Every rank's run log under ``run_dir``: the head's ``globalfit_run.log``
    first, then ``globalfit_run.rank<k>.log`` files sorted by rank number.

    Each rank writes its own log file under the walker-block layout
    (``run.py::_rank_log_filenames``); concatenating them (head first) is
    what lets the regex scans below (e.g. ``RJ_SPLIT_RE``) see every rank's
    ``[GB_ACCEPT rj-split]`` lines, not just the head's (Plan 5 Task 4).

    The walk is RECURSIVE and deterministic (directories and file names
    sorted), identical to ``gf_run_log_digest.py``'s copy of this helper. A
    second file for a rank already seen (the same run unpacked twice under
    ``run_dir``) is NOT silently dropped -- the first one found wins and the
    duplicate is named on stderr.
    """
    found = {}
    for root, dirs, fns in os.walk(run_dir):
        dirs.sort()
        for fn in sorted(fns):
            if fn == "globalfit_run.log":
                key = -1
            else:
                m = re.match(r"^globalfit_run\.rank(\d+)\.log$", fn)
                if m is None:
                    continue
                key = int(m.group(1))
            path = os.path.join(root, fn)
            if key in found:
                label = "head" if key < 0 else f"rank {key}"
                print(
                    f"# WARNING: duplicate {label} run log {path}; keeping {found[key]}",
                    file=sys.stderr,
                )
                continue
            found[key] = path

    # ---- slurm stdout: the SUPERSET, and the only source of some lines ---
    #
    # ⚠ WITHOUT THIS THE PAGE IS BLIND ON THE CLUSTER. Measured on the 6mo
    # v9 tars (2026-09-28): ``slurm_stdout_<job>.log`` is a verbatim
    # superset of ``globalfit_run.log`` plus the per-rank logs (3000/3000
    # and 2960/3000 sampled lines found in it), AND it alone carries
    # ``[GF_TIMING]``, ``[V9-SEED]``, the ``[r4/saver]`` lines and the
    # stage table -- those never reach the run logs at all. So:
    #
    #  * ``GFT_RE`` could never match on a cluster-built page, which is
    #    why the "search efficiency" panel has been dead there, and
    #  * a page built from a snapshot whose head log was shipped as the
    #    filtered + tail pair (``globalfit_run_filtered.log`` /
    #    ``_tail.log``, which the names above do not match) saw NO head
    #    text at all, and a short tar gave it nothing whatsoever.
    #
    # Appended LAST so the head log keeps priority for everything it does
    # carry, and only the NEWEST stdout is taken: older ones are dead jobs
    # whose lines would be replayed as if current.
    _stdouts = []
    for root, dirs, fns in os.walk(run_dir):
        dirs.sort()
        for fn in sorted(fns):
            if re.match(r"^slurm_stdout_\d+\.log$", fn):
                p = os.path.join(root, fn)
                try:
                    _stdouts.append((os.path.getmtime(p), p))
                except OSError:
                    continue
    out = [found[k] for k in sorted(found)]
    if _stdouts:
        out.append(max(_stdouts)[1])
    elif not out:
        # Neither kind present: say so rather than silently rendering a
        # page with every log-derived panel empty.
        print(f"# WARNING: no run log and no slurm_stdout_*.log under "
              f"{run_dir}; every log-derived panel will be empty",
              file=sys.stderr)
    return out
