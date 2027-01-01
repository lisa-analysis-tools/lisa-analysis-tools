"""The monitor's bounded reads (2026-10-20, docs/monitor-memory-audit.md).

After the 9mo job-795 OOM (node B killed 80 s into a page build), Mike: "audit
the monitor so we can do smaller data reads". Pinned here:

* THE LOG READ. ``log_text`` is the tagged lines of the run logs, streamed
  (``_logs.read_tagged_lines``), not every log whole in one str. Every
  consumer of ``log_text`` in the generator -- found by walking its AST, so a
  new one cannot slip past -- returns the SAME matches on the filtered text as
  on the whole-file read, on a corpus with progress-bar carriage returns, CRLF
  and non-ASCII. A consumer added without a corpus line fails here.
* THE EXTRACT. A dataset copied whole is copied in bounded row blocks (no
  source read above ``BLOCK_BYTES``), with the same content and chunk layout
  as the whole read; a last-K dataset reads only its last K rows.
* THE READ BUDGET. ``_row`` / ``_safe`` / ``_opt`` refuse a read above
  ``GF_MONITOR_READ_CAP_GB`` before reading a byte, with a reason on the page.
* the generator wires all three (source pins).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from lisatools.globalfit.monitor import _logs
from lisatools.globalfit.monitor import _store_extract as se
from lisatools.globalfit.monitor import generator_path
from lisatools.globalfit.monitor._short import _generator_functions


def _src():
    with open(generator_path(), encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# the log read
# ---------------------------------------------------------------------------
TS = "2026-10-16 05:0{}:0{},123"
#: One or more lines for EVERY consumer of log_text, plus the noise a real
#: slurm stdout carries (progress bars on \r, CRLF, non-ASCII, untagged lines).
CORPUS_HEAD = [
    f"{TS.format(0, 1)} - x - INFO - starting async save/plot loop",
    f"{TS.format(0, 2)} - gb - INFO - [GB_BAND_SHUTOFF rj_fstat_search] band 17 empty 5 iters; births OFF",
    f"{TS.format(0, 3)} - gb - INFO - [GB_GATE gb_search_1] occupied 120 pairs, 30 shut -- streak p50 2 p90 5 of 3; ok (tol 20.0)",
    f"{TS.format(0, 4)} - gb - INFO - [GB_ACCEPT rj-split rj_fstat_search] births 100: viable 40 (acc 5, 0.12) | gated: prior 10 oob 20 capped 30 | scored-dropped: snr 5 kernel 3",
    f"{TS.format(0, 5)} - gb - INFO - [GB_TIMING rj_fstat_search] total=12.5s tracked=10.0s | rj_step=3.0s run_proposal=9.0s | picked_sources=40 inmodel_blocks=2",
    f"{TS.format(0, 6)} - gb - INFO - [GB_TIMING rj_fstat_search head r0] rj_step=3.0s inmodel_repeats=5.0s",
    f"{TS.format(0, 7)} - gb - INFO - [GB_ACCEPT rj_fstat_search] rj cold 0.25 (n=40)",
    f"{TS.format(0, 8)} - gb - INFO - [GB_STAGE gb_search_1] per-walker RJ shutoff: 12 (walker, band) pairs converged this check; 30 of 400 pairs now shut",
    f"{TS.format(0, 9)} - gb - INFO - [GB_STAGE gb_search_1] per-walker RJ shutoff valve is LIVE (4 walkers x 1232 bands, window 3)",
    f"{TS.format(1, 0)} - gb - INFO - [GB_CELL_LL rj_fstat_search] unit: residual",
    f"{TS.format(1, 1)} - gb - WARNING - [GB_CELL_LL gb_pe] per-repeat sampled-vs-actual diff 1.5e-3 exceeds its temperature-scaled allowance 1e-3 (temp 0)",
    f"{TS.format(1, 2)} - gb - INFO - [GB_VERT gb_pe] all-rungs swap: proposed 100 accepted 40; T0-T1: 40/100 T1-T2: 30/90",
    f"{TS.format(1, 3)} - gb - INFO - ALL-RUNGS on, 3 pair(s) dropped (unpriceable)",
    "    rung pair detail T2-T3: 5/9",                      # untagged: the generic pattern
    f"{TS.format(1, 4)} - gb - INFO - [GB_IMCONV gb_pe] newborn calibration: repeats p10/p50/p90/max = 1/2/3/4, AT FLOOR (<=2) 10 (5.0%)",
    f"{TS.format(1, 5)} - gb - INFO - [GB_IMCONV gb_pe] armed (on): window 50, floor 2",
    f"{TS.format(1, 6)} - x - INFO - [V9-STAGE gb_search_1] running: 12 occupied (walker, band) pair(s) still active",
    f"{TS.format(1, 7)} - x - INFO - [V9-STAGE gb_search_1] STAGE COMPLETE after 40 iterations",
    f"{TS.format(1, 8)} - gb - INFO - band unit complete after 12 pick rounds (6000 cells)",
    f"{TS.format(1, 9)} - gb - INFO - grouped in-model rj_fstat_search 10 flushes, mean batch 4.5 sources (128 buffer slots)",
    f"{TS.format(2, 0)} - gb - INFO - direct batches rj_fstat_search 3 rj batch(es), 40 survivors polished in 2 in-model chunk(s) (64 buffer slots)",
    f"{TS.format(2, 1)} - gb - INFO - at-cap skip -- 5 dead (birth) slots excluded across 3 at-cap cells",
    f"{TS.format(2, 2)} - gb - INFO - GPU pool used 10.5 / total 20.0 GB; device used/total GB: dev0 50.0/99.9, dev1 40.0/99.9",
    f"{TS.format(2, 3)} - x - INFO - an untagged line ✓ with non-ASCII — and nothing to match",
    # a [GB_CELL_LL line no consumer matches: folded away entirely
    f"{TS.format(2, 4)} - gb - INFO - [GB_CELL_LL rj_fstat_pe] COLD breakdown -- saw-RJ n=74 realized -54.1",
    # the fan-out-degenerate rj line (one '|'): tm_rj's [^|]+ runs on into the
    # next lines, up to whatever next line carries a '|' (see _rj_panel)
    f"{TS.format(2, 5)} - gb - INFO - [GB_TIMING rj_fstat_pe] total=288.3s tracked=0.000s untracked=288.3s | ",
    f"{TS.format(2, 5)} - gb - INFO - [GB_TIMING rj_fstat_pe head r0] run_proposal=232.9s inmodel_repeats=181.6s rj_step=38.0s",
    f"{TS.format(2, 6)} - x - INFO - mbh update, leaf 5:  40%|████ | 10/25 (max=2)",
]


def _write_corpus(d):
    head = os.path.join(d, "globalfit_run.log")
    with open(head, "w", encoding="utf-8") as fh:
        fh.write("\n".join(CORPUS_HEAD) + "\n")
    out = os.path.join(d, "slurm_stdout_795.log")
    with open(out, "wb") as fh:
        # a progress bar updated in place, then a TAGGED log line glued onto
        # its last update on the same raw line, a CRLF line, an undecodable byte
        fh.write("mbh update, leaf 5:   0%|          | 0/25\rmbh update, leaf 5:  40%|████ | 10/25"
                 .encode())
        fh.write(f"{TS.format(3, 0)} - gb - INFO - [GB_TIMING rj_prior_removal] total=2.0s | a=1.0s | b=1.0s | picked_sources=3\n"
                 .encode())
        fh.write(f"{TS.format(3, 1)} - x - INFO - [GF_TIMING] stage=gb_search_1 move=rj_fstat_search it=5 wall_s=120.5\r\n"
                 .encode())
        fh.write(b"\xff\xfe garbage line without tags\n")
        fh.write(("\n".join(CORPUS_HEAD[1:6]) + "\n").encode())
        fh.write(f"{TS.format(3, 2)} - gb - INFO - [GB_GATE gb_search_2] occupied 99 pairs (tol 6.5) \xff"
                 .encode("latin-1") + b"\n")
    return [head, out]


def _consumers():
    """Every consumer of ``log_text`` in the generator, from its AST:
    ``[(kind, pattern, flags, lineno)]`` with kind ``"scan"`` (findall /
    finditer / search over the text) or ``"line"`` (``.match`` on each line of
    ``log_text.splitlines()``)."""
    tree = ast.parse(_src())
    compiled = {}
    for n in tree.body:
        if (isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "compile"):
            try:
                compiled[n.targets[0].id] = ast.literal_eval(n.value.args[0])
            except ValueError:
                continue

    def has_log_text(node):
        return any(isinstance(x, ast.Name) and x.id == "log_text" for x in ast.walk(node))

    def flags_of(call):
        fl = 0
        for a in call.args[2:]:
            if isinstance(a, ast.Attribute) and a.attr in ("M", "MULTILINE"):
                fl |= re.M
        return fl

    out = []
    line_loops = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Attribute)
                and node.iter.func.attr == "splitlines" and has_log_text(node.iter)):
            line_loops.append(node)
            for c in ast.walk(node):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                        and c.func.attr == "match" and isinstance(c.func.value, ast.Name)
                        and c.func.value.id in compiled):
                    out.append(("line", compiled[c.func.value.id], 0, c.lineno))
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in ("findall", "finditer", "search"):
            continue
        if not any(has_log_text(a) for a in node.args):
            continue
        obj = node.func.value
        if isinstance(obj, ast.Name) and obj.id in ("re", "_re"):
            out.append(("scan", ast.literal_eval(node.args[0]), flags_of(node), node.lineno))
        elif isinstance(obj, ast.Name) and obj.id in compiled:
            out.append(("scan", compiled[obj.id], 0, node.lineno))
        else:
            raise AssertionError(f"unrecognised log_text consumer at line {node.lineno}")
    return out


#: The consumers whose lines the reader folds into sums (``_logs._VertSums``).
FOLDED = {r"\[GB_VERT (\w+)\][^\n]*?proposed (\d+) accepted (\d+)",
          r"ALL-RUNGS on, (\d+) pair\(s\) dropped",
          r"T(\d+)-T(\d+): (\d+)/(\d+)"}


def _gate_sums(text):
    """What the page makes of the folded family -- the generator's own code
    (gate section), and its only uses: _g_vert truthiness and its sums,
    _g_drop, _g_rung."""
    vert, drop, rung = {}, 0, {}
    for m in re.finditer(r"\[GB_VERT (\w+)\][^\n]*?proposed (\d+) accepted (\d+)", text):
        vert.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r"ALL-RUNGS on, (\d+) pair\(s\) dropped", text):
        drop += int(m.group(1))
    for m in re.finditer(r"T(\d+)-T(\d+): (\d+)/(\d+)", text):
        r = rung.setdefault(int(m.group(1)), [0, 0])
        r[0] += int(m.group(3))
        r[1] += int(m.group(4))
    return (bool(vert), sum(p for v in vert.values() for p, a in v),
            sum(a for v in vert.values() for p, a in v), drop, rung)


#: ``tm_rj`` (the rj breakdown): its ``[^|]+`` groups cross line ends on the
#: fan-out-degenerate line, so its raw match carries whatever text follows up
#: to the next '|' -- different text once untagged lines are gone. What the
#: page draws from it is compared instead (``_rj_panel``).
TM_RJ = (r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*?\[GB_TIMING (rj_\w+)\] "
         r"(total=[^|]+)\|([^|]+)\|(.*)$")


def _rj_panel(text):
    """The rj breakdown bars, verbatim from the generator (RJ_BREAK): per move
    the last record's total, enclosing wrappers and top-9 leaf spans. (Its
    ``gbt_counters`` -- from the junk-prone tail -- is never read anywhere.)"""
    last = {}
    for stamp, name, head, body, _tail in re.findall(TM_RJ, text, re.M):
        last[name] = (stamp, head, body)
    out = {}
    for name, (stamp, head, body) in last.items():
        parts = dict(re.findall(r"(\w+)=([\d.]+)s", head + body))
        tot = float(parts.pop("total", 0))
        parts.pop("tracked", None)
        parts.pop("untracked", None)
        wrap = {w: float(parts.pop(w)) for w in ("run_proposal", "run_tempering") if w in parts}
        out[name] = (stamp, tot, wrap, sorted(parts.items(), key=lambda kv: -float(kv[1]))[:9])
    return out


def _matches(kind, pat, flags, text):
    rx = re.compile(pat, flags)
    if kind == "line":
        return [m.group(0) for ln in text.splitlines() for m in [rx.match(ln)] if m]
    return [m.group(0) for m in rx.finditer(text)]


class LogReadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.paths = _write_corpus(self.tmp)

    def test_every_consumer_is_found(self):
        c = _consumers()
        # 1 band shutoff + 1 gate settings + RJ split + TIM + GFT + SPLIT + ACC
        # + 11 gate families + 4 grouped-RJ + tm_rj + mem_re = 24. A change here
        # means a consumer was added or removed: give it a corpus line above
        # and, if new, its tag in _logs.LOG_KEEP_TOKENS.
        self.assertEqual(len(c), 24, [x[3] for x in c])

    def test_filtered_text_gives_every_consumer_the_same_matches(self):
        old = "".join(open(p, errors="replace").read() for p in self.paths)
        new, st = _logs.read_tagged_lines(self.paths)
        self.assertLess(len(new), len(old))
        self.assertEqual(st["files"], 2)
        self.assertGreaterEqual(st["folded"], 3)          # 1 [GB_VERT + 2 [GB_CELL_LL lines
        for kind, pat, fl, ln in _consumers():
            want = _matches(kind, pat, fl, old)
            self.assertTrue(want, f"line {ln}: the corpus has no line for {pat!r}")
            if pat in FOLDED or pat == TM_RJ:
                continue                    # compared as what the page draws, below
            self.assertEqual(_matches(kind, pat, fl, new), want, f"line {ln}: {pat!r}")
        self.assertEqual(_gate_sums(new), _gate_sums(old))
        self.assertEqual(_rj_panel(new), _rj_panel(old))
        self.assertTrue(_rj_panel(old))
        # the corpus does exercise tm_rj's cross-line run-on (else the panel
        # comparison above would be the only, untested, reason for it)
        self.assertNotEqual(_matches("scan", TM_RJ, re.M, new), _matches("scan", TM_RJ, re.M, old))

    def test_the_folded_patterns_are_the_generators_own(self):
        pats = {p for _k, p, _f, _ln in _consumers()}
        for rx in (_logs._VERT_RE, _logs._VERT_DROP_RE, _logs._RUNGPAIR_RE,
                   _logs._CELLLL_UNIT_RE, _logs._CELLLL_EXC_RE):
            self.assertIn(rx.pattern, pats)
        self.assertEqual(FOLDED, {_logs._VERT_RE.pattern, _logs._VERT_DROP_RE.pattern,
                                  _logs._RUNGPAIR_RE.pattern})

    def test_the_page_only_ever_sums_the_folded_family(self):
        """Folding [GB_VERT lines into per-flush sums is exact only because the
        generator SUMS them. A new use of _g_vert / _g_rung / _g_drop must
        come with a look at _logs._VertSums."""
        src = _src()
        self.assertEqual(len(re.findall(r"\b_g_vert\b", src)), 6)
        self.assertIn("_vp = sum(p for v in _g_vert.values() for p, a in v)", src)
        self.assertIn("_va = sum(a for v in _g_vert.values() for p, a in v)", src)
        self.assertEqual(len(re.findall(r"\b_g_rung\b", src)), 6)
        self.assertEqual(len(re.findall(r"\b_g_drop\b", src)), 5)
        # tm_rj's junk-prone tail feeds only this, which nothing reads
        self.assertEqual(src.count("gbt_counters"), 1)
        self.assertIn(TM_RJ, {p for _k, p, _f, _ln in _consumers()})

    def test_the_rewind_cut_is_exact_for_the_folded_sums(self):
        """The generator cuts log_text at its LAST launch marker on a rewound
        store; the folded sums are flushed before every marker, so the cut
        keeps exactly the sums of the lines after it."""
        p = os.path.join(self.tmp, "globalfit_run.rank1.log")
        vert = CORPUS_HEAD[11]
        with open(p, "w") as fh:
            fh.write("\n".join([vert, vert, CORPUS_HEAD[0], vert, CORPUS_HEAD[13]]) + "\n")
        mark = "starting async save/plot loop"
        old = open(p, errors="replace").read()
        new, _ = _logs.read_tagged_lines([p])
        cut = lambda t: t[t.rfind("\n", 0, t.rfind(mark)) + 1:]  # noqa: E731
        self.assertEqual(_gate_sums(cut(new)), _gate_sums(cut(old)))
        self.assertNotEqual(_gate_sums(cut(old)), _gate_sums(old))      # the cut matters

    def test_small_blocks_give_the_same_text(self):
        new, _ = _logs.read_tagged_lines(self.paths)
        for b in (7, 64, 333):
            self.assertEqual(_logs.read_tagged_lines(self.paths, block_bytes=b)[0], new, b)

    def test_the_cap_drops_the_oldest_lines_and_says_so(self):
        full, _ = _logs.read_tagged_lines(self.paths)
        capped, st = _logs.read_tagged_lines(self.paths, cap_mb=1000 / 1048576)
        self.assertLessEqual(len(capped), 1000 + 300)
        self.assertTrue(full.endswith(capped))
        self.assertGreater(st["capped"], 0)

    def test_the_rewind_marker_survives(self):
        new, _ = _logs.read_tagged_lines(self.paths)
        self.assertIn("starting async save/plot loop", new)

    def test_untagged_lines_are_dropped(self):
        new, st = _logs.read_tagged_lines(self.paths)
        self.assertNotIn("garbage line", new)
        self.assertNotIn("nothing to match", new)
        self.assertNotIn("COLD breakdown", new)

    def test_a_missing_file_is_counted_not_fatal(self):
        new, st = _logs.read_tagged_lines(self.paths + [os.path.join(self.tmp, "gone.log")])
        self.assertEqual(st["unreadable"], 1)
        self.assertTrue(new)

    def test_the_generator_streams_its_logs(self):
        src = _src()
        self.assertIn("log_text, LOG_SCAN = read_tagged_lines(logpaths)", src)
        self.assertNotIn('"".join(open(p, errors="replace").read() for p in logpaths)\n', src.replace(
            '#     "".join(open(p, errors="replace").read() for p in logpaths)\n', ""))


# ---------------------------------------------------------------------------
# the snapshot extract
# ---------------------------------------------------------------------------
CAP, IT, NW = 50, 30, 4


def _make_store(path):
    rng = np.random.default_rng(3)
    with h5py.File(path, "w") as f:
        g = f.create_group("global_fit")
        g.attrs["iteration"] = IT
        ll = np.zeros((CAP, 1, 1, NW))
        ll[:IT] = rng.normal(size=(IT, 1, 1, NW))
        g.create_dataset("log_like", data=ll, maxshape=(None, 1, 1, NW), compression="gzip")
        inds = np.zeros((CAP, 1, 1, NW, 8000), bool)
        inds[:IT] = rng.random((IT, 1, 1, NW, 8000)) < 0.3
        g.create_dataset("inds/gb", data=inds, maxshape=(None, 1, 1, NW, 8000),
                         compression="gzip")                 # 1.6 MB, FULL_ALWAYS
        big = np.zeros((CAP, NW, 2000))
        big[:IT] = rng.normal(size=(IT, NW, 2000))
        g.create_dataset("sub_backend/gb/valve_hist", data=big,
                         maxshape=(None, NW, 2000), compression="gzip")   # 3.2 MB, unlisted
        ch = np.zeros((CAP, 3, NW, 500, 9))
        ch[:IT] = rng.normal(size=(IT, 3, NW, 500, 9))
        g.create_dataset("sub_backend/gb/chain", data=ch, maxshape=(None, 3, NW, 500, 9),
                         chunks=(1, 1, 1, 125, 1), compression="gzip")    # 2.2 MB, last-K
        g.create_dataset("saved_after", data=np.array([b"x"] * CAP, dtype=object),
                         dtype=h5py.string_dtype())


class _ReadLog:
    """Every read of the SOURCE store during an extract: (name, sel, nbytes)."""

    def __init__(self, src_name):
        self.src, self.reads = os.path.basename(src_name), []
        self._orig = h5py.Dataset.__getitem__

    def __enter__(self):
        log, orig = self, self._orig

        def getitem(ds, args, new_dtype=None):
            out = orig(ds, args) if new_dtype is None else orig(ds, args, new_dtype)
            if os.path.basename(ds.file.filename) == log.src:
                log.reads.append((ds.name, args, int(getattr(out, "nbytes", 0))))
            return out
        h5py.Dataset.__getitem__ = getitem
        return self

    def __exit__(self, *a):
        h5py.Dataset.__getitem__ = self._orig


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src = os.path.join(self.tmp, "gf_prod_testing.h5")
        _make_store(self.src)

    def _extract(self, out, **caps):
        with mock.patch.multiple(se, **caps), _ReadLog(self.src) as rl:
            se.extract(self.src, out, keep=3)
        return rl.reads

    def test_whole_copies_go_in_bounded_blocks_with_identical_content(self):
        new = os.path.join(self.tmp, "new_extract.h5")
        old = os.path.join(self.tmp, "old_extract.h5")
        reads = self._extract(new, WHOLE_READ_CAP=1 << 20, BLOCK_BYTES=256 << 10,
                              LISTED_CAP=100 << 10)
        self._extract(old, WHOLE_READ_CAP=1 << 40, LISTED_CAP=100 << 10)   # the old path
        big = [r for r in reads if r[0] in ("/global_fit/inds/gb",
                                            "/global_fit/sub_backend/gb/valve_hist")]
        self.assertGreater(len(big), 2)
        self.assertLessEqual(max(r[2] for r in big), 256 << 10)
        with h5py.File(new, "r") as a, h5py.File(old, "r") as b, h5py.File(self.src, "r") as s:
            for name in ("global_fit/inds/gb", "global_fit/sub_backend/gb/valve_hist",
                         "global_fit/log_like", "global_fit/saved_after"):
                np.testing.assert_array_equal(a[name][()], s[name][()], name)
                np.testing.assert_array_equal(a[name][()], b[name][()], name)
                self.assertEqual(a[name].chunks, b[name].chunks, name)
                self.assertEqual(a[name].compression, b[name].compression, name)
            self.assertEqual(a["global_fit"].attrs["iteration"], IT)

    def test_a_last_k_dataset_reads_only_its_last_k_rows(self):
        out = os.path.join(self.tmp, "x_extract.h5")
        reads = self._extract(out, LISTED_CAP=100 << 10)
        rows = [r[1] for r in reads if r[0] == "/global_fit/sub_backend/gb/chain"]
        self.assertEqual(rows, [IT - 3, IT - 2, IT - 1])
        with h5py.File(out, "r") as a, h5py.File(self.src, "r") as s:
            d = a["global_fit/sub_backend/gb/chain"]
            np.testing.assert_array_equal(d[IT - 3:IT], s["global_fit/sub_backend/gb/chain"][IT - 3:IT])
            self.assertFalse(np.any(d[:IT - 3]))

    def test_block_rows_align_to_the_row_chunking(self):
        class _D:
            shape, dtype, ndim = (1000, 4, 1232), np.dtype(float), 3
            chunks = (90, 1, 77)
        self.assertEqual(se._block_rows(_D, budget=64 << 20) % 90, 0)
        self.assertLessEqual(se._block_rows(_D, budget=64 << 20) * 4 * 1232 * 8, 64 << 20)
        _D.chunks = None
        self.assertEqual(se._block_rows(_D, budget=4 * 1232 * 8 * 7), 7)


# ---------------------------------------------------------------------------
# the read budget
# ---------------------------------------------------------------------------
class ReadCapTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        p = os.path.join(self.tmp, "gf_prod_testing.h5")
        with h5py.File(p, "w") as f:
            g = f.create_group("global_fit")
            # the 9mo all-rung GB chain's row shape, 1000 rows: 138 GB logical,
            # nothing written, so the file stays tiny
            g.create_dataset("sub_backend/gb/chain", shape=(1000, 24, 4, 20000, 9),
                             dtype=float, chunks=(1, 2, 1, 1250, 1), compression="gzip")
        self.f = h5py.File(p, "r")
        self.addCleanup(self.f.close)
        self.ns = _generator_functions(
            {"np": np, "os": os, "h5py": h5py, "g": self.f["global_fit"], "NIT": 1000,
             "RUN_DIR": self.tmp, "_BACKUP_G": None, "_TORN_ROWS": [], "MISSING": []},
            names=("_row", "_safe", "_opt", "_backup_group"))

    def test_row_refuses_a_huge_read_before_reading(self):
        with mock.patch.object(h5py.Dataset, "__getitem__",
                               side_effect=AssertionError("read attempted")):
            got = self.ns["_row"]("sub_backend/gb/chain", (slice(0, 1000),))
        self.assertIsNone(got)
        self.assertIn("read refused", self.ns["_TORN_ROWS"][-1])
        self.assertIn("GF_MONITOR_READ_CAP_GB", self.ns["_TORN_ROWS"][-1])

    def test_safe_and_opt_refuse_with_a_reason_on_the_page(self):
        self.assertEqual(self.ns["_safe"](self.ns["g"], "sub_backend/gb/chain", "dflt"), "dflt")
        self.assertIsNone(self.ns["_opt"](self.ns["g"], "sub_backend/gb/chain"))
        self.assertEqual(sum("read refused" in m for m in self.ns["MISSING"]), 2)

    def test_a_row_sized_read_passes(self):
        got = self.ns["_row"]("sub_backend/gb/chain", (3, 0, 0, slice(None), 1))
        self.assertEqual(got.shape, (20000,))

    def test_the_cap_is_a_knob(self):
        with mock.patch.dict(os.environ, {"GF_MONITOR_READ_CAP_GB": "0"}):
            self.assertIsNone(self.ns["_over_read_cap"](
                self.ns["g"]["sub_backend/gb/chain"], (slice(0, 1000),)))
        with mock.patch.dict(os.environ, {"GF_MONITOR_READ_CAP_GB": "0.001"}):
            self.assertIsNotNone(self.ns["_over_read_cap"](
                self.ns["g"]["sub_backend/gb/chain"], (slice(0, 2), 0, 0)))


class SnapshotToFdOneChannelTest(unittest.TestCase):
    """``snapshot_wdm_to_fd`` converts one channel at a time (the 3-at-once
    inverse transform took the 9mo page to a 7.1 GB footprint): the same
    numbers as the old 3-channel conversion."""

    def test_per_channel_equals_the_three_channel_transform(self):
        from lisatools.domains import FDSettings, WDMSettings, WDMSignal

        ns = _generator_functions({"np": np}, names=("snapshot_wdm_to_fd",))
        nf, nt, dt = 16, 32, 2.0
        full = WDMSettings(nf, nt, dt, force_backend="cpu")
        wdm = WDMSettings(nf, nt, dt, min_freq=3.0 / (2 * nf * dt),
                          max_freq=11.0 / (2 * nf * dt), min_time=4 * nf * dt,
                          max_time=(nt - 4) * nf * dt, force_backend="cpu")
        n = nf * nt
        fds = FDSettings(n // 2 + 1, 1.0 / (n * dt), force_backend="cpu")
        arr = np.random.default_rng(1).normal(
            size=(3, int(wdm.Nf_active), int(wdm.Nt_active)))
        pad = np.zeros((3, nf, nt))                    # the old code, verbatim
        pad[:, wdm.active_slice_f, wdm.active_slice_t] = arr
        old = np.asarray(WDMSignal(pad, full).wdm_to_fd(settings=fds).arr)
        new = ns["snapshot_wdm_to_fd"](arr, wdm, full, fds)
        self.assertEqual(new.shape, old.shape)
        self.assertEqual(new.dtype, old.dtype)
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-13 * np.abs(old).max())


class GeneratorPinsTest(unittest.TestCase):
    def test_the_valve_family_is_released_after_its_panels(self):
        src = _src()
        i = src.index('for _vname in ("_shut_w", "_cmax"')
        self.assertLess(src.rindex("_stage_w", 0, i), i)
        tail = src[i + 400:]
        for name in ("_shut_w", "_cmax", "_cnow", "_strk", "_rset", "_stage_w", "CAPS_W"):
            self.assertIsNone(re.search(rf"(?<![\w.]){name}(?![\w])", tail), name)


if __name__ == "__main__":
    unittest.main()
