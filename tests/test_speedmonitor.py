"""The speed / accuracy monitor's framework: knobs, records, timing, harness, page.

CPU-only and cheap: no waveform is generated. The per-source measurements are
exercised by ``python -m lisatools.globalfit.speedmonitor run --preset laptop``;
here each source's report half (checks, headlines, render) runs on synthetic
records shaped like the ones its measurement half writes.
"""

import argparse
import json
import os
import tempfile
import time
import unittest

import numpy as np

from lisatools.globalfit.speedmonitor import config as C
from lisatools.globalfit.speedmonitor import harness as H
from lisatools.globalfit.speedmonitor import records as R
from lisatools.globalfit.speedmonitor._metrics import flat_mismatch, waveform_summary
from lisatools.globalfit.speedmonitor._timing import StageClock, Timing, is_oom, timed
from lisatools.globalfit.speedmonitor.sources import get_source, source_names


class KnobTest(unittest.TestCase):
    def test_flags_cover_every_knob_of_every_source(self):
        from lisatools.globalfit.speedmonitor.__main__ import _run_parser

        ap = _run_parser()
        flags = {s for a in ap._actions for s in a.option_strings}
        for name in source_names():
            from dataclasses import fields

            for f in fields(get_source(name).Config):
                self.assertIn(f"--{name}-{f.name.replace('_', '-')}", flags)
        self.assertIn("--days", flags)
        self.assertIn("--no-speed", flags)

    def test_explicit_beats_preset_beats_default(self):
        cls = get_source("sobbh").Config
        cfg = C.resolve_config(cls, {}, "production")
        self.assertEqual(cfg.rows, (8, 32, 96, 288))
        cfg = C.resolve_config(cls, {}, "laptop")
        self.assertEqual(cfg.rows, (2, 4))
        self.assertTrue(cfg.laptop)
        cfg = C.resolve_config(cls, {"rows": "3, 5"}, "laptop")
        self.assertEqual(cfg.rows, (3, 5))

    def test_sequences_parse_commas_and_spaces_and_empty(self):
        cls = get_source("emri").Config
        cfg = C.resolve_config(cls, {"chunks": "1 2,4", "band_hz": ""})
        self.assertEqual(cfg.chunks, (1, 2, 4))
        self.assertEqual(cfg.band_hz, ())

    def test_choices_and_unknown_knobs_are_refused(self):
        cls = get_source("emri").Config
        with self.assertRaises(ValueError):
            C.resolve_config(cls, {"grids": "sparse,nope"})
        with self.assertRaises(TypeError):
            C.resolve_config(cls, {"no_such_knob": 1})

    def test_namespace_round_trip_with_prefix(self):
        ap = argparse.ArgumentParser()
        C.add_knob_arguments(ap, C.CommonConfig)
        C.add_knob_arguments(ap, get_source("emri").Config, "emri")
        ns = ap.parse_args(["--days", "180,360", "--no-accuracy", "--emri-thresh", "1e-4",
                            "--emri-orbits", "equal-arm"])
        common = C.config_from_namespace(C.CommonConfig, ns)
        self.assertEqual(common.days, (180.0, 360.0))
        self.assertFalse(common.accuracy)
        emri = C.config_from_namespace(get_source("emri").Config, ns, "emri")
        self.assertEqual(emri.thresh, (1e-4,))
        self.assertEqual(emri.orbits, "equal-arm")
        self.assertEqual(emri.rows, 32)                      # untouched default
        json.dumps(C.config_dict(emri))                      # JSON-ready


class RecordTest(unittest.TestCase):
    def test_writer_reader_round_trip_and_strict_json(self):
        with tempfile.TemporaryDirectory() as d:
            w = R.RecordWriter(d, tag="t")
            w(R.make_record("sobbh", "speed", 180, "x", metrics=dict(
                a=np.float64(1.5), b=float("nan"), c=np.arange(3), d=np.int64(2))))
            with open(os.path.join(d, R.RECORDS), "a") as fh:
                fh.write('{"torn": ')                        # a killed writer's last line
            recs = R.read_records(d)
            self.assertEqual(len(recs), 1)
            m = recs[0]["metrics"]
            self.assertEqual(m, dict(a=1.5, b=None, c=[0, 1, 2], d=2))
            self.assertEqual(recs[0]["tag"], "t")

    def test_check_passed_semantics(self):
        self.assertTrue(R.Check("s", 1.0, "x", 1e-7, 1e-6).passed)
        self.assertFalse(R.Check("s", 1.0, "x", 1e-5, 1e-6).passed)
        self.assertIsNone(R.Check("s", 1.0, "x", None, 1e-6).passed)
        self.assertTrue(R.Check("s", 1.0, "x", 2.0, 1.0, op=">").passed)

    def test_waveform_round_trip(self):
        rng = np.random.default_rng(0)
        ref = np.zeros((3, 64, 128))
        ref[:, 10:20, 30:90] = rng.normal(size=(3, 10, 60))
        new = ref * (1 + 1e-3)
        s = waveform_summary(ref, new, layer_df=1e-4, layer_dt=3600.0)
        self.assertLess(s["ref_map"].shape[0], 64)          # cropped to where the power is
        self.assertTrue(np.all(np.asarray(s["mismatch"]) < 1e-12))
        np.testing.assert_allclose(s["norm_ratio"], 1 + 1e-3)
        # an active-band array: row 0 is layer f_offset, so the axes move up by it
        s14 = waveform_summary(ref, new, layer_df=1e-4, layer_dt=3600.0, f_offset=14)
        np.testing.assert_allclose(s14["freq"] - s["freq"], 14 * 1e-4)
        np.testing.assert_allclose(s14["f_edges"] - s["f_edges"], 14 * 1e-4)
        with tempfile.TemporaryDirectory() as d:
            R.save_waveform(d, "emri", 180, "thr1e-3 sparse", s)
            ws = R.load_waveforms(d, "emri")
            self.assertEqual(len(ws), 1)
            self.assertEqual(ws[0]["days"], 180.0)
            np.testing.assert_array_equal(ws[0]["ref_map"], s["ref_map"])


class _Owner:
    def meth(self, x):
        time.sleep(0.001)
        return x + 1

    @staticmethod
    def stat(x):
        return 2 * x

    @classmethod
    def klass(cls, x):
        return (cls.__name__, x)


class TimingTest(unittest.TestCase):
    def test_stage_clock_wraps_and_restores_class_static_classmethod_instance(self):
        o = _Owner()
        before = (_Owner.__dict__["meth"], _Owner.__dict__["stat"], _Owner.__dict__["klass"])
        with StageClock(lambda: None) as clock:
            clock.wrap(_Owner, "meth", "m")
            clock.wrap(_Owner, "stat", "s")
            clock.wrap(_Owner, "klass", "k")
            clock.wrap(o, "meth", "inst")
            self.assertEqual(o.meth(1), 2)
            self.assertEqual(_Owner().meth(1), 2)
            self.assertEqual(_Owner.stat(3), 6)
            self.assertEqual(o.stat(3), 6)
            self.assertEqual(o.klass(4), ("_Owner", 4))
            self.assertEqual(clock.cnt["inst"], 1)
            self.assertEqual(clock.cnt["m"], 2)                 # o.meth -> inst -> class wrap
            self.assertEqual(clock.cnt["s"], 2)
            self.assertEqual(list(clock.per(1.0)), ["m", "s", "k", "inst"])
        after = (_Owner.__dict__["meth"], _Owner.__dict__["stat"], _Owner.__dict__["klass"])
        self.assertEqual(before, after)
        self.assertNotIn("meth", vars(o))

    def test_stage_clock_restores_inherited_attribute(self):
        class Child(_Owner):
            pass

        with StageClock(lambda: None) as clock:
            clock.wrap(Child, "meth", "m")
            self.assertIn("meth", vars(Child))
        self.assertNotIn("meth", vars(Child))
        self.assertEqual(Child().meth(1), 2)

    def test_timed_cold_and_warm(self):
        calls = []
        t = timed(lambda: calls.append(1) or 7, lambda: None, repeats=3, keep=(kept := []))
        self.assertEqual(len(calls), 4)
        self.assertEqual(kept, [7])
        self.assertEqual(len(t.warm), 3)
        self.assertEqual(Timing(2.0).median, 2.0)

    def test_oom_detection(self):
        self.assertTrue(is_oom(MemoryError()))
        self.assertTrue(is_oom(RuntimeError("RESOURCE_EXHAUSTED: out of memory")))
        self.assertFalse(is_oom(ValueError("shape")))

    def test_flat_mismatch(self):
        a = np.ones((3, 4, 10))
        self.assertTrue(np.allclose(flat_mismatch(a, 2 * a), 0.0))
        b = a.copy()
        b[0, 0, 0] = -1
        self.assertGreater(flat_mismatch(a, b)[0], 0.0)
        self.assertEqual(flat_mismatch(a, b, slice(1, None))[0], 0.0)


class HarnessTest(unittest.TestCase):
    def test_find_brick_order_and_exact_id(self):
        with tempfile.TemporaryDirectory() as d:
            l1 = os.path.join(d, "data", "EMRI", "L1")
            os.makedirs(l1)
            for name in ("EMRI_731d_2.5s_L1_source11_x.h5", "EMRI_731d_2.5s_L1_source1_x.h5"):
                open(os.path.join(l1, name), "w").close()
            deep = os.path.join(d, "other", "nested")
            os.makedirs(deep)
            open(os.path.join(deep, "MBHB_731d_2.5s_L1_source16_y.h5"), "w").close()
            env = dict(os.environ)
            try:
                os.environ["MOJITO_LIGHT_PATH"] = d
                os.environ.pop("MOJITO_DATA_PATH", None)
                os.environ.pop("MOJITO_INFO_PATH", None)
                self.assertTrue(H.find_brick("emri", 1).endswith("source1_x.h5"))
                self.assertTrue(H.find_brick("EMRI", 11).endswith("source11_x.h5"))
                self.assertIsNone(H.find_brick("MBHB", 16))       # not under data/MBHB/L1
                os.environ["MOJITO_DATA_PATH"] = os.path.join(d, "other")
                self.assertTrue(H.find_brick("MBHB", 16).endswith("source16_y.h5"))
                # an explicit l1_dir is the only place searched
                self.assertIsNone(H.find_brick("MBHB", 16, l1_dir=l1))
            finally:
                os.environ.clear()
                os.environ.update(env)

    def test_check_window_refuses_past_the_ltt_table(self):
        class Orb:
            ltt_t = np.array([0.0, 100.0 * H.DAY])

        H.check_window(Orb, 0.0, 50 * H.DAY, "test")
        with self.assertRaises(ValueError):
            H.check_window(Orb, 0.0, 100 * H.DAY, "test")

    def test_windowed_l1_orbits_is_an_l1_orbits(self):
        from lisatools.detector import L1Orbits

        self.assertTrue(issubclass(H.WindowedL1Orbits, L1Orbits))


def _synthetic_records():
    """Records shaped like each source's measurement half writes them."""
    mk = R.make_record
    recs = []
    base_e = dict(src=1, nf=180, nt=384, dt=20.0, thr=1e-3, brick=None, noise="scirdv1 XYZ",
                  tobs_s=1.0, foreground=True, data_snr=None, snr_edge=8)
    for d in (16.0, 32.0):
        for grid in ("sparse/kernel", "pixels/python"):
            for ch in (0, 2):
                recs.append(mk("emri", "speed", d, f"{grid} {ch}", params=dict(
                    base_e, days=d, grid=grid, chunk=ch, rows=1 if ch == 0 else 4), metrics=dict(
                    ms_per_template=20.0 + ch, production_ms=118.0, speedup=118.0 / (20 + ch),
                    stages_ms={"1 mode list": 1.0, "  FEW generator calls (both)": 0.5},
                    stage_calls={"1 mode list": 1}, snr_direct=10.0001, snr_production=10.0,
                    mm_vs_production=4e-7, data_direct=None, data_production=None, modes=40,
                    n_response=100, lookup_effective=grid.split("/")[1])))
        recs.append(mk("emri", "accuracy", d, "thr=0.001", params=dict(base_e, days=d), metrics=dict(
            snr_production=10.0, pixels_single_ms=30, sparse_single_ms=25, pixels_n_response=384,
            sparse_n_response=60, pixels_mm_vs_prod=[1e-8] * 3, sparse_mm_vs_prod=[1e-8] * 3,
            pixels_snr=10.0, sparse_snr=10.0, pixels_mm_vs_production=1e-8,
            sparse_mm_vs_production=2e-4, pixels_batch_ms_per_template=20,
            sparse_batch_ms_per_template=15, pixels_batch_n_response=1, sparse_batch_n_response=1,
            mm_sparse_vs_pixels=[1e-12, 1e-16, 4e-12])))
        for lk in ("kernel", "python"):
            for n in (2, 4):
                recs.append(mk("sobbh", "speed", d, f"{lk} rows={n}", params=dict(
                    nf=180, nt=256, dt=20.0, rows=n, lookup=lk), metrics=dict(
                    look_first_s=0.5, look_warm_s=0.1 * n, look_fill_s=0.1, snr=1.0,
                    look_response_s=0.01, look_pn_s=0.0, look_tracer_s=0.01, look_lookup_s=0.05,
                    look_inner_s=0.01, ch_warm_s=0.9, ch_fill_s=0.5, speedup=9.0 / n,
                    max_abs_dll=1e-3)))
        recs.append(mk("sobbh", "speed", d, "kernel response profile", params=dict(
            lookup="kernel", kind="response_profile"), metrics=dict(
            stages_s={"4b_run_wave_tdi_kernel": 0.2}, calls={"4b_run_wave_tdi_kernel": 3})))
        for i in range(2):
            recs.append(mk("sobbh", "accuracy", d, f"src{i}", params=dict(
                src=i, f_low=4.5e-3, kind="source"), metrics=dict(
                snr=1.2, mm=[2e-6, 1e-6, 3e-6], ratio=[1.0001, 1.0, 0.9999], mm_w=1e-5,
                mm_w_int=6e-6, dlogL=-1e-4, t_tof_dense_s=1.0, t_lookup_s=0.1)))
        recs.append(mk("sobbh", "accuracy", d, "scoring/kernel", params=dict(
            rows=2, lookup="kernel", kind="scoring"), metrics=dict(
            lookup_vs_exact_max_abs=1e-3, median_abs_exact=1.0, lookup_get_ll_s=0.1,
            lookup_fill_s=0.1)))
    recs.append(mk("sobbh", "speed", 32.0, "python rows=4", status="error",
                   message="ValueError: synthetic\nTraceback ..."))
    base_m = dict(nf=96, nt=180, dt=10.0, tobs_days=2.0, layer_s=960.0, active_f=[3, 48],
                  active_t=[4, 176], window_days=dict(before=0.5, after=1 / 6, pad=1 / 12,
                                                      margin=1 / 24), backend="cpu", snr=111.0,
                  geometry=dict(n_start=41, Nt_keep=70, Nt_seg=88, lattice_samples=10010))
    mem = dict(rss_peak_gb=1.5, device_peak_delta_gb=None)
    for d in (16.0, 32.0):
        recs.append(mk("mbh", "speed", d, "stock o8 T0.5d", params=dict(
            base_m, kind="stock", order=8, T_days=0.5, rows=2), metrics=dict(
            s_per_row=50.0, first_call_s=150.0, s_per_row_instrumented=51.0,
            stages_s_per_row=dict(pol=46.0, resp=0.03, xform=0.01, like=0.01), mem=mem)))
        for B, s in ((1, 0.8), (2, 0.5)):
            recs.append(mk("mbh", "speed", d, f"batched o8 B={B}", params=dict(
                base_m, kind="batched", B=B, rows=4, order=8, T_days=0.5), metrics=dict(
                s_per_row=s, first_call_s=20.0, s_per_row_instrumented=s * 1.1,
                stages_s_per_row=dict(pol=s * 0.5, resp=s * 0.3, onset=0.0, xform=0.05,
                                      score=0.01),
                move_telemetry=dict(fallbacks=0, outside_box=0, outside_data=0, chunks=1),
                n_batch_fallbacks=0, expose_s_per_walker=0.1, fold_s_per_walker=0.1, mem=mem,
                accuracy=dict(max_abs_dlogL=1e-3, ok=True))))
        recs.append(mk("mbh", "accuracy", d, "source", params=dict(
            base_m, kind="accuracy_source", source_id=16), metrics=dict(
            passed=True, max_abs_dlogL_stock90=1.5e-3, max_mismatch_stock90=1.7e-10,
            max_abs_dlogL_prod=12.0, max_mismatch_prod=1e-3, mm_vs_production=1e-3, snr=111.0,
            data_snr=111.0, batched_s=30.0, batched_rows=2)))
        for i, kind in enumerate(("truth", "near")):
            recs.append(mk("mbh", "accuracy", d, f"stock90 row{i} {kind}", params=dict(
                base_m, kind="accuracy_row", ref="stock90", gating=True, row=i, row_kind=kind,
                source_id=16), metrics=dict(
                dlogL=1e-3, mismatch=1e-10, kept_layer_rel_err=1e-6,
                ref_power_outside_box=1e-10, ref_snr2_outside_box=1e-10, delta_norm=0.01,
                snr_ref=111.0, snr_batched=111.0, vs_ref=dict(mm=1e-10), ref_s=5.0)))
    return recs


class SourceCheckTest(unittest.TestCase):
    def test_emri_production_gate_scales_with_snr(self):
        """mm_vs_production <= 1e-4 AND mm * snr_production^2 <= 0.1 (the expected |dlogL|)."""
        cls = get_source("emri")
        cfg = C.resolve_config(cls.Config, {})

        def rec(mm, snr):
            return R.make_record("emri", "speed", 180.0, "x", params=dict(
                grid="sparse/kernel", thr=1e-3, chunk=0), metrics=dict(
                mm_vs_production=mm, snr_production=snr, snr_direct=snr))

        def verdicts(mm, snr):
            return {c.name.split(" (")[0]: c.passed for c in cls.checks([rec(mm, snr)], cfg)}

        self.assertEqual(verdicts(5e-5, 10.0), {"mm vs production": True,
                                                 "mm vs production x SNR^2": True,
                                                 "|SNR ratio - 1|": True})
        v = verdicts(5e-5, 100.0)                 # 5e-5 * 1e4 = 0.5 > 0.1
        self.assertTrue(v["mm vs production"])
        self.assertFalse(v["mm vs production x SNR^2"])
        self.assertFalse(verdicts(2e-4, 1.0)["mm vs production"])


class IngestTest(unittest.TestCase):
    """The scripts' own output files -> the monitor's records -> the page."""

    def _script_dirs(self, root):
        def write(d, name, lines, raw=False):
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "w") as fh:
                for ln in lines:
                    fh.write((ln if raw else json.dumps(ln)) + "\n")

        sob = os.path.join(root, "sobbh_speed_durations_x")
        base = dict(nf=1440, nt=4320, dt=2.5, edge=60, foreground="on", backend="cuda13x")
        write(sob, "speed.jsonl", [
            dict(base, rows=8, lookup="kernel", look_first=1.0, look_warm=0.03, look_fill=0.03,
                 snr=0.5, look_response=0.03, ch_first=1.8, ch_warm=1.7, ch_fill=1.7,
                 max_abs_dll=7e-4),
            dict(base, rows=8, lookup="python", look_first=1.1, look_warm=0.12, look_fill=0.1,
                 snr=0.5)])
        src = dict(nt=4320, lookup="kernel", edge=60, foreground="on", f_low=4.5e-3, snr=0.5,
                   mm=[1e-7] * 3, ratio=[1.0] * 3, mm_w=7e-7, mm_w_int=7e-7, dlogL=-2e-7,
                   t_tof_dense_s=4.5, t_lookup_s=0.05)
        write(sob, "gate.jsonl", [dict(src, src=0), dict(src, src=0, lookup="python"),
                                  dict(timing=dict(lookup="kernel", rows=4, nt=4320,
                                                   lookup_get_ll=0.05, lookup_fill=0.05,
                                                   lookup_vs_exact_max_abs=2e-6))])
        write(sob, "mojito.jsonl", [dict(src=0, days=180, nt=4320, nf=1440, dt=2.5,
                                         foreground="on", data_snr=9.2,
                                         lookup=dict(path="kernel", snr=9.2, t_get_ll_ms=28,
                                                     data=dict(mm=3.4e-6)),
                                         production=dict(snr=9.2, t_s=33, data=dict(mm=3.3e-6)),
                                         mm_vs_production=1.3e-7)])
        emri = os.path.join(root, "emri_speed_durations_x")
        st = dict(src=1, days=180.0, dt=2.5, nf=1440, nt=4320, backend="cuda13x", thr=1e-3,
                  grid="sparse/kernel", production_ms=118.0, snr_production=40.0,
                  snr_direct=40.0002, mm_vs_production=1.6e-5, stages_ms={"1 mode list": 1.0})
        write(emri, "stages.jsonl", [dict(st, chunk=0, rows=1, ms_per_template=25.0),
                                     dict(st, chunk=16, rows=32, ms_per_template=15.0)])
        acc = dict(src=1, days=180.0, dt=2.5, thr=1e-3, snr_production=40.0,
                   mm_sparse_vs_pixels=[1e-12] * 3, sparse_mm_vs_production=1.6e-5,
                   pixels_mm_vs_production=1.6e-5, sparse_snr=40.0, pixels_snr=40.0,
                   pixels_n_response=4320, sparse_n_response=600, pixels_single_ms=30,
                   sparse_single_ms=25, sparse_batch_ms_per_template=15)
        write(emri, "accuracy_180d.log", ["[sparse] thr=0.001 ...", json.dumps(acc)], raw=True)
        mbh = os.path.join(root, "mbh_speed_durations_x")
        mb = dict(days=120.0, Nf=1440, Nt=2880, dt=2.5, source_id=16, order=8, backend="cuda13x",
                  window_days=dict(before=90.0, after=10.0, pad=4.0, margin=1.0),
                  snr_stock90=500.0, gpu_name="NVIDIA H100", git="abc123")
        write(mbh, "speed.jsonl", [
            dict(mb, kind="stock", label="stock o8 T90d", T_days=90.0, rows=3, s_per_row=0.07,
                 stages_s_per_row=dict(pol=0.03, resp=0.02, xform=0.01, like=0.005)),
            dict(mb, kind="batched", label="batched o8 T90d", B=8, rows=32, T_days=90.0,
                 s_per_row=0.037, n_batch_fallbacks=0, move_telemetry=dict(outside_box=0),
                 accuracy=dict(max_abs_dlogL=1e-4, ok=True)),
            dict(mb, kind="batched", label="batched o8 T90d", B=32, rows=64, T_days=90.0,
                 oom=True, error="OutOfMemoryError"),
            dict(mb, kind="summary")])
        write(mbh, "accuracy.jsonl", [
            dict(mb, kind="accuracy_row", ref="stock90", row=0, row_kind="truth", dlogL=1e-3,
                 mismatch=1e-10, vs_ref=dict(mm=1e-10), degenerate_reference=False),
            dict(mb, kind="accuracy_source", status="ok", passed=True,
                 max_abs_dlogL_stock90=1.5e-3, max_mismatch_stock90=1.7e-10),
            dict(mb, kind="accuracy_source", status="skipped_not_admitted", source_id=17,
                 reason="merges outside")])
        return dict(sobbh=sob, emri=emri, mbh=mbh)

    def test_ingest_builds_records_checks_and_page(self):
        from lisatools.globalfit.speedmonitor.ingest import ingest_outputs
        from lisatools.globalfit.speedmonitor.page import evaluate

        with tempfile.TemporaryDirectory() as root:
            dirs = self._script_dirs(root)
            # an archive is accepted as well as a directory
            import shutil

            zp = shutil.make_archive(os.path.join(root, "sob"), "zip", root,
                                     os.path.basename(dirs["sobbh"]))
            out = os.path.join(root, "page_from_scripts")
            counts = ingest_outputs(out, dict(dirs, sobbh=zp))
            self.assertEqual(counts, dict(emri=3, mbh=6, sobbh=5))
            ent = evaluate(out)
            sob = {r["label"]: r for r in ent["sobbh"]["records"]}
            # the chunked numbers of the first lookup are shared with the second
            self.assertAlmostEqual(sob["python rows=8"]["metrics"]["speedup"], 1.7 / 0.12)
            self.assertEqual(sum(1 for r in ent["sobbh"]["records"] if r["label"] == "src0"), 1)
            names = {c.name for c in ent["emri"]["checks"]}
            self.assertIn("mm vs production x SNR^2 (sparse/kernel thr=0.001)", names)
            mbh_status = {r["label"]: r["status"] for r in ent["mbh"]["records"]}
            self.assertEqual(mbh_status["batched o8 T90d B=32"], "oom")
            self.assertEqual(mbh_status["src17 source"], "skipped")
            oom = [c for c in ent["mbh"]["checks"] if c.name.startswith("OOM at B")]
            self.assertTrue(oom and oom[0].passed)            # B=32 > 16: not a gating OOM
            html = open(out + ".html").read()
            self.assertNotIn("section failed", html)
            self.assertIn("NVIDIA H100", html)


EMRI_CONSOLE = """\
[durations] 180 d: grids sparse,pixels, lookups kernel,python, band 2.5e-4,2.5e-2, rows per call 1,2,4,8,16,32 over 32 rows -> x/stages_180d.log
[speed] orbits: L1 brick /shared/data/mojito_cache/data/EMRI/L1/EMRI_731d_2.5s_L1_source1_0_x.h5
[summary] 180 d thr=0.001: ms per template (production 88)
  grid/lookup       single    1/call    2/call    4/call    8/call   16/call   32/call
  sparse/kernel         25        24        20        17        16        15        15
  pixels/python         63        67        44        33        28        26        25
  optimal SNR (scirdv1 XYZ, 0.25-25 mHz, 60 px edges cropped): production 13.963; sparse/kernel 13.963 (ratio 1.000013, mm vs production 1.56e-05), pixels/python 13.963 (ratio 1.000013, mm vs production 1.56e-05)
  vs mojito data EMRI_x.h5 (data SNR 13.609): production mm 6.536e-03 logL -1.305 SNR ratio 1.02599; sparse/kernel mm 6.552e-03 logL -1.308 SNR ratio 1.02600; pixels/python mm 6.552e-03 logL -1.308 SNR ratio 1.02600
[durations] 180 d accuracy sparse vs pixels vs production -> x/accuracy_180d.log
[sparse] thr=0.001 response points pixels 4324 -> sparse 368 (batch 368); mm sparse vs pixels 4.4e-16/2.2e-16/4.4e-16; vs production: pixels 3.7e-07/9.6e-08/1.0e-07, sparse 3.7e-07/9.6e-08/1.0e-07
[sparse] thr=0.001 ms/template single: pixels 54, sparse 40 | batch of 16: pixels 18, sparse 16
[sparse] thr=0.001 optimal SNR (180 d; scirdv1 XYZ, 0.25-25 mHz, 60 px edges cropped): production 13.963, pixels 13.963, sparse 13.963; noise-weighted mm vs production: pixels 1.56e-05, sparse 1.56e-05
[sparse] thr=0.001 vs mojito data EMRI_x.h5 (data SNR 13.609): production mm 6.536e-03 logL -1.305 SNR ratio 1.02599; pixels mm 6.552e-03 logL -1.308 SNR ratio 1.02600; sparse mm 6.552e-03 logL -1.308 SNR ratio 1.02600
[durations] 720 d: grids sparse,pixels, lookups kernel,python, band 2.5e-4,2.5e-2, rows per call 1,2,4,8,16,32 over 32 rows -> x/stages_720d.log
[summary] 720 d thr=0.001: ms per template (production 300)
  grid/lookup       single    1/call    2/call    4/call    8/call   16/call   32/call
  sparse/kernel        760      2600       nan       nan       nan       nan       nan
"""

SOBBH_CONSOLE = """\
[mojito] src 0: m1 71.1 m2 66.2 f_low 15.265 mHz D 369 Mpc catalogue SNR 14.2  brick SOBHB_731d_2.5s_L1_source0_0_x.h5
[mojito] src 0  180 d  data_snr 9.21 (catalogue 14.2)  lookup[kernel] snr 9.21 mm 3.41e-06 snr_ratio 1.00000 logL -2.891e-04 get_ll 31.0 ms | production mm 3.28e-06 logL -2.783e-04 | lookup vs production mm 1.32e-07
[mojito] src 0 720 d: the source leaves the 25-mHz box (or merges) 415 d into the window; box stops 8 layers before
[mojito] src 0  720 d  data_snr 12.1 (catalogue 14.2)  lookup[kernel] snr 12.1 mm 2.30e-05 snr_ratio 1.00000 logL -3.367e-03 get_ll 31.9 ms | production mm 2.29e-05 logL -3.345e-03 | lookup vs production mm 1.70e-07
"""


class ConsoleIngestTest(unittest.TestCase):
    def test_console_logs_and_exclusions(self):
        from lisatools.globalfit.speedmonitor.ingest import ingest_outputs
        from lisatools.globalfit.speedmonitor.page import evaluate

        with tempfile.TemporaryDirectory() as root:
            e, s = os.path.join(root, "emri.log"), os.path.join(root, "sobbh.log")
            open(e, "w").write(EMRI_CONSOLE)
            open(s, "w").write(SOBBH_CONSOLE)
            out = os.path.join(root, "page")
            counts = ingest_outputs(out, dict(emri=e, sobbh=s), exclude=["emri:720"])
            # 2 grids x 7 columns + 1 accuracy at 180 d; the 720 d rows are excluded
            self.assertEqual(counts, dict(emri=15, sobbh=2))
            ent = evaluate(out)
            emri = {r["label"]: r for r in ent["emri"]["records"]}
            single = emri["sparse/kernel thr=0.001 single"]["metrics"]
            self.assertEqual(single["ms_per_template"], 25.0)
            self.assertAlmostEqual(single["speedup"], 88.0 / 25.0)
            self.assertEqual(single["mm_vs_production"], 1.56e-05)
            self.assertEqual(single["data_direct"]["mm"], 6.552e-03)
            acc = emri["thr=0.001"]["metrics"]
            self.assertEqual(acc["sparse_n_response"], 368)
            self.assertEqual(acc["sparse_mm_vs_production"], 1.56e-05)
            self.assertEqual(acc["sparse_vs_data"]["logL"], -1.308)
            self.assertFalse(any(r["days"] == 720.0 for r in ent["emri"]["records"]))
            sob = {(r["days"], r["label"]): r for r in ent["sobbh"]["records"]}
            m720 = sob[(720.0, "src0 mojito")]["metrics"]
            self.assertEqual(m720["band_exit_days"], 415.0)
            self.assertEqual(m720["production"]["data"]["mm"], 2.29e-05)
            gates = {c.name: c.passed for c in ent["sobbh"]["checks"] if c.days == 720.0}
            # SNR-scaled: 2.3e-5 x 12.1^2 = 3.4e-3 <= 0.1
            self.assertTrue(gates["mojito src 0: lookup mm vs data x SNR^2"])
            html = open(out + ".html").read()
            self.assertIn("excluded", html)
            self.assertIn("emri:720", html)


class IngestSafetyTest(unittest.TestCase):
    def test_missing_inputs_leave_the_existing_page_alone(self):
        from lisatools.globalfit.speedmonitor.ingest import ingest_outputs

        with tempfile.TemporaryDirectory() as root:
            s = os.path.join(root, "sobbh.log")
            open(s, "w").write(SOBBH_CONSOLE)
            out = os.path.join(root, "page")
            ingest_outputs(out, dict(sobbh=s))
            before = open(out + ".html").read()
            with self.assertRaises(FileNotFoundError):
                ingest_outputs(out, dict(sobbh=os.path.join(root, "gone.zip")))
            empty = os.path.join(root, "empty.log")
            open(empty, "w").write("nothing to parse\n")
            with self.assertRaises(RuntimeError):
                ingest_outputs(out, dict(sobbh=empty))
            self.assertEqual(open(out + ".html").read(), before)
            self.assertTrue(R.read_records(out))
            self.assertFalse(os.path.exists(out + ".ingest-tmp"))


class DiscoverTest(unittest.TestCase):
    def test_newest_run_per_source_and_manifest(self):
        from lisatools.globalfit.speedmonitor.ingest import apply_manifest, discover_outputs

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for d, name in ((a, "mbh_speed_durations_20261003_0030.zip"),
                            (b, "mbh_speed_durations_20261003_0913.zip"),
                            (a, "sobbh_speed_durations_20261002_2317"),
                            (a, "emri_speed_durations_notes.txt")):
                pth = os.path.join(d, name)
                os.mkdir(pth) if not name.endswith((".zip", ".txt")) else open(pth, "w").close()
            time.sleep(0.01)
            open(os.path.join(b, "mojito.jsonl"), "w").close()       # newer than the run
            out = discover_outputs([a, b])
            self.assertEqual(sorted(out), ["mbh", "sobbh"])           # a .txt is not a run
            # every run of a source, oldest first (a later one overrides; split runs assemble)
            self.assertEqual([os.path.basename(p) for p in out["mbh"]],
                             ["mbh_speed_durations_20261003_0030.zip",
                              "mbh_speed_durations_20261003_0913.zip"])
            self.assertEqual([os.path.basename(p) for p in out["sobbh"]],
                             ["sobbh_speed_durations_20261002_2317", "mojito.jsonl"])
            exc, notes, drops = apply_manifest({
                "mbh_speed_durations_20261003_0913": {"notes": {"mbh": ["post-fix"]}},
                "sobbh_speed_durations_20261002_2317": {"exclude": ["sobbh:720:src3"]},
                "mbh_speed_durations_20261003_0030": {"notes": {"mbh": ["pre-fix"]}}}, out)
            self.assertEqual(exc, {"sobbh_speed_durations_20261002_2317": ["sobbh:720:src3"]})
            self.assertEqual(notes, {"mbh": ["pre-fix", "post-fix"]})


class PageTest(unittest.TestCase):
    def _write(self, d, recs, sources=("emri", "mbh", "sobbh")):
        w = R.RecordWriter(d)
        for r in recs:
            w(r)
        common = C.CommonConfig(sources=sources, preset="laptop")
        R.write_run(d, dict(started="2026-10-02T00:00:00", common=C.config_dict(common),
                            sources={n: C.config_dict(C.resolve_config(get_source(n).Config,
                                                                         {}, "laptop"))
                                     for n in sources},
                            env=dict(backend="cpu", hostname="test", git={"describe": "abc x"})))

    def test_page_renders_every_section_from_records_alone(self):
        from lisatools.globalfit.speedmonitor.page import build_page, evaluate, source_status

        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "run")
            self._write(d, _synthetic_records())
            rng = np.random.default_rng(1)
            ref = np.zeros((3, 32, 64))
            ref[:, 5:9, 10:50] = rng.normal(size=(3, 4, 40))
            R.save_waveform(d, "sobbh", 16.0, "src0", waveform_summary(ref, ref * 1.001, 1e-4, 3600))
            out = build_page(d)
            self.assertEqual(out, d + ".html")
            html = open(out).read()
            for anchor in ('id="overview"', 'id="emri"', 'id="mbh"', 'id="sobbh"', 'id="errors"',
                           'id="environment"', "data:image/png;base64"):
                self.assertIn(anchor, html)
            self.assertNotIn("section failed", html)
            ent = evaluate(d)
            # EMRI: the sparse 2e-4 mismatch to production breaks the 1e-4 gate
            self.assertEqual(source_status(ent["emri"]["records"], ent["emri"]["checks"]), "fail")
            # MBH: every gating check holds (accuracy, fallbacks, outside box, no OOM)
            self.assertEqual(source_status(ent["mbh"]["records"], ent["mbh"]["checks"]), "pass")
            # SOBBH: the synthetic error record wins over passing checks
            self.assertEqual(source_status(ent["sobbh"]["records"], ent["sobbh"]["checks"]),
                             "error")
            self.assertEqual(source_status(ent["sobbh"]["records"], ent["sobbh"]["checks"],
                                           16.0), "pass")

    def test_baseline_comparison_flags_regressions(self):
        from lisatools.globalfit.speedmonitor.page import build_page

        recs = _synthetic_records()
        slow = json.loads(json.dumps(recs))
        for r in slow:
            if r["source"] == "sobbh" and "look_warm_s" in r["metrics"]:
                r["metrics"]["look_warm_s"] *= 2.0
        with tempfile.TemporaryDirectory() as root:
            old, new = os.path.join(root, "old"), os.path.join(root, "new")
            self._write(old, recs)
            self._write(new, slow)
            html = open(build_page(new, baseline=old)).read()
            self.assertIn('id="baseline"', html)
            self.assertIn("regressed", html)
            # a speed regression beyond tolerance is a gating check: 16 d passes without the
            # baseline and fails with it
            from lisatools.globalfit.speedmonitor.page import evaluate, source_status

            alone, vs = evaluate(new)["sobbh"], evaluate(new, baseline=old)["sobbh"]
            self.assertEqual(source_status(alone["records"], alone["checks"], 16.0), "pass")
            self.assertEqual(source_status(vs["records"], vs["checks"], 16.0), "fail")


if __name__ == "__main__":
    unittest.main()
