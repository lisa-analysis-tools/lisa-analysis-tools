"""Exercise the timing harness with tiny arrays; no Phentax, orbit tables or CUDA."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import mbh_knot_timing as timing

sys.path.pop(0)


def test_timer_brackets_each_call_and_counts_only_measured_routes(monkeypatch):
    events = []
    adapter = SimpleNamespace()

    def call(p):
        events.append("call")
        adapter.last_heterodyned = p > 0
        return object()

    def sync(result=None):
        events.append("pre" if result is None else "ready")

    def clock():
        events.append("clock")
        return len(events)

    monkeypatch.setattr(timing, "perf_counter", clock)
    _, warmup, repeat, counts = timing.measure(call, [np.arange(4)], sync, 1, 2, adapter)
    assert events == ["pre", "clock", "call", "ready", "clock"] * 3
    assert warmup == [3] and repeat == [3, 3] and counts == [1, 1]


def test_reused_numpy_output_cannot_overwrite_measured_batch():
    fields = np.empty((1, 1)), np.empty(1), np.empty(1)
    calls = iter([1.0, 3.0])  # measured waveform, then independent singleton

    def full(p):
        value = next(calls)
        for field in fields:
            field.fill(value)
        return fields

    records, gold = [], {}
    result = timing.benchmark_method(
        "full_fallback",
        full,
        None,
        np.ones((1, 1)),
        np,
        lambda *_: None,
        SimpleNamespace(batches=[1], warmup=0, repeat=1),
        np.vdot,
        gold,
        {},
        records.append,
    )
    assert not result
    assert records[-1]["bitwise_row_parity"] == [False]
    assert records[-1]["err_vs_full"] == [2.0]
    for cached, original in zip(gold[0][0], fields, strict=True):
        assert not np.shares_memory(cached, original)
        np.testing.assert_array_equal(cached, original)


def test_production_timing_compares_with_independent_fallback_without_changing_oracle():
    trials = np.array([[1.0], [3.0]])
    args = SimpleNamespace(batches=[2], warmup=0, repeat=1)
    gold, medians, records = {}, {}, []

    def fallback(p):
        return p[:, None], np.zeros_like(p), np.ones_like(p)

    def production(p):
        pixels, f, t = fallback(p)
        return pixels + 0.125, f, t

    for name, call in (("full_fallback", fallback), ("pyresponse", production)):
        check = timing.benchmark_method(
            name, call, None, trials, np, lambda *_: None, args, np.vdot, gold, medians, records.append
        )
        assert check.bitwise_row_parity and check.accepted_rows == 0
    assert records[-1]["err_vs_full"] == [0.125, 0.125]
    assert records[-1]["within_budget"] == [None, None]
    assert records[-1]["fallback_pixels_equal"] == [None, None]
    assert records[-2]["reasons"] == ["pyresponse", "pyresponse"]
    assert medians[2, (0, 1)] == records[0]["median_s"]


@pytest.mark.parametrize("reverse_change", ["route", "pixels"])
def test_independent_full_labels_fallback_pixels_and_reversed_batch(reverse_change):
    trials = np.arange(1.0, 5.0)[:, None]
    args = SimpleNamespace(batches=[4], warmup=0, repeat=1)
    gold, costs, records = {}, {}, []
    adapter = SimpleNamespace()

    def full(p):
        return (p - 1)[:, None], np.ones_like(p), np.zeros_like(p)

    def candidate(p):
        pixels, freq, starts = full(p)
        adapter.last_heterodyned = p != 1
        if len(p) > 1 and p[0] == 4:
            if reverse_change == "route":
                adapter.last_heterodyned[0] = False
            else:
                pixels[0] += 1
        adapter.last_reason = np.where(adapter.last_heterodyned, "heterodyned", "span")
        pixels[p == 1] = -0.0  # consistently incorrect fallback, zero weighted error
        freq[p == 2] += 1
        starts[p == 3] = -0.0
        return pixels, freq, starts

    for name, call, owner in [("full_fallback", full, None), ("native", candidate, adapter)]:
        timing.benchmark_method(
            name,
            call,
            owner,
            trials,
            np,
            lambda *_: None,
            args,
            np.vdot,
            gold,
            costs,
            records.append,
        )
    row = records[-1]
    assert row["bitwise_row_parity"] == [False] * 4
    assert row["singleton_parity"] == [True] * 4
    assert row["full_labels_equal"] == [True, False, False, True]
    assert row["fallback_pixels_equal"] == [False, None, None, None]
    assert row["reversed_batch_parity"] == [True, True, True, False]
    assert row["err_vs_full"] == [0.0] * 4
    assert row["accepted_over_budget"] == 0


def test_requested_batch_without_b1_checks_every_field_and_the_measured_route():
    args = SimpleNamespace(batches=[4], warmup=1, repeat=2)
    # Three distinct singleton controls for four rows. Include a repeated rejected row.
    trials = np.arange(3.0)[:, None]
    gold, costs, records = {}, {}, []

    def full(p):
        return p[:, None].astype(complex), np.ones_like(p), np.zeros_like(p)

    def run(name, call, adapter):
        return timing.benchmark_method(
            name,
            call,
            adapter,
            trials,
            np,
            lambda *_: None,
            args,
            lambda a, b: 4 * np.vdot(a, b).real,
            gold,
            costs,
            records.append,
        )

    assert run("full_fallback", full, None) == (True, 0, 0)
    assert set(gold) == {0, 1, 2}
    assert records[-1]["mismatch_vs_full"] == [None, 0.0, 0.0, None]
    adapter = SimpleNamespace()

    def candidate(p):
        pixels, freq, starts = full(p)
        adapter.last_heterodyned = p != 0
        adapter.last_reason = np.where(adapter.last_heterodyned, "heterodyned", "span")
        pixels[adapter.last_heterodyned] += 0.125
        pixels[p == 1] += 1.125e-12j  # 1e-12 phase shift, below direct overlap resolution
        pixels[p == 2] = 0.0
        if len(p) > 1:
            starts[p == 2] = -0.0  # equal numerically, a parity failure in an extra field
        return pixels, freq, starts

    assert run("stride", candidate, adapter) == (False, 2, 2)
    stamp, validation = records[-2:]
    assert stamp["trial_ids"] == [0, 1, 2, 0]
    assert stamp["fallback_counts"] == [2, 2] and stamp["fallback_fraction"] == 0.5
    assert stamp["reasons"] == ["span", "heterodyned", "heterodyned", "span"]
    assert validation["bitwise_row_parity"] == [True, True, False, True]
    assert validation["err_vs_full"] == [0, 0.25, 4.0, 0]
    assert validation["mismatch_vs_full"] == [
        None,
        pytest.approx(5e-25, rel=1e-12, abs=0),
        None,
        None,
    ]
    assert validation["accepted_over_budget"] == 2


@pytest.mark.parametrize("backend", [None, "cuda12x"])
def test_template_td_and_waveform_backend(monkeypatch, backend):
    src = SimpleNamespace(kind="mbh", dt=2.5, num=24, t0=123, ref_epoch=100)
    expected = backend or "cpu"
    orbit = object()
    monkeypatch.setitem(
        sys.modules,
        "lisatools.domains",
        SimpleNamespace(TDSettings=lambda n, dt, **kw: SimpleNamespace(n=n, dt=dt, **kw)),
    )
    monkeypatch.setitem(
        sys.modules,
        "lisatools.sources.bbh.waveform",
        SimpleNamespace(PhenomTHMTDIOnFlyWaveform=SimpleNamespace),
    )
    options = {} if backend is None else {"force_backend": backend}
    wf = timing.H.ms.mbh_waveform(src, orbit, start_freq=2e-4, sampling_dt=5, **options)
    assert wf.orbits is orbit and wf.data_td_settings.n == 12
    assert wf.force_backend == wf.data_td_settings.force_backend == expected


@pytest.mark.parametrize("binding, backend, label", [
    (None, "auto", "numpy array"), (abs, "native", "builtins.abs"),
    (abs, "array", "numpy array"), (abs, "jax", "jax"),
])
def test_cli_near_native_grid_and_complete_jsonl(monkeypatch, tmp_path, binding, backend, label):
    import json

    from lisatools.reftemplate import NativeKnotGrid

    factories = []
    waveform = SimpleNamespace(backend=SimpleNamespace(mbh_hermite_project=binding))

    class Template:
        def __init__(self, wf, **options):
            assert wf is waveform
            factories.append(options)

        def set_reference(self, *theta):
            assert theta == timing.H.h.MBH_THETA

        def fallback(self, *params):
            return params[-1][:, None], np.zeros_like(params[0]), np.ones_like(params[0])

        def __call__(self, *params):
            self.last_heterodyned = np.ones_like(params[0], dtype=bool)
            self.last_reason = np.full(len(params[0]), "heterodyned")
            pixels, freq, starts = self.fallback(*params)
            return pixels + 0.25, freq, starts

    monkeypatch.setitem(
        sys.modules,
        "lisatools.sources.bbh.reftemplate",
        SimpleNamespace(mbh_heterodyned_template=Template),
    )
    monkeypatch.setattr(timing, "runtime", lambda _: (np, lambda *_: None, {}))
    monkeypatch.setattr(
        timing.H.ms, "load_source", lambda *_: SimpleNamespace(theta=timing.H.h.MBH_THETA)
    )
    monkeypatch.setattr(timing, "prepare", lambda *_: (waveform, np.vdot, {}))
    path = tmp_path / "timing.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "timing",
            "--mojito",
            ".",
            "--stage",
            "S4",
            "--index",
            "19",
            "--stride",
            "8",
            "--keep",
            "7",
            "--correction-backend",
            backend,
            "--out",
            str(path),
        ],
    )
    if binding is None:
        timing.main()
    else:
        sys.argv.append("--require-budget")
        with pytest.raises(SystemExit, match="Weighted error budget exceeded"):
            timing.main()
    assert factories == [
        dict(method="sparse"),
        dict(correction_backend=backend, method="sparse"),
        dict(correction_backend=backend, method="native_hermite",
             response_grid=NativeKnotGrid(8, 3600, keep=7)),
        dict(correction_backend=backend, method="native_hermite"),
    ]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    setup = records[0]
    assert (setup["case"], setup["stride"], setup["keep"], setup["edge_seconds"]) == (
        "S4_mbh19",
        8,
        7,
        3600,
    )
    stamps = [r for r in records if r["kind"] == "timing"]
    assert {(r["method"], r["batch_size"]) for r in stamps} == {
        (m, b) for m in ("full_fallback", *timing.METHODS) for b in (1, 4, 8, 16)
    }
    assert all(len(r["repeat_s"]) == 3 and len(r["warmup_s"]) == 1 for r in stamps)
    assert [
        r["hermite_projection"]
        for r in records
        if r.get("method") in ("stride", "native") and r["kind"] == "method_setup"
    ] == [label, label]
    assert records[-1]["kind"] == "complete" and records[-1]["bitwise_row_parity"]
    assert records[-1]["within_budget"] is False
    assert records[-1]["accepted_rows"] == records[-1]["accepted_over_budget"] > 0


@pytest.mark.parametrize("options", [
    ["--stage", "S2", "--methods", "native"],
    ["--stage", "production", "--methods", "sparse"],
])
def test_unsupported_merger_timing_rejected_before_backend_setup(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["timing", "--index", "0", "--mojito", ".",
                                     "--merger-response", "production", *options])
    monkeypatch.setattr(timing, "runtime", lambda _: pytest.fail("backend setup attempted"))
    with pytest.raises(SystemExit) as exc:
        timing.main()
    assert exc.value.code == 2
