"""Runner controls with injected generators and no catalogue or waveform allocation."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mbh import direct_stft_run2 as run
from lisatools.reftemplate.grid import SegmentGrid


def test_metrics_obey_xyz_norm_and_report_dead_segment_leakage():
    ref = np.zeros((3, 2, 4), dtype=complex)
    ref[0, 0, 0] = 2j
    w = np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 2, 4))
    got = run.compare(2 * ref, ref, w)
    assert got["err_vs_ref"] == np.sqrt(8)
    assert got["mismatch"] == 0
    assert got["segment_l2"] == [1, None]
    assert got["empty_segments_exact"]
    h = ref.copy()
    h[2, 1, 0] = 1e-10
    assert not run.compare(h, ref, w)["empty_segments_exact"]
    assert run.compare(0 * ref, ref, w)["mismatch"] is None


@pytest.mark.parametrize("bad_jax", [False, True])
def test_control_runner_compares_both_oracles_and_keeps_complete_timings(monkeypatch, bad_jax):
    import lisatools.sources.bbh.direct_stft as adapter_module

    grid = SegmentGrid(1e8, 5, np.array([0]), 8, np.ones(8), 1, 4)
    h = np.ones((1, 3, 1, 4), dtype=complex)

    class Wave:
        xp = np

        def __init__(self, scale):
            self.scale = scale

        def __call__(self, *params, **kwargs):
            return self.scale * h, np.array([1 / 40]), np.array([grid.t0])

    class Adapter(Wave):

        def __init__(self, wf, tol=1e-4, max_depth=None, max_pairs=None, family_backend="array"):
            # Offset two candidates in opposite directions within tol of dense.
            # When bad_jax=True only their direct-to-direct comparison fails.
            shift = 0.75 * tol if family_backend == "array" else 0
            if family_backend == "jax" and bad_jax:
                shift = -0.75 * tol
            super().__init__(wf.scale + shift)
            self.grid = grid

        def tracks(self, *args, **kwargs):
            return SimpleNamespace(xp=np)

    def dense(tracks, grid, *, family_backend, stats=None, **kwargs):
        assert family_backend == "array"
        if stats is not None:
            stats.update(evaluations=100, rfft_points=24)
        return h

    seen = []

    def direct(tracks, grid, tol, max_depth, *, family_backend, stats=None, **kwargs):
        seen.append((max_depth, tol, family_backend, stats is not None))
        if stats is not None:
            stats.update(
                evaluations=20,
                rfft_points=0,
                fft_points={4: 12},
                dropped_pairs=(np.array([], int), np.array([], int)),
            )
        return h

    monkeypatch.setattr(
        run,
        "load_stft_preset",
        lambda _: SimpleNamespace(checked_grid=lambda wf: grid, metadata=lambda g: {"t0": g.t0}),
    )
    src = SimpleNamespace(
        ref_epoch=97729089.327664,
        t0=grid.t0,
        t_event=grid.t0 + 100,
        t_end=grid.t0 + 40,
        dt=2.5,
        theta=(5.0,),
        names=("m1",),
    )
    monkeypatch.setattr(run, "load_source", lambda *_: src)
    monkeypatch.setattr(run, "orbits", lambda *a, **k: object())
    monkeypatch.setattr(run, "generators", lambda *_: (Wave(2), Wave(1)))
    monkeypatch.setattr(
        run,
        "run2_noise_weights",
        lambda *a, **k: (np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 1, 4)), {}),
    )
    monkeypatch.setattr(run, "dense_stft", dense)
    monkeypatch.setattr(run, "direct_stft", direct)
    monkeypatch.setattr(adapter_module, "MBHDirectSTFT", Adapter)
    args = SimpleNamespace(
        onfly_buffer="historical",
        integration_cache=None,
        depths=[0, 1, "full"],
        tols=[1e-4, 1e-5],
        scale=12,
        repeat=2,
        backend="cpu",
        mojito_root=None,
        max_pairs=512,
        family_backend=["array", "native", "jax"],
    )
    records = []
    assert run.run_row(15, args, np, lambda _: None, records.append) == (not bad_jax)
    json.dumps(records, allow_nan=False)
    assert len(records) == 20
    assert records[1]["dense_family_backend"] == "array"
    for row in records[2:]:
        assert row["direct_vs"]["pyresponse"]["err_vs_ref"] > 0
        backend = row["family_backend"]
        assert row["dense_family_backend"] == "array"
        assert all((row["depth"], row["tol"], backend, stats) in seen for stats in (True, False))
        assert row["core_vs_dense"]["err_vs_ref"] == 0
        assert row["within_tol"] == (backend != "jax" or not bad_jax)
        if backend == "array":
            assert row["vs_array_direct"] is None
        else:
            assert row["vs_array_direct"]["core"]["err_vs_ref"] == 0
            expected = (1.5 if backend == "jax" and bad_jax else 0.75) * row["tol"]
            assert row["vs_array_direct"]["adapter"]["worst_segment_l2"] == pytest.approx(
                expected / (1 + 0.75 * row["tol"])
            )
        assert row["evaluation_fraction"] == 0.2 and row["fft_fraction"] == 1
        assert len(row["seconds"]["repeats"]) == len(row["core_seconds"]["repeats"]) == 2


def test_integration_cache_compares_pixels_and_checks_provenance(tmp_path):
    grid = SegmentGrid(100, 5, np.array([0]), 8, np.ones(8), 1, 4)
    prod = np.ones((3, 1, 4), dtype=complex)
    weights = np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 1, 4))
    refs = dict(pyresponse=prod, onfly=2 * prod, same_tracks_dense=2.1 * prod)
    cache = tmp_path / "response-7.npz"
    np.savez(
        cache,
        row=7,
        t0=100,
        dt=5,
        nperseg=8,
        bin_lo=1,
        production=prod,
        onfly=2 * prod,
        weights=weights,
        integration_head="integration",
        direct_record_sha256="catalogue",
    )
    digest = run.hashlib.sha256(prod).hexdigest()
    got = run.integration_control(cache, 7, grid, refs, weights, digest)
    assert got["onfly_vs_integration"]["err_vs_ref"] == 0
    assert got["dense_vs_integration"]["err_vs_ref"] == pytest.approx(np.sqrt(24) * 0.1)
    with pytest.raises(ValueError, match="different row"):
        run.integration_control(cache, 18, grid, refs, weights, digest)
    with pytest.raises(ValueError, match="different production"):
        run.integration_control(cache, 7, grid, refs, weights, "different")
    with pytest.raises(ValueError, match="different noise"):
        run.integration_control(cache, 7, grid, refs, 2 * weights, digest)


def test_rejects_bad_direct_labels():
    grid = SegmentGrid(1e8, 5, np.array([0]), 8, np.ones(8), 1, 4)
    with pytest.raises(ValueError, match="segment label"):
        run.place(
            (np.zeros((1, 3, 1, 4), dtype=complex), np.array([1 / 40]), np.array([grid.t0 + 40])),
            grid,
            np,
            whole_grid=True,
        )


def test_run2_block_builds_real_td_settings_and_preserves_physical_parameters(monkeypatch):
    from lisatools.sources.bbh import waveform

    block = run.read_yaml(run.RUN2_YAML.parent / "blocks" / "mbh.yaml")
    src = SimpleNamespace(t0=1e8, dt=2.5, num=34560, ref_epoch=97729089.327664)
    orbit = object()
    monkeypatch.setattr(waveform, "PhenomTHMTDIWaveform", lambda **kw: kw)
    monkeypatch.setattr(waveform, "PhenomTHMTDIOnFlyWaveform", lambda **kw: kw)
    full, onfly = run.generators(src, orbit, run.load_stft_preset(), block, "cpu", 12)
    for model in (full, onfly):
        assert model["orbits"] is orbit and model["force_backend"] == "cpu"
        assert model["data_td_settings"].N == 17280 and model["sampling_frequency"] == 0.2
        assert model["waveform_t0"] == src.ref_epoch
        assert model["tukey_alpha"] == 10000 / 86400
        assert model["start_freq"] == 5e-5 and model["Tobs"] == 5259692
    assert full["waveform_kwargs"]["coarse_grain"] is False
    assert onfly["waveform_kwargs"]["coarse_graining_scale_factor"] == 12
    assert full["order"] == 20 and "order" not in onfly
    assert "buffer_time" not in onfly
    _, configured = run.generators(
        src, orbit, run.load_stft_preset(), block, "cpu", 12, "production"
    )
    assert onfly["merger_response"] == "onfly" and onfly["response_epoch"] is None
    assert configured["merger_response"] == "onfly" and configured["response_epoch"] is None
    assert configured["buffer_time"] == full["buffer_time"]
    _, new = run.generators(src, orbit, run.load_stft_preset(), block, "cpu", 12, "defaults")
    assert new["buffer_time"] == full["buffer_time"]
    assert "merger_response" not in new and "response_epoch" not in new
    with pytest.raises(ValueError, match="onfly_buffer"):
        run.generators(src, orbit, run.load_stft_preset(), block, "cpu", 12, "typo")


@pytest.mark.parametrize(
    "buffer, cache, refused",
    [
        ("defaults", True, True),
        ("defaults", False, False),
        ("production", True, False),
        ("historical", True, False),
    ],
)
def test_defaults_buffer_is_refused_with_the_integration_cache(
    monkeypatch, capsys, tmp_path, buffer, cache, refused
):
    # --repeat 0 stops an accepted combination at the next argument check, before any backend,
    # catalogue or waveform is touched.
    argv = ["direct_stft_run2.py", "--onfly-buffer", buffer, "--repeat", "0"]
    argv += ["--out", str(tmp_path / "out.jsonl")]
    if cache:
        argv += ["--integration-cache", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code == 2
    stderr = capsys.readouterr().err
    message = stderr[stderr.index(": error: ") :]  # without the usage lines, which name every flag
    if refused:
        assert "--onfly-buffer defaults" in message and "--integration-cache" in message
        assert "invalid repeat" not in message
    else:
        assert "invalid repeat" in message and "--integration-cache" not in message
    assert not (tmp_path / "out.jsonl").exists()


def test_refuses_real_pixels_and_missing_array_labels():
    grid = SegmentGrid(1e8, 5, np.array([0]), 8, np.ones(8), 1, 4)
    h = np.zeros((1, 3, 1, 4))
    with pytest.raises(ValueError, match="complex XYZ"):
        run.place((h, np.array([1 / 40]), np.array([grid.t0])), grid, np)
    with pytest.raises(ValueError, match="array backend"):
        run.place((h.astype(complex), [1 / 40], np.array([grid.t0])), grid, np)


def test_numpy_scalar_start_override_reaches_both_phenom_solvers():
    pytest.importorskip("bbhx.waveformbuild")
    pytest.importorskip("jax")
    from lisatools.jax.jaxbase import JaxBase
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    class SolverCalled(Exception):
        pass

    durations = []

    def observe(*params, t_min, T, **kwargs):
        assert np.asarray(t_min) == np.float32(-1000)
        durations.append(T)
        raise SolverCalled

    wf = SimpleNamespace(
        xp=np,
        buffer_time=15000.0,
        dt=5.0,
        phentax_delta_t=0.1,
        waveform=SimpleNamespace(T=100.0, compute_strain_components_amp_phase=observe),
        _uniform_clock=SimpleNamespace(initial_processing=observe),
        get_reference_quantities=lambda *args, **kwargs: {},
        _to_jax=JaxBase()._to_jax,
    )
    theta = (1.0,) * 8
    runtime = dict(t_min=np.float32(-1000), T=80.0)
    with pytest.raises(SolverCalled):
        PhenomTHMTDIOnFlyWaveform._production_support(wf, theta, np.array([0.0]), 1, **runtime)
    with pytest.raises(SolverCalled):
        PhenomTHMTDIOnFlyWaveform.get_amp_phase(wf, *theta, merger_time=np.array([0.0]), **runtime)
    assert durations == [5.0, 80.0]
