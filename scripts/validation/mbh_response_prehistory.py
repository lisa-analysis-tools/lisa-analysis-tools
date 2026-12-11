"""Measure the effect of the production response buffer at fixed catalogue parameters.

Keep the production waveform and a dense evaluation of the same polarizations
with an extra zero prehistory. Compare both against the on-the-fly waveform and
the individually filtered L1 source. The validation window is the Run 2 source
window. Only the diagnostic prehistory call changes the production input.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emri_run2_brick import brick_pixels
from mbh_response_parity import comparison
from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_sources import DAY, _file_grid, load_source, orbits
from lisatools.domains import TDSettings
from lisatools.globalfit.stock.l2d.io import DataSection, read_yaml
from lisatools.sources import waveformbase
from lisatools.sources.bbh import waveform
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform


def score(a, b, weight):
    result = comparison(a, b, weight, reference_name="first", candidate_name="second")
    return dict(
        error=result["weighted_error"],
        mismatch=result["mismatch"],
        norms=[result["first_norm"], result["second_norm"]],
        segment_error=result["segment_error"],
    )


def pixels(wf, grid, t, xyz):
    # build_common_grid can use a hint cached by _apply_response for its own times.
    wf._common_grid_hint = None
    h, f0, t0 = wf.transform_to_domain(*wf.build_common_grid(t, xyz))
    np.testing.assert_allclose(f0 * grid.duration, grid.bin_lo, atol=1e-8, rtol=0)
    return grid.place(h, t0)[0]


def run(index, root, cache=None):
    src = load_source(root, "mbh", index)
    preset = load_stft_preset("run2")
    cfg = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")["waveform"]
    assert cfg["class"] == "PhenomTHMTDIWaveform"
    span = (
        min(src.t0, src.t_event - cfg["kwargs"]["Tobs"]) - DAY,
        max(src.t_end, src.t_event) + DAY,
    )
    orbit = orbits(root, span, **preset.orbit_kwargs())
    td = TDSettings(
        round(src.num * src.dt / preset.sampling_dt),
        preset.sampling_dt,
        t0=src.t0,
        force_backend="cpu",
    )
    options = dict(
        cfg["kwargs"],
        waveform_t0=src.ref_epoch,
        data_td_settings=td,
        sampling_frequency=1 / td.dt,
        orbits=orbit,
        force_backend="cpu",
        **preset.waveform_kwargs(),
    )
    a = PhenomTHMTDIWaveform(**options)
    for k in ("buffer_time", "run_async", "order"):
        options.pop(k)
    options["waveform_kwargs"] = dict(
        options["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=12
    )
    b = PhenomTHMTDIOnFlyWaveform(**{**options, "merger_response": "onfly", "response_epoch": None})
    g = preset.checked_grid(a)
    params = tuple(np.array([v]) for v in src.theta)
    ra, dec, tc = params[-3:]
    t, hp, hx, pad = a.wave_gen_batch(*params, **(cfg.get("runtime_kwargs") or {}))
    if pad.item() != 0:
        raise ValueError("Unexpected leading padding for singleton")
    ta, xa = a._apply_response(t, hp, hx, ra, dec, tc, num_pad=pad)
    apix = pixels(a, g, ta, xa)

    # Move the numerical response's leading discard into explicit prehistory.
    # Preserve the data-grid phase and the physical h+/hx samples bit for bit.
    n = round(a.buffer_time / td.dt)
    history = t[:, :1] - np.arange(n, 0, -1) * td.dt
    tz, xz = a._apply_response(
        np.concatenate((history, t), axis=1),
        np.pad(hp, ((0, 0), (n, 0))),
        np.pad(hx, ((0, 0), (n, 0))),
        ra,
        dec,
        tc,
        num_pad=pad,
    )
    zpix = pixels(a, g, tz, xz)
    tb, xb = b.compute_tdi_channels(*params, **(cfg.get("runtime_kwargs") or {}))
    bpix = pixels(b, g, tb, xb)
    # This additional diagnostic only enforces the final output support of A.
    lo = float(ta[0, np.flatnonzero(np.any(xa[0] != 0, axis=0))[0]])
    hi = float(ta[0, -1])
    clipped = pixels(b, g, tb, np.where(((tb >= lo) & (tb <= hi))[:, None], xb, 0))
    data = DataSection.model_validate(read_yaml(RUN2_YAML)["data"])
    w, noise = preset.noise_weights(g, orbit, input_dt=src.dt)
    origin, input_dt, size, _ = _file_grid(src.brick)
    available = min(g.t0 - origin, origin + input_dt * size - src.t_end)
    context_days = min(8, int(np.floor(available / DAY)))
    if context_days < 2:
        raise ValueError("Insufficient filter context to compare two context lengths")
    shorter_days = context_days // 2
    inj = brick_pixels(src, g, data, context_days, left_days=context_days)
    shorter = brick_pixels(src, g, data, shorter_days, left_days=shorter_days)
    if cache:
        np.savez(
            cache / f"response-{index}.npz",
            production=apix,
            zero_history=zpix,
            onfly=bpix,
            injection=inj,
            t0=g.t0,
            dt=g.dt,
            nperseg=g.nperseg,
            bin_lo=g.bin_lo,
        )
    d = dict(
        index=index,
        grid=preset.metadata(g),
        brick=Path(src.brick).name,
        buffer_s=a.buffer_time,
        package_sha256=hashlib.sha256(Path(waveformbase.__file__).read_bytes()).hexdigest(),
        bbh_sha256=hashlib.sha256(Path(waveform.__file__).read_bytes()).hexdigest(),
        noise=noise,
        production=cfg,
        onfly_coarse_scale=b.waveform.coarse_graining_scale_factor,
        filter_context_days=[shorter_days, context_days],
        local_grid_phase_s=round((g.t0 - origin) / input_dt) % round(g.dt / input_dt) * input_dt,
        original_first_label=float(ta[0, 0]),
        production_first_live=lo,
        onfly_first_live=float(tb[0, np.flatnonzero(np.any(xb[0] != 0, axis=0))[0]]),
    )
    for k, v1, v2 in (
        ("onfly_production", bpix, apix),
        ("onfly_padded", bpix, zpix),
        ("clipped_production", clipped, apix),
        ("padded_production", zpix, apix),
        ("production_injection", apix, inj),
        ("onfly_injection", bpix, inj),
        ("padded_injection", zpix, inj),
        ("injection_context", shorter, inj),
    ):
        d[k] = score(v1, v2, w)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=int, choices=range(20))
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    record = run(opt.index, opt.mojito, opt.cache_dir)
    with opt.out.open("x") as stream:
        print(json.dumps(record, allow_nan=False), file=stream)
