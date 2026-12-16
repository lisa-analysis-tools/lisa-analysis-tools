"""Public production-clock waveform and native Hermite against the independent bounded replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mbhb_bounded_proposals import (
    PhenomTHMTDIWaveform,
    archived_steps,
    bounded_projection,
    prepare,
    replace_samples,
    select,
    selected_trials,
    spectra,
)
from mbh_response_parity import evaluate, comparison
from lisatools.sources.bbh import merger_response, native_heterodyne, reftemplate, waveform
from lisatools.sources import waveformbase


def run(index, record, emit):
    src, production, original, grid, weights, runtime, setup, _ = prepare(
        record, index, production_buffer=True
    )
    settings = original.kwargs
    settings["waveform_kwargs"]["coarse_graining_scale_factor"] = setup["onfly_scale"]
    public = type(original)(**{**settings, "merger_response": "production"})
    assert (
        public.waveform.coarse_graining_scale_factor
        == original.waveform.coarse_graining_scale_factor
    )
    receiver = PhenomTHMTDIWaveform(
        **setup["production"]["kwargs"],
        waveform_t0=src.ref_epoch,
        data_td_settings=production.domain_settings,
        sampling_frequency=1 / grid.dt,
        orbits=production.orbits,
        force_backend="cpu",
    )
    template = reftemplate.mbh_heterodyned_template(
        public, method="native_hermite", correction_backend="native"
    )
    table, steps = archived_steps(f"S2_mbh{index}")
    params = [
        src.theta,
        *(theta for _, _, theta in selected_trials(src.theta, steps, ["random 0"], [1, 10])),
    ]
    assert len(params) == 3
    modules = (waveformbase, waveform, merger_response, reftemplate, native_heterodyne)
    emit(
        dict(
            setup,
            step_table=table,
            directions="S2 random 0, scales 1 and 10",
            source_sha256={
                m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
            },
            driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    )
    template.set_reference(*(np.asarray([v]) for v in params[0]), **runtime)

    def norm(a, b):
        return comparison(a, b, weights)["weighted_error"]

    outputs, corrections = [], []
    for scale, values in zip((0, 1, 10), params):
        theta = tuple(np.asarray([v]) for v in values)
        # Reconstruct the frozen research control independently from the new public path.
        modes = original.get_amp_phase(*theta, **runtime)
        proj = bounded_projection(original, receiver, theta, modes, grid, runtime)
        with patch.object(original, "get_amp_phase", return_value=modes):
            bt, bx = original.compute_tdi_channels(*theta, **runtime)
        b = spectra(grid, bt, bx)
        expected = replace_samples(
            grid, b, proj, bt, bx, proj.blend(select(bt, bx, proj.labels), proj.xyz, 256)
        )
        p, _ = evaluate(production, values, runtime, grid)
        h, _ = evaluate(public, values, runtime, grid)
        result = template(*theta, **runtime)
        fallback = template.fallback(*theta, **runtime)
        corr = result[0][0]
        if scale == 0:
            p0, h0, c0 = p, h, corr
        native_score = comparison(corr, h, weights)
        touched = np.unique(proj.indices // grid.nperseg)
        if scale == 0:
            reference_days = touched
        touched = np.union1d(touched, reference_days)
        errors = dict(
            touched_segment_error=float(
                np.linalg.norm(np.asarray(native_score["segment_error"])[touched])
            ),
            public_vs_replay=norm(h, expected),
            public_vs_production=norm(h, p),
            hermite_vs_public=native_score["weighted_error"],
            hermite_vs_production=norm(corr, p),
            public_change_error=norm(h - h0, p - p0),
            hermite_change_error=norm(corr - c0, p - p0),
        )
        assert np.isfinite(list(errors.values())).all()
        same = np.array_equal(fallback[0][0], h)
        ident = np.array_equal(corr, h) if scale == 0 else None
        emit(
            dict(
                kind="proposal",
                scale=scale,
                params=dict(zip(src.names, values)),
                **errors,
                fallback_matches=same,
                reference_identity=ident,
                route=template.last_reason.tolist(),
                pixel_max_vs_replay=float(np.abs(h - expected).max()),
            )
        )
        if (
            errors["public_vs_replay"] > 1e-6
            or errors["touched_segment_error"] > 1e-6
            or errors["hermite_vs_public"] > 0.1
            or not same
            or ident is False
            or not template.last_heterodyned.all()
        ):
            raise ValueError(
                f"Public waveform, reference, fallback or native route failed at scale {scale}"
            )
        outputs.append(h)
        corrections.append(result)
    order = [2, 0, 1, 2]
    columns = tuple(np.array([params[i][j] for i in order]) for j in range(len(src.theta)))
    raw, freq, starts = public(*columns, **runtime)
    batch = grid.place(raw, starts)
    heterogeneous = template(*columns, **runtime)
    dense_equal = np.array_equal(batch, np.stack([outputs[i] for i in order]))
    fields_equal = [
        np.array_equal(field, np.concatenate([corrections[i][j] for i in order]))
        for j, field in enumerate(heterogeneous)
    ]
    emit(
        dict(
            kind="batch",
            order=order,
            public_placed_singletons=dense_equal,
            native_fields_equal=fields_equal,
            route=template.last_reason.tolist(),
        )
    )
    if not dense_equal or not all(fields_equal):
        raise ValueError("Reordered public or native batch differs from singletons")
    emit(dict(kind="complete", index=index))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=int, choices=(2, 3))
    p.add_argument("--direct-record", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    with a.out.open("x") as stream:
        run(
            a.index,
            a.direct_record,
            lambda row: print(json.dumps(row, allow_nan=False), file=stream, flush=True),
        )
