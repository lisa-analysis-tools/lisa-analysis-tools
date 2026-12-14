"""Repeat the four held-out proposals of one source (row 19 by default) on the public fixed local
response clock."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import heldout as sweep

# Fixed public response clocks verified independently by the output catalogue
# (`../mbhb_output_results/catalogue/row-NN.jsonl`, field `local_origin_s`).
VERIFIED_EPOCHS = {17: 148348800.0, 19: 132796800.0}


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(ordinary_path, emit, row=19):
    from mbh_response_parity import evaluate
    from mbh_stft_preset import load_stft_preset
    from lisatools.response import local_clock
    from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform

    saved = read_records(ordinary_path)
    setup, done = saved[0], saved[-1]
    if (
        setup["row"] != row
        or done["kind"] != "complete"
        or done["row"] != row
        or setup["seed"] != sweep.SEED
        or setup["draws_per_scale"] != 2
        or setup["settings"].get("response_epoch") is not None
        or setup["settings"]["merger_response"] != "production"
        or setup["correction_backend"] != "native"
    ):
        raise ValueError(f"Expected the completed ordinary-clock row {row} native survey")
    baseline = {
        (r["policy"], r["scale"], r["label"]): r for r in saved if r["kind"] == "correction"
    }
    ordinary_hash = next(
        r["pixel_sha256"] for r in saved if r["kind"] == "oracle" and not r["scale"]
    )
    if len(baseline) != 15 or ordinary_hash != setup["reference_sha256"]:
        raise ValueError("Incomplete ordinary survey or inconsistent ordinary reference")

    def configure(ordinary, src, core, inner, archive, settings):
        if (
            ordinary.response_epoch is not None
            or json.loads(json.dumps(settings["noise"])) != setup["settings"]["noise"]
        ):
            raise ValueError("Ordinary clock or inverse covariance differs from the original survey")
        expected = [("reference", 0, setup["reference_params"])]
        expected.extend((r["label"], r["scale"], r["theta"]) for r in setup["heldout"])
        if [(k, s, list(t)) for k, s, t in core] != expected:
            raise ValueError("Held-out parameters differ from the ordinary survey")
        snapshot = next(r for r in archive if r["kind"] == "comparison" and r["scale"] == 0)
        if archive[0]["reference_epoch_s"] != ordinary.waveform_t0:
            raise ValueError("Unexpected physical waveform epoch")
        epoch = float(np.rint((ordinary.waveform_t0 + src.theta[-1]) / 86400) * 86400)
        if epoch != VERIFIED_EPOCHS[row]:
            raise ValueError(f"Row {row} disagrees with the verified fixed public response clock")
        options = dict(ordinary.kwargs, response_epoch=epoch)
        options["waveform_kwargs"] = {
            **options["waveform_kwargs"],
            "coarse_graining_scale_factor": ordinary.waveform.coarse_graining_scale_factor,
        }
        local = type(ordinary)(**options)
        independent = type(ordinary)(**options)
        if any(
            wf.response_epoch != epoch
            or wf.merger_response != "production"
            or wf.merger_backend != "array"
            or wf.node_grid is not None
            for wf in (local, independent)
        ):
            raise ValueError(
                "Local fallback must use full native knots and the bounded array merger"
            )
        preset = load_stft_preset("run2")
        grid = preset.checked_grid(ordinary)
        production = PhenomTHMTDIWaveform(
            **archive[0]["production"]["kwargs"],
            **preset.waveform_kwargs(),
            waveform_t0=src.ref_epoch,
            data_td_settings=ordinary.domain_settings,
            sampling_frequency=1 / ordinary.dt,
            orbits=ordinary.orbits,
            force_backend="cpu",
        )
        raw, raw_info = evaluate(production, src.theta, {}, grid)
        frozen, frozen_info = evaluate(ordinary, src.theta, {}, grid)
        reconstructed, local_info = evaluate(independent, src.theta, {}, grid)
        if raw_info["pixel_sha256"] != snapshot["production_sha256"]:
            raise ValueError("Raw pyResponse reference differs from its production archive")
        if (
            frozen_info["pixel_sha256"] != ordinary_hash
            or ordinary_hash != snapshot["candidate_sha256"]
        ):
            raise ValueError(
                "Ordinary bounded reference differs from its frozen survey and archive"
            )
        return local, dict(
            fixed_epoch_s=epoch,
            epoch_from="round_to_nearest_day(waveform_t0 + reference_merger_time)",
            correction_grids=["full", "stride2", "keep7of8"],
            ordinary_survey_sha256=sweep.source_digest(ordinary_path),
            clock_driver_sha256=sweep.source_digest(Path(__file__)),
            local_clock_module_sha256=sweep.source_digest(Path(local_clock.__file__)),
            raw_production_reference_sha256=raw_info["pixel_sha256"],
            frozen_ordinary_reference_sha256=frozen_info["pixel_sha256"],
            independent_local_reference_sha256=local_info["pixel_sha256"],
            raw_vs_ordinary_reference=sweep.norm(inner, frozen - raw),
            raw_vs_local_reference=sweep.norm(inner, reconstructed - raw),
            local_vs_ordinary_reference=sweep.norm(inner, reconstructed - frozen),
        )

    def compare(record):
        if record["kind"] == "correction":
            old = baseline[record["policy"], record["scale"], record["label"]]
            record.update(
                ordinary_weighted_error=old["weighted_error"],
                ordinary_accepted=old["accepted"],
                ordinary_selected_knots=old["selected_knots"],
                ordinary_over_budget=old["over_budget"],
            )
        emit(record)

    args = SimpleNamespace(
        backend="cpu",
        correction_backend="native",
        merger_response="production",
        stage="production",
        stft_preset="run2",
        index=row,
        draws=2,
        paired_jax=False,
        mojito=os.environ["MOJITO_DATA_PATH"],
    )
    sweep.run(args, compare, waveform_control=configure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--row", type=int, default=19, choices=sorted(VERIFIED_EPOCHS))
    p.add_argument(
        "--ordinary", type=Path, required=True, help="Completed ordinary receipt of that row"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with args.out.open("x") as stream:

        def emit(row):
            print(
                json.dumps(row, default=sweep.H.json_scalar, allow_nan=False),
                file=stream,
                flush=True,
            )

        run(args.ordinary, emit, args.row)
