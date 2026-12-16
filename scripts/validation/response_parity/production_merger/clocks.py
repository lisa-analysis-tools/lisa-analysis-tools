"""Compare the clocks actually presented to the projection kernel on two revisions.

Use the final detached source on PYTHONPATH. Import the original control-flow
implementations from the detached physical-survey checkout. The expensive XYZ
and strain values are replaced by zeros: they do not participate in the time
calculations. Only source clocks, orbit delay and detector labels are at issue.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VALIDATION))
from correction_backend_results.mbhb19_response_baseline import prepare
from mbh_native_hermite import archived_steps, selected_trials
from mbh_stft_preset import load_stft_preset
from lisatools.sources import waveformbase
from lisatools.sources.bbh import merger_response


def previous(root, module):
    name = module.__name__
    path = root / "src" / (name.replace(".", "/") + ".py")
    alias = name.rsplit(".", 1)[0] + "._physical_survey_" + name.rsplit(".", 1)[1]
    spec = importlib.util.spec_from_file_location(alias, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[alias] = result
    spec.loader.exec_module(result)
    return result


def clocks(module, apply, wf, args, runtime, *, revised):
    row, = module.source_rows(wf, args, runtime) if revised else module.source_rows(args, runtime)
    theta, kw = row
    support, limits = wf._production_support(theta[:8], theta[-1], 1, **kw, with_clock=True)
    receiver = wf._merger_receiver
    out = dict(theta_sha256=sha256(np.array(theta, dtype="<f8").tobytes()).hexdigest(),
               runtime={k: np.asarray(v).tolist() for k, v in kw.items()}, support=support[0].tolist())

    def zeros(_wf, _theta, _modes, _delay, times):
        out.update(input_count=times.size, input_sha256=sha256(times.tobytes()).hexdigest())
        return (np.zeros((1, times.size)),) * 2

    def projections(_strain, *, t0, t0_shift_to_data, **ignored):
        out.update(t0=float(t0.item()), shift=float(t0_shift_to_data.item()))
        return None

    def capture(*args, **kwargs):
        times, xyz = apply(receiver, *args, **kwargs)
        out.update(labels=times.size, clock_sha256=sha256(times.tobytes()).hexdigest())
        return times, xyz

    dummy = SimpleNamespace(x=np.array([[0., 0.]]))
    with (patch.object(module, "_polarizations", zeros),
          patch.object(receiver, "_apply_response", capture),
          patch.object(receiver.response, "get_projections", projections),
          patch.object(receiver.response, "get_tdi_delays", side_effect=lambda **kw: np.zeros((3, receiver.response.num_pts)))):
        try:
            merger = module.project_merger(wf, theta, None, SimpleNamespace(output=dummy), support[0], *limits[0])
            out["span"] = [int(merger.first), int(merger.stop)] if merger is not None else None
        except ValueError as exc:
            out["error"] = str(exc)
    return out


def run(rows, records, old_root, old_revision, new_revision, emit):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=old_root, text=True).strip() != old_revision:
        raise ValueError("Unexpected frozen physical-survey revision")
    old_module = previous(old_root, merger_response)
    old_apply = previous(old_root, waveformbase).TDPyResponseWaveformBase._apply_response
    for i in rows:
        record = records / f"fac6446c-{i:02d}.jsonl"
        archive = next(r for r in map(json.loads, record.read_text().splitlines()) if r.get("kind") == "source")
        # This control uses only clocks. The physical survey verifies the covariance.
        with patch.object(type(load_stft_preset("run2")), "noise_weights", return_value=(None, archive["noise"])):
            src, _, original, _, _, runtime, setup, _ = prepare(record, i, production_buffer=True)
        if setup["integration_head"] != new_revision:
            raise ValueError("Unexpected final revision")
        opts = original.kwargs
        opts["waveform_kwargs"]["coarse_graining_scale_factor"] = setup["onfly_scale"]
        wf = type(original)(**{**opts, "merger_response": "production"})
        _, sigma = archived_steps(f"S2_mbh{i}")
        for _, scale, v in [("reference", 0, src.theta), *selected_trials(src.theta, sigma, ["random 0"], [1, 10])]:
            args = tuple(np.asarray([x]) for x in v)
            old = clocks(old_module, old_apply, wf, args, runtime, revised=False)
            new = clocks(merger_response, waveformbase.TDPyResponseWaveformBase._apply_response, wf, args, runtime, revised=True)
            emit(dict(row=i, scale=scale, old=old, new=new, equal=old==new and "error" not in old,
                      old_revision=old_revision, new_revision=new_revision))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=range(20))
    for name in ("old-root", "records", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("old-revision", "new-revision"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        run(args.rows, args.records, args.old_root, args.old_revision, args.new_revision,
            lambda r: print(json.dumps(r,allow_nan=False),file=stream,flush=True))
