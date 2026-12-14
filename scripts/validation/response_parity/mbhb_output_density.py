"""Refine detector output intervals independently of intrinsic Phenom sampling.

Run from the integration checkout with the Run 2 data and CPU environment used
for mbhb_interior.py. The input record defaults to the direct catalogue.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbh_heterodyne_vs_production import archived_steps, evaluate, metrics, prepare, selected_trials
from response_parity.mbhb_interior import direct
from lisatools.reftemplate.marching import NativeKnotGrid


class MoreKnots(NativeKnotGrid):
    def select_times(self, times, *, xp):
        groups = [times]
        left = times[:-1]
        width = times[1:] - left
        live = width > self.stride * 10
        for i in range(1, self.stride):
            groups.append(left[live] + width[live] * (i / self.stride))
        return xp.sort(xp.concatenate(groups))


def run(row, records, emit):
    source_record = records / f"row-{row:02d}.jsonl"
    src, prod, onfly, grid, weights, kw, setup, _ = prepare(source_record, row, production_buffer=True)
    emit({key: value for key, value in setup.items() if key != "params"})
    _, steps = archived_steps(f"S2_mbh{row}")
    trials = [("reference", 0, src.theta), *selected_trials(src.theta, steps, ["random 0"], [1])]
    ref_errors = {}
    for _, scale, theta in trials:
        args = tuple(np.array([v]) for v in theta)
        modes = onfly.get_amp_phase(*args, **kw)
        oracle, _ = evaluate(prod, theta, kw, grid)
        raw, _ = direct(onfly, args, modes, grid)
        for factor in (1, 2, 4, 8):
            with patch.object(onfly, "node_grid", MoreKnots(factor)), patch.object(onfly, "get_amp_phase", return_value=modes):
                fit, _ = evaluate(onfly, theta, kw, grid)
            error = fit - oracle
            comparison = dict(scale=scale, subdivision=factor, vs_production=metrics(oracle, fit, weights),
                              vs_raw=metrics(raw, fit, weights))
            if scale == 0:
                ref_errors[factor] = error
            else:
                comparison["change_error"] = metrics(ref_errors[factor], error, weights)["weighted_error"]
            emit(comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=19)
    parser.add_argument("--records", type=Path, default=Path(".claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        run(args.index, args.records, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
