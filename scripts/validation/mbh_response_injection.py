"""Score frozen public reference pixels against a filtered single-source Mojito injection.

--waveform-cache is the --reference-cache output of mbh_response_parity.py.
--injection-cache is the corresponding source NPZ from mbh_response_prehistory.py.
The independent production control must reproduce the archived public waveform.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mbh_response_parity import comparison


def measure(waveform_cache, injection_cache):
    with (
        np.load(waveform_cache, allow_pickle=False) as waves,
        np.load(injection_cache, allow_pickle=False) as truth,
    ):
        for key in ("t0", "dt", "nperseg", "bin_lo"):
            np.testing.assert_array_equal(waves[key], truth[key], err_msg=key)
        a, b, injection, control = (
            waves["production"],
            waves["onfly"],
            truth["injection"],
            truth["production"],
        )
        if a.shape != b.shape or a.shape != injection.shape or a.shape != control.shape:
            raise ValueError(
                f"Incompatible reference and injection grids: {a.shape}, {b.shape}, {injection.shape}, {control.shape}"
            )
        if not np.array_equal(a, control):
            maximum = float(np.max(np.abs(a - control)))
            norm = comparison(a, control, waves["weights"])["weighted_error"]
            raise ValueError(
                f"Cached production differs from the public waveform: max pixel {maximum}, weighted {norm}"
            )
        weights = waves["weights"]
        scores = {
            name: comparison(
                injection, pixels, weights, reference_name="injection", candidate_name=name
            )
            for name, pixels in (("pyresponse", a), ("onfly", b))
        }
        return dict(
            row=int(waves["row"]),
            integration_head=waves["integration_head"].item(),
            direct_record_sha256=waves["direct_record_sha256"].item(),
            production_pixels_equal=True,
            injection_pixel_sha256=sha256(injection.tobytes()).hexdigest(),
            pyresponse_pixel_sha256=sha256(a.tobytes()).hexdigest(),
            onfly_pixel_sha256=sha256(b.tobytes()).hexdigest(),
            **scores,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--waveform-cache", type=Path, required=True)
    p.add_argument("--injection-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = measure(args.waveform_cache, args.injection_cache)
    with args.out.open("x") as stream:
        print(json.dumps(result, allow_nan=False), file=stream)
