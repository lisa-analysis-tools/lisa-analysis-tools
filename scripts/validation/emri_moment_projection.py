"""Decompose the source 3 public signed moment against the sampled real linear model.

Run with the integration CPU extension, local Mojito path and the independent
production pilot cache: `--cache dense3.npz --out moment_projection3.json`.
All alternatives copy the exact first day. On track days each successive link
in `chain` changes one convention:

1. Sample the positive branch with the data window inside each native harmonic band.
2. Keep that sampled branch throughout the data frequency range.
3. Add the conjugate branch of the real cosine on that range.
4. Replace the analytic signed slope with the archived five-second central difference.
5. Compare this reproduction of the historical sampled model with independent production.

`step_errors` are individual weighted norms. The sum of every entry in
`residual_gram` reconstructs the squared public error, including interference.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import emri_run2_sweep as sweep
from emri_direct_control import direct_control
from emri_direct_sensitivity import reference_case
from lisatools.stft_tracks import STFTTrackAccumulator


def measure(args):
    wf, grid, theta, kw, sync, meta, dense, weights, noise = reference_case(args)
    wf.linear_envelope, wf.cubic_tol, wf.n_side = True, 0.03, 30
    source, num, batched = wf._track_source(*theta, **kw)
    captured = {}
    project = STFTTrackAccumulator.__call__

    def observe(acc, *fields, **options):
        captured.update(
            fields=fields, derivative=options["amp_derivative"], widths=options["half_width"]
        )
        return project(acc, *fields, **options)

    with (
        patch.object(wf, "_track_source", return_value=(source, num, batched)),
        patch.object(STFTTrackAccumulator, "__call__", observe),
    ):
        (pixels, _, _), _ = sweep.evaluate(wf, theta, grid, sync, **kw)
    public = pixels[0]
    mode = np.asarray(wf.last_segment_mode)[0]
    if mode.tolist() != [2] + [1] * 35:
        raise ValueError(f"Unexpected segment routes {mode}")
    amp, phase, f, fdot = captured["fields"]
    derivative, widths = captured["derivative"], captured["widths"]
    if np.any(f < 0):
        raise ValueError("Expected mirrored positive-frequency tracks")
    mid = wf._sample_times(grid.start) + grid.duration / 2
    stencil = (source.eval_envelope(mid + grid.dt)[0] - source.eval_envelope(mid - grid.dt)[0]) / (
        2 * grid.dt
    )
    names = ("sampled_positive_in_band", "sampled_positive", "sampled_real", "sampled_real_stencil")
    spectra = {name: public.copy() for name in names}
    bins = np.arange(grid.bin_lo, grid.bin_lo + grid.num_freqs)
    u = np.arange(grid.nperseg) * grid.dt - grid.duration / 2
    df = wf._accumulator.df
    for j in np.flatnonzero(mode == 1):
        for result in spectra.values():
            result[:, j] = 0
        for first in range(0, amp.shape[0], 4):
            block = slice(first, first + 4)
            a, p, freq, d, da = (v[block, :, j, None] for v in (amp, phase, f, fdot, derivative))
            phi = p + np.pi * u * (2 * freq + d * u)
            carrier = np.exp(1j * phi)
            z = (a + da * u) * carrier
            spec = (0.5 * grid.dt) * np.fft.fft(z * grid.window, axis=-1)
            positive = spec[..., bins]
            kept = np.abs(bins - np.floor(freq / df + 0.5)) <= widths[block, j, None, None]
            spectra["sampled_positive_in_band"][:, j] += (positive * kept).sum(axis=0)
            spectra["sampled_positive"][:, j] += positive.sum(axis=0)
            spectra["sampled_real"][:, j] += (positive + spec[..., -bins].conj()).sum(axis=0)
            signed = (a + stencil[block, :, j, None] * u) * carrier.real
            spectra["sampled_real_stencil"][:, j] += grid.transform(signed.sum(axis=0))
    spectra.update(public=public, dense=dense)
    inner = sweep.h.make_inner(weights)
    chain = ["public", *names, "dense"]
    deltas = [spectra[a] - spectra[b] for a, b in zip(chain, chain[1:])]
    gram = np.array([[float(inner(x, y)) for y in deltas] for x in deltas])
    vs_dense = {n: direct_control(inner, spectra[n], dense) for n in chain[:-1]}
    if not np.isclose(gram.sum(), vs_dense["public"]["err"] ** 2, rtol=2e-8):
        raise ValueError("The pairwise residuals do not reconstruct the total")
    prior = Path(__file__).with_name("emri_run2_results") / "track_days3.jsonl"
    controls = (json.loads(row) for row in prior.read_text().splitlines())
    old_error = next(
        r["err"]
        for r in controls
        if r.get("left") == "linear_amp_midpoint_phase" and r.get("right") == "dense"
    )
    if not np.isclose(vs_dense["sampled_real_stencil"]["err"], old_error, rtol=1e-8, atol=0):
        raise ValueError("The sampled control did not reproduce its archived dense-reference error")
    return dict(
        index=args.index,
        reference=theta,
        brick=meta["brick"],
        noise=noise,
        segment_mode=mode.tolist(),
        n_side=wf.n_side,
        max_half_width=int(widths.max()),
        harmonics=amp.shape[0],
        chain=chain,
        step_errors=np.sqrt(gram.diagonal()).tolist(),
        residual_gram=gram.tolist(),
        vs_dense=vs_dense,
        archived_stencil_error=old_error,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.set_defaults(index=3, backend="cpu")
    args = p.parse_args()
    result = measure(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=lambda x: x.item())
        stream.write("\n")
