# MBHB direct STFT re-validation on the 20 Mojito sources (2026-12-17, code d6c92db8)

First census of the direct STFT MBHB template at the current library defaults: bounded receiver,
merger-day clock, 15000 s buffer, refined grid, `tol=1e-5` (gated) with `1e-4` as a diagnostic.

Command per source (CPU, array family sampler; `run_mbh.sh` here is the as-run script):

    direct_stft_run2.py --onfly-buffer defaults --tols 1e-5 1e-4 --depths 1 \
        --family-backend array --scale 12 --repeat 1

Gate at `tol=1e-5`: `within_tol` and noise-weighted error (Run 2 covariance from `mojito_input/mojito_run_2`)
against the dense template on the same tracks <= 0.1. Result: **all 20 pass.**

- Weighted error vs same-track dense: at most 1.2e-4 at 1e-5 (source 1) and 2.5e-3 at 1e-4 (source 2).
  Worst-segment relative L2: 1.3-3.5e-6 at 1e-5, 1.2-2.8e-5 at 1e-4. Mismatch vs pyResponse <= 4.9e-9.
- The former failures (fac6446c / 0d8fe5a5, tol 1e-4, older defaults) are gone: sources 7, 10, 13 were
  4.39, 1.42, 0.214 and source 18 was 0.1407; now 3.5e-5, 7.3e-6, 4.2e-6, 1.2e-7 at 1e-5. The bounded
  receiver computes the merger segment (1 segment; 2 for sources 15-19) at full cadence, so the old
  segment-34 error disappears; what remains sits in segments 32-33.
- Direct vs pyResponse equals on-the-fly vs pyResponse to 4 digits on every source (the direct template
  adds nothing). Not gated. Source 19 is 0.342 (next largest 0.035, 0.025, 0.020): an on-the-fly response
  model difference, open item.
- Cost (single CPU process): 41-97 s wall and 2.7-6.9 GiB peak per source; sources 11 and 12 took 212 s and
  305 s because of off-CPU stalls on the machine, not template time. Evaluations / dense: 0.06-0.46.
- `table20.py` tabulates the receipts `row-RR.jsonl`.
