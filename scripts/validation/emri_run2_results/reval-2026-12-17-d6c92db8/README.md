# EMRI sparse direct STFT re-validation on the 8 Mojito sources (2026-12-17, code d6c92db8)

The sparse direct EMRI template at the TRUE library defaults (the tracked drivers pin
`fallback_via_polarizations=True`; the library default is False), against the dense production template on the
Run 2 grid (5 s, one-day segments, production threshold 1e-4), at the archived proposals of each source
(scales 0 / 1 / 10). Driver `emri_direct_defaults.py`, run script `run_emri.sh`, parser `parse_reval_emri.py`
(copies of the reviewed, as-run files). Per source: `dense<i>.jsonl` (tracked `emri_run2_sweep.py --phase dense`),
`direct<i>.jsonl` (defaults + control + batch), `brick<i>.jsonl` (tracked `emri_run2_brick.py`, vs the stored L1
injection); `band3.jsonl` (source 3 harmonic band, `n_side` 60 and 120).

Gate: noise-weighted error (Run 2 covariance from `mojito_input/mojito_run_2`) vs dense production <= 0.1, plus
enforced checks (exit 4 on failure). Result: **all 8 pass, no failures.**

| src | default err (0 / 1 / 10) | vs L1: dense / direct |
|---|---|---|
| 0 | 0.0277 / 0.0279 / 0.0274 | 0.595 / 0.595 |
| 1 | 0.0233 / 0.0235 / 0.0243 | 0.811 / 0.812 |
| 2 | 0.0103 / 0.0102 / 0.0118 | 0.368 / 0.368 |
| 3 | 0.0592 / 0.0602 / 0.0572 | 0.646 / 0.649 |
| 4 | 0.0206 / 0.0207 / 0.0258 | 0.519 / 0.520 |
| 5 | 0.0083 / 0.0084 / 0.0138 | 0.208 / 0.208 |
| 6 | 0.0178 / 0.0184 / 0.0182 | 0.266 / 0.267 |
| 7 | 0.0210 / 0.0212 / 0.0222 | 0.530 / 0.530 |

- Enforced and held on every source: extension, projector and tracks hashes equal the 04ea049f setup records;
  theta and dense pixel hashes equal 04ea049f; the control (archived recipe: production fill, pinned modes,
  `cubic_tol=0.03`) reproduces the archived signed-moment pixels bit for bit (3/3 rows); a reordered batch is
  bitwise identical to single calls (3/3); `linear_envelope` is the library default.
- The default fill moves the template by at most 2.0e-5 (weighted norm of default minus control), so the
  240-proposal sweep was not rerun. Rows 0 and 3 are the retrograde sources.
- Source 3: band truncation at the default `n_side=30` is about half of its error; `n_side` 60 gives
  0.032 / 0.032 / 0.040, 120 only 1-2e-4 better.
- Dense vs L1 equals the archived `brick_references.jsonl`; direct is within 0.003 of dense against L1.
- CPU cost (single process): on high-mode sources the direct call is slower than dense (source 5: 26.9 s vs
  4.4 s at scale 1; 6: 7.7 vs 3.9 s; 7: 12.9 vs 6.0 s); faster on 0 and 3. Not gated; the GPU comparison is a
  box item.
