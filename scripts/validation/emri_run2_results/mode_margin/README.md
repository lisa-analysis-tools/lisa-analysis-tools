# EMRI heterodyne: margin on the reference's harmonic list

This measures whether a pinned heterodyned EMRI template can be made at least as accurate as
free mode selection by choosing the reference's FEW harmonic list at a lower threshold than
production. Measurement only: no default changed.

- `t_p = 1e-4`: the Run 2 EMRI block's `runtime_kwargs` (`mojito_input/mojito_run_2/blocks/emri.yaml`).
  The sweep passes it to every call, `set_reference` included.
- Reference lists: selected at `r` = `t_p`, `t_p/10` or `t_p/100`, through
  `het.set_reference(*theta0, mode_selection_threshold=r)`. Later calls use the production
  keywords; the pinned list then overrides the threshold.
- Control `C`: the all-exact fill (`cubic_tol=-1`) with free selection at `t_c = t_p/1000`.
  Errors use the sweep's weighted norm `err` against `C`, on the same noise, grid, band and
  sample window (`emri_run2_sweep.py` compare phase with `--linear-envelope`).
- Heterodyne: `emri_heterodyned_template(wf)` with factory defaults (pinned, `n_side=60`,
  `tail=64800`, single precision, `correction_backend="auto"`, which resolved to native).
- Proposals per source: the reference, plus the following picks from `head-04ea049f/linear`:
  - at 1x, the changed-list proposal with the largest `pin_vs_free`;
  - at 1x, the unchanged-list proposal with the largest `step_pin`;
  - at 10x, the changed-list proposal with the largest `pin_vs_free`.

  Sources 0 and 1 have no 1x changed list, which leaves 30 proposals. The driver rebuilt every
  proposal; parameters, free lists and `pin_vs_free` match the receipts bit for bit.

## Reproduce

Run from integration `4749b350` (branch `exp-emri-mode-margin`). `$PY` is the untracked
launcher `.claude/pyoverlay/py`: the trunk venv's Python, with this worktree's `src` put first by
a sitecustomize overlay. The native extension is the venv's.

```sh
export FEW_FILE_ALLOW_DOWNLOAD=0
export FEW_FILE_EXTRA_PATHS="$HOME/Library/Application Support/few/v2.1.0/download"
export MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for index in 0 1 2 3 4 5 6 7; do
  if [ "$index" = 0 ] || [ "$index" = 6 ]; then set -- --convergence "10x changed"; else set --; fi
  /usr/bin/time -l $PY -Bu scripts/validation/emri_mode_margin.py --index "$index" \
    --out scripts/validation/emri_run2_results/mode_margin/margin$index.jsonl "$@"
done
$PY -B scripts/validation/emri_mode_margin.py --summary scripts/validation/emri_run2_results/mode_margin/margin*.jsonl
```

The `--convergence` flag also computes the control at `t_c/10` and re-scores every candidate
against it. The run takes 74–500 s per source (36 min in total) on an 8-core arm64
Mac with one BLAS thread. Peak RSS is 3.5–7.4 GB.

## Summary (30 proposals, 14 with a changed list)

| r | worst E_pin/E_free | median E_pin/E_free | E_pin > E_free | worst E_het | E_het > 0.1 | heterodyned | median het call / t_p | median n_ref / t_p | median setup / t_p |
|---|---|---|---|---|---|---|---|---|---|
| t_p | 3.25 | 1 | 10/30 | 0.85 | 30/30 | 29/30 | 1 | 1 | 1 |
| t_p/10 | 1.4 | 0.324 | 2/30 | 0.392 | 14/30 | 29/30 | 1.26 | 1.73 | 1.08 |
| t_p/100 | 0.557 | 0.099 | 0/30 | 0.17 | 1/30 | 29/30 | 1.58 | 2.59 | 1.64 |

Control convergence: the control at `t_c/10` differs from the control at `t_c` by:

| src | proposal | n_free t_c / t_c/10 | ‖C(t_c) - C(t_c/10)‖ | vs C(t_c/10): E_free | E_pin(t_p) | E_pin(t_p/10) | E_pin(t_p/100) | E_het(t_p) | E_het(t_p/10) | E_het(t_p/100) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10x changed (random 2) | 35/49 | 0.00998 | 0.257 | 0.407 | 0.129 | 0.0411 | 0.407 | 0.129 | 0.0411 |
| 6 | 10x changed (qK) | 1020/1333 | 0.00391 | 0.129 | 0.421 | 0.181 | 0.0691 | 0.421 | 0.181 | 0.0691 |

- Even at the reference itself, `E_free = E_pin(t_p)` is 0.15–0.46: the production threshold's
  own truncation.
- The two `t_p/10` cases with `E_pin > E_free` are source 3 (10x qK) and source 6 (10x qK). In
  both, the margin list misses harmonics of the free `t_p` list at the proposal (5 and 31 missing).
- At `t_p/100`, every reference list contains the proposal's free `t_p` list, and `E_pin < E_free`
  for all 30 proposals.
- `E_het` follows `E_pin` to at most 0.005 at every `r`.
- The single fallback (source 5, 10x, drift 6.3 rad) is the same at every `r`.
- The control's own truncation (0.004–0.010) is small against every `E_free − E_pin` gap at
  `t_p/10` and `t_p/100`; the smallest gap is 0.035. It is not small against the smallest
  `E_pin(t_p/100)` values (0.010–0.05).

Per-proposal values: run `--summary` or see the `proposal` records.
