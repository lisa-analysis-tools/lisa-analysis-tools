# MBHB on-the-fly defaults: local response clock and bounded merger

Status: decisions approved by the user in conversation on 2026-12-11 (quoted below). Evidence:
`.superpowers/sdd/2026-12-03-reference-heterodyned-templates/defaults-explore-report.md` (file:line map),
`scripts/validation/response_parity/mbhb_output_results/README.md` (catalogue + combined receipts),
`scripts/validation/response_parity/production_merger/README.md` (held-out survey).

## Intent

The 20-source Run 2 catalogue shows that the MBHB on-the-fly response is most accurate against independent
production (pyResponseTDI) with both opt-in options on: the local (fixed-epoch) delayed-response clock and the
bounded production-cadence merger. Combined, no source exceeds 0.1 noise-weighted change error at 10x
(median 0.0019, max 0.0315), against 10 sources above 0.1 with neither. The user decided to make both the
default ("make the two the default. and port the local clock to the direct branch").

## Scope

- Integration branch `feat-emri-device-frontend-l2d` (base `04ea049f` or later): `PhenomTHMTDIOnFlyWaveform`
  and everything built on it (`mbh_heterodyned_template`, `NativeHermiteTemplate`, the JAX native template,
  `ragged_tdi`, the JAX MBH adapter).
- Direct branch `feat-mbh-direct-stft` (`b7c30178`, worktree `.claude/worktrees/mbh-direct-stft`): port the
  local clock (it has none), then the same defaults; `MBHDirectSTFT` follows them.
- Not in scope: the dense `PhenomTHMTDIWaveform`, the Run 2 settings files, `global_fit_input/`,
  `mojito_input/`, `CompositeSensitivityBackend` (never edit these). EMRI.

## Decisions (user)

1. **Both on by default** on both branches.
2. **Default epoch rule (user: "your recommendation sounds good, go with it")**: each parameter row gets its own
   origin `rint((waveform_t0 + merger_time_row) / 86400) * 86400`, computed from that row's own parameters
   only. Rows are grouped by origin: one delayed-response call per distinct origin (in practice one per batch,
   since a batch is many walkers of one source; two only when walkers straddle a half-day boundary). A row's
   output must be bit-identical alone or in any batch.
3. **Heterodyned template**: keeps the reference's day as the origin for the reference, every proposal and the
   fallback (as validated; the correction is a difference, so both sides share one clock).
4. **`waveform_t0` alone is rejected** as the origin (Run 2 sets it to REF = 97729089.327664 s for all sources;
   mergers are 92-713 days later, gain only 2-16x).
5. **No hardcoded cadence**: remove the `dt == 5 s` guard of the bounded merger (user: "that should not be an
   hardcoded parameter"). Add a second-cadence check (2.5 s) against an independent dense production reference.
6. **No `buffer_time` → raise** (user choice "Raise"): the bounded-merger default requires `buffer_time`; the
   error names both remedies (pass the production `buffer_time`, or opt out with `merger_response="onfly"`).
   No hardcoded buffer value, no silent fallback.
7. **D2: heterodyned template default** becomes `method="native_hermite"` with `response_grid=None` (full knots)
   (user choice "Full knots"). Thinned grids (`NativeKnotGrid`) stay opt-in.

8. **Direct branch: port `native_hermite`** (user choice "Port native_hermite", answering the plan's open
   question 1): the direct branch's `mbh_heterodyned_template` gains the integration branch's
   `method="native_hermite"` (default, full knots), so decision 7 holds on both branches.
9. **Direct branch: port `df5b5d82`** ("preserve intrinsic MBHB modes across batch layouts") so that a source is
   bit-identical alone or in a batch on the opted-out path too (user choice, open question 2).
10. **Direct worktree's pending `scripts/validation/mojito_sources.py` edit** (`armlength=2.5e9`): discarded
    (user choice, open question 3); saved as
    `.superpowers/sdd/2026-12-03-reference-heterodyned-templates/discarded-direct-mojito_sources-armlength.patch`.
    The historical pin of `mbh_waveform` is added there like on integration.

## Controller calls (technical, may be revised by the plan with reasons)

- Spelling: `response_epoch` accepts a float (fixed origin, as today), `None` (ordinary absolute clock = the
  opt-out), and a new default mode for rule 2 (e.g. `"merger_day"`). `fixed_epoch` and
  `tests/test_mbh_response_epoch.py:13-17` change accordingly.
- `kwargs` always exports `response_epoch` and `merger_response` (and the merger order), so replicas
  (`addremovemove.py:1343-1348`) keep their meaning; update the four validation drivers that rebuild with
  `type(x)(**x.kwargs, merger_response=...)`.
- The receiver interpolation order (hardcoded `order=20`, `waveform.py:641`) becomes a constructor parameter,
  default 20.
- Keep real checks in place of the 5 s guard: receiver minimum buffer, phentax uniform step == data dt.
- Raw track APIs (`build_tdi_tracks`, `evaluate_tdi_tracks`) keep raising under the bounded merger (raw
  tracks lack the merger patch); internal consumers move to the patch-aware paths.
- Direct-branch port: cherry-pick `3b4d62d2` then `f5d43a9b`, dropping the hunks with no target
  (`ragged_tdi.py`, `jax/reftemplate/mbh.py`) and trimming `tests/test_mbh_response_epoch.py`; then the new
  defaults.

## Acceptance

- Missing or reversed setting fails: tests show that turning either default off (or reversing it) changes the
  output and that the defaults are what the constructor produces; a missing `buffer_time` raises with the
  documented message.
- Batch identity: each row bit-identical alone and in a batch, including a batch whose rows straddle a
  half-day boundary (two origins).
- Origin placed after the whole window (all shifted times negative) and before it (all positive) both agree
  with the ordinary clock to the measured tolerance (guards against truncation-toward-zero indexing).
- Regenerating a template from `kwargs` reproduces it bit for bit.
- Catalogue spot check: the new defaults reproduce the frozen "local + bounded" (variant d) receipts on at least
  sources 17 and 19 (`mbhb_output_results/combined/`), up to the expected per-row vs per-reference origin
  difference on proposals.
- Second cadence (2.5 s) check against the dense reference; report the numbers (heavy run, after the EMRI FEW
  sweep; never edit `global.yaml`).

## Constraints

- One heavy process (FEW / phentax / JAX) at a time; one test file per pytest process; never `pytest tests`.
- Code changes in worktrees only; local only (no push, no merge to `l2d-dev`/`dev`).
- A template must be identical alone or in a batch.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
