# MBH PhenomTHMTDIWaveform (A, reference) vs PhenomTHMTDIOnFlyWaveform (B) — match

Branch `fix-mbh-onfly-merger-spike` (worktree `wt-mbh-onfly-match`, off `l2d-dev` cd31460d).
Repro: `scripts/mbh/mbh_onfly_vs_pyresponse_repro.py` (f7d21f0e).

## Phase 1 findings (lead, 2026-11-26)
- [x] Reproduced: mismatch ~1 in every band with the test-suite MBH settings.
- [x] A drops the last `buffer_time` of every signal (end = raw end − buffer_time for 5k/10k/15k/30k s),
      single + batched path — the merger is zeroed, not shifted.
- [x] B keeps only the last `max_length=2000` eval points (`get_evaluation_times`).
- [x] B deviates from the validated `bbhx.MBHTDIonFly`: phentax `delta_t=dt` (not `dt_min=0.1`),
      response inclination not zeroed by default, onset ramp multiplied into the phase, edge padding.

## Team (one worktree each, merged back here)
- [ ] ref    (`wt-mbh-onfly-ref`, `fix-mbh-ref`): root-cause + fix A's tail truncation.
- [ ] onfly  (`wt-mbh-onfly-onfly`, `fix-mbh-onfly`): B structural deviations (eval grid, ramp, pad, inclination).
- [ ] merger (`wt-mbh-onfly-merger`, `fix-mbh-merger`): merger-region diagnostics (grid density, mode
      continuity, waveform-level reconstruction, spline overshoot).

## Integration
- [ ] Merge the three branches here; rerun the harness over a parameter grid (masses, inclinations, sky).
- [ ] Unit tests touching the wrappers pass.
- [ ] Review section below.

## Review
