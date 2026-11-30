# MBH on-the-fly TDI, round 2: 21-mode zero, null handling, onset reference

Approved by the user on 2026-11-27 ("yes go ahead with round 2"). Evidence: round 4 spike in
`tasks/todo_mbh_onfly_match.md` (commit c5eb9dde).

## Intent

`PhenomTHMTDIOnFlyWaveform` (B) should match the pyResponse reference (A) at the reference's own
floor for every system, including light / near-equal-mass ones. Its remaining error is a
3e-4-of-peak bump at merger, caused by the (2,1) mode amplitude passing through zero: phentax hands
back `(|A|, unwrap(arg))`, a kink plus a pi step that B's cubic splines ring on. Separately, the
harness compares B with an A whose onset is zeroed, so its full-band floor (1e-10 heavy, 2.8e-7
light) measures A's onset, not B.

## Goals

- Fix the 21-mode zero at 1x cost, with no change for systems without a zero.
- One source-agnostic sign-through-zero helper shared by the EMRI output path and the MBH input.
- A harness reference whose onset matches B's, so the harness reports B's real error.
- Document in code why B's onset ramp stays (dev's 2096d2dc removes it).

## Non-goals

- No change to the output-side TDI null handling: the Re/Im envelope in `TDTDIOutput.eval_tdi` stays
  (the EMRI helper on the MBH output was worse: near-q1 3.1e-4 vs 1.1e-5).
- No phentax change; no C++ change; no complex-amplitude kernel.
- No change to A's dead onset ramp (A zeroes its first `buffer_time`, longer than the ramp).
- Not now: the coarse-grid ramp resolution (chi^2 ~3e-3), dev's per-call `delta_t` API, the
  template-truncation length (`start_freq` / phentax `Tobs`) in production.

## Anti-goals

- Any change in B's output for systems without an amplitude zero (heavy, heavy-cg, near-q1, q10
  were identical to every printed digit in the spike; that must hold).
- Bending GB code, or MBH-specific code in the shared core.

## Approaches considered

1. Re/Im feed: each mode as two signed-amplitude sub-sources on carriers (m/2) phi22 and
   (m/2) phi22 + pi/2. Robust, but 1.5-2.2x the call time and slightly less accurate on some grids.
2. **Signed amplitude (picked).** Apply the EMRI line's `signed_amplitude_through_nulls` to the
   residual phase phi_lm - (m/2) phi22: a ~pi step becomes an amplitude sign flip. Same accuracy as
   1 on the light case at 1x cost; 0 flips and identical output on four cases without a zero; max
   residual step 0.136 rad/node against the pi/2 misfire threshold.
3. Complex-amplitude kernel (dev's `TDDenseTDIWaveform`): its phase input is EMRI-specific (three
   DOPR853 phases), so it needs a C++ generalisation and a GPU validation. Rejected for now.

## Design

1. **Helper to the core.** Move `signed_amplitude_through_nulls` from
   `sources/emri/sparse_tracks.py` to `response/tdionfly.py`, unchanged; `sparse_tracks.py`
   imports it from there (the EMRI behaviour is unchanged). Its docstring states the general
   contract (a sequence of `(amp, phase)` whose phase steps by ~pi at zeros of a signed amplitude)
   and its condition (the phase moves by less than pi/2 between samples elsewhere).
   Expected merge note: `feat-emri-device-frontend` adds code right after the helper in
   `sparse_tracks.py`; that merge keeps their addition and drops the helper body.
2. **MBH adapter.** At the end of `PhenomTHMTDIOnFlyWaveform.get_amp_phase` (after the onset ramp
   and the batch-padding phase continuation): the carrier of each mode is `(m/2) * phi_22`, with
   the signed `m` from phentax (`waveform.mms`, then `waveform.negative_mms` when negative modes
   are on; the 22 mode is first, checked). The helper runs on `(amp, phase - carrier)` and the mode
   is returned as `(signed amp, carrier + residual)`. The complex mode `amp * exp(i phase)` is
   unchanged at every node. `xp`-generic (CPU and GPU).
3. **Onset ramp comment.** One comment where B's ramp is built: an abrupt strain onset switches the
   2nd-generation TDI terms on one delay at a time, the low-frequency cancellation is lost for
   ~35 s and the template gets a broadband burst at ~8% of the merger peak (round 4); the ramp also
   keeps B batch-invariant. Expose the taper duration as a property (`onset_taper_time`) so the
   harness reuses it.
4. **Harness reference.** `scripts/mbh/mbh_onfly_vs_pyresponse_repro.py` gets
   `--ref-onset {ramp,zeroed}` (default `ramp`) and `--ref-start-freq` (default 1e-5 Hz). `ramp`
   builds A from an early start (its zeroed `buffer_time` falls before B's onset, checked) and
   multiplies h+/hx by B's raised-cosine ramp from B's first node; `zeroed` is A as built (today's
   numbers).

## Tests

- Helper unit tests (new file): a signed amplitude through a zero on an uneven grid gives one flip,
  a continuous phase and the same complex values; a smooth signal is untouched; a non-finite phase
  step stays local.
- Adapter tests (conditioning file): the light system (4e5+3e5, s1z 0.3, s2z -0.2, edge-on) has
  exactly one sign change in the (2,1) mode and its -m partner near merger, `amp * exp(i phase)`
  equals the abs/arg modes, and the heavy default system's modes are untouched.
- Verification runs (not unit tests): harness light / heavy / heavy-cg with `--ref-onset ramp`;
  light bump 3e-4 -> ~2e-5, heavy unchanged at ~1.7e-12; test outcomes base vs branch on the
  round-3 file list.

## Left to the builder

- Names of the new test file and helper tests; exact docstring wording.
- How the harness subclass of A hooks the window (override of `wave_gen_batch` is fine).
