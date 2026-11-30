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

## Team (one worktree each, merged back here; worktrees removed, branches kept)
- [x] ref    (`fix-mbh-ref`): root-cause + fix A's tail truncation.
- [x] onfly  (`fix-mbh-onfly`): B structural deviations (eval grid, ramp, pad, inclination).
- [x] merger (`fix-mbh-merger`): merger-region diagnostics (grid density, mode
      continuity, waveform-level reconstruction, spline overshoot).

## Integration
- [x] Merge the three branches here; rerun the harness over a parameter grid (masses, inclinations, sky).
- [x] Unit tests touching the wrappers pass (base vs fix: identical 21 pre-existing errors, all the
      coalescence-time prior ValueError in test_l2d_sources; +11 new tests pass).
- [x] Review section below.

## Review
Root causes (all Python, no C++ change):
1. `TDPyResponseWaveformBase` (A) defaulted `sampling_frequency=0.4` regardless of the data dt: at
   dt=5 the kernel read the strain at the wrong rate and zeroed the last `buffer_time` (merger
   included). Callers passing `1/dt` (l2d engine) were unaffected. Now defaults to 1/dt, raises
   on a mismatch. (7b882efb)
2. B kept only the last `max_length=2000` evaluation nodes (a real GPU shared-memory limit, ~2300
   points/call): now evaluated over the whole signal in phase-aligned chunks. (07a6c2c5)
3. B applied the inclination twice (phentax modes already carry -2Y_lm(inc)); the MBH adapter now
   forces `zero_inclination=True`. (a27c57f5)
4. Merger spike proper: separate amp/phase splines of the TDI output ring where a mode crosses a
   TDI transfer null (0.03/0.06 Hz) -> spline the complex envelope instead. (59957f61)
5. B evaluated on SSB-frame nodes, so the detector-frame merger (k.x/c up to ~500 s away) fell on
   coarse inspiral nodes, and a 600 s right-edge trim zeroed late-arriving mergers. (f26db043)
6. Smaller: onset ramp multiplied into the phase, sample-count ramp on coarse grids, edge-mode
   padding, phase junk in batch padding, phentax delta_t tied to the data dt.

Results (harness, 1e6+5e5, inc 1, 12 d signal): all-band mismatch ~1 -> 1e-10 (white) / 2e-9
(PSD); merger peak residual 0.46 -> 6e-6 of peak, stock and coarse-grained settings alike.

Remaining: light (4e5+3e5) edge-on systems keep a ~2-6e-4-of-peak residual at merger (white mm
~1e-8), independent of A's dt and Lagrange order and of negative modes; it shrinks with B's
per-mode input node spacing (5 s -> 1 s: 6.1e-4 -> 1.65e-4) but not as h^4. Not chased further.
Flags: dense per-mode TDI now spans the whole signal (GPU memory ~ num_modes x A's); the GPU
chunk limit could be lifted by moving the kernel scratch to global memory; SOBBHTDIonFly
evaluates every sample in one call and can pass `max_points_per_call`.

## Round 2 (2026-11-26): validate against dev + EMRI sparse/het lines; light-system residual
Context: `dev` (diverged 2026-07-08, never merged into l2d-dev) already has d6f746b8 (C++ tiered
spline-TDI scratch: shared -> opt-in -> global; removes the ~2300-point GPU cap), 2e5f1987 (keep
post-merger grid, pad rounds up), 2096d2dc (full adaptive grid, no onset ramp, per-call delta_t).
The EMRI sparse line (feat-emri-sparse-stft -> modesum-kernel -> device-frontend, base 2026-11-19)
carries dev's lat_spline_tdi_waveform.cu byte-identical and +308 lines in tdionfly.py. The
"heterodyned likelihood" is the GB chunked-het/signal-het code, identical on all three lines.
- [x] dev-validate (dev @ e25ff72f, private build, dev unchanged): dev still has issue 1 (A 0.4 Hz
      default; global fit safe, builders pass 1/dt), 3 (double inclination: 46% peak error as shipped),
      4 (amp/phase TDI spline) and 5 (SSB-frame nodes); 2 and the right trim fixed differently (C++
      scratch tiers d6f746b8, 2e5f1987); 6 partly (per-call delta_t, default data dt). Our 3/4/5/6
      patched onto dev at runtime reproduce this branch to every printed digit. dev's own on-the-fly
      tests pass; 3 of 4 fail on our branch by design (ramp, delta_t API, leading trim). Not on this
      branch (by patch id): d6f746b8, 52f9ca50, e339bd9b, 5d42b6e2, 805fbc79 (GPU), 18db12af, 198e2146.
      Logs: $JOB/devval/.
- [x] emri-het-validate: trial merge 48aa2e08 on `trial-merge-emri-mbh-onfly` (one mechanical conflict
      in TDIonTheFly.__call__: EMRI stage timer + force_backend kept). Test outcomes identical on 25
      files (+11 new pass). GB het (chunked/signal/wdm_het, GBGPU) never touches the changed Python.
      Chunking is a no-op outside the MBH wrapper. Envelope eval_tdi: identical (<=1e-9) for slow
      envelopes and GB tones, but 3-4x worse between nodes for fast amplitude-phase swings on 1-2 h
      nodes (production EMRI sparse path uses its own output class, unaffected). ~49 EMRI tests and
      the EMRI accuracy scripts blocked by `No module named 'few'` (pre-existing). Logs: $JOB/emrival/.
- [x] lead: light-system residual. Cause: the (2,1) mode amplitude passes through zero ~24 s before
      merger (4e5+3e5, s1z 0.3, s2z -0.2: min 7e-5 of max at SSB t=-23.93 s, phase step +pi in 0.06 s).
      phentax returns (|A|, arg): a C0 kink + pi step that B's cubic splines (input amp/phase AND
      output envelope/phase_ref) ring on -> 3-6e-4 of peak at merger. Dropping the 21 mode removes it.
      Not a "light" effect per se: it depends on mass ratio/spins (heavy 1e6+5e5 has no zero).
      Response formulas are identical line by line; phentax is grid-independent to 1e-13.
      Floor left at the peak (1-2e-5) is the REFERENCE's own dt=5 error (A(5) vs A(1.25): 1.2e-5;
      A(2.5): 1.8e-6; Lagrange order 15 -> 8.8e-5).
      Prototype (script monkeypatch, $JOB/light/envelope_modes.py): feed each mode as Re/Im of
      E = A exp(i(phi - r phi_22)) on carriers r phi_22 and r phi_22 + pi/2 (r = m/2; kernel is linear
      and takes signed amplitudes): light bump 5.1e-4 -> 1.4e-6, white mm 1.5e-8 -> 7.9e-11; heavy
      unchanged (5.6e-12). Cost x1.9 (all modes) or ~+25% if applied to |m|=1 only.
- [ ] Decide with the user: envelope feed in the MBH adapter (all modes vs |m|=1) vs a phentax-side fix.
- [ ] Decide with the user: keep Python chunking vs port d6f746b8 (C++ rebuild).

## Round 3 (2026-11-26): rebased onto feat-emri-sparse-stft (user: match dev as closely as possible)
Branch `fix-mbh-onfly-emri-sparse` (worktree `wt-mbh-onfly-emri`) = feat-emri-sparse-stft 992a5fab
(dev's spline-TDI C++ via de2a4d5a: tiered scratch, TDDenseTDIWaveform, GPU fixes) + our commits.
`fix-mbh-onfly-merger-spike` kept unchanged as the pre-rebase reference.
- [x] Python chunking (07a6c2c5 tdionfly part) dropped: the tiered scratch has no length cap, as on
      dev. Its waveformbase part (whole-grid evaluation) kept; max_length kept but no longer applied.
- [x] 74856cc1 / f26db043 / e3db088d conflicts resolved to the validated state; the 9da02bb1 merge
      resolution (pad by tdi_buffer_time + max|detector delay|) ported as its own commit.
- [x] Chunking tests dropped; conditioning tests kept as tests/test_tdionfly_wrapper_conditioning.py.
- [x] Verified on a private build (C++ = base): harness identical to the pre-rebase branch (heavy
      stock 1.012e-10 / 1.953e-9, coarse 9.156e-11 / 1.779e-9, light 2.92e-4 bump at +285 s); one
      unchunked call with ~1.1M evaluation nodes per mode (CPU) gives 1.01e-10. Tests base vs new on
      25 files: 228/19F/13E/25S vs 237/19F/13E/25S, the only differences being the 9 new passing tests
      (failures/errors pre-existing: FEW missing, compiled GBGPU mismatch, sighet env, l2d_sources prior).
- [ ] GPU: the tiered-scratch path with N >> 2300 must be checked on the box (no nvcc here).
- [ ] Round 2 items (null handling vs signed_amplitude_through_nulls, 21-mode zero, dev's MBH Python API).

## Round 4 (2026-11-26): spike, 21-mode zero fix + is the onset ramp needed (user-approved, scripts only)
Throwaway scripts in $JOB/r4 (monkeypatches on the private build emri_rebase/site_new = this branch).
User: "check if the onset ramp is needed at all; I introduced it to prevent spikes in the fft from a
sudden jump, but maybe the issue was caused by something else".
Context found: A zeroes its first buffer_time (6000-15000 s) per source, longer than the 3000 s ramp, so
A's ramp never reaches A's output; B ramps from its first node. The heavy full-band 1e-10 sits at B's
onset (peak |B-A| 2e-6 at ramp end), merger-only it is 5.6e-12. Production (mojito mbh settings:
start_freq 1e-4, phentax Tobs 1/24 yr, year-long data) puts every template onset inside the data.
Ramp origin 468976ce (2026-05-28, "jump from zero in the batch"), before 8cd9975f fixed the 0/pi phase
phentax leaves in the batch padding (a known source of spurious onset strain).
- [x] nulls: per case (heavy stock, heavy cg, light cg, near-q1 spin-asym, q=10) A once, B with input
      {abs/arg, Re/Im feed, signed amplitude on the carrier residual} x output {Re/Im envelope, signed
      amp/phase (EMRI helper)}; merger-window peaks, onset-excluded white/PSD mm, call time, flip counts
      and phase headroom (misfire check). Logs $JOB/r4/nulls_<case>.log.
      Input: signed amplitude (EMRI helper applied to phi_lm - (m/2) phi_22, flip -> amp sign) = Re/Im feed
      on light (bump 3.0e-4 -> 1.9e-5 = A's own floor, white mm 1.5e-8 -> 7.9e-11) at 1x cost (Re/Im
      1.5-2.2x); identical to the branch to every printed digit on heavy/heavy-cg/near-q1/q10 (0 flips);
      one flip in light (21 and its -m partner at t = -28.5 s); max residual step 0.136 rad/node in all
      cases (misfire at pi/2). Re/Im is slightly worse on some grids (heavy +200-400 s 5.2e-10 vs 1.9e-10).
      Output: EMRI helper worse than the Re/Im envelope for MBH: light 8e-4 vs 3e-4, near-q1 inspiral
      3.1e-4 vs 1.1e-5 (mm 2.5e-9 vs 1.2e-11), headroom 1.30-1.47 rad -> keep the envelope.
      Heavy merger-only (onset cut) white mm 1.7e-12: the harness's 1e-10 is the onset.
- [x] onset: references from A started earlier: R_full (no truncation), R_step (h x H(t-t_on)),
      R_ramp (h x B's 3000 s time ramp from t_on); compare B_on vs R_ramp, B_off vs R_step, A vs R_ramp
      at the onset; physics: approx-PSD chi^2 of R_step/R_ramp vs R_full (Tukey data window) and vs each
      other. Logs $JOB/r4/onset_<case>.log, chi^2 $JOB/r4/chi2band.py (X only; the 2nd-gen PSD shape is
      used below the first TDI null, 0.025 Hz, else the null bins dominate).
      Abrupt start: TDI burst 7.2e4 (heavy) / 2.8e2 (light) x the local amplitude = 7-9% of the merger
      peak. chi^2 vs R_full (heavy SNR^2 6.9e5 / light 3.4e4), 2nd-gen <0.025 Hz | 1st-gen full band:
        heavy  R_step 280 | 380   R_ramp 16 | 0.026   A 16 | 0.026   B_on 16 | 0.026   B_off 280 | 1600
        light  R_step 730 | 100   R_ramp 680 | 19     A 760 | 22     B_on 680 | 21     B_off 910 | 1600
      B_on vs R_ramp: 9.4e-7 heavy stock, 3.3e-3 heavy cg (ramp under-resolved by cg nodes), 0.1/4.2e-3
      light; B_on vs A 0.9 heavy / 68 light = A's zeroed onset (A's ramp is dead code: it zeroes its first
      buffer_time >= 6000 s > the 3000 s ramp). Full-band mm B_on vs R_ramp 1.67e-12 heavy (= merger-only),
      B_on vs A 1.01e-10: the harness floor is A's onset, not B. Truncation itself (any onset) costs
      chi^2 16 (heavy, 12.8 d before merger) to 680 (light, 13 h) at these SNRs.
      Conclusion: keep B's amplitude-only time ramp (dev's 2096d2dc drops it -> B gets the burst back).
- [x] batch: B ramp off in a 2-source batch vs single calls, with and without 8cd9975f's padding phase.
      [4e5+3e5, 8e5+5e5], stock: B branch 4.7e-8; B ramp off 8.3e-2 of peak at onset-5 s (mm 1.5e-4) even
      with the phase continued; raw padding phase 1.6e-1; ramp(amp)+raw phase 3.2e-7; June ramp(amp+phase)
      5.2e-8; A ramp on/off 4e-13 (its per-source buffer_time zeroing, 2b95109c 2026-11-03, postdates the
      ramp). Inputs identical batch vs single (amp 1e-16, phase 1e-12): the difference is the output
      spline ringing back from the step into the zero padding; a single call cuts at its first node.
      Ramp off, the abrupt strain onset gives a ~35 s TDI burst (2nd-gen TDI terms switch on one delay at a
      time, the low-f cancellation is incomplete): this is the broadband "spike". The ramp is doing real work.
- [x] Report to the user; pick the 21-mode fix and the ramp policy with them (proposal sent 2026-11-26).

## Round 2 implementation (2026-11-27, user: "yes go ahead with round 2")
Spec docs/superpowers/specs/2026-11-27-mbh-onfly-round2-design.md, plan
docs/superpowers/plans/2026-11-27-mbh-onfly-round2.md (inline execution).
- [x] Task 1: signed_amplitude_through_nulls moves to response/tdionfly.py (+ helper tests) — 2471c685
- [x] Task 2: MBH adapter signs modes through amplitude zeros (mode_m, _sign_through_amplitude_zeros) — 87dea8d4
- [x] Task 3: onset_taper_time + ramp comment; harness --ref-onset ramp (default) / zeroed — 49c19336
- [x] Task 4: branch verification (round-3 test list) and records
Review (2026-11-27):
- Harness (CPU, private build), full-band white / PSD mismatch:
  heavy, ramp reference 1.672e-12 / 2.797e-11 (vs zeroed A: 1.012e-10 / 1.953e-09, identical to round 3,
  so B is bit-unchanged for a system without a zero); heavy-cg ramp 2.122e-11 / 3.042e-10;
  light-cg ramp: merger peak |B-A| 1.7-2.4e-5 of peak at +330..370 s (was 2.92e-4 at +285 s; what is
  left is A's own dt=5 floor), white 9.2e-11, PSD 1.08e-7.
- Tests on the round-3 list (21 files present) + the new file: 246 passed / 19 failed / 13 errors /
  43 skipped vs round 3 237 / 19 / 13 / 42: the differences are the 9 new passing tests and the EMRI
  re-export test, which skips without FEW. Failures and errors pre-existing (FEW, compiled GBGPU, l2d_sources).
- Expected merge note: feat-emri-device-frontend adds code right after the helper's old place in
  sources/emri/sparse_tracks.py: keep their addition, drop the helper body (now imported from tdionfly).
- Open: GPU run on the box (tiered scratch at N >> 2300, and the new adapter code on cupy); dev's
  per-call delta_t API; coarse-grid ramp resolution (chi^2 ~3e-3); production template truncation.

## GPU readiness (2026-11-27, user: "can you start making it gpu friendly?")
Static audit of the on-the-fly MBH path (adapter, waveformbase on-the-fly, envelope eval_tdi, helper):
xp-only except explicit, small host syncs (trim_and_shift_times max, get_tdi_buffers float of a 0-d,
detector_frame_delay .get() of ra/dec/t_merger and x1, compute_tdi_channels float(max|delay|),
mode_m from phentax's mode tables). No CUDA here: the box validates kernels and JAX-GPU.
Nodes per mode (eval grid): light-cg 1647, heavy-cg 4976, light stock 9723, heavy stock 221545 -> the
four cases span the scratch tiers (shared < ~2300 < opt-in < global).
- [x] Harness: --backend (default cpu) for data settings, orbits, A and B; host() copies for outputs
      and t_on; timings include the device->host copy (syncs). CPU numbers must not change: heavy-cg
      and light-cg reruns identical to Task 3 (all lines but the timing line).
- [x] Box gate tests/test_mbh_onfly_gpu.py (skips without a CUDA backend): B GPU vs CPU on the four
      cases (white mm < 1e-10, peak |diff| < 1e-5 of peak, first thresholds), 21-mode sign change on
      cupy, A GPU vs CPU on light. MBH_GPU_GATE_BACKEND=cpu runs it CPU vs CPU here to check the test.
      Done: 6 skip here without CUDA; forced cpu 6 pass in 127 s (heavy stock 54 s).
      Checked (cupy v13.3.0 source): xp.atleast_1d(numpy or float) converts via cupy.asarray, so A
      takes host parameters on the GPU; no library change needed.
- [x] GPU_VALIDATION_CHECKLIST.md: MBH on-the-fly items with the commands and the CPU numbers.
