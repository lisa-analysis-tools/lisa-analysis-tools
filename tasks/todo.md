# Task: generalize `to_lisa_frame` / `from_lisa_frame` to batched sources

Crash: `np.dot((1,3),(1,3)) not aligned` at `sources/utils.py:862` from
`mbh_catalogue_to_sampling_basis`. Root cause: the HEAD version was scalar-only
(`get_pos(float, ...)` squeezes to `(3,)`, so `np.dot(vec3, vec3)` was a plain
inner product). The batching change routes inputs through `np.atleast_1d`, so
every vector becomes `(N,3)` and `np.dot` turns into a matrix multiply.
Latent batch bugs beyond the crash (correct only coincidentally at N=1):
- axis-less `np.linalg.norm` on `(N,3)` normalizations (also in
  `_get_orbital_quantities`),
- `(N,) * (N,3)` broadcasts: `p = cp*u + sp*v`, and
  `k = -cb*cl*x_lisa - ...` in `from_lisa_frame`.

## Plan
- [ ] Add tiny helpers next to `_get_orbital_quantities`: `_dot(a,b)` =
      row-wise dot over last axis; `_unit(v)` = axis-aware normalization.
- [ ] `_get_orbital_quantities`: norms -> `axis=-1, keepdims=True`.
- [ ] `to_lisa_frame`: `k = np.stack([...], axis=-1)`; all `np.dot` -> `_dot`;
      `_unit` for u/u_lisa; `cp[..., None]`/`sp[..., None]` in p.
- [ ] `from_lisa_frame`: `(cb*cl)[..., None] * x_lisa` etc.; all `np.dot` ->
      `_dot`; `_unit`; `cp[..., None]`.
- [ ] Verify (scratchpad script):
      - scalar path == HEAD implementation (loaded from `git show HEAD:`),
      - batched (N=8) == HEAD looped source-by-source,
      - round trip `from(to(x)) ~= x` for scalar + batch.

## Review
(to fill after verification)

## Team 3 bounded STFT executor

- [x] Tile spline evaluation inside full-cadence and decimated cells, including oversized
      families. Tile FFT buffers and first-round reference storage. Forward the budget from MBH.
- [x] Check singleton and reordered CPU batches, actual evaluation and FFT shapes, retries,
      reference storage and the pre-change executor. Prepare strict CuPy checks for the box.

### Review

The bounded test file passed 13 CPU cases at 404 MB peak RSS. Two native CUDA cases require
CuPy on the box. Six selected executor regressions and the hand-counted statistics test passed
in separate processes. The measured allocation and the single-transform, reference, planner
and output memory terms are in `docs/direct_stft/porting.md`.

## Bounded production-clock direct MBHB STFT

- [x] Bring the scoped e0371f04 physical replay and its required clock/mode hooks into this branch.
- [x] Carry row-specific corrected samples through cached direct and dense transforms, sharing samples across overlapping windows.
- [x] Check overlap, support edges, mixed and reordered singletons, and sources 3 and 19 against independent dense bounded waveforms under the serial lock.
- [x] Record measurements, scope and local revisions.

### Review

31 focused CPU tests passed. The two 47-day physical controls and their measured residuals are archived in `docs/direct_stft/bounded-response.md`.

## Portable bounded receiver on direct

- [x] Carry Ohm's tested f85ebfb8 receiver, required stream and owner hooks by exact source.
- [x] Keep bounded samples/FFTs on the owner and test shared detector samples in overlapping windows.
- [x] Exercise the CPU portable path, provide a strict physical CUDA driver with provenance, and document the box commands and limits.

### Review

The three portable receiver tests and eight direct CPU tests passed. The full source 3 JAX receiver/native-family run matched its cached public outputs and reordered fields. Both 47-day CPU controls and the CUDA box commands are in `docs/direct_stft/bounded-response.md`. This host has no GPU.

## Mojito correction parity

- [x] Gate backend residuals in individual pixels and in the Run 2 weighted norm.
- [x] Check the mixed step moves toward its own independent fallback proposal.
- [x] Demonstrate acceptance of small perturbations and rejection of zero and reversed corrections.
- [x] Flush comparison and failure records before exiting.
- [x] Run the real fixtures in the assigned slot and retain failed attempts.
- [x] Repeat EMRI source 0 after the JAX reference identity fix.
- [x] Measure full native knots at the identical shifted S4 source 18 proposal.
- [x] Complete direct reference sensitivity for the two worst catalogue sources.
- [x] Compare actual Fresnel pixels, sampled midpoint chirps, sampled fitted harmonics and production dense pixels on sources 3 and 6.
- [x] Measure sampled signed linear-amplitude errors against the fitted-amplitude oracle and production dense.

Nine synthetic checks passed, including independent weighted and maximum-pixel failures.
Each injected zero or sign reversal failed both parity gates even though its absolute
error was below 0.1.
The initial EMRI run passed all numerical gates and failed JAX reference identity.
The S4 source 18 run passed both gates and all repeat and reference identity checks.
Its deliberately shifted mixed proposal differed from full fallback by 0.364 in the Run 2 norm.
The EMRI CPU FFT fix passed all six singleton repeats and three reference identities.
All five additional JAX reference calls after the mixed proposal matched the pinned fallback byte-for-byte.
All three final fixtures passed on the same rebuilt CPU binary. The complete setup of the two
MBHB runs matched except for knot selection. Retaining all 834 knots lowered the error from
0.364182 at 627 knots to 0.00216638 on array, native and JAX.

## Direct EMRI acceptance on the exact-support CPU build

- [x] Require the source 0 and 5 reference routes and compare both implementations' reordered rows to their own singletons.
- [x] Verify the GPU commands, CUDA discovery, precision descriptions and guard readbacks against their entry points.
- [x] Verify and archive both locked physical fixtures on the same binary.

The source 0 reference used 36 track days. Source 5 used 32 track days and four
exact days. The two mixed proposals on source 5 had three and zero exact days.
For each source all six native and six JAX reordered rows matched their own
singletons in pixels, labels and segment classifications. The largest cross-backend
weighted differences were 6.85e-12 and 1.56e-11. The parent’s completed source 5 run
matched the driver and binary hashes from source 0, so its record was reused.

## MBHB response support parity

- [x] Measure the production clock, link prehistory, coarse ramp and spline-edge contribution on row 19. Report mechanism before package edits.
- [x] Align the shared response tracks with the configured reference where the measurements warrant it. Preserve the interior sparse evaluation and unchanged reference.
- [x] Verify the affected entry points, two locked physical controls and coordinate the catalogue rerun.

The support-only controls use the complete 47-day source windows. Row 19 changed
from 833.32575 to 23.79409 and row 15 from 7.79245 to 0.91457. Their mixed
residuals are 23.87253 and 0.92379. The onset-day reference errors are 0.0383055
and zero. Both records in `scripts/validation/response_parity/row*-support-only.jsonl`
use CPU binary `73d16c7650`. The two waveform source hashes recorded for row 19
match commit `17c94eba`, and row 15 ran on that isolated revision. The configured
wrapper uses the singleton production clock. At that revision the production
batch could choose the adjacent sample at an exact half-sample tie with odd leading padding.

## Light MBHB merger response

- [x] Compare fixed coarse incident modes through the configured uniform response, direct detector evaluation and the stored injection on sources 3 and 2.
- [x] Test finite-cadence local projections at five merger extents and two finer response cadences. Verify bounded replays against the full coarse control.
- [x] Record all segment errors and report the scope of any prospective integration.

On the pinned response the ±512M pilot gave 47-day production residuals of 0.006594 and 0.005628 on rows 3 and 2. The respective filtered-injection residuals were 0.433174 and 4.947535. The narrower splices worsened row 2. Both physical runs exited zero.

## Light MBHB response clock check

- [x] Fit a fractional lag at each response cadence on the common Run 2 merger day.
- [x] Cross-check projection and TDI clock origins, emitted indices and a known analytic delayed link.
- [x] Retain the unshifted residuals and assess which stage the evidence supports.

All eight public clocks and raw XYZ arrays matched their emitted labels and samples. A common lag changed the weighted residual by less than 0.000001. Filtering 0.625 s direct XYZ before taking 5 s samples gave 0.00546 and 3.94796 against the configured response on sources 3 and 2. Both locked clock records completed.

## Bounded MBHB proposal controls

- [x] Rebuild the uniform input phase from source metadata, project the fitted modes only in a local crop and check its actual labels against the separate full generator.
- [x] On references and archived 1×/10× mixed steps, compare hard ±512M and a cosine transition from 256M to 512M. Score absolute errors, differences of changes and reference injection residuals with the same weights.
- [x] Verify and archive both CPU runs and report candidate limits.

The tapered ±512M candidate had a largest absolute residual of 0.006588 and a largest change residual of 0.009223 over the six source/parameter sets. Every input crop agreed with its independent full clock within 3.64e-12 s. At reference 2 the filtered 0.625 s merger on the production exterior was closer to the injection (3.04375 vs 4.94754). Both jobs exited zero.

## Opt-in production-clock MBHB waveform

- [x] Share intrinsic modes, support and a bounded local six-link replay in the CPU on-the-fly path.
- [x] Apply it consistently to full native Hermite reference, proposal and fallback, and reject incompatible per-mode adapters explicitly.
- [x] Exercise batch order, empty and partial windows, identity and the two locked physical source controls.

Review: implementation `cf8d775f`, receipts and final factory guard `01a9e6af`. The two locked runs passed every reference, proposal and reordered comparison. Worst public/production residual 0.00658806, native/public 8.163e-10, proposal-change residual 0.00922316. Final focused run: 30 passed, one opt-in S4 data fixture skipped.

## Production half-sample batch alignment

- [x] Reproduce both nearest-even tie directions for singleton, padded and reordered rows.
- [x] Align the response from each row's own first valid sample and verify the shared clock on CPU and JAX (989c8e9a, both real response regressions passed).
- [x] Measure the delayed detector tail on a negative-delay Run 2 source and identify the follow-up owner.

At 59c6120f, all 1,216,971 row 18 production pixels had the archived byte hash.
The 90 detector ticks beyond the shifted mode endpoint changed the weighted template by
1.083e-15 when evaluated directly. Team 1 retains the separate short out-of-range
output-spline query reproducer. Confucius continues the physical projection-clock controls.

## Bounded MBHB reference-frequency cardinality

- [x] Reproduce public and full-native row selection for inactive and active vector reference frequencies.
- [x] Share effective row options across corrected waveform, reference, proposal and fallback, including configured defaults.
- [x] Reproduce the 5 s crop discrepancy at a nearest-even tie; pass the signed first crop index to the local receiver.
- [x] Run focused locked checks and coordinate the independently measured cropped-clock control.

Review: `e0371f04`. Full and cropped Phentax clocks agree at the final detector sample and across both nearest-even shift directions. Runtime and configured active frequency vectors produce two distinct rows; ignored ref_freq produces one. Locked focused suite: 38 passed, one opt-in Mojito fixture skipped.

## Signed EMRI amplitude in the direct STFT

- [x] Pass the fitted channel amplitude derivative to the existing midpoint moment, including zero-amplitude crossings.
- [x] Check the native CPU/CUDA source and JAX mirror against quadrature, signed chirps, singleton and reordered batches on CPU.
- [x] Build a private CPU extension, hand the opt-in waveform to catalogue validation and verify a physical waveform separately.

Review of `6455af52`: four synthetic tests and 18 subtests passed. The optional FEW source 3, day 17 test measured a maximum derivative discrepancy of 8.74e-11 relative to the peak signed derivative across 80 harmonics. Native and JAX each agreed with quadrature on the strongest derivative to 1.95e-11. The existing accumulator suite passed 26 tests. CUDA execution awaits a GPU.

## Portable bounded MBHB merger projection

- [x] Confirm the array-owner and JAX receiver interface with the correction and direct-STFT owners.
- [x] Keep the full-source crop origin and summed XYZ contract across CPU, CUDA and JAX receivers.
- [x] Compare analytic two-mode input with all full-clock production XYZ samples over the blend, and stage strict device tests.
- [x] Verify the archived Run 2 row 19 reference and 1× mixed proposal, including full-window pixels, weights and sample labels.
- [x] Review and commit only the portable-merger changes in the shared waveform module.

Portable merger review: three focused CPU cases, fourteen existing merger
regressions and the opt-in physical test passed. Both compiled row 19 pixel
hashes and both 27,871-sample receiver clocks matched the catalogue. The
x64 JAX receiver differed by 2.19837e-8 and 2.63636e-8 in the Run 2 norm.
The strict three-case CuPy/CUDA box check awaits hardware.
