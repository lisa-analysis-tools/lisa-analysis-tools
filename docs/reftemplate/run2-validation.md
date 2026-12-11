# Run 2 waveform validation

The catalogue comparisons use the time and frequency labels of the production STFT
and its window-convolved XYZ inverse noise covariance, including cross-channel terms.
Weighted error means ‖h₁ − h₂‖ at fixed physical parameters and alignment.
Mismatch measures normalized overlap and can be small even when a loud source
has appreciable absolute error. The 0.1 MBHB budget applies to accepted heterodyne
proposals against their own fallback at both step sizes. For EMRI corrections,
0.1 is a diagnostic level. The comparison with the configured production response
reports per-source errors and mismatches at fixed parameters. [Response comparisons](response-parity.md)

## What each comparison measures

| Comparison | Interpretation |
|---|---|
| Array, compiled and JAX implementations of one method | Numerical changes caused by execution backend, plus checks of reference identity, routing and placement |
| Heterodyne versus an independently called fallback | Error of interpolating the change in the waveform |
| Direct STFT versus the dense transform of the same tracks | Error of the time-frequency approximation |
| Direct or all-exact waveform versus polarizations through pyResponseTDI | Combined waveform and response discrepancy from the configured dense production calculation |
| Calculated reference versus the individually filtered stored L1 source | Agreement with the catalogue injection, including generator, response and observation boundaries |

## Heterodyned EMRI proposals

The eight systems each contributed 15 physical directions at two nominal
step sizes. All 240 proposals used the same parameters for the independent
dense waveform, free and pinned all-exact controls, standalone sparse waveform
and heterodyne. The catalogue sweep used the frozen pre-port array code so a
change in backend could be checked separately. It used the Run 2 grid and
covariance on 36 days per source, all before plunge.

| Scale | Accepted / tried | Accepted above 0.1 against pinned harmonics | Accepted above 0.1 against free harmonics | Worst pinned / free |
|---|---:|---:|---:|---:|
| 1× | 115 / 120 | 0 | 12 | 0.0748 / 0.211 |
| 10× | 114 / 120 | 32 | 54 | 0.292 / 0.774 |

Pinning keeps the FEW harmonics of the reference. Free selection recomputes
them for the proposal, as in the dense production waveform. All 12 excursions
at 1× occurred when that list changed. At 10×, 14 accepted cases exceeded 0.1
even with the same harmonic list. A production guard therefore needs to
address both mode changes and interpolation error. All 11 refused proposals
returned their pinned fallback exactly. The free all-exact control agreed with
independent production dense to within 4.15e-6 across the 240 proposals.
All eight references and 96 selected batch calls reproduced their singleton
controls, including placement labels.

![Accepted errors at both scales against the pinned and free controls](../../scripts/validation/emri_run2_results/accepted_errors.png)

The 16-proposal mixed pilot also tested halving the table half-width from
60 to 30 bins and removing the 18-hour exact tail, one change at a time.
All three policies accepted 14 proposals, with worst free errors between
0.4465 and 0.4466. The larger sweep used the 60-bin half-width and 18-hour
tail. Median CPU singleton times were 3.09 s for production dense, 0.362 s for
standalone sparse and 0.140 s for the 229 accepted corrections. The 11 calls
that went to fallback took a median 3.98 s. These timings include the waveform
calculation and exclude scoring. [Complete per-source results and gate audit](../../scripts/validation/emri_run2_results/SUMMARY.md)

## Reference-free EMRI waveform

The Run 2 grid has 5 s samples, one-day segments, a 10,000 s Tukey taper and
8,631 retained frequency bins. All eight EMRI comparisons cover the same
source-local 36-day windows used for the earlier proposals. They include both
retrograde systems, 0 and 3. All eight windows precede plunge. The first day is
included in the reported errors. A full Run 2 analysis also has a 200-hour
observation trim at each end.

At the catalogue parameters the standalone track approximation at
`n_side=30, cubic_tol=0.03` used tracks on 284 of 288 source-days. The other
four days, all on source 5, used the production-response exact fill. Across
the eight systems the weighted error against dense production ranged from
0.0743 to 1.558. Source 3 had the largest mismatch, 0.01499.

| Catalogue source | Default direct error | Four times the band width | Ten times tighter cubic tolerance | All 36 days exact |
|---|---:|---:|---:|---:|
| 3 | 1.55796 | 1.55706 | 1.55796 | 5.71e-9 |
| 6 | 0.39005 | 0.39000 | 0.39005 | 2.66e-7 |

Both sources still used tracks on all 36 days with the tighter cubic tolerance.
Turning up the band width alone leaves nearly the entire discrepancy in place.
The exact control reproduces the dense waveform to the precision shown.
[Source 3 settings and daily errors](../../scripts/validation/emri_run2_results/sensitivity3.jsonl) ·
[Source 6](../../scripts/validation/emri_run2_results/sensitivity6.jsonl)

A second control samples every harmonic on the same 5 s grid and changes one
approximation at a time. At fixed midpoint phase, replacing the constant
amplitude by its fitted value changes the waveform by **1.5354** on source 3
and **0.36498** on source 6. With the fitted amplitudes in place, restoring
the full fitted phases changes it by only 0.00121 and 0.00106. The full fitted
tracks still differ from the production dense waveform by 0.260 and 0.138.
These are norms of separate waveform differences; their sum need not equal
the total error. [Source 3 controls](../../scripts/validation/emri_run2_results/breakdown3.jsonl) ·
[Source 6 controls](../../scripts/validation/emri_run2_results/breakdown6.jsonl)

Using a **linear signed amplitude** at unchanged midpoint phase reduces the
error against dense samples of the same fitted tracks from 1.5355 to 0.0322
on source 3, and from 0.3650 to 0.00361 on source 6. Against production the
linear model gives 0.262 and 0.138 respectively. Almost all of the remaining
squared error against production on these two references is on day one. This
control samples the linear model and takes the ordinary FFT. To reproduce it
with sparse frequency projection, the Fresnel accumulator must retain the
signed amplitude derivative through a response null, including when its
midpoint amplitude is zero. [Source 3 linear model](../../scripts/validation/emri_run2_results/linear_amp3.jsonl) ·
[Source 6 linear model](../../scripts/validation/emri_run2_results/linear_amp6.jsonl)

### Signed first moment on all eight sources

The public option `linear_envelope=True` of `EMRISparseSTFTWaveform` adds the
signed amplitude derivative to the first Fresnel moment (`6455af52`). Rerun at
`04ea049f` on the CPU extension `720139e9…`, it reduced the reference error
against dense production on every source. Since `172e6ae7` the default is
`linear_envelope=True`; `linear_envelope=False` gives the constant-amplitude
transform, the default when these runs were made (the "Default" columns and
rows below). For EMRIs, 0.1 is a diagnostic level, not a budget.

| Source | Default (`False`): reference / 1× / 10× | `linear_envelope=True`: reference / 1× / 10× | Moment mismatch at the reference |
|---:|---|---|---:|
| 0 | 0.0851 / 0.0840 / 0.0946 | 0.0277 / 0.0279 / 0.0274 | 1.68e-6 |
| 1 | 0.0311 / 0.0308 / 0.0337 | 0.0233 / 0.0235 / 0.0243 | 1.68e-6 |
| 2 | 0.1184 / 0.1257 / 0.0660 | 0.0103 / 0.0102 / 0.0118 | 1.97e-6 |
| 3 | 1.5121 / 1.5225 / 1.6040 | 0.0592 / 0.0602 / 0.0572 | 2.21e-5 |
| 4 | 0.0552 / 0.0558 / 0.0649 | 0.0206 / 0.0207 / 0.0258 | 1.68e-6 |
| 5 | 0.2471 / 0.2453 / 0.3393 | 0.0083 / 0.0084 / 0.0138 | 1.66e-6 |
| 6 | 0.3619 / 0.3652 / 0.3694 | 0.0178 / 0.0184 / 0.0182 | 1.89e-6 |
| 7 | 0.0243 / 0.0245 / 0.0257 | 0.0210 / 0.0212 / 0.0222 | 1.68e-6 |

These are weighted errors of the direct waveform against the cached dense
production pixels (`EMRITDIWaveform`, pyResponseTDI) at fixed parameters on the
36-day windows, with the FEW mode list of dense production. They combine the
Fresnel projection error with the on-the-fly response difference, which is
at most 3.39e-4 on these references. No heterodyne correction and no injection
enters. The 1× and 10× columns are the archived random-0 pilot proposals. Each
default reproduced the archived reference error of the post-fix catalogue
(0.0243–1.512) within relative 2e-10 and its frozen baseline pixels bit for
bit. The option changed only track days. Exact and zero days stayed bitwise,
and routes did not change: every source has 35 track days and one exact day,
except source 5 with five, three and one exact days at the three scales. On source 3, 0.0497 of the remaining error is the finite
harmonic band ([projection control](../../scripts/validation/emri_run2_results/moment_projection3.json)).
Every reordered three-row batch reproduced its singletons bit for bit.
[Eight paired receipts](../../scripts/validation/emri_signed_amplitude_results/head-04ea049f/)

The 240 catalogue proposals were rerun through the same comparison driver
with each option. The direct waveform of every proposal is scored against its
own dense production pixels. The diagnostic count has three code states:

| Code state | Proposals above 0.1 (diagnostic) | Worst | Median direct call on CPU |
|---|---:|---:|---:|
| Frozen pre-port code `6c7592cc`, before the detector-start fix (archived) | 209 / 240 | 2.603 | 0.362 s |
| `04ea049f`, default `linear_envelope=False` | 116 / 240 | 2.541 | 0.402 s |
| `04ea049f`, `linear_envelope=True` | **0 / 240** | **0.0696** | 0.464 s |

At `04ea049f` the default exceeds 0.1 on 1, 27, 30, 28 and 30 proposals of
sources 0, 2, 3, 5 and 6. With the signed moment, the largest error per source
ranges from 0.0266 (source 7) to 0.0696 (source 3). It reduced the error of
every one of the 240 proposals and left every route unchanged. The drop from
209 to 116 comes from the detector-start fix and the native port, not from
the moment. On the same proposals the moment's paired cost ratio is 1.13 at
the median (interquartile 1.10–1.20, worst source 5 at 1.30). The ratio of
summed direct time is 1.19. Both reruns reused the archived dense caches and
ran one process at a time. The peak RSS was 6.0 GB with the default and 6.8 GB
with the moment.
[Default sweep](../../scripts/validation/emri_run2_results/head-04ea049f/default/) ·
[Signed-moment sweep](../../scripts/validation/emri_run2_results/head-04ea049f/linear/)

```sh
# Run from the integration worktree. Use the FEW environment of the reproduction
# notes in emri_run2_results/README.md, without the frozen-source overlay.
uv run --no-sync python -Bu scripts/validation/emri_signed_amplitude.py --index "$i" \
  --phase-name staged --cache-dir "$dense_cache_dir" --scratch "$baseline_dir" \
  --revision 04ea049f --out "case-$i.jsonl"
uv run --no-sync python -Bu scripts/validation/emri_run2_sweep.py --phase compare \
  --coverage pilot|remaining --index "$i" --backend cpu [--linear-envelope] \
  --cache "$dense_cache" --out "compare$tag.jsonl"
```

The drivers pass the setting explicitly (`172e6ae7`): without `--linear-envelope`
they keep `linear_envelope=False`, as recorded, so these commands reproduce the
receipts under the new default.

### Comparison with the stored injections

The individually stored L1 XYZ signals went through the configured Run 2
filter and decimation chain before scoring on the 36-day grid. Filtering
from the original data origin preserves decimation phase. Doubling the
input after the window from four days to eight changed the weighted signals
by at most 5.22e-6.

| EMRI | Dense vs stored injection | Direct sparse vs stored injection | Direct sparse vs dense |
|---:|---:|---:|---:|
| 0 | 0.595 | 0.567 | 0.261 |
| 1 | 0.811 | 0.788 | 0.204 |
| 2 | 0.368 | 0.383 | 0.141 |
| 3 | 0.646 | 1.647 | 1.558 |
| 4 | 0.519 | 0.346 | 0.328 |
| 5 | 0.208 | 0.288 | 0.293 |
| 6 | 0.266 | 0.431 | 0.390 |
| 7 | 0.530 | 0.523 | 0.074 |

These are fixed-parameter weighted errors. The largest normalized mismatches
against the stored injections were 0.00249 for dense and 0.01662 for the
direct sparse waveform. Where the sparse model happens to be closer to an
injection, the two differences can partially cancel. The dense column
measures the baseline discrepancy already present in these windows.
[All eight records, including scores after day one](../../scripts/validation/emri_run2_results/brick_references.jsonl)

Repeating every direct reference with the rebuilt native projection changed the
pre-port pixels by at most 1.10e-8 in the weighted norm. The 284 track days,
four exact days and measured differences against the stored injections persisted.
[Paired native, dense and injection comparisons](../../scripts/validation/emri_run2_results/ported_direct_references.jsonl)

## Physical checks of the ports

On the integration checkout, the correction test exercises one accepted mixed proposal
and the reference for each backend. Source 0 uses both EMRI table and exact days.
MBHB 18 has changing support. The following two MBHB comparisons use the *same*
source parameters, offsets, full fallback and window. Each passed the implementation
parity checks. Only full knots met the physical budget for this proposal.

| MBHB 18, shifted onset | Weighted error against the full fallback | JAX difference from the array implementation |
|---|---:|---:|
| Intermediate response knots | 0.36418 | 8.5e-9 |
| Full response knots | 0.0021664 | 5.6e-9 |

EMRI 0 reproduced its stored reference byte for byte after a mixed call.
The regression suite also checks reordered and duplicate batches. An earlier JAX
CPU implementation changed the last bits of zero-offset pixels when the real FFT
was evaluated in differently shaped batches. The repaired CPU transform evaluates
each spectrum in the same shape.
The three records use the same CPU extension (`73d16c76…`) with compiled
support-edge sampling. Both MBHB comparisons exercised six reference-only and
six proposal-only samples. Their phase guards stayed inactive and their common
samples had matching clocks. Synthetic tests exercise guarded samples and
unequal clocks.
[EMRI correction](../../scripts/validation/correction_backend_results/signal_edges/emri.jsonl) ·
[Intermediate MBHB](../../scripts/validation/correction_backend_results/signal_edges/intermediate.jsonl) ·
[Full-knot MBHB](../../scripts/validation/correction_backend_results/signal_edges/full.jsonl)

For the standalone sparse EMRI waveform, the native and JAX frequency projections
and delayed responses agreed within 1.56e-11 in the weighted norm at the reference
and two mixed proposals on systems 0 and 5. Source 0 used harmonic tracks on all
36 days. Source 5 used 32 track days and four exact days at the reference. Every
tested row reproduced all its singleton pixels and labels in both tested batch orders.
An independent quadrature test covers a nearly stationary chirp crossing the join
between Fresnel approximations, where the old native calculation lost accuracy.
[EMRI 0 direct](../../scripts/validation/correction_backend_results/direct_emri0_cpu.jsonl) ·
[EMRI 5 direct](../../scripts/validation/correction_backend_results/direct_emri5_cpu.jsonl)

## Reference-free MBHB waveform

The direct branch (`feat-mbh-direct-stft`) records the 18 physical cases
on planner revision `fac6446c` in `docs/direct_stft/run2.md`. Three sources
each ran at two tolerances and three maximum subdivision depths. All 18 passed.
The largest per-segment relative L2 error against dense samples of the same
TDI tracks was 0.699 times the requested tolerance. Empty segments were zero.

On source 18 at depth one and tolerance 1e-4, the weighted error was
0.000123 against the on-the-fly waveform and 33.787 against the production
polarizations through pyResponseTDI. The two reference waveforms already
differed by 33.787, concentrated at the beginning of their signal. The extra
coherent-cancellation check made 19 full-cadence rebuilds on sources 15 and
18 relative to the intermediate planner. Across the 18 physical cases,
evaluation counts rose 28.6% relative to the earlier implementation at
`08f37f41`. On the 18 cached cases, full-depth counts fell 28.6% and all
the matched-accuracy cost checks passed. The cost trade-off depends on the
signal.

The default-policy census on the direct branch covers **all 20 catalogue
binaries**, each on a 47-day source-local window. Both array and native family
samplers passed on every source at depth one and tolerance 1e-4, with exact
zeros on empty reference segments. The largest relative segment error against
the on-the-fly waveform was 2.76e-5. Native and array direct differed by at
most 3.57e-17 in relative segment L2. The median number of member samples was
2.95% of dense (range 1.94–21.9%). This count excludes FFT and orchestration costs.

The window-convolved XYZ norm identified three cases the relative L2 test
allowed. At the default tolerance the weighted residual against dense on-the-fly
was **4.391, 1.418 and 0.214** on sources **7, 10 and 13**, respectively.
Each error was concentrated in the final live segment. Repeating just these
three at 1e-5 brought the residuals to 9.21e-5, 1.06e-5 and 0.00606.
Substituting the dense value of the last segment in the default results would
also yield errors below 0.00054, measured from the per-segment records. This
is a diagnostic substitution. A runtime policy would need to select the
segment from its physical support and include the full-cadence cost in timing.

The largest difference from production occurred on **source 19**. The direct
waveform differed from its dense on-the-fly control by 0.01856. That control
already differed from pyResponse by 833.326 (normalized mismatch 0.02772).
The first live segment, index 27, contributed 832.986 to the weighted norm.
A separate comparison using the integration checkout reproduced the same error,
mismatch and all the segment residuals. Both waveforms started at 5e-5 Hz and
their first intrinsic times differed by only 1.20 s, but the on-the-fly XYZ
channels first became nonzero 14,505 s earlier. Segment 27 accounted for
99.918% of squared error. The residual excluding it was 23.79. This localizes
the largest discrepancy to the response onset. The comparison used the
configured production response buffer and different Phenom coarse-graining
settings. Isolating their individual effects requires separate controls.
[Cross-branch measurement and clocks](../../scripts/validation/correction_backend_results/mbhb19_response_baseline_cpu.jsonl)

The per-source records and repeat sweeps are in
`docs/direct_stft/catalogue-fac6446c/` and `docs/direct_stft/weighted-fac6446c.md`
on `feat-mbh-direct-stft`.

A synchronized GPU benchmark is needed to choose among methods at
comparable accuracy. [GPU runs](gpu-validation.md) ·
[Implementation boundaries](porting.md) · [Consolidation sequence](consolidation.md)
