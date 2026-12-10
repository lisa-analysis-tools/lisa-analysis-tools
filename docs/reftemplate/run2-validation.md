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
