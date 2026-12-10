# Run 2 waveform validation

The catalogue comparisons use the time and frequency labels of the production STFT
and its window-convolved XYZ inverse noise covariance, including cross-channel terms.
Weighted error means ‖h₁ − h₂‖ at fixed physical parameters and alignment.
Mismatch measures normalized overlap and can be small even when a loud source
has appreciable absolute error. The MBHB acceptance budget is 0.1 at both proposal
scales. For EMRIs, 0.1 is a diagnostic level.

## What each comparison measures

| Comparison | Interpretation |
|---|---|
| Array, compiled and JAX implementations of one method | Numerical changes caused by execution backend, plus checks of reference identity, routing and placement |
| Heterodyne versus an independently called fallback | Error of interpolating the change in the waveform |
| Direct STFT versus the dense transform of the same tracks | Error of the time-frequency approximation |
| Direct or all-exact waveform versus polarizations through pyResponseTDI | Combined waveform and response discrepancy from the configured dense production calculation |
| Calculated reference versus the individually filtered stored L1 source | Agreement with the catalogue injection, including generator, response and observation boundaries |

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

The separate reference-free MBHB branch contains the matched tolerance/depth study
in `docs/direct_stft/run2.md`. A synchronized GPU benchmark is needed to choose
among methods at comparable accuracy. [GPU runs](gpu-validation.md) ·
[Implementation boundaries](porting.md) · [Consolidation sequence](consolidation.md)
