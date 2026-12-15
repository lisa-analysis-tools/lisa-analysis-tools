# Production response comparisons on Mojito Run 2

The production reference uses FEW or PhenomTHM polarizations through pyResponseTDI.
The comparison uses identical physical parameters, an absolute detector clock and all
three XYZ channels. The catalogue windows span 36 days for EMRIs and about 47 days
for MBHBs. The norm uses the full window-convolved Run 2 inverse noise covariance.
It measures the waveform difference at fixed time, phase and amplitude. No response
cutoff is applied.
[Per-source reference, proposal, change and injection measurements](response-catalogue.md)

The stored L1 XYZ data were filtered independently, with the decimator aligned
to the source's physical 5 s grid. Across the 20 MBHBs the distance from
configured production to the stored injection ranged from 0.0807 on source 14
to 4.948 on source 2. Doubling the available filter context changed a filtered
injection by at most 0.000883. Source 14 had enough surrounding data for a
two-day versus four-day check. The other 19 used four versus eight days.

The original 20-source MBHB catalogue separates two effects. The largest
segment residual was at onset for sources 15, 16, 18 and 19. For each of the
other 16 it was on the merger day. For example, on source 7 imposing the
measured production support left the full residual at 4.7984. On source 18
the same control reduced 33.787 to 2.446. Source indices here are zero-based.

On all 20 sources, applying the production support and the ±120M output-knot
refinement reduced the median reference difference from 3.717 to 0.449.
The reference difference increased on sources 0, 1, 2, 4, 5 and 10. The
largest remaining difference was 14.013 on source 3. For 16 sources the
largest squared-error contribution still came from the merger day. The
largest disagreement in a predicted change was 0.494 at 1× (source 19) and
3.728 at 10× (source 3).

The bounded merger, `merger_response="production"`, computes the delayed links
at production cadence near merger: the finite receiver of order `merger_order`
(default 20) at the data `dt`, with no 5 s restriction. It is now the waveform's
default, together with `response_epoch="merger_day"`; opt out with
`merger_response="onfly"` and `response_epoch=None`. It requires `buffer_time`
(the pyResponse buffer); without it the constructor raises "PhenomTHMTDIOnFlyWaveform
defaults to merger_response='production', which needs the production buffer: pass
buffer_time=<the pyResponse buffer_time in seconds>, or opt out with
merger_response='onfly'." The measurements below ran it on the CPU on the ordinary
clock (`response_epoch=None`). Against configured production
it reduced the absolute error for all 20 reference waveforms and all 40 mixed
proposals. The reference median was 0.0187, with a range of 0.00248–0.531.
The median disagreement in the predicted change was 0.0196 at 1× and 0.0227
at 10×. Source 19 had the largest change errors, 0.472 and 0.493. Source 8
was the one change comparison that increased, from 0.01304 to 0.01341 at 1×.
The full-knot Hermite correction, the template default (`method="native_hermite"`),
uses this same waveform for its reference, proposals and fallback, all on the
reference's merger day. A `NativeKnotGrid` thins only the correction fits; the
reference template and fallback keep all their knots and the bounded receiver.
`method="sparse"` needs `merger_response="onfly"`: the
bounded merger refuses the raw tracks (`build_tdi_tracks`, `evaluate_tdi_tracks`).
The direct STFT still uses the ordinary on-the-fly response.
[Bounded merger results, including the independent injection joins](../../scripts/validation/response_parity/production_merger/README.md)

At a second cadence, 2.5 s (the stored data's own, not decimated), the defaults were
compared with dense production built at 2.5 s on sources 19 and 17, at the reference and
the same 1× and 10× proposals. The constructor accepted the 15,000 s buffer; the order-20
receiver needs 2,052.5 s at 2.5 s. The Run 2 noise helper is tied to the 5 s cadence and
its decimation filters, so the weights are the Run 2 XYZ sensitivity at 2.5 s with no
filter response at all (no 1e-5 Hz highpass, 0.1 Hz lowpass or decimation filter) and no
alias term (the `psd.yaml` injection, zero foreground). Both
objects use the same weights: the numbers compare the defaults with the opted-out object
(`merger_response="onfly"`, `response_epoch=None`), not with the 5 s values above in
absolute value. Each cell gives defaults / opted out.

| Source | Reference | 1× change | 10× change |
|---:|---:|---:|---:|
| 19 | 0.3424 / 0.5644 | 0.003424 / 0.4940 | 0.03153 / 0.5168 |
| 17 | 0.02037 / 0.1116 | 0.002083 / 0.1254 | 0.002772 / 0.1553 |

The defaults have the lower error at every point, both before the merger and on the
merger day. Before the merger, source 19 gives 0.3159 / 0.5415 at the reference and
0.03149 / 0.5024 in the 10× change. On the merger day it gives 0.1321 / 0.1592 and
0.001576 / 0.1212. The 10× change error of the defaults stays below 0.1 on both sources.
By `/usr/bin/time -l` wall clock, imports included, source 19 took 48.2 s with a peak RSS
of 4.24 GB, and source 17 took 99.2 s with 8.39 GB and a peak memory footprint of 11.8 GB.
The receipts' `elapsed_s` are 44.8 s and 95.0 s.
[Second-cadence receipts](../../scripts/validation/response_parity/mbhb_output_results/cadence-2p5s/row-19.jsonl)
· [Source 17](../../scripts/validation/response_parity/mbhb_output_results/cadence-2p5s/row-17.jsonl)

## What this measures for a heterodyne

Let $A$ be production, $B$ the on-the-fly waveform and $H$ the result of the
heterodyne. At any proposal, $H-A=(H-B)+(B-A)$. The two waveform differences
add before taking the norm. Their norms alone cannot establish the total error.
At the reference a heterodyne that exactly returns $B_0$ inherits its entire
production discrepancy. With a production anchor, the corresponding diagnostic is
$A_0+(H-H_0)$. This cancels the reference discrepancy and retains any error
in the predicted change. It can be measured by evaluating production at both
parameter points.

## MBHB 19

The two intrinsic series began 1.20 s apart. The first nonzero on-the-fly XYZ
sample appeared 14,505 s before production's. The production response discards
its first 15,000 s on its uniform detector clock. The original on-the-fly fit
started near the sky-delayed first mode knot, and its coarse output spline also
overshot the raw response during onset.

| Before-fix control | Noise-weighted difference |
|---|---:|
| On-the-fly versus production, full window | 833.326 |
| Same two outputs, first live day only | 832.986 |
| On-the-fly with production's measured output support, full window | 23.794 |
| Same support control, first live day only | 0.0383 |
| Production versus the filtered L1 injection | 1.859 |
| On-the-fly versus the filtered L1 injection | 833.409 |
| Production after supplying 15,000 s of extra zero input history versus the injection | 44.065 |

The independent injection favors the configured production boundary on this source.
Changing only the filter context from four to eight days changed the measured
injection by 0.0000183. This check aligns the decimator to the source window's
5 s lattice, which begins on an odd sample of the stored 2.5 s stream.

The remaining difference is concentrated near merger. The original output spline
gave 23.788 on the merger day. Evaluating the delayed response at each detector
sample with the same coarse intrinsic modes gave 0.1474. Putting those coarse
polarizations through production instead gave 0.1320. Holding the coarse modes
fixed, the two response operators differed by 0.0657 on that day. These norms
come from separate paired evaluations.

At the archived one-step mixed proposal the original baseline discrepancy was
833.282. Subtracting each generator's own reference still left a discrepancy of
0.8393 in the change, compared with a production change of 0.7827.

With the production support and the merger refinement at `4d145794`, the full
reference discrepancy fell to 0.5641 (mismatch 1.33e−8). Both heterodynes
reproduced their on-the-fly reference bit for bit. Each column below is a
separately evaluated noise-weighted difference, using the original production
grid at the archived mixed proposal.

| Proposal | On-the-fly vs production | Disagreement in change from reference | Full-knot heterodyne vs on-the-fly | Sparse heterodyne vs on-the-fly | Sparse heterodyne vs production |
|---|---:|---:|---:|---:|---:|
| 1× | 0.556 | 0.494 | 8.94e−11 | 0.962 | 1.055 |
| 10× | 0.544 | 0.517 | 1.08e−10 | 1.025 | 1.097 |

Using a production reference with the full-knot correction left errors of
0.494 and 0.517. At 1×, evaluating the change with the coarse intrinsic modes
through pyResponse gave an error of 2.80e−5 against production. Changing the
projection of those modes to on-the-fly at the detector samples changed the
answer by 0.0881. Replacing that sampled response with the fitted detector
output changed it by a further 0.491. The last measurement includes any
differences at the supported edges. This identifies the largest contribution
in this proposal. Both sparse proposals were accepted and exceeded the 0.1
heterodyne-versus-fallback budget.
[Paired waveforms and operator controls](../../scripts/validation/response_parity/mbhb19-heterodyne-4d145794.jsonl)

## Two other mixed-proposal controls

On source 3 the full-knot correction reproduced its fallback to within 5.7e−10,
while the fallback differed from production by 14.013 at the reference.
Anchoring the predicted change to production gave errors of 0.0269 and 3.728
at 1× and 10×. On source 18 the corresponding reference discrepancy was
0.0588 and the anchored errors were 0.0462 and 0.0615. For both sources the
sparse guard selected the fallback at both proposals. In these four cases the
returned sparse waveform had zero measured difference from its independently
evaluated fallback. The production anchor is an offline diagnostic of the predicted
change. [Source 3](../../scripts/validation/response_parity/mbhb03-heterodyne-dc5f9ccd.jsonl) ·
[Source 18](../../scripts/validation/response_parity/mbhb18-heterodyne-6b06df6f.jsonl)

For MBHBs 2 and 3, sending the on-the-fly model's *incident polarizations*
through the configured production response reproduced the production template
to 3.33e−5 and 6.52e−5, respectively. Using direct on-the-fly detector
samples from those same modes left merger-day differences of 7.13 and 14.01.
Replaying the six links independently localized most of the cadence dependence
to their delayed combination into XYZ. A production response computed on a
bounded merger window reproduced most of the missing signal. Its width matters:
on source 2 a hard replacement over ±60 total-mass times increased the residual
to 76, while ±512 reduced it to 0.00563. The configured production and
corrected model are also compared separately with the stored source injection.
[Fixed-input, link and merger-window controls](../../scripts/validation/response_parity/light-projection.md)

The tapered local response uses the full configured 5 s calculation within
256 total-mass times of merger and blends it into the ordinary on-the-fly
response by 512. The 47-day reference differences became 0.00573 on source 2
and 0.00655 on source 3. At the two mixed proposals the worst absolute
difference was 0.00659. The worst error in a predicted change was 0.00922.
Each proposal used its own incident modes and physical clock. The local
receiver processed fewer than 4,000 incident samples per source. These runs used
the configured 5 s data; the waveform has no 5 s restriction: the receiver runs at
the data `dt` with order `merger_order` (default 20).

Increasing the detector cadence tests a different physical question. With
the production exterior held fixed, the filtered high-cadence merger on
source 2 had a distance of 3.044 to its stored injection. Configured 5 s
production had a distance of 4.948. On source 3 the corresponding distances
were 0.433134 and 0.433144. Reproducing configured production and improving
agreement with an injection can favor different merger treatments.
[Mixed-proposal and injection measurements](../../scripts/validation/response_parity/bounded-proposals.md)
· [Independent clock and aliasing controls](../../scripts/validation/response_parity/tdi-clock.md)

On source 19 a separate test kept every physical knot and detector sample
fixed and moved the response's internal time origin near merger. The
fit-versus-direct difference fell from 0.5494 to 0.3392. This identifies
absolute-clock precision as one contributor. The larger share of the
original fit error was in the inspiral, on days 28–33. The public catalogue
used the original absolute clock. The waveform's default is now
`response_epoch="merger_day"`: each row's origin is
`rint((waveform_t0 + merger_time) / 86400) * 86400`, the day boundary nearest
its own merger. `waveform_t0` alone would not do: Run 2 sets it to
97729089.327664 s for every source, 92-713 days before the mergers. A
heterodyned template keeps its reference's day for every proposal and the
fallback. `response_epoch=None` restores the absolute clock.
[Fixed-knot clock and output-density controls](../../scripts/validation/response_parity/row19-output-fit.md)

## What changed for the eight EMRI references

The original all-sample on-the-fly responses differed from dense production
by 0.0656–0.323 on the 36-day windows. Including production's detector-start
discard reduced the range to 2.72e−5–3.39e−4, with a median of 9.03e−5.
The largest residual was on source 4. Each comparison includes the opening
day and uses all 622,080 detector samples. All eight windows precede plunge.

The reference-free sparse waveform uses a Fresnel approximation within each
track segment. Its post-fix errors were 0.0243–1.512 on the same references,
with the largest on source 3. In the source 3 measurement 35 days used tracks
and one used exact time samples. Switching the exact day between windowed
pyResponse and on-the-fly changed the reported full-window error by less than
1e−9. Existing fixed-track experiments identify variation of the signed
amplitude within a day as the leading approximation on sources 3 and 6.
Holding the opening day's exact pixels fixed and sampling a linearly varying
signed amplitude on the other 35 days gave errors of 0.03210 and 0.00357
against production, respectively. These are ordinary FFT controls for a
future sparse first-moment implementation.
[Source 3 reference](../../scripts/validation/emri_response_results/after3.jsonl)
· [Post-fix signed-amplitude controls](../../scripts/validation/emri_run2_results/sensitivity.md)

The eight stored injections give an independent reference at the catalogue
parameters. The dense-production distances to those injections span
0.2080–0.8114. Substituting the corrected all-sample on-the-fly waveform
changed any of the eight *distances* by at most 2.78e−6. This is the change
in a norm against a third signal. The pairwise response differences are the
separately measured 2.72e−5–3.39e−4 above. Regenerating the filtered injections
reproduced every earlier dense-production score; doubling the filter context
changed the weighted injection by at most 5.22e−6.
[Three-way injection comparisons for all eight sources](../../scripts/validation/response_parity/emri-injections.jsonl)
