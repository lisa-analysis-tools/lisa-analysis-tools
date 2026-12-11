# Common STFT interface for EMRI and MBHB waveforms

The inference caller needs XYZ pixels, their time and frequency labels, and a way to generate an independent template at any proposal. The interpolation and response calculations can differ by source. This plan covers the integration branch, the reference-free MBHB work in `feat-mbh-direct-stft`, and the geometry in `feat/stft-overlap`.

| Calculation | EMRI | MBHB |
|---|---|---|
| Independent dense control | `EMRITDIWaveform`, FEW polarizations through pyResponseTDI | `PhenomTHMTDIWaveform`, PhenomTHM polarizations through pyResponseTDI |
| Reference-free STFT | `EMRISparseSTFTWaveform` projects linearized harmonic tracks with Fresnel integrals. It classifies segments as tracks, exact or zero. | `MBHDirectSTFT` partitions the TDI tracks into cells, mixes to a bin, and adds short FFTs. Full-cadence cells retain rapidly varying signal. Available on the direct branch. |
| Heterodyned STFT | `emri_heterodyned_template` uses banded reference spectra and quadratic corrections. Coverage, the exact tail, the optional maximum band width and a negative-frequency image entering the band determine which segments are exact. | `mbh_heterodyned_template` supports sparse envelope ratios and native Hermite corrections. The response-knot density is independently adjustable for the latter. |
| Proposal fallback | Callable generating the complete template. Pinning the reference harmonics makes a controlled comparison. Free selection is a separate scientific test. | The full on-the-fly waveform supplies the native Hermite reference and fallback. The sparse-ratio factory can use a grid-compatible alternative. |

An exact segment is a local construction decision *within* one accepted waveform. A proposal fallback recomputes the whole row. Record both. Record table width, block size and peak memory separately. The temporary-element budget controls how many segments are transformed together, down to one segment per block.

## What the reference-free EMRI already does

The public STFT entry point builds device-compatible cubics from FEW's sparse holder, evaluates TDI harmonic tracks, and accumulates their contributions in frequency bins. It can fill exact segments using the TDI-on-the-fly response or mode-summed polarizations through the production response. Its `compute_tdi_channels` method evaluates exact samples. To measure the approximation, call the waveform with a positive `cubic_tol` and record `last_segment_mode`. A run with `cubic_tol=-1` is an exact-fill control.

The historical 36-day plunge fixture reported a noise-weighted mismatch of about 9.1e-6 at `cubic_tol=0.03` and 1.0e-6 at 0.003 with production-response fill. That fixture used different weighting and segment geometry from Mojito Run 2. Earlier two-year GPU timings (roughly 0.97 s sparse and 0.27–0.30 s dense for one system) predate the compiled mode sum and batched front end. Use the current catalogue controls for accuracy and a synchronized GPU run for throughput. [Historical measurements](../emri/sparse_stft/results.md)

## Integration sequence

The Run 2 response comparison precedes the branch consolidation. Preserve the
sample support and detector clock for a given response, then compare its
time samples, the transform of those same samples, and the final approximated
pixels separately. A direct-transform tolerance cannot correct a different
detector response. MBHB 19 demonstrates both effects: after the support and
merger-grid fixes the reference-free transform differed from dense on-the-fly
by 0.000155 and from production by 0.5641.

The bounded MBHB production-cadence option returns corrected *summed XYZ* on
integer detector samples. On the direct branch every window intersecting the
merger uses those samples. Overlapping windows share one corrected timeline
and apply their own weights. On MBHB 19 the direct transform at the reference
differed from its independent bounded dense control by 0.0000331. Both
differed from configured pyResponse by 0.53148. On source 3 the same errors
were 0.00204 for the transform and 0.00655 for the dense response. These
CPU controls are recorded in `docs/direct_stft/bounded-response.md` on
`feat-mbh-direct-stft`. EMRI exact fill can share the integer sample and
window placement while retaining its own harmonic selection and emission boundary.
[Run 2 response measurements](response-parity.md)

1. **Fix the comparison contract.** For a given source, reuse its physical offsets, mode policy, detector orbit, data epoch and settings across methods. Report the norm of the pixel difference in the full window-convolved XYZ inverse covariance and the normalized mismatch. At both proposal scales measure heterodyne versus its own independent fallback, direct versus dense, and each versus an injection where available. Record the fallback's error at the reference. These comparisons answer different questions even when the zero-offset heterodyne exactly reproduces its reference.
2. **Share the grid and placement first.** Construct one grid from the analysis settings with integer segment-start samples, sample cadence, segment length, actual window values, first frequency bin and band length. Compare to `dt * rfft(window * samples)` with phase origin at each segment start. Preserve the waveform tuple `(pixels, start_freqs, start_times)`, with full-grid pixels of shape `(rows, 3, segments, bins)` after placement. For a local row, validate its frequency and time labels against the common bin and start arrays before placing it. Test nonzero epochs, shifted onsets, a partially covered segment, a band away from DC and a row entirely outside the data.
3. **Carry row identity and diagnostics through each adapter.** Use stable component keys and preserve summation order. FEW needs the harmonic indices, signed amplitude, residual phase and trajectory support. PhenomTHM needs mode identity, both carrier orientations, response-envelope phase and the mode-specific onset and end. Keep these mappings in the source adapters. Expose row route and reason, grid, number of active components, retained bins or knots, exact segments or full-cadence cells, memory policy and backend. Repeat a system as a singleton, inside a reordered batch and beside a fallback row. Require identical pixels and labels for that system on the same backend.
4. **Integrate the direct MBHB implementation behind the existing callable.** Start on a local integration branch after the direct branch's onset, bounds and catalogue checks pass. Compare its dense-cell limit with the on-the-fly STFT and compare both against pyResponseTDI. Preserve `h0 = fallback(reference)` at zero offset. Today the native Hermite factory explicitly requires the same waveform object for reference and fallback. Substituting a direct template requires either building its correction against that exact generator or demonstrating the reference difference and accounting for it in the returned template. Keep native and sparse response-grid modes selectable until matched-error GPU timings are available.
5. **Integrate overlap once for all callers.** Take the hop, segment starts and symmetric or periodic window from `STFTSettings` on the overlap branch. That branch supports contiguous segments and overlap factors of at least three. `SegmentGrid.place` currently assumes contiguous segments, and the direct EMRI waveform enumerates starts in units of a full segment. Replace those assumptions together. Test overlap 1 and 4 for stationary signals, a moving onset and a plunge near a boundary. Compare every overlapping segment with an independently windowed dense FFT, including repeated use of the same sample in adjacent segments. Keep the likelihood's redundancy and log-determinant weights in the analysis-domain layer.
6. **Choose production defaults from matched measurements.** Record reference build time and memory separately from warmed proposal time. Compare all retained methods at the same physical proposals, acceptance budget and batch sizes 1, 4, 8 and 16. Include fallback work, host transfers and synchronization. Report the fraction routed to each method and the worst *accepted* residual. Require CPU, JAX and CUDA parity at the track-data boundary with the external waveform generators held fixed.

The first integration can share grid construction, controls and route reporting. Keep the EMRI band accumulator and the MBHB cell planner separately replaceable. Their failure modes (a changing harmonic list or a fast plunge, and a moving onset or merger) need different fixtures and different fallback decisions.

A local three-way merge preview against the direct branch at `1ea7be46`
identified eight conflicts. Four involve native/JAX registration (CMake, the
backend slots, detector bindings and the JAX loader). Keep the kernels from both
branches and exercise each public factory in the same build. Three involve Run 2
validation (the STFT preset, the noise helper and its test). Compare their grid,
convolved covariance and weight normalization numerically before keeping one
implementation. The eighth is the task ledger. A separate preview against the
overlap branch at `02becf37` identified `domains.py` and `sources/waveformbase.py`.
Resolve the overlap geometry after the direct MBHB merge so all four waveform
paths can run the same placement checks.

At three XYZ channels and 8,631 bins, a 713-segment complex128 template occupies
282 MiB per row (4.40 GiB for 16 rows) before reference tables or FFT workspace.
Use that geometry for a separate memory test on the GPU box. If full-grid output
dominates, a common block iterator can emit labelled segments directly to the
likelihood. Check its accumulated inner products against the materialized templates
before adopting it for either source.

On the reference-free EMRI side, test one concrete extension on the shared
grid: carry the signed amplitude derivative into the first Fresnel moment
on each track day. A sampled linear-amplitude control reduced direct-model
error against the same fitted tracks by factors of about 48 and 101 on the
two worst catalogue references. At a null, compute the amplitude and
derivative contributions separately. The existing fractional slope requires
division by the midpoint amplitude. Compare against a densely sampled linear
track and an unapproximated track before rechecking the catalogue, including
the first-day production-response boundary. [Measured controls](run2-validation.md)

For EMRI heterodyning, keep the choice of FEW harmonics visible in both the
reference and the fallback. In the 240-proposal catalogue comparison, all
12 one-step excursions above 0.1 against the free-harmonic control coincided
with changed mode lists. At ten steps, 14 accepted cases still exceeded 0.1
with unchanged lists. Test a mode-change fallback or a correction for added
and removed harmonics separately from an additional interpolation-error check.
Choose between these on the worst accepted error *and* the fraction of proposals
that keep the fast path. Calibrate on these offsets and verify on held-out
directions and a plunging window before selecting a default. [Eight-source sweep](../../scripts/validation/emri_run2_results/SUMMARY.md)

## Evidence for the first integration

The direct MBHB branch has now exercised 18 Run 2 cases, crossing three catalogue systems,
two tolerances and three maximum cell depths. All passed against dense samples of the same
TDI tracks. On those systems, the weighted differences between the on-the-fly and production
polarization responses ranged from 0.87 to 33.79. Keep both controls when connecting a
direct MBHB waveform as a fallback. The branch includes an array, C++/CUDA and JAX family
sampler behind the same executor and a common dense oracle. The measured cases and their
settings are in `docs/direct_stft/run2.md` on `feat-mbh-direct-stft`.

The 20-source depth-one census adds two integration checks. First, calibrate
full-cadence merger or end-of-support segments on noise-weighted error. All
20 met relative segment tolerance 1e-4, but sources 7, 10 and 13 exceeded
0.1 against their own dense tracks, almost entirely on their final live day.
A source-specific exact-segment decision can use the same grid and diagnostics
as EMRI exact fill. Test it across overlap and when signal termination falls
between samples. Second, align the on-the-fly and pyResponse onset semantics
before changing a production fallback. On source 19 the direct transform
agreed with its own tracks within 0.019 while the two reference waveforms
differed by 833 on both branches. The first nonzero on-the-fly XYZ sample
precedes the production sample by 14,505 s. Vary prehistory, response buffer
and coarse sampling independently, then compare both paths to the stored
injection. [Physical comparisons](run2-validation.md)

For the heterodyned MBHB path, the same shifted-onset proposal on source 18 gave
‖h − h_fallback‖ = 0.364 with the intermediate grid and 0.00217 at full knot
density. On a *different* mixed direction for the same source, full knots gave
6.86e-7 and 5.36e-5 at 1× and 10×. Stride four gave 0.0520 and 0.10024;
the sparse ratio gave 1.083 and 0.982. The JAX batch of four included duplicates
and agreed byte for byte with singleton and reversed calls. These cases support
keeping the full-knot control beside the sparse options when measuring GPU throughput
at the 0.1 error budget. [Moving onset, full knots](../../scripts/validation/correction_backend_results/mbhb18_cpu_full.jsonl) ·
[Batched mixed proposals](../../scripts/validation/correction_backend_results/mbhb18_jax_batch.jsonl)
