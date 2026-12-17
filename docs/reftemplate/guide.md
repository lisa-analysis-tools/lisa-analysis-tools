# Templates heterodyned with a reference

`lisatools.reftemplate` builds the template of a proposal as `h = h0 + dh`: `h0` is the template of
one reference point, computed once, and `dh` is a correction computed from the proposal's slow
quantities at a few times (the nodes). A row whose correction cannot be trusted is computed by the
fallback, a full template generator (by default the waveform itself). The object is called like
the waveform and returns what it returns, `(template, start_freqs, start_times)` on the full STFT
grid of the data.

Both source factories accept `correction_backend`. Use `"array"` for the NumPy/CuPy control,
`"native"` for the compiled CPU or CUDA implementation, and `"jax"` to run the correction and
supported response operations in JAX from the external generator's tracks. The default,
`"auto"`, uses the registered native correction kernels when available. Choose the MBHB
algorithm separately: `method="native_hermite"` with full knots is the default (a
`NativeKnotGrid` can thin its response grid), and `method="sparse"` needs a waveform built with
`merger_response="onfly"`. [Port coverage](porting.md) · [JAX examples](jax.md)

`PhenomTHMTDIOnFlyWaveform` has two defaults. `merger_response="production"` is the bounded
merger: the finite pyResponse receiver of order `merger_order` (default 20) at the data `dt`
(there is no 5 s restriction). `response_epoch="merger_day"` runs each row's delayed response on
its own clock, with origin `rint((waveform_t0 + merger_time) / 86400) * 86400`, the day boundary
nearest that row's merger. `waveform_t0` alone is not the origin: Run 2 sets it to
97729089.327664 s for every source, 92-713 days before the mergers. Opt out with
`merger_response="onfly"` (the ordinary output splines everywhere) and `response_epoch=None`
(the ordinary absolute clock); a float fixes one origin. The bounded merger needs `buffer_time`
(the pyResponse buffer, 15000 s in Run 2); without it the constructor raises "PhenomTHMTDIOnFlyWaveform
defaults to merger_response='production', which needs the production buffer: pass
buffer_time=<the pyResponse buffer_time in seconds>, or opt out with merger_response='onfly'."
Under the bounded merger `build_tdi_tracks` and `evaluate_tdi_tracks` raise. A heterodyned template
runs its reference, every proposal and the fallback on the reference's merger day.

Each template is a sum of components (EMRI harmonics, MBHB modes); in each TDI channel a component
is `Re[E exp(i Psi)]`, with the carrier `Psi` increasing in time and the envelope `E` complex and
slow (its tracks). A proposal enters `dh` through `zeta = E exp(i (Psi - Psi0))` at the nodes
(`E0`, `Psi0`: the reference's). `SegmentTables` (EMRIs) works per STFT segment from stored spectra
of the reference's phase factor, and uses the proposal's exact time series on the few segments near
the end of the reference's tracks. `DenseTracks` (MBHBs) splines `zeta / E0` from the nodes to every
sample, multiplies it into the reference's tracks and applies the waveform's STFT.

```python
# An EMRI (FEW)
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform
from lisatools.sources.emri.reftemplate import emri_heterodyned_template
few = dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS))
wf = EMRISparseSTFTWaveform(
    orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu", waveform_kwargs=few,
    waveform_class="FastKerrEccentricEquatorialFlux", waveform_t0=2e7 - 86400.0,
    data_td_settings=TDSettings(N=51840, dt=10.0, t0=2e7), sampling_frequency=0.1,
    tukey_alpha=0.5, stft_dt=21600.0, freq_min=1e-4, freq_max=3e-2, cubic_tol=-1.0,
    fallback_via_polarizations=True)
het = emri_heterodyned_template(wf, pin_fallback_modes=True)
# m1, m2, a, p0, e0, x0, dist, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, ra, dec: all positional
theta0 = (1e6, 10.0, 0.9, 9.5, 0.3, 1.0, 1.0, 0.5, 2.0, 0.3, 0.0, 1.2, 1.1, 0.4)
het.set_reference(*theta0, mode_selection_threshold=1e-3)
batch = [[v, v] for v in theta0]  # B = 2 rows: one (B,) sequence per parameter
template, start_freqs, start_times = het(*batch, mode_selection_threshold=1e-3)
het.last_heterodyned, het.last_reason, het.last_drift  # per row of the last call

# An MBHB (phentax), with the first two imports above
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
DAY, DT, T0 = 86400.0, 5.0, 97729089.327664
wf = PhenomTHMTDIOnFlyWaveform(
    waveform_kwargs=dict(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                         coarse_grain=True, atol=1e-12, rtol=1e-12),
    Tobs=30 * DAY, waveform_t0=T0, orbits=EqualArmlengthOrbits(force_backend="cpu"),
    data_td_settings=TDSettings(int(30 * DAY / DT), DT, t0=T0, force_backend="cpu"),
    tdi_generation="2nd generation", tdi_channels="XYZ", sampling_frequency=1.0 / DT,
    start_freq=2e-4, use_reference_time=True, stft_dt=DAY, freq_min=1e-5, freq_max=0.1,
    buffer_time=15000.0,  # required by the default bounded merger
    force_backend="cpu")
het = mbh_heterodyned_template(wf)  # native_hermite, full knots, the reference's merger day
# m1, m2, s1z, s2z, dist, phi, inc, psi, ra, dec, t_merge: all positional
theta0 = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * DAY)
het.set_reference(*theta0)
template, start_freqs, start_times = het(*[[v, v] for v in theta0])
```

## Choosing the fallback

`h0` is the fallback's template at the reference and `dh` is exactly zero there: `het(*theta0)` is
`het.fallback(*theta0)` bit for bit. `set_reference` raises if the reference fails its own rule.
For EMRI, since 2026-12-17, `h0` is always the fallback's template on the reference's harmonic
list (`mode_selection=tracks_of.modes`), as the correction is relative to it; the identity then
holds with `pin_fallback_modes=True` (the default), and with `pin_fallback_modes=False` only at
`reference_threshold_factor=1`. A custom EMRI `fallback=` must accept `mode_selection` either way.

- EMRI: the default is the waveform. With `cubic_tol=-1` every segment comes from the exact time
  series; with the sparse fill (`cubic_tol > 0`) the fallback's own fill error is frozen at the
  reference inside the validity rule. `fallback=` takes the dense `EMRITDIWaveform`.
- EMRI, `pin_fallback_modes=True` (recommended for sampling): while a reference is set the fallback
  takes the reference's harmonic list, as the heterodyned rows do. Otherwise it selects its own, and
  where it differs (4 of 15 proposals at one step, 36 d source) its template is `err` 0.6-2.7 away.
  Since 2026-12-16 this is the default; `pin_fallback_modes=False` gives the free selection.
  Since 2026-12-17 the reference's list is selected at `reference_threshold_factor = 0.01` times the
  `set_reference` call's `mode_selection_threshold` (its keyword, else FEW's call default): on 30
  Run 2 proposals it always held the proposal's own list and beat the free selection on 30/30
  (median error ratio 0.099), see `scripts/validation/emri_run2_results/mode_margin/README.md`. It
  costs on CPU 2.6x the harmonics, 1.6x the fast-path call, up to 2.75x the reference setup and up
  to 354 MB of reference tables (GPU unmeasured); `reference_threshold_factor=1` keeps the call's
  own list.
- MBHB: the default is the on-the-fly waveform, run on the reference's merger day once a reference
  is set; `fallback=` takes the dense `PhenomTHMTDIWaveform` on the same STFT grid, with
  `method="sparse"` and `merger_response="onfly"` (native Hermite accepts only `fallback=None`
  or the waveform itself). With `node_grid=marching_node_grid(a=1)` the on-the-fly waveform is
  twice as fast, but each proposal marches its own nodes (`err` 8.2e-2 at ten steps, near the
  merger).

## Row validity for EMRI tables and the sparse MBHB method

`het.last_reason` gives per row `"heterodyned"` or the first rule failed: `"tracks"` (e.g. another
harmonic list), `"components"`, `"span"` (tracks short of what the backend needs), `"limit"` (signal
where the backend cannot place it, such as a mode that is exactly zero in the reference: a face-on
or equal-mass MBHB reference), `"not finite"` (at a node or in the template), `"drift"`: the largest
change of the phase of `zeta / E0` between neighbouring nodes, counted where both envelopes exceed
1% of that pair's peak.

- `max_drift` (default 0.6 rad) selects rows for fallback when their node-to-node drift exceeds the threshold. Measure weighted waveform error separately.
- EMRI `tail` [s], default 64800 (18 h): segments within `tail` of the end of the reference's
  tracks are computed from each proposal's exact time series. `n_side`, default 60: bins kept on
  each side of a harmonic's track in the tables (not the waveform's own `n_side`), calibrated for a
  Tukey window with alpha 0.5. With `overlap > 1` pass the overlapping fallback and its `window`.
- MBHB `edge_margin` [s], default 300: a proposal's tracks must cover the reference's span less
  `edge_margin` at each end, and its signal stay within that span plus `edge_margin`. `a`, default
  2: the nodes are marched along the reference's modes (Cornish, arXiv:2609.28316, Sec. II.3), every
  tolerance scaled by `a`. `refine`, default 0.1, adds sample times to the reference's grid where
  its TDI envelope varies quickly, including near response nulls. `lo`, default 0.005, sets the
  minimum usable envelope relative to its local peak. Use `refine=None, lo=0.03` for the original
  marching grid.
- `precision="single"` (default) stores EMRI moment tables in complex64 and accumulates their
  corrections in complex128. For the sparse MBHB method it stores the dense reference tracks,
  correction spline coefficients and sample offsets in single precision. The reference pixels,
  carrier phases and node changes retain double precision.

## Limits measured so far

`err = sqrt(<delta|delta>)`, `delta` the heterodyned minus the fallback template, is the standard
deviation of the `logL` error over noise; a step is the offset of one parameter with `<dh|dh> = 1`.
Initial synthetic CPU baselines in `scripts/validation/heterodyned_out/`, worst `err` at one and ten
steps. The MBHB figures below use the original marching grid and analytic noise weights.

- EMRI, 8 d, no plunge, SNR 50: 7.3e-5 / 7.7e-4 (`n_side` 30: 1.8e-4 / 1.9e-3; full band: 5.2e-5 /
  5.4e-4). The tail also applies at the end of the data, where this source needs none: `tail=0`
  gives 8.7e-5 / 8.5e-4 and a call 2.5 times faster.
- EMRI, 36 d, plunging: 9.9e-4 / 2.9e-3 (12 h tail: 3.7e-3 / 2.1e-2, in the last tabled segment);
  with the sparse fallback 4.3e-3 / 5.3e-2. Both EMRI defaults are calibrated on these two sources.
- MBHB (`a = 2`, SNR 1652), signal starting inside the data: 7.5e-3 / 7.6e-3. Parameters that move
  the start (masses, merger time, sky) leave about 7e-3 in the first day, as the correction keeps
  the reference's onset; a start moved by +300 s is still heterodyned, with `err` 0.13 (2.5e-4 of
  `sqrt(<dh|dh>)`). Spins: 2.2e-4 / 2.3e-3. Signal starting before the data: 1.4e-4 / 1.4e-3.
- On these historical fixtures the largest measured change from single-precision storage was 9.6e-6.
- Batch rows must equal their single calls bit for bit, including frequency and time labels.
  The MBHB generator computes each binary's intrinsic modes with the singleton layout before
  grouping compatible TDI responses. The package timing check exercises singles and reordered batches.
- CPU time per call, heterodyned / fallback: EMRI 8 d 0.042 / 0.298 s, EMRI 36 d 0.201 / 1.287 s,
  MBHB 0.121 / 1.770 s. A reference takes 1.0 s, 8.5 s, 5.0 s and holds 13 MB, 119 MB, 68 MB.
- The Mojito catalogue results are in `scripts/validation/heterodyned_out/mojito/SUMMARY.md`.
  The new MBHB tables use the refined grid and the Run 2 XYZ covariance convolved with the
  validation STFT window. Each noise model defines its own proposal step sizes. Matched probes
  show opposite accuracy effects from refinement on MBHBs 5 and 17. An in-band onset is a separate
  source of large errors, so verify the waveform's actual onset when configuring a pre-data lead.
- GPU and JAX timings and the fraction of proposals accepted by the rule in a real chain are open.

## Choosing the MBHB response knots

The sparse method evaluates the XYZ response at the reference's marching-grid nodes; it
needs `merger_response="onfly"`, because the bounded merger refuses the raw tracks. The
Hermite method, the default with full knots, evaluates the reference and the proposal on
each binary's own response grid. It forms their demodulated difference in double precision and applies the
same STFT as the fallback. Both methods return the same waveform fields.

Full and intermediate Hermite use binary64. The sparse-method options (`max_drift`, `a`,
`refine`, `lo`, `edge_margin`, `precision`) do not apply to them: given with
`method="native_hermite"` (the default) they raise `ValueError`. On a shared detector
clock, a bound on relative carrier-phase variation strictly above 0.6 rad selects direct spline samples for that mode in that occupied subcell.
The row can still be heterodyned. `last_exact_phase_samples` counts those mode-samples.
At unmatched samples the correction subtracts the full reference and adds the proposal
from its configured grid, each where supported and on its own clock. Check the returned
template against full fallback to measure its absolute weighted error.

```python
from lisatools.reftemplate import NativeKnotGrid
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

# wf, theta0: the MBHB example above; the sparse method needs the unbounded merger
onfly_wf = PhenomTHMTDIOnFlyWaveform(**{**wf.kwargs, "merger_response": "onfly"})
sparse = mbh_heterodyned_template(onfly_wf, method="sparse")
native = mbh_heterodyned_template(wf)  # the default: method="native_hermite", full knots
intermediate = mbh_heterodyned_template(
    wf, method="native_hermite", response_grid=NativeKnotGrid(4, edge_seconds=3600)
)
intermediate.set_reference(*theta0)
theta = (*theta0[:-1], theta0[-1] + 30.0)  # a proposal: the merger 30 s later
h, start_freqs, start_times = intermediate(*theta)
```

Use an on-the-fly waveform with its original intrinsic grid for `wf`. The example keeps
every fourth interior response knot and every knot within an hour of either end. To
test a smaller reduction, `NativeKnotGrid(8, edge_seconds=3600, keep=7)` drops one in
eight interior knots. Both settings retain the full reference template and fallback.
The reduced-grid method also retains the full reference fit for samples exposed by a
moving signal boundary. The four Hermite subdivisions inside a knot interval reuse
its spline coefficients.

Validate a grid against both the full-knot correction and the independent fallback
at the same physical proposals. A `heterodyned` route records which template ran.
The absolute weighted residual measures whether that template met the 0.1 budget.
The retained knot fraction needed to meet it varies across the catalogue.
[Mojito results and sweep](../../scripts/validation/heterodyned_out/mojito/native_spline/README.md)

For GPU throughput, build the matching LAT CUDA backend and run the paired benchmark
on the GPU with the Mojito dataset available via `MOJITO_DATA_PATH`. The default validation
preset reads the Run 2 frequency band, window and noise-processing settings. Each timing
includes the proposal waveform, routing and STFT. The runner also compares each
batch row with its singleton and a reversed batch, and measures both absolute error
and normalized mismatch against the full on-the-fly waveform. Add `--require-budget`
when a run should fail on any accepted row above 0.1. The setup record identifies
the compiled projector or array implementation used.

```sh
python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage S4 --index 19 \
    --correction-backend native --stft-preset run2 --directions mixed --stride 4 --edge-seconds 3600 --batches 1 4 8 16 \
    --repeat 3 --out mbhb19-gpu.jsonl
```

## Adding a source

The [STFT consolidation plan](consolidation.md) maps the direct and heterodyned
waveforms for both sources and describes the shared grid, overlap and validation work.
The [GPU validation commands](gpu-validation.md) cover numerical parity and end-to-end timings.

Outside `lisatools.reftemplate`, which never imports from `lisatools.sources`, write:
1. A `CarrierTracks` class: `num_rows`, `num_components`, `ok` `(R,)`; `envelope(t)` `(R, C, nch,
   M)` complex; `carrier(t)` `(R, C, nch or 1, M)` float64, increasing (conjugate `E` and negate
   `Psi` where it decreases); `span()`, `signal_span()`; `exact_channels(row, t)` (exact segments).
2. `tracks_of(params, nodes, **kw)`: for `nodes=None` (the reference), tracks that answer at any
   time; else tracks that answer at those nodes, with a zero envelope outside the row's span.
3. A factory returning `HeterodynedTemplate(fallback, tracks_of, correction, max_drift)` with
   `SegmentTables(segment_grid(wf))` or `DenseTracks(sample_times, node_grid, to_domain)`, and a
   fallback that puts every batch on one fixed grid (`SegmentGrid.place`), as the two factories do.

## Reference-free EMRI execution

For a configured `EMRISparseSTFTWaveform`, `waveform.with_jax()` returns a callable on
the same grid with the same FEW generator and mode-selection rules. It computes the
delayed TDI tracks and their band-limited Fresnel sum in JAX. Its exact-fill route uses
the waveform's configured response convention. The original callable provides the native
CPU or CUDA control. The Run 2 parity driver checks the pixels and both placement labels and
repeats the physical proposals in reordered batches. [Device commands](gpu-validation.md)
