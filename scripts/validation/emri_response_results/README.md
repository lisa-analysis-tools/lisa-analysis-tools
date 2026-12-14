# EMRI response parity on the Run 2 grid

These CPU measurements use the eight catalogue systems on the 36-day pre-plunge
windows of the [independent production survey](../emri_run2_results/README.md).
The detector clock starts 11,650.5 s after the source epoch. Each day contains
17,280 samples at 5 s cadence. Errors are absolute noise-weighted XYZ norms
after the daily Tukey window and selection of bins 9–8639. Every score includes
the normalized mismatch and both waveform norms. The geometry probes a
production startup transient that falls before the first retained sample when
using Run 2's full 200-hour trim.

## Catalogue reference results

All columns use independent production as the reference. On-the-fly uses
the compiled response on all 622,080 samples. Direct uses the public
positive-tolerance Fresnel approximation. The table gives weighted errors
except for the indicated mismatch column.

| Source | On-the-fly before | On-the-fly after | Mismatch after | Windowed pyResponse | Direct before | Direct after |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2463614 | 3.821323e-5 | 3.19e-12 | 2.22e-9 | 0.2605326 | 0.08506155 |
| 1 | 0.1999851 | 2.723750e-5 | 2.29e-12 | 6.02e-9 | 0.2035642 | 0.03104945 |
| 2 | 0.06558565 | 3.638883e-5 | 2.46e-11 | 2.16e-10 | 0.1412503 | 0.1183764 |
| 3 | 0.2599541 | 9.665620e-5 | 5.90e-11 | 5.71e-9 | 1.557956 | 1.512060 |
| 4 | 0.3231334 | 3.394150e-4 | 4.56e-10 | 7.09e-10 | 0.3283663 | 0.05524401 |
| 5 | 0.1515077 | 8.395295e-5 | 1.71e-10 | 3.10e-6 | 0.2930524 | 0.2471159 |
| 6 | 0.1377226 | 1.682665e-4 | 1.69e-10 | 2.66e-7 | 0.3900479 | 0.3618773 |
| 7 | 0.07058476 | 1.038827e-4 | 4.10e-11 | 6.97e-9 | 0.07426545 | 0.02425521 |

Zeroing the first 670 data samples on the original on-the-fly series
reproduced the patched error exactly for every source. The raw series after
those samples and the entire windowed pyResponse series were bitwise identical
between revisions. The direct driver switched the first day to exact
evaluation, leaving 35 track days and one exact day for seven sources.
Source 5 used 31 track and five exact days. The constant daily harmonic
amplitude used on track days is independently measured to dominate the
direct error on sources 3 and 6. [Amplitude controls](../emri_run2_results/sensitivity.md)

The packaged heterodyne used 34 table days and two exact boundary days in
each reference setup. All eight reference outputs matched the independently
pinned exact waveforms bit for bit. Fourteen mixed proposals used the
heterodyne and had weighted errors 4.07e-5 to 0.0012874 against the pinned
oracle. Both proposals on source 5 took the drift fallback and matched it
exactly. Against freely selected dense production the largest heterodyne
error was 0.4456381 on source 3 at 10×. Mode pinning is part of that comparison.
The first and last days agreed with the pinned oracle to within 9.0e-12 in
weighted error. Each two-row reversed batch reproduced the singleton pixels
and decisions.

## Free mixed proposals against independent production

These are whole-waveform scores for the public on-the-fly path on all 36 days,
with `cubic_tol=-1` and `fallback_via_polarizations=False`. Production and the
padded sparse response independently selected identical FEW mode sets on each
of the 16 proposals. Each file also contains the separate all-exact windowed
pyResponse call, the full-precision physical offset, timings and output labels.

| Source | Error at 1× | Mismatch at 1× | Error at 10× | Mismatch at 10× |
|---:|---:|---:|---:|---:|
| 0 | 3.73976e-5 | 3.02e-12 | 4.07695e-5 | 3.73e-12 |
| 1 | 2.77936e-5 | 2.34e-12 | 3.10039e-5 | 2.73e-12 |
| 2 | 3.50817e-5 | 2.30e-11 | 3.75214e-5 | 1.94e-11 |
| 3 | 9.62929e-5 | 5.68e-11 | 9.02869e-5 | 5.05e-11 |
| 4 | 3.36210e-4 | 4.42e-10 | 4.37476e-4 | 4.95e-10 |
| 5 | 7.43524e-5 | 1.34e-10 | 4.14272e-5 | 1.95e-11 |
| 6 | 1.67089e-4 | 1.62e-10 | 2.09696e-4 | 2.55e-10 |
| 7 | 1.05763e-4 | 4.16e-11 | 9.45556e-5 | 3.13e-11 |

Across these proposals the windowed pyResponse error was 2.27e-10 to 3.22e-7.
Taking proposal minus reference independently on each side gave on-the-fly
errors from 2.78e-5 to 2.71e-4. Individual on-the-fly calls took 13.3–644.6 s
on the shared laptop, and windowed pyResponse calls took 2.04–11.95 s.
These are single-call wall times. The source 0, 1× repeat at revision
`93e6a3e4` reproduced every score, label and exact-day count from
`b88c2d10`. [Repeat at the fractional-boundary revision](final0_s1.jsonl)

## What was measured

* `beforeI.jsonl` and `afterI.jsonl` contain a reference measurement for each
  source index I. `onfly_vs_dense` uses the compiled per-harmonic delayed
  response at **every detector sample**. `pyresponse_vs_dense` independently
  sums the sparse holder's polarizations and applies windowed pyResponse.
  The target in both is the original dense-class production cache.
  The `day` records compare each daily transform independently. The
  `detector_mask_vs_dense` control changes only the first 670 data samples.
  Daily `call_s` includes both time-series evaluations and the transforms.
  The separate mixed-proposal records time individual public waveform calls.
* `direct` is the public direct Fresnel waveform at `cubic_tol=0.03` and
  `n_side=30`. Its two records select on-the-fly or windowed pyResponse for
  days requiring a time series. Counts are zero, track and exact days, in order.
  The waveform and support change is local commit `b88c2d10` relative to
  `a4592054`. Its implementation is in the EMRI source adapter and waveform.
  Follow-up `93e6a3e4` handles segment-local rounding and true half-sample
  window boundaries. At the eight measured epochs, all 622,080 global sample
  labels per source equal the segment-local labels bit for bit. Both opening
  calculations select index 670. The 0.5 s shift is below a half sample (2.5 s).
* `afterI.jsonl` also exercises the packaged array heterodyne with a pinned
  all-exact windowed-pyResponse fallback, 60 side bins and a 64,800 s exact
  tail. It scores the reference and the two archived mixed proposals, records
  the first/last-day errors against the independent pinned call, and checks
  batch/singleton pixel and routing identity. `heterodyne_backends0.jsonl`
  exercises the same source 0 fixture through the array, native and JAX CPU
  implementations.
* `mixedI_sS.jsonl` exercises both exact public waveform paths on the same
  mixed proposal at S = 1 or 10. Run 2's free selection threshold is applied
  independently to each proposal. Historical S1 drew a new random direction
  for each nominal scale. Each row retains its own physical offset and all
  methods at that scale receive the identical proposal. The setup regenerates
  the selector's mode lists at the sparse and production integration durations.
  `vs_dense` compares
  whole proposal waveforms, and `delta_vs_dense_delta` compares their changes
  from the corresponding reference. The latter uses the measured reference
  series. The reference cache and every proposal are checked against the
  source's archived setup by the driver.

## Reproduction

Use the [survey's FEW, orbit and covariance setup](../emri_run2_results/README.md).
Generate the eight `--phase dense --coverage pilot` caches first, retaining
separate production and sparse generator processes. The following commands
are for one source. Use the same validation script at both package revisions,
an output directory of new files and the normal CPU extension on the import
path. `SERIAL` is the shared lock wrapper on the laptop, `PYTHON` the configured
interpreter, and `CACHE` the source's dense pilot NPZ. The local runs used FEW
downloads disabled and the CPU extension with SHA-256
`17e4cb3273377ed623a545a105377919f7798e705731665b6a105c0254006aa6`.

```sh
tool=scripts/validation/emri_response_parity.py
# With a4592054 on the package import path
python3 "$SERIAL" "$PYTHON" "$tool" --label before --index "$i" --cache "$CACHE" \
  --out "$OUT/before$i.jsonl" --td "$SCRATCH/before$i.npy"
# With b88c2d10 on the package import path
python3 "$SERIAL" "$PYTHON" "$tool" --label after --index "$i" --cache "$CACHE" \
  --out "$OUT/after$i.jsonl" --td "$SCRATCH/after$i.npy" --heterodyne
for s in 1 10; do
  python3 "$SERIAL" "$PYTHON" "$tool" --label after --index "$i" --cache "$CACHE" \
    --out "$OUT/mixed${i}_s${s}.jsonl" --reference-td "$SCRATCH/after$i.npy" --mixed-scale "$s"
done
```

The optional TD scratch files hold the genuinely evaluated on-the-fly and
windowed pyResponse series in that order, each shaped (3, 36, 17280).
All eight trajectories continue beyond these data windows. Physical plunge
and the configured emission taper at a trajectory endpoint require a separate
comparison. These are CPU measurements. CUDA FEW and CUDA response have not
been run in this suite.

On source 3, day index 17, the on-the-fly/stock windowed discrepancy was
8.625e−6. Increasing the discrete Lagrange order from 25 to 35 changed the
windowed waveform by 2.10e−11 in this norm. Halving and quartering the
polarization and link cadence together, while retaining the original detector
query times, gave discrepancies of 1.733e−5 and 2.142e−5 against on-the-fly.
The stock-cadence repeat reproduced the original pixels exactly. This control
does not identify the cause of the residual. Reproduce it with the original
source 3 TD archive, `--right-edge` and `--interior-day 17`.
[Interior cadence and order controls](interior3.jsonl)

## Final emission boundary control

Source 6 has a finite production polarization train, while the sparse holder
extends beyond the observation for delayed response evaluation. On its last day
the error against dense production was 0.000159623. Extending only the input to
windowed pyResponse reduced its distance from the native on-the-fly result to
0.0000081945. Cutting the native harmonic series at the last production
emission sample gave a production error of 0.05819. Cutting half a sample later
gave 0.07727. These tests hold the amplitudes, phases and orbits fixed, restrict
the last polynomial interval to the specified stop, and disable the emission
taper at this artificial cut. The discrete production projection of an abrupt
end and a continuous-time cutoff give substantially different edge samples.
[Source 6 last-day controls](edge6.jsonl)

A separate hybrid diagnostic projected only the 130 polarization samples absent
from production and subtracted that contribution over 268 detector samples.
The source 6 last-day error fell to 0.00000819531 with mismatch
1.80e−11. This edge calculation uses the discrete pyResponse operator. All
reported on-the-fly catalogue cases use the continuous per-harmonic kernel.
[Absent-emission projection](edge6_tail.jsonl)

In the final 1,200 seconds, sources 4–7 had a peak on-the-fly minus windowed
amplitude between 0.129 and 1.022 times the largest absolute windowed sample
anywhere in their observations. For sources 0–3 this ratio was below 4.5e-8.
The same discrete diagnostic accounted for most of the final-day weighted
error on all four sources with a large time-domain discrepancy.

| Source | Last-day on-the-fly error | After subtracting absent-emission contribution | Polarization samples | Detector samples |
|---:|---:|---:|---:|---:|
| [4](edge4_tail.jsonl) | 3.377988e-4 | 5.020257e-6 | 131 | 268 |
| [5](edge5_tail.jsonl) | 7.846970e-5 | 5.500568e-6 | 131 | 268 |
| [6](edge6_tail.jsonl) | 1.596230e-4 | 8.195310e-6 | 130 | 268 |
| [7](edge7_tail.jsonl) | 9.955677e-5 | 3.656077e-6 | 131 | 268 |

```sh
python3 "$SERIAL" "$PYTHON" "$tool" --index 6 --cache "$CACHE6" --label upper \
  --right-edge "$SCRATCH/before6.npy" --edge-tail --out "$OUT/edge6_tail.jsonl"
```
