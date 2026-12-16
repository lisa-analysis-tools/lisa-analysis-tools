# Bounded production-clock MBHB STFT

Select the bounded receiver on the waveform. The public direct adapter and its cached path accept the same waveform.

```python
waveform = PhenomTHMTDIOnFlyWaveform(
    **onfly_settings, buffer_time=15000, merger_response="production"
)
adapter = MBHDirectSTFT(waveform, tol=1e-4, max_depth=1, overlap=1)
pixels, frequencies, starts = adapter(*params, **runtime)
tracks = adapter.tracks(*params, **runtime)
cached = direct_stft(tracks, adapter.grid, tol=1e-4, max_depth=1)
full_cadence = dense_stft(tracks, adapter.grid)
```

**Default tolerance, 2026-12-16.** `direct_stft` and `MBHDirectSTFT` now default to `tol=1e-5` (`1e-4` before): at `1e-4`, Run 2 sources 7, 10 and 13 lose 9.64, 1.01 and 0.023 log-likelihood units, at `1e-5` their weighted residuals all fall below 0.007 ([weighted-error diagnostics](weighted-fac6446c.md)). The example keeps `tol=1e-4`, the setting of the measurements below.

Here `onfly_settings` supplies the ordinary intrinsic, orbit, XYZ and STFT settings and excludes the two explicit keywords. The default `merger_response="onfly"` retains the ordinary cubic response. The bounded receiver requires a 5 s data cadence. On a NumPy or CuPy waveform, `merger_backend="array"` uses the compiled order-20 receiver on the waveform device. With `merger_backend="jax"` the incident spline, discrete receiver and blend use x64 JAX on that device. The adapter independently selects the direct family sampler through `family_backend="array" | "native" | "jax"`.

**Defaults, 2026-12-15.** This replaces two statements of the previous paragraph: that `merger_response` defaults to `"onfly"`, and that the bounded receiver requires a 5 s data cadence (it steps at the waveform's `dt`; see below). `PhenomTHMTDIOnFlyWaveform` now defaults to the bounded receiver: `merger_response="production"` with `merger_backend="array"` and `merger_order=20`. Its default delayed-response clock is `response_epoch="merger_day"`: the origin of each binary's clock is the day boundary nearest its own merger (`merger_day_origin`); the response does not start there. `mbh_heterodyned_template` defaults to `method="native_hermite"`. Because the bounded receiver needs the production buffer, `buffer_time` is required by default: the constructor raises without it. There are two opt-outs, usable separately or together. `merger_response="onfly"` keeps the ordinary cubic response, and `buffer_time` is then optional. `response_epoch=None` keeps the absolute response clock. The bounded receiver runs on Phentax's uniform clock, which must step by the waveform's data cadence `dt`. The runs recorded on this page used 5 s; the direct path has not been measured at other cadences here. The Run 2 driver's `generators(..., "defaults")` (`--onfly-buffer defaults`) builds this default configuration. It keeps the production buffer and leaves the merger response and the response epoch to the waveform defaults. The driver's own default remains `"historical"`.

Each binary generates its own coarse intrinsic modes and physical input clock. Near detector-frame merger the package evaluates the incident polarizations over a short portion of the source's full uniform clock and runs the six-link response with its production history. The start of the crop inherits the full source's nearest-even snapped detector index. The resulting summed XYZ includes the full local correction through ±256 total-mass times and a raised-cosine transition to the output spline by ±512. Its inclusive physical output support and the observation bound the replacement. The CPU measurements below use the projector from integration `e0371f04`. The portable projector is carried byte-for-byte from `f85ebfb8` (Git blob `82ea4905a49ff0dbb4b913236ebbff13d1214d69`). Both live in the direct package at their respective revisions.

Every intersecting window uses full-cadence samples. The executor fills the shared interval of overlapping windows once, uses the replacement for its covered ticks and samples the original mode families on the two exteriors. Each window is applied to its own slice immediately before its FFT. Other windows retain the tolerance-controlled planner. Real data scratch for a contiguous group is bounded by the replacement length plus two windows per channel. Disjoint groups and sources are processed separately. The replacement can extend beyond fitted mode knots.

Cached tracks may use another window, overlap or aligned subgrid within the same observation. A different cadence or off-clock origin raises an error. The low-level additive `transform_cells` accepts individual cubic cells and rejects a track cache carrying a summed replacement. Use `direct_stft` or `dense_stft` on that cache. With statistics enabled, `replacement_segments` counts exact output windows across the batch. Work to generate the physical response precedes the cached transform statistics.

## CPU measurements

Both runs used code `cb6b5b97`, depth 1 and `tol=1e-4`. Errors are 47-day noise-weighted norms. The direct array and native family samplers returned identical pixel hashes at all four parameter sets.

| Source | Parameters | Direct vs dense bounded | Direct vs configured pyResponse | Dense bounded vs configured pyResponse | Direct vs dense on intersecting days |
|---:|:---|---:|---:|---:|---:|
| 3 | Reference | 0.00203711 | 0.00716198 | 0.00654764 | 2.88e-10 |
| 3 | Mixed 1× | 0.00205945 | 0.00561926 | 0.00540068 | 3.37e-10 |
| 19 | Reference | 0.0000330984 | 0.531483 | 0.531483 | 3.31e-11 |
| 19 | Mixed 1× | 0.0000331820 | 0.510057 | 0.510057 | 1.45e-11 |

Source 3 replaced 770 detector samples in segment 34. Source 19 replaced 24,650 samples spanning segments 33 and 34. For the mixed displacement, the direct-vs-dense change errors were 0.001217 on a step of 0.82574 and 0.000002984 on a step of 0.91407, respectively. Across all four cases, the largest full-cadence cached vs public dense residual was 3.39e-10. The largest direct relative L2 error in any scored segment was 2.04e-5. The public direct array adapter and cached execution gave identical pixels. Every pixel and both labels in each reordered batch (mixed, reference, mixed) matched its singleton byte for byte. [Source 3 receipt](bounded-cb6b5b97/row-03.jsonl) · [Source 19 receipt](bounded-cb6b5b97/row-19.jsonl)

All four independent dense bounded vs pyResponse norms reproduced the integration catalogue measurements to 1e-12. All four production pixel hashes and all three available bounded pixel hashes matched. The source 3 mixed integration record has a weighted comparison and no bounded pixel hash. These real runs cover CPU array and native family sampling. CPU JAX family sampling and overlapped windows were checked on synthetic inputs. CUDA and runtime speedup were outside these measurements.

The portable direct revision `39d6a408` also ran source 3 with the x64 JAX receiver and native family sampler against the independent public compiled bounded waveform. The direct weighted errors were 0.00203711 and 0.00205945 at the reference and mixed proposal. On the intersecting day these fell to 1.03e-9 and 8.46e-10. Both receivers produced 41,634 float64 link values at each point. The direct native/array family distance was zero and all nine reordered fields were byte-identical. The run started on parent `2a6df4c2` with the pending portable changes. All eleven recorded module hashes and the driver hash match `39d6a408`. [Portable source 3 receipt](bounded-39d6a408/row-03-jax-cpu.jsonl)

## Reproduction

Use an interpreter importing this checkout, its direct-family CPU extension, Phentax and BBHx. Set `MOJITO_DATA_PATH` to the Run 2 data root and `WAVEFORM_LOCK_RUNNER` to the serial waveform launcher.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for row in 3 19; do
    python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -Bu scripts/mbh/direct_stft_bounded.py \
        --row "$row" --out "bounded-$row.jsonl" || exit 1
done
```

To reproduce the archived driver and exact pixel hashes, use direct revision `cb6b5b97` and its indicated binary. The current driver also measures the selected public family sampler and records the actual receiver buffers. The driver requires a fresh output path. Each run scores the physical reference and archived S2 random-0 unit mixed proposal on 47 full Run 2 days, using the original window and convolved 3×3 XYZ instrument covariance. It constructs a separate public bounded waveform and configured pyResponse waveform, scores full-cadence and direct spectra, then compares a reordered public direct batch to singletons. The independent integration baseline is recorded for each physical parameter set.

## CUDA box verification

Run from the direct checkout with its editable package or its `src` first on `PYTHONPATH`. Use the direct CPU and CUDA LAT/GBT builds, Phentax, BBHx, the configured pyResponse implementation, CuPy and matching CUDA/x64 JAX. Set `PYTHON`, `WAVEFORM_LOCK_RUNNER` and `MOJITO_DATA_PATH` for the box. Select the CUDA backend built for that installation. These shell commands use one file or physical case per locked process.

```sh
set -eu
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true LISATOOLS_REQUIRE_CUDA=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
backend=cuda12x
out=$(mktemp -d)
run() { python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -B "$@"; }

run -m pytest -q tests/test_mbh_merger_device.py -k cuda
run -m pytest -q tests/test_mbh_direct_merger.py::test_cuda_shared_samples_before_overlapping_ffts
for row in 3 19; do
    run scripts/mbh/direct_stft_bounded.py --row "$row" --backend "$backend" \
        --merger-backend array --family-backend native --out "$out/row-$row-native.jsonl"
    run scripts/mbh/direct_stft_bounded.py --row "$row" --backend "$backend" \
        --merger-backend jax --family-backend jax --out "$out/row-$row-jax.jsonl"
done
```

The two test selections each require three CUDA cases. The overlap cases compare four windows against a single independently corrected dense timeline and count each exterior detector sample. The physical commands verify receiver placement from the six-link buffers, compare the selected family with the array family, compare each against an independent public dense bounded waveform using the compiled receiver, and require byte-identical public singleton/reordered outputs. Each fresh JSONL contains a completion row on success. A route, numerical, or allocation failure exits nonzero and preserves the partial record.

The compiled receiver uses the waveform/GBT legacy stream with events at the caller boundary. The bounded samples, exterior family evaluation, window views, FFTs and assembled pixels stay on the waveform device. Python schedules source rows and overlapping groups. Clock endpoints, masks, row/family metadata and fit/receiver validity checks can synchronize with the host. Initializing the discrete JAX receiver also stages orbit tables through host memory. The validation driver additionally copies pixels to the host for weighted scoring and hashing. CUDA execution and timings await the box.
