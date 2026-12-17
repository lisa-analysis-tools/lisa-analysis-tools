# GPU waveform validation

Use the Python environment for the checkout being measured. The integration branch contains the corrected and direct EMRI paths and the corrected MBHB paths. The reference-free MBHB STFT is on `feat-mbh-direct-stft`. Build each in its own environment using the box's usual dependency setup and CUDA architecture. Pass `--config-settings=cmake.define.LISATOOLS_WITH_GPU=ON` to the project's pip build so a missing CUDA toolkit fails at configure time. Set `MOJITO_DATA_PATH` to the dataset root containing `catalogues`, `data` and `spacecraft`. The timing drivers write new result files.

## Integration checkout

Run the parity suite first. It runs each selection in a fresh process and fails on a skipped or empty selection. Use the same strict runner from the direct checkout for that branch's device tests. An explicit native Hermite run needs all three bindings: `mbh_hermite_cells`, `mbh_hermite_project` and `mbh_hermite_signal`.

```sh
python scripts/validation/waveform_gpu_checks.py --suite native
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/waveform_gpu_checks.py --suite jax
```

Measure the MBHB sparse, intermediate and full-knot corrections on identical proposals. Choose `--correction-backend native` for the compiled kernels, `jax` for the JAX port or `array` for the numerical control. For a smaller reduction in knot count use `--stride 8 --keep 7`. Retain the output from both settings. The `S4` case includes an onset within the data. Use `--stage S2` for the catalogue window. The optional `--require-budget` makes an accepted error above 0.1 fail the run.

```sh
python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage S4 --index 19 \
    --correction-backend native --stft-preset run2 --directions mixed --stride 4 --edge-seconds 3600 \
    --batches 1 4 8 16 --repeat 3 --out mbhb19-onset-stride4.jsonl
```

For comparison with the production-response catalogue, use `--stage production`.
This reads the source start frequency, observation length, intrinsic tolerances and
15,000 s detector buffer from the Run 2 MBHB block. It uses the same archived
S2 parameter offsets as the CPU comparison. The following measures the sparse,
thinned and full-knot corrections against the independently evaluated on-the-fly
fallback. The production-versus-on-the-fly errors have their own catalogue.
[Production-response comparisons](response-parity.md)

```sh
python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage production --index 19 \
    --correction-backend native --stft-preset run2 --directions 'random 0' --scales 1 10 \
    --batches 1 4 8 16 --repeat 3 --out mbhb19-production-support.jsonl
```

In the singleton CPU check on source 19, this stage reproduced the independent
1× full-knot correction error of 8.94e−11 with the 15,000 s production buffer.
[Independent source 19 proposal](../../scripts/validation/response_parity/mbhb19-heterodyne-4d145794.jsonl)

This CPU example measures the bounded 5 s merger receiver with the full
native-knot correction and its independent fallback at the same parameters.

```sh
python scripts/validation/mbh_knot_timing.py --backend cpu --stage production --index 19 \
    --merger-response production --methods native --correction-backend native --stft-preset run2 \
    --directions 'random 0' --scales 1 --batches 1 --warmup 1 --repeat 3 --out mbhb19-bounded.jsonl
```

| MBHB | Merger response | Fallback, s | Full-knot correction, s | Fallback time / correction time |
|---:|---|---:|---:|---:|
| 3 | Ordinary on-the-fly | 15.88 | 5.74 | 2.76 |
| 3 | Bounded production cadence | 10.84 | 3.87 | 2.80 |
| 19 | Ordinary on-the-fly | 1.98 | 1.10 | 1.80 |
| 19 | Bounded production cadence | 2.02 | 1.50 | 1.35 |

These are medians of three timed singleton calls after one warm-up, one 1×
mixed proposal per source. Each row used a separate process. The full-knot
waveforms agreed with their own independent fallbacks to within 5.66e−10 in
the Run 2 norm. The ratios compare methods within each run. Measuring the
incremental cost of the merger operation itself would require a paired stage
benchmark. GPU cost for this option remains open.
[Raw timing samples and setup costs](../../scripts/validation/response_parity/production_merger/cpu-timings.jsonl)

For the GPU comparison, select the receiver with `--merger-backend` and the
Hermite implementation with `--correction-backend`. The `pyresponse` method
times the configured dense Run 2 waveform and places it on the same analysis
grid. Its validation error is a baseline response comparison. The 0.1 budget
applies only to accepted heterodyne rows versus their own full fallback.
Use sources 3 and 19 to sample a light merger and a long inspiral.

On the source 19 mixed 1× proposal the warmed CPU production template took
0.601 s and its independent bounded on-the-fly comparator took 1.990 s
(three singleton calls each). Their difference was 0.510057 in the Run 2
norm. A correction can save time against the bounded waveform and still cost
more than dense production on this hardware. [Matched dense CPU timing](../../scripts/validation/response_parity/production_merger/dense-timing-row-19.jsonl)

```sh
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true
for source in 3 19; do
    for impl in native jax; do
        receiver=array
        if [ "$impl" = jax ]; then receiver=jax; fi
        python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage production \
            --index "$source" --merger-response production --merger-backend "$receiver" \
            --stft-preset run2 --correction-backend "$impl" --methods pyresponse native stride \
            --stride 8 --keep 7 --directions mixed --scales 1 10 --batches 1 4 8 16 --repeat 3 \
            --out "mbhb-$source-$impl-bounded.jsonl" || exit 1
    done
done
```

For each trial list and batch size, divide the dense `pyresponse` median by
the candidate median to measure speedup against today's production template.
The recorded `speedup_vs_fallback` divides the full on-the-fly median by the
candidate median. Report setup time and rejected rows separately.
For peak GPU memory, sample process VRAM with `nvidia-smi` during each run
and retain the samples for the benchmark PID. The CuPy pool reservation in the
timing output excludes allocations made by JAX and other native libraries.

For EMRIs, run dense and compare as separate processes. The scratch archive holds dense pixels for exactly that source, backend and proposal list. Keep the two JSONL outputs. Repeat for indices 0 through 7. The `pilot` covers the reference and the same mixed direction at both scales across the band/tail choices. The `remaining` coverage adds the other proposal directions at the default policy and needs its own archive.

```sh
python scripts/validation/emri_run2_sweep.py --backend cuda12x --index 0 --coverage pilot \
    --phase dense --cache emri0-pilot.npz --out emri0-pilot-dense.jsonl
python scripts/validation/emri_run2_sweep.py --backend cuda12x --index 0 --coverage pilot \
    --phase compare --correction-backend native --cache emri0-pilot.npz --out emri0-pilot-compare.jsonl
```

For the catalogue reference comparison, name the pilot archives `dense0.npz` through `dense7.npz` and pass `--direct-reference-output directN-reference.npy` once per source to a compare run. With both sets of files in the current directory, the following command compares the dense and direct waveforms to the independently filtered stored L1 signals. It repeats filtering with a longer right-hand context to check the crop.

```sh
python scripts/validation/emri_run2_brick.py --cache-dir . --direct-dir . --out emri-bricks.jsonl
```

Run one EMRI timing method per process. All three use the same six mixed proposals. The dense entry point processes each row individually. The other methods accept batches. The driver requires each result and its route to agree with its singleton and reversed-batch results. The correction backend applies to the heterodyned method.

```sh
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method heterodyne \
    --correction-backend native --batches 1 4 8 16 --repeat 3 --out emri0-native.jsonl
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method direct \
    --batches 1 4 8 16 --repeat 3 --out emri0-direct.jsonl
JAX_PLATFORMS=cuda python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 \
    --method direct --track-backend jax --batches 1 4 8 16 --repeat 3 --out emri0-direct-jax.jsonl
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method dense \
    --batches 1 4 8 16 --repeat 3 --out emri0-dense.jsonl
```

The heterodyne command above times the reference's list at the run's own threshold
(`--reference-threshold-factor 1`, the default of the driver). To time the factory's default
margin (0.01, since 2026-12-17), add `--reference-threshold-factor 0.01`, e.g.
`python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method heterodyne --correction-backend native --reference-threshold-factor 0.01 --batches 1 4 8 16 --repeat 3 --out emri0-native-margin.jsonl`.

Run each physical comparison in a fresh process. The source 0 correction uses pinned harmonics, single-precision tables and an exact day. Both MBHB runs use binary64 Hermite corrections on the same shifted S4 source 18 proposal. Check the weighted and pixel differences across implementations, then inspect `within_physical_budget` for the separate MBHB comparison against full fallback.

```sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source emri --out gpu-parity-emri.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source mbhb --mbhb-grid intermediate --out gpu-parity-mbhb-intermediate.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source mbhb --mbhb-grid full --out gpu-parity-mbhb-full.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 0 --out gpu-parity-direct-emri0.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 5 --out gpu-parity-direct-emri5.jsonl
```

With the production detector-start buffer, the standalone direct EMRI reference
has 35 track days and one exact day for source 0, and 31 track days and five
exact days for source 5. The opening day crosses the detector boundary.
The driver compares native and JAX
singletons, then checks each backend's pixels, labels and segment classifications
against its own singletons in both batch orders.

Repeat the two `emri_direct_backend_parity.py` commands and `--method direct`
timings with `--linear-envelope` and fresh output filenames to exercise the
signed first Fresnel moment. Since `172e6ae7` that moment is the waveform's
default (`linear_envelope=True`), so these runs check the default path; the
drivers pass `linear_envelope=False` explicitly without the flag, so the commands
above keep the recorded constant-amplitude transform. The dense and heterodyned
benchmarks above provide the independent costs on the same inputs.

For the historic synthetic plunge fixture, the dense and sparse timers synchronize the device at both ends of each call. Its optional analytic A/E/T statistic is specific to that fixture.

```sh
python scripts/emri/compare_sparse_stft_vs_dense.py --preset plunging --backend cuda12x \
    --fallback-via-polarizations --repeat 3 --no-show
```

Add `--linear-envelope` to this command for the default projection; without it the
script keeps the constant-amplitude transform of its recorded runs.

## Direct MBHB checkout

From the direct checkout, invoke the parity runner by its path in the integration checkout, using the Python that imports this checkout's `lisatools.direct_stft`. Run the following in the same environment.

```sh
set -e
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true
python "$INTEGRATION_CHECKOUT/scripts/validation/waveform_gpu_checks.py" --suite direct
python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 \
    --family-backend array native jax --tols 1e-4 1e-5 --depths 0 1 full --out mbhb-direct.jsonl
for sampler in array native jax; do
    for b in 1 4 8 16; do
        python scripts/mbh/direct_stft_benchmark.py --backend cuda12x --source waveform \
            --family-backend "$sampler" --tol 1e-4 1e-5 --max-depth 0 1 full \
            --batch "$b" --repeat 3 --require-measured --out "mbhb-direct-$sampler-b$b.jsonl"
    done
done
```

The Run 2 comparison evaluates all three samplers against the same dense array oracle.
The benchmark accepts one numeric batch size per call. Keep each JSONL so an
out-of-memory case and the measurements that completed can both be inspected.

On the direct branch run `scripts/mbh/direct_stft_bounded.py` for Run 2
sources 3 and 19 as well. Choose `--merger-backend array --family-backend native`
and repeat with `--merger-backend jax --family-backend jax`. Supply
`--backend cuda12x --row N --out NEW_FILE` each time. This exercises the
finite receiver, direct transform and dense control together. The
`--suite direct` command above includes the overlapping-window and receiver
device tests. See `docs/direct_stft/bounded-response.md` in that checkout
for prerequisites and the corresponding CPU receipts.

Compare warmed end-to-end proposal time at matched errors, including any exact or fallback work. Record device and software versions, reference setup cost, peak device memory and fraction of rows using each method alongside wall time. CPU timings alone cannot select the production algorithm.
