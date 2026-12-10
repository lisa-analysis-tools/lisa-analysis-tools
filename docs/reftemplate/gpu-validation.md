# GPU waveform validation

Use the Python environment for the checkout being measured. The integration branch contains the corrected and direct EMRI paths and the corrected MBHB paths. The reference-free MBHB STFT is on `feat-mbh-direct-stft`. Build each in its own environment using the box's usual dependency setup and CUDA architecture. Pass `--config-settings=cmake.define.LISATOOLS_WITH_GPU=ON` to the project's pip build so a missing CUDA toolkit fails at configure time. Set `MOJITO_DATA_PATH` to the dataset root containing `catalogues`, `data` and `spacecraft`. The timing drivers write new result files.

## Integration checkout

Run the parity suite first. It runs each selected test file in a fresh process and treats skipped device tests as failures.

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

For a physical cross-backend comparison at fixed parameters, run each source in a fresh process. These cases exercise an EMRI with table and exact segments and an MBHB with moving support and an intermediate response grid. Inspect the reported weighted residuals against the array control along with the exact-reference and repeat checks.

```sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source emri --out gpu-parity-emri.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source mbhb --out gpu-parity-mbhb.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 0 --out gpu-parity-direct-emri0.jsonl
```

Repeat the standalone direct EMRI comparison for index 5. Its data include days filled by
the exact waveform as well as days projected with Fresnel integrals. Index 0 exercises
an entirely track-projected window.

For the historic synthetic plunge fixture, the dense and sparse timers synchronize the device at both ends of each call. Its optional analytic A/E/T statistic is specific to that fixture.

```sh
python scripts/emri/compare_sparse_stft_vs_dense.py --preset plunging --backend cuda12x \
    --fallback-via-polarizations --repeat 3 --no-show
```

## Direct MBHB checkout

From the direct checkout, invoke the parity runner by its path in the integration checkout, using the Python that imports this checkout's `lisatools.direct_stft`. Run the following in the same environment.

```sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python "$INTEGRATION_CHECKOUT/scripts/validation/waveform_gpu_checks.py" --suite direct
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 \
    --family-backend array native jax --tols 1e-4 1e-5 --depths 0 1 full --out mbhb-direct.jsonl
python scripts/mbh/direct_stft_benchmark.py --backend cuda12x --source waveform \
    --family-backend native --tol 1e-4 1e-5 --max-depth 0 1 full --batch 1 4 8 16 --repeat 3
```

Repeat the timing command with `--family-backend array` and `--family-backend jax`.
The Run 2 comparison above evaluates the three samplers against the same dense array oracle.

Compare warmed end-to-end proposal time at matched errors, including any exact or fallback work. Record device and software versions, reference setup cost, peak device memory and fraction of rows using each method alongside wall time. CPU timings alone cannot select the production algorithm.
