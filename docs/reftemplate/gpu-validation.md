# GPU waveform validation

Use the Python environment for the checkout being measured. The integration branch contains the corrected and direct EMRI paths and the corrected MBHB paths. The reference-free MBHB STFT is on `feat-mbh-direct-stft`. Build each in its own environment using the box's usual dependency setup and CUDA architecture. Pass `--config-settings=cmake.define.LISATOOLS_WITH_GPU=ON` to the project's pip build so a missing CUDA toolkit fails at configure time. Set `MOJITO_DATA_PATH` to the dataset root containing `catalogues`, `data` and `spacecraft`. The timing drivers write new result files.

## Integration checkout

Run the parity suite first. It runs each selected test file in a fresh process and treats skipped device tests as failures.

```sh
python scripts/validation/waveform_gpu_checks.py --suite native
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
    --phase compare --cache emri0-pilot.npz --out emri0-pilot-compare.jsonl
```

For the historic synthetic plunge fixture, the dense and sparse timers synchronize the device at both ends of each call. Its optional analytic A/E/T statistic is specific to that fixture.

```sh
python scripts/emri/compare_sparse_stft_vs_dense.py --preset plunging --backend cuda12x \
    --fallback-via-polarizations --repeat 3 --no-show
```

## Direct MBHB checkout

From the direct checkout, invoke the parity runner by its path in the integration checkout, using the Python that imports this checkout's `lisatools.direct_stft`. Run the following in the same environment.

```sh
python "$INTEGRATION_CHECKOUT/scripts/validation/waveform_gpu_checks.py" --suite direct
python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 \
    --tols 1e-4 1e-5 --depths 0 1 full --out mbhb-direct-run2.jsonl
python scripts/mbh/direct_stft_benchmark.py --backend cuda12x --source waveform \
    --tol 1e-4 1e-5 --max-depth 0 1 full --batch 1 4 8 16 --repeat 3
```

Compare warmed end-to-end proposal time at matched errors, including any exact or fallback work. Record device and software versions, reference setup cost, peak device memory and fraction of rows using each method alongside wall time. CPU timings alone cannot select the production algorithm.
