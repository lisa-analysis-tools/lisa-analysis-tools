# JAX reference-template corrections

Use the existing EMRI or MBHB factory with `correction_backend="jax"`. The two
convenience factories in `lisatools.jax.reftemplate` select the same backend.
Pass the ordinary production waveform and its usual parameters.

```python
from lisatools.jax.reftemplate import emri_heterodyned_template, mbh_heterodyned_template
from lisatools.reftemplate import NativeKnotGrid

emri = emri_heterodyned_template(emri_waveform, pin_fallback_modes=True)
sparse = mbh_heterodyned_template(mbh_waveform, method="sparse", precision="single")
native = mbh_heterodyned_template(mbh_waveform, method="native_hermite")
thinned = mbh_heterodyned_template(
    mbh_waveform, method="native_hermite", response_grid=NativeKnotGrid(4, keep=3)
)
emri.set_reference(*theta0, **few_options)
pixels, start_freqs, start_times = emri(*theta, **few_options)
```

| Path | JAX computation | Owner or host computation |
| --- | --- | --- |
| EMRI track construction | Evaluate DOP853 phases and complex amplitude cubics from FEW knots, project each harmonic at delayed emission/reception times, extract signed amplitude and residual, evaluate response cubics and orient carriers at correction nodes | FEW generates trajectory, harmonics and amplitudes. The frontend converts the holder, chooses modes and grid, fits output splines with GPUBackendTools, and applies row/support masks. |
| EMRI segment tables | Build window moments by FFT, apply quadratic envelope corrections per harmonic, accumulate retained bins. For exact segments, subtract the windowed real FFT of the reference from that of the proposal. | Reference geometry, band classification, row selection and fallback routing use the existing segment-table rules. |
| EMRI exact channels | With direct channel sampling, sum tapered complex harmonic differences for each TDI unit. With production polarization windows, evaluate the FEW mode sum and Lagrangian projections/TDI on the production grid. | The original code selects windows, aligns, pads and trims them. Production exact polarization windows require Lagrangian projection. The owner rejects quintic windows when computing their margins. The fallback and the reference pixels use the original generator. |
| MBHB response | Fit the padded PhenomTHM amplitude and phase samples in JAX. Evaluate delayed links, TDI, phase at spacecraft one, and signed amplitude and residual at detector nodes. | PhenomTHM generates mode samples. The frontend groups compatible row layouts, shifts clocks, constructs padding, zero anchors and output spline objects. |
| MBHB sparse correction | Orient proposal envelopes, calculate relative change and drift, apply the reference spline operators, evaluate ratio/difference terms and accumulate the dense channel correction. | Reference node placement, refinement, sparse masks, and SciPy interpolation operator setup use the original code. The waveform supplies the final domain transform for custom grids. |
| MBHB native Hermite, full or thinned | Evaluate both native clocks, reconstruct Hermite differences on quarter-cells, switch to direct samples at the phase guard, handle unpaired clocks and the full-reference edge, then window, FFT and place each segment. | The owner validates modes, sampled support, zero anchors and spline fits, prepares the reference carrier cache and provides full reference pixels. On thinned grids the original full fit supplies the unpaired reference samples. |

Phases, relative changes, native Hermite and exact-segment spectra use binary64
or complex128. The `single` segment-table policy stores moments in complex64
and accumulates in complex128. The sparse MBHB policy casts interpolation
coefficients to the dense carrier precision and sums channels in the selected
real precision. The production objects return their usual NumPy or CuPy arrays.
CuPy buffers cross via DLPack, including on the return to CuPy before a native
binding can consume them. Host route flags, drift diagnostics, knot selections
and grid metadata still synchronize the device.

The hot functions can be jitted independently. Knots and ragged response query
axes use power-of-two storage buckets with true lengths for spline ends, delay
evaluation and valid outputs. References fix segment lengths, bins and
correction nodes. Exact Lagrangian projections and TDI also bucket their padded input, then apply the
original right margin. Mode count, compatible row count, TDI configuration, bucket and
precision can each select a different compilation. Generator
calls, proposal selection, refits and fallback routing are Python entry points.

## Validation

Run from the integration checkout with the checkout's CPU/CUDA extensions,
GPUBackendTools, FEW, PhenomTHM and matching JAX plugin installed. The small
CPU comparisons generate synthetic tracks and never call an inspiral generator.

```sh
JAX_PLATFORMS=cpu uv run --no-sync python -m pytest -q tests/test_jax_reftemplate.py -k 'not cuda'
```

On arm64 macOS, the CPU selection above plus
`tests/test_jax_direct_response.py::TestJaxBackend::test_loader_names_every_slot`
passed 15 checks in 27.51 s with JAX/jaxlib 0.8.3, binary64 enabled and the
rebuilt native CPU extension. The GPU case was deselected. This includes a
finite-difference phase derivative of the FEW mode sum and byte-identical
singleton/reordered checks. Peak resident memory was unavailable from the
sandboxed macOS timing wrapper. CUDA numerical results, peak device memory
and timings require the box run below.

On the CUDA box select one visible device for both JAX and CuPy. The runner
requires a real CUDA JAX device and fails if a selected GPU test skips.
It runs `tests/test_jax_reftemplate.py::test_cuda_corrections`.

```sh
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run --no-sync python scripts/validation/waveform_gpu_checks.py --suite jax
```

With `MOJITO_DATA_PATH` set, run the real waveform controls sequentially.
Select the LAT CUDA backend installed on that machine. The EMRI sweep uses
a dense cache produced with the same backend, source and proposal coverage.
The MBHB timing driver compares sparse, full and thinned native proposals. The cross-backend driver writes reference and mixed-proposal controls for each class.

```sh
uv run --no-sync python scripts/validation/emri_run2_sweep.py --backend cuda12x --index 0 \
    --coverage pilot --phase dense --cache emri0.npz --out emri0-dense.jsonl
uv run --no-sync python scripts/validation/emri_run2_sweep.py --backend cuda12x --index 0 \
    --coverage pilot --phase compare --correction-backend jax --cache emri0.npz --out emri0-jax.jsonl
uv run --no-sync python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage S4 --index 19 \
    --stft-preset run2 --directions mixed --stride 4 --edge-seconds 3600 \
    --batches 1 4 8 16 --repeat 3 --correction-backend jax --out mbhb19-jax.jsonl
uv run --no-sync python scripts/validation/correction_backend_parity.py --backend cuda12x \
    --source emri --out correction-emri-cuda.jsonl
uv run --no-sync python scripts/validation/correction_backend_parity.py --backend cuda12x \
    --source mbhb --out correction-mbhb-cuda.jsonl
```

Compare the same rows against `--correction-backend array`. Check the reference
pixels and labels, singleton and reordered batch outputs, route reasons,
guarded samples and weighted errors. Record cold setup and warmed wall time
after device synchronization, with peak device memory and software versions.
