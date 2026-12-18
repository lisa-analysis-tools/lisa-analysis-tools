# GPU waveform validation

Run everything from this checkout, with its Python environment. It contains the corrected and direct EMRI paths, the corrected MBHB paths and the reference-free MBHB STFT. Build it using the box's usual dependency setup and CUDA architecture, as an editable install so that `lisatools` is the checkout's `src` (the re-validation scripts refuse any other). Pass `--config-settings=cmake.define.LISATOOLS_WITH_GPU=ON` to the project's pip build so a missing CUDA toolkit fails at configure time. The EMRI paths need FEW (`fastemriwaveforms`) with its CUDA 12 plugin (`fastemriwaveforms-cuda12x`) and its data files. Without them the `native` suite's dense-fallback selection skips, which fails the suite, and `run_emri.sh` crashes at source 0 (exit 3). `run_emri.sh` turns FEW downloads off (`FEW_FILE_ALLOW_DOWNLOAD=0` unless set), so fetch the files first or set `FEW_FILE_EXTRA_PATHS` to the directory that holds them. Set `MOJITO_DATA_PATH` to the root of the `mojito_light_2p5s` release (2.5 s input cadence), the dataset of the 2026-12-17 CPU re-validation receipts, containing `catalogues`, `data` and `spacecraft`. The drivers do not check the release: on other data every difference from a CPU receipt is a data difference. The timing drivers write new result files.

Some drivers default to the configuration of their recorded receipts rather than to the library defaults. Each block below says which one it runs:

- The [Mojito re-validation](#mojito-re-validation-28-sources) runs the direct EMRI and the reference-free MBHB templates at the full library defaults.
- The EMRI timing and direct-parity commands pass the library defaults their drivers have flags for (`--reference-threshold-factor 0.01`, `--linear-envelope`) and keep the recorded configuration as comparison runs with their own output names. Their direct EMRI keeps `fallback_via_polarizations=True` (no flag; the library default is False).
- In the reference-free MBHB section, `direct_stft_run2.py` passes `--onfly-buffer defaults`; `direct_stft_bounded.py` keeps its recorded production merger on the absolute response clock (`response_epoch=None`), and `direct_stft_benchmark.py` has no such option.
- The EMRI sweep pilot and brick commands reproduce the recorded Run 2 sweep recipe. They do not run at the library defaults.
- Both runs of the synthetic plunge fixture pass `--fallback-via-polarizations`, the fixture's recorded fill (the library default is False). Only their projections differ.
- The MBHB knot-timing commands keep the on-the-fly configuration of their receipts (`merger_response="onfly"` and the absolute response clock, pinned by `mojito_sources.mbh_waveform`); their bounded runs select the production merger explicitly.

## Parity suites, corrections and EMRI paths

Run the parity suite first. It runs each selection in a fresh process and fails on a skipped or empty selection. Its `direct` suite, in the reference-free MBHB section below, covers the direct STFT device tests. An explicit native Hermite run needs all three bindings: `mbh_hermite_cells`, `mbh_hermite_project` and `mbh_hermite_signal`.
The `native` suite also runs the heterodyned EMRI template with the dense `EMRITDIWaveform` as its pinned fallback (`tests/test_emri_dense_fallback.py::DenseFallbackCUDATest`: FEW sums the tracks' harmonics, and the reference and a mixed batch match their single calls bit for bit); it builds two FEW generators on the device and runs last. It needs FEW's CUDA 12 plugin and data files: without them it skips, and the suite fails.
If its `test_dense_call_is_reproducible` fails, the device TDI response (it sums with `atomicAdd`) is not reproducible, a library finding that contradicts the reference identity of [the guide](guide.md#choosing-the-fallback) on the GPU, not the pin; otherwise look at the dense FEW stepper's history, then at the batch tracks and the correction kernel.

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

The loop runs in a subshell, so its exports and its `exit 1` stay out of your shell.

```sh
(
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
)
```

For each trial list and batch size, divide the dense `pyresponse` median by
the candidate median to measure speedup against today's production template.
The recorded `speedup_vs_fallback` divides the full on-the-fly median by the
candidate median. Report setup time and rejected rows separately.
For peak GPU memory, sample process VRAM with `nvidia-smi` during each run
and retain the samples for the benchmark PID. The CuPy pool reservation in the
timing output excludes allocations made by JAX and other native libraries.

For EMRIs, run dense and compare as separate processes. The scratch archive holds dense pixels for exactly that source, backend and proposal list. Keep the two JSONL outputs. Repeat for indices 0 through 7. The `pilot` covers the reference and the same mixed direction at both scales across the band/tail choices. The `remaining` coverage adds the other proposal directions at the default policy and needs its own archive.

This block and the brick command below reproduce the recorded Run 2 sweep recipe, as archived at 04ea049f. They are not at the library defaults. The compare phase scores a direct candidate at `cubic_tol=0.03`, with `fallback_via_polarizations=True` and the constant-amplitude transform (no `--linear-envelope`). It scores the candidate beside exact-fill controls (`cubic_tol=-1`) with pinned modes, and keeps the heterodyned reference's harmonic list at factor 1. The brick command scores that direct candidate. For the direct EMRI at the library defaults, use the [Mojito re-validation](#mojito-re-validation-28-sources).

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
    --correction-backend native --reference-threshold-factor 0.01 \
    --batches 1 4 8 16 --repeat 3 --out emri0-native.jsonl
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method direct \
    --linear-envelope --batches 1 4 8 16 --repeat 3 --out emri0-direct.jsonl
JAX_PLATFORMS=cuda python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 \
    --method direct --track-backend jax --linear-envelope \
    --batches 1 4 8 16 --repeat 3 --out emri0-direct-jax.jsonl
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method dense \
    --batches 1 4 8 16 --repeat 3 --out emri0-dense.jsonl
```

These are the library defaults the driver can reach: the heterodyned reference's harmonic list
at the factory's margin (`--reference-threshold-factor 0.01`, the default since 2026-12-17) and
the direct transform with the signed first Fresnel moment (`--linear-envelope`, the waveform's
default `linear_envelope=True` since `172e6ae7`). Without these flags the driver keeps the
configuration of the recorded timings: the reference's list at the run's own threshold
(factor 1) and `linear_envelope=False`, passed explicitly. The direct runs still use
`fallback_via_polarizations=True` from the recorded sweep (the library default is False; the
driver has no flag for it); the [Mojito re-validation](#mojito-re-validation-28-sources) runs the
direct EMRI at the full library defaults. For the comparison with the recorded timings, run:

```sh
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method heterodyne \
    --correction-backend native --reference-threshold-factor 1 \
    --batches 1 4 8 16 --repeat 3 --out emri0-native-recorded-list.jsonl
python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 --method direct \
    --batches 1 4 8 16 --repeat 3 --out emri0-direct-constant-amplitude.jsonl
JAX_PLATFORMS=cuda python scripts/validation/emri_run2_timing.py --backend cuda12x --index 0 \
    --method direct --track-backend jax \
    --batches 1 4 8 16 --repeat 3 --out emri0-direct-jax-constant-amplitude.jsonl
```

Run each physical comparison in a fresh process. The source 0 correction uses pinned harmonics, single-precision tables and an exact day. Both MBHB runs use binary64 Hermite corrections on the same shifted S4 source 18 proposal. Check the weighted and pixel differences across implementations, then inspect `within_physical_budget` for the separate MBHB comparison against full fallback.

```sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source emri --out gpu-parity-emri.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source mbhb --mbhb-grid intermediate --out gpu-parity-mbhb-intermediate.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/correction_backend_parity.py \
    --backend cuda12x --source mbhb --mbhb-grid full --out gpu-parity-mbhb-full.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 0 --linear-envelope --out gpu-parity-direct-emri0.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 5 --linear-envelope --out gpu-parity-direct-emri5.jsonl
```

With the production detector-start buffer, the standalone direct EMRI reference
has 35 track days and one exact day for source 0, and 31 track days and five
exact days for source 5. The opening day crosses the detector boundary.
The driver compares native and JAX
singletons, then checks each backend's pixels, labels and segment classifications
against its own singletons in both batch orders.

The two `emri_direct_backend_parity.py` commands pass `--linear-envelope`, the
waveform's default signed first Fresnel moment (`linear_envelope=True` since
`172e6ae7`). Without the flag the driver passes `linear_envelope=False`
explicitly, the constant-amplitude transform of the recorded receipts. Like the
timings, the driver keeps `fallback_via_polarizations=True`. Run the
constant-amplitude comparison too, with its own output names:

```sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 0 --out gpu-parity-direct-emri0-constant-amplitude.jsonl
JAX_PLATFORMS=cuda JAX_ENABLE_X64=true python scripts/validation/emri_direct_backend_parity.py \
    --backend cuda12x --index 5 --out gpu-parity-direct-emri5-constant-amplitude.jsonl
```

The dense and heterodyned benchmarks above provide the independent costs on the
same inputs.

For the historic synthetic plunge fixture, the dense and sparse timers synchronize the device at both ends of each call. Its optional analytic A/E/T statistic is specific to that fixture. The first command uses the default projection (`--linear-envelope`); the second keeps the constant-amplitude transform of the fixture's recorded runs. The script overwrites the figures in its output directory, so each run names its own.

```sh
python scripts/emri/compare_sparse_stft_vs_dense.py --preset plunging --backend cuda12x \
    --fallback-via-polarizations --linear-envelope --repeat 3 --no-show \
    --outdir emri_sparse_vs_dense_plunging
python scripts/emri/compare_sparse_stft_vs_dense.py --preset plunging --backend cuda12x \
    --fallback-via-polarizations --repeat 3 --no-show \
    --outdir emri_sparse_vs_dense_plunging_constant_amplitude
```

## Reference-free MBHB STFT

Run the following in the same environment. The subshell keeps `set -e` and the exports out of your shell, and so out of the Mojito re-validation below.

```sh
(
set -e
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true
python scripts/validation/waveform_gpu_checks.py --suite direct
python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 --onfly-buffer defaults \
    --family-backend array native jax --tols 1e-4 1e-5 --depths 0 1 full --out mbhb-direct.jsonl
for sampler in array native jax; do
    for b in 1 4 8 16; do
        python scripts/mbh/direct_stft_benchmark.py --backend cuda12x --source waveform \
            --family-backend "$sampler" --tol 1e-4 1e-5 --max-depth 0 1 full \
            --batch "$b" --repeat 3 --require-measured --out "mbhb-direct-$sampler-b$b.jsonl"
    done
done
)
```

The Run 2 comparison evaluates all three samplers against the same dense array oracle.
An exit 1 from `direct_stft_run2.py` is a `within_tol` finding with a complete receipt, not a crash. `set -e` stops the block there, so run the benchmark loop on its own afterwards.
`--onfly-buffer defaults` builds the on-the-fly model at the waveform defaults (production
buffer, bounded merger, merger-day response clock). Keep the flag: the driver's own default is
still `historical`, the recorded configuration without the buffer.
The benchmark accepts one numeric batch size per call. Keep each JSONL so an
out-of-memory case and the measurements that completed can both be inspected.

Run `scripts/mbh/direct_stft_bounded.py` for Run 2
sources 3 and 19 as well. Choose `--merger-backend array --family-backend native`
and repeat with `--merger-backend jax --family-backend jax`. Supply
`--backend cuda12x --row N --out NEW_FILE` each time. This exercises the
finite receiver, direct transform and dense control together. The
`--suite direct` command above includes the overlapping-window and receiver
device tests. See [the bounded direct STFT notes](../direct_stft/bounded-response.md)
for prerequisites and the corresponding CPU receipts.

Compare warmed end-to-end proposal time at matched errors, including any exact or fallback work. Record device and software versions, reference setup cost, peak device memory and fraction of rows using each method alongside wall time. CPU timings alone cannot select the production algorithm.

## Mojito re-validation (28 sources)

On 2026-12-17 all 20 MBHB and 8 EMRI Mojito sources passed on the CPU at the library defaults
([MBHB receipts](../direct_stft/reval-2026-12-17-d6c92db8/README.md),
[EMRI receipts](../../scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8/README.md)).
Rerun the same census on the GPU with the scripts in
[`scripts/validation/mojito_reval/`](../../scripts/validation/mojito_reval/README.md). The MBHB
script runs the CPU command per source (`direct_stft_run2.py --onfly-buffer defaults --tols 1e-5
1e-4 --depths 1 --scale 12 --repeat 1`), scoring the `array`, `native` and `jax` samplers in one
process. The EMRI script runs the dense production cache, the direct template at the library
defaults and the stored L1 injection for each source. Each script runs one heavy process at a
time and needs a fresh output directory. Both read `MOJITO_DATA_PATH`, which must name the
`mojito_light_2p5s` release; `compare.py` reports whether each source's grid, noise and brick
equal the CPU receipt's. Check the commands first:

```sh
out=$HOME/mojito-reval-$(git rev-parse --short=8 HEAD)
scripts/validation/mojito_reval/run_mbh.sh --dry-run --backend cuda12x --python python --out "$out/mbh"
scripts/validation/mojito_reval/run_emri.sh --dry-run --backend cuda12x --python python --out "$out/emri"
```

Then run the census inside `tmux` or `screen`: if the SSH session drops, the hangup kills the
running Python step and the script stops.

```sh
set -o pipefail
out=$HOME/mojito-reval-$(git rev-parse --short=8 HEAD)
scripts/validation/mojito_reval/run_mbh.sh --backend cuda12x --python python --out "$out/mbh"
scripts/validation/mojito_reval/run_emri.sh --backend cuda12x --python python --out "$out/emri"
python scripts/validation/mojito_reval/compare.py --mbh "$out/mbh" --emri "$out/emri" \
    | tee "$out/compare.md"
```

`run_mbh.sh` exits 1 when a row has a `within_tol` finding; its receipts are complete and the
loop has gone on to the next rows. Each MBHB process loads all its samplers before it opens its
receipt, so a sampler that cannot load (the native kernel or the JAX port) leaves row 0 without
a complete record and the script stops with exit 3. Rerun with `--samplers array` (the CPU
census's sampler) or `--samplers "array jax"` into a fresh directory, and give `compare.py` only
that directory.

`compare.py` applies the CPU run's gate against the dense reference of the same backend:
noise-weighted error at most 0.1, MBHB `within_tol` at `tol=1e-5`, and the EMRI driver's enforced
checks. It exits nonzero on a failure. It also prints each error minus its CPU receipt value
without a tolerance. On CUDA the bitwise comparisons with the CPU archive (extension hash, dense
and control pixels) are reported, not enforced; the scripts' README gives the classification.
It fails if any of the 28 sources is missing; `--allow-partial` lists the missing ones instead.
A crashed source stops a script (exit 3), and a step refused by the guard stops it with exit 5.
An EMRI source whose enforced checks failed stops `run_emri.sh` with exit 4 and keeps its receipt.
After exit 3 or 5, rerun the stopped source and the ones after it into a new directory; after
exit 4, rerun only the later sources. Then give the directories in one call; `compare.py` merges
them per source. Give it only directories that hold receipts: a directory without any fails the
merge with "no receipts in DIR". For example, after EMRI source 5 crashed:

```sh
scripts/validation/mojito_reval/run_emri.sh --backend cuda12x --python python --out "$out/emri-rerun" 5 6 7
python scripts/validation/mojito_reval/compare.py --mbh "$out/mbh" \
    --emri "$out/emri" --emri "$out/emri-rerun" | tee "$out/compare.md"
```

The copy of a source that holds its terminal record is used, and a crashed copy is listed as
not used. A source finished in both directories, passing or failing, is refused: a rerun does not
replace a finished receipt. The source 3 `n_side` band study of the CPU run is not part of this
census.
