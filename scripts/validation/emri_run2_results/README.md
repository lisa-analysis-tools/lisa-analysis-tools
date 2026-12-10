# Run 2 EMRI catalogue validation

[Eight-source measurements and resource totals](SUMMARY.md)

These are source-local, 36-day waveform comparisons. All eight systems start at
the historical brick window, 11,650.5 seconds after the catalogue reference epoch.
The dense response uses its configured 15,000-second buffer, which extends
3,349.5 seconds beyond this lead. The first day stays in every score. The full
Run 2 search trims 200 hours at either end of the observation. None of the eight
short windows reaches the catalogue plunge.

The driver reads the Run 2 waveform block and STFT/noise presets. Each day has
17,280 samples at 5 seconds and 8,631 retained positive-frequency bins (indices
9 through 8,639 inclusive). The checked Tukey window has taper setting 10,000
seconds. The full XYZ covariance includes the configured transfer functions,
filtering, signed alias and window convolution at the injected instrumental
noise parameters, with zero Galactic foreground. The inner product acts on
the original windowed waveform pixels. The noise record gives the parameters.

FEW receives physical spin magnitude and signed equatorial inclination.
Sources 0 and 3 have negative inclination sign. Spin steps perturb the positive
physical coordinate. The waveform uses the Run 2 prior fill of zero for
`Phi_theta0`. Setup records retain the original catalogue polar phase and the
exact 14-component vectors actually passed to each generator. The 12 physical
coordinates and mixed directions follow historical S1, reconstructed from its
four-significant-figure printed steps and seed 1. S1 drew separate mixed vectors
at 1× and 10×. Both scales are nominal. The `step_*` columns give the newly
measured displacement norms.

Historical S1 used 144 six-hour segments, 10-second sampling, 646 retained
bins, Tukey alpha 0.5 and analytic weights. Its reported catalogue-wide worst
pinned errors were 0.0016 and 0.013 at the two scales. Its worst free-selection
errors were 1.0 and 2.4. The present report scores the Run 2 grid and noise model
independently. [Historical S1 tables](../heterodyned_out/mojito/SUMMARY.md)

## Reproduce

From the integration worktree, use the local Mojito catalogue, L1 source bricks
and orbit, and an installation of FEW with its model data available offline.
For the Mac baseline, the package Python sources came from
`6c7592cc012f0e58e77e360a0c66a25bfff09b0b`, with the existing installed
CPU extensions. Every archived CPU comparison used the legacy array
implementation. Early pilot records predate the selector and can be identified by
the segment-tables source hash
`634a05f0e6d72c2e5ddfce2f3b425839dd9441e59fcbc02f55ca708178365cac`.
An isolated import path protected the run from concurrent
development in the checkout. The driver reports the package path, table-source
hash, driver hash, worktree HEAD and FEW version. To reproduce that baseline
with an editable installation of lisaanalysistools, use a fresh scratch directory.

```sh
set -e
scratch=$(mktemp -d)
mkdir -p "$scratch/base" "$scratch/results"
git archive 6c7592cc012f0e58e77e360a0c66a25bfff09b0b src/lisatools | tar -x -C "$scratch/base"
cat > "$scratch/base/sitecustomize.py" <<'PY'
import sys
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != "_lisaanalysistools_editable"]
PY
export PYTHONPATH="$scratch/base:$scratch/base/src"
export FEW_FILE_ALLOW_DOWNLOAD=0
export FEW_FILE_EXTRA_PATHS="$HOME/Library/Application Support/few/v2.1.0/download"
export MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for coverage in pilot remaining; do
  for index in 0 1 2 3 4 5 6 7; do
    tag="$index"
    if [ "$coverage" = remaining ]; then tag="_remaining$index"; fi
    for phase in dense compare; do
      .venv/bin/python -Bu scripts/validation/emri_run2_sweep.py \
        --phase "$phase" --coverage "$coverage" --index "$index" --backend cpu \
        --cache "$scratch/${coverage}$index.npz" --out "$scratch/results/$phase$tag.jsonl"
    done
  done
done
```

Each cache is local scratch, approximately 43 MiB for the pilot and 413 MiB
for remaining coverage. Use the optional comparison argument
`--direct-reference-output direct0-reference.npy` to retain the placed
complex128 XYZ pixels at the reference from the positive-tolerance direct
call. Both phases check physical inputs and geometry. Files
are created exclusively. Each completed phase ends with a `complete` record.

For a **CUDA box run**, select the installed target checkout without the Mac
snapshot overlay, use that box's local FEW/Mojito paths, an empty result/cache
directory and `--backend cuda12x` or `cuda13x`. Select the correction with
`--correction-backend array|native|jax|auto`. The default is `array`. Run the
dense phase once per source/coverage/backend, then reuse the cache with a new
comparison output file for each correction implementation. New method records
identify the resolved segment-table and carrier-node implementations and the
correction class. Explicit native/JAX requests require a supporting package.
The JAX timing path checks the selected device, waits for returned values and
effects, and synchronizes the CUDA owner when present. Both phases must use the same
backend. Calls and reference setup synchronize the selected device before and
after timing. Call times exclude the subsequent host copy and norm calculation.
Process RSS measures host memory. Production CUDA FEW/response accuracy, peak
VRAM and speed require execution on the box.

## Record schema

- `setup` identifies the source, configuration, coordinate order, physical
  proposals, band, cadence, sample window, software and process setup time.
- `dense` measures an independent `EMRITDIWaveform` call with free FEW mode
  selection at threshold `1e-4`. Its cached pixels are the production baseline.
- `noise` records the noise construction and weight allocation.
- `method_setup` measures construction of a source reference. `segment_counts`
  is ordered zero, table, exact. `mode` identifies each day. `width_bins` is
  the widest allocated per-component band. `table_bytes` and `array_bytes`
  are actual array sizes. The minimum block is one day even if it exceeds
  `max_elements`. RSS includes the generator and its allocations.
  `unsupported` means the package could not construct any table for that policy.
- `baseline` separately calls the all-exact fill (`cubic_tol=-1`) with pinned
  and free harmonic selection, and the standalone sparse waveform
  (`n_side=30, cubic_tol=.03`) with free selection. The latter can select zero,
  track or exact segments. `exact_counts` and `direct_counts` give the counts
  in that order. `modes` contains the free harmonic list. `step_pin`,
  `step_free` and `step_dense` are true new norms relative to each method's
  own reference.
- `heterodyne` scores the generated waveform on the same grid against
  independently called `pin`, `free` and `dense` controls. Each score contains
  absolute weighted error, fixed-time/phase normalized mismatch and both norms.
  `reason`, `accepted` and `drift` give the package decision.
  `exact_pinned_fields` includes the pixels and both placement labels.
  The two positive-bin labels produced by dividing by duration versus
  multiplying by the reciprocal can differ by one binary64 ULP. Both must
  represent the same raw first bin, all 36 days and the exact start time.
- `batch` compares the two selected singleton rows with their corresponding
  rows in forward and reversed pairs, byte-for-byte including labels. These
  are random 0 at both scales in the pilot, and m1 and m2 at 1× in remaining
  coverage. `route_equal` also checks the heterodyne fallback reasons.

The pilot compares `side60_tail64800`, `side30_tail64800` and `side60_tail0` on
the reference and two mixed proposals. Remaining coverage uses only the first
policy and repeats the reference, then evaluates the other 14 directions per
scale. The independent dense generator accepts singletons.

Audit completed files with `python3 scripts/validation/emri_run2_results/audit.py`.
Use `--directory PATH` for another output tree, `--pilot` for mixed-only coverage
and `--indices 0 1` for a subset. This check reads only JSONL metadata and scores.
