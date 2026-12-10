# Finite-cadence MBHB merger response

On Run 2 references 3 and 2, the scale-12 harmonic fits reproduce the configured production waveform when passed through its 5 s response. Directly evaluating the same fitted modes through the on-the-fly response gives a different result on merger day 34. Both comparisons use the original detector labels, without time or phase alignment.

| Weighted residual | Source 3 | Source 2 |
|---|---:|---:|
| Full 47-day original on-the-fly fit vs production | 15.033317 | 6.999009 |
| Full 47-day coarse modes through production vs production | 0.00006520 | 0.00003328 |
| Merger day, direct on-the-fly samples vs the same modes through production | 14.013404 | 7.128420 |
| Merger day, original detector spline vs direct on-the-fly samples | 1.020512 | 0.176026 |
| Production vs filtered injection | 0.433144 | 4.947541 |
| Original on-the-fly fit vs filtered injection | 15.040466 | 6.511193 |

## Sampling the six links and forming XYZ

The 2.5 s and 1.25 s controls reuse the identical fitted incident modes at the new sample times. Each resulting XYZ series is sampled on the original 5 s analysis labels. In the hybrid control the finer six links are sampled on the actual 5 s link labels and combined using the original 5 s TDI delay routine and its original split time origin. Replaying the original links this way reproduces the local XYZ exactly on both sources.

| Weighted change inside ±2048M | Source 3 | Source 2 |
|---|---:|---:|
| Direct on-the-fly vs 5 s response | 14.01354 | 7.12841 |
| Direct on-the-fly vs 2.5 s response | 14.83082 | 5.56531 |
| Direct on-the-fly vs 1.25 s response | 0.10815 | 0.94650 |
| Substitute 2.5 s links, fixed 5 s combination | 0.00105 | 0.05210 |
| Change 5 s to 2.5 s combination, fixed 2.5 s links | 0.82058 | 4.00390 |
| Substitute 1.25 s links, fixed 5 s combination | 0.00136 | 0.05211 |
| Change 5 s to 1.25 s combination, fixed 1.25 s links | 13.90600 | 6.37093 |

These norms locate the large change downstream of the six sampled link values. They do not determine its origin within the TDI combination. The highest instantaneous frequency found among the eight incident modes at detector labels within ±120M was 0.035052 Hz on source 3 and 0.067482 Hz on source 2. The 5 s Nyquist frequency is 0.1 Hz. Those samples give no bound on the bandwidth of the six projected links.

## Replacing a bounded set of detector samples

The trial replaces original on-the-fly XYZ only at the data labels within the stated half-width of detector-frame merger. Here M is the total mass in seconds, 3.76296 s and 3.33657 s respectively. The unmodified production projection uses reconstructed coarse-mode polarizations, the production incident lattice including its fractional offset, the actual orbit, the configured 15,000 s discard and the same TDI order. The shortest input crop includes this history, the on-the-fly delay buffer and the sky delay, clipped at physical input endpoints. The table gives full 47-day norms against each independent comparator. All smaller crops reproduced the corresponding full coarse-projection XYZ to relative sample L2 below 8.2e-11.

| Half-width | Output samples 3 / 2 | Against production, 3 / 2 | Against injection, 3 / 2 |
|---|---:|---:|---:|
| 20M | 30 / 27 | 1.21205 / 138.86335 | 1.28807 / 138.83728 |
| 60M | 90 / 80 | 0.04145 / 76.00966 | 0.43519 / 76.16195 |
| 120M | 180 / 161 | 0.01425 / 0.83831 | 0.43338 / 5.01949 |
| 512M | 770 / 683 | 0.00659 / 0.00563 | 0.43317 / 4.94753 |
| 2048M | 3082 / 2733 | 0.00627 / 0.00550 | 0.43317 / 4.94753 |

A short hard splice can increase the weighted error substantially. At ±512M the local replay required 3,936 and 3,795 incident samples from series of 1,051,939 samples. This is the smallest tested extent that gave residuals below 0.01 on both references. The 0.01 describes these measurements. The experiment covers two CPU reference parameters, the original detector-knot policy and one physical cadence. It measures neither runtime speedup nor proposal accuracy.

A possible downstream interface would carry the integer detector indices and replacement XYZ per source. A dense evaluator would replace those indices before windowing. A relative template would use the union of the proposal and reference indices with each waveform's own full values and support. A direct spectral evaluator would split affected cells or evaluate the affected day on the exact sample grid, preserving the original window and counting each sample once. Any deployment would need independent tests of those paths, reordered batches, crossing segment edges and mixed proposals. The experiment leaves waveform settings unchanged.

## Reproduction

The archived row JSONLs include physical parameters, helper and binary digests, all 47 segment residuals and normalized mismatches. The waveform checkout was `17c94ebac8f77ed5c78fbe27146150bfabb355df`. The filtered single-source helper was `scripts/validation/emri_run2_brick.py` from `fffbd408`, with eight days of context requested on both sides. The staged CPU extension SHA-256 was `73d16c765071ac2575f1633553c2e6fa8df7884accf9811ebcf4d54fe1c9dc73`. Both source rows are from the direct catalogue at `fac6446c`. The shared setup checks catalogue coordinates, Run 2 waveform settings, orbit span, sample labels and the instrument covariance configuration. The analysis uses 47 Tukey-windowed days of XYZ, 17,280 samples per day, bins 9–8639, and the convolved Run 2 instrument weights.

For the archived experiment, place the adjacent driver in the corresponding validation directory of an isolated checkout of the waveform revision, copy in the indicated filter helper, and select an interpreter importing that checkout, Phentax, BBHx and the staged extension. Set `MOJITO_DATA_PATH` to the Run 2 data root, `DIRECT_CATALOGUE` to the direct checkout's `docs/direct_stft/catalogue-fac6446c` directory and `WAVEFORM_LOCK_RUNNER` to the shared lock launcher. Run from the isolated checkout with fresh output paths.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for row in 03 02; do
    python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -Bu \
        scripts/validation/response_parity/mbhb_light_projection.py \
        --index "$row" --direct-record "$DIRECT_CATALOGUE/row-$row.jsonl" \
        --out "row$row-projection.jsonl" || exit 1
done
```
