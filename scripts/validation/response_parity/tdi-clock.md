# MBHB merger clock and alias controls

A common fractional delay accounts for less than 0.000001 of the Run 2 weighted residual on either reference. On source 3, filtering oversampled on-the-fly XYZ before decimation explains nearly the entire 5 s discrepancy. On source 2 the configured finite-cadence response also has a substantial high-frequency difference.

## Clock and fractional lag

The measurement uses the same fixed scale-12 incident modes, orbit, binary and production configuration as the paired projection replays. The candidate is the finite-cadence response selected on the original 5 s detector labels. The comparator evaluates the fitted modes directly at those labels. The fit applies one factor exp(−2πifτ) to all three windowed candidate channels, minimizing the unchanged merger-day weighted norm over ±5 s. The table gives the actual incident-to-link shift and fitted lag in seconds. Every unaligned residual is retained.

| Row | Receiver cadence (s) | Actual grid shift (s) | Fitted lag (s) | Unaligned norm | Norm after lag |
|---:|---:|---:|---:|---:|---:|
| 3 | 5 | −1.685973 | −0.000003063 | 14.013404 | 14.013404 |
| 3 | 2.5 | +0.814027 | −0.000002182 | 14.830806 | 14.830806 |
| 3 | 1.25 | −0.435973 | −0.000001724 | 0.108147 | 0.108147 |
| 3 | 0.625 | +0.189027 | −0.000000087 | 0.064845 | 0.064845 |
| 2 | 5 | +0.557569 | +0.000093749 | 7.128420 | 7.128420 |
| 2 | 2.5 | +0.557569 | +0.000001578 | 5.565145 | 5.565145 |
| 2 | 1.25 | +0.557569 | +0.000000288 | 0.946072 | 0.946072 |
| 2 | 0.625 | −0.067431 | −0.00000000046 | 0.013823 | 0.013823 |

The physical input starts at the same epoch for every cadence within each source. The projection buffer starts at that epoch plus the actual grid shift. The delayed-link routine returns channel samples. Its corresponding times come from the stored projection clock. In all eight calls every emitted label matched its raw TDI label exactly, and every XYZ value at those indices compared equal. The JSONLs report the kernel discard in samples, array bounds and the first and last nonzero labels separately. The physical response can already have decayed to zero within the emitted interval.

For an independent check, one of the six links carried a 5 mHz complex exponential. The predicted X channel was computed from the signed stock TDI-2 terms using the measured orbit light times at the actual output labels. The CPU combiner evaluated both real and imaginary inputs. Across all eight cases its relative error was at most 6.16e-14 and its phase-equivalent lag below 2.0e-12 s. Three synthetic spectra with injected common lags of −1.84, 0 and +0.397 s verified the weighted fit's sign and recovery to 9e-9 s. An auxiliary unweighted time-domain fit in the records uses a different, coarser optimizer tolerance. Its microsecond estimates do not establish precision below that tolerance.

## Filtering before retaining the data labels

This diagnostic evaluates direct XYZ and finite-cadence XYZ on each finer clock. A zero-phase polyphase FIR (SciPy, Kaiser β = 10) decimates each to the original 5 s labels. Thirty extra 5 s samples on either side provide the filter history. Only the difference within ±2048M enters the norm below. This is a diagnostic filter distinct from the Run 2 injection preprocessing.

| Weighted norm at 0.625 s input cadence | Source 3 | Source 2 |
|---|---:|---:|
| Direct XYZ, raw 5 s samples vs filtered 5 s samples | 14.01500 | 5.90163 |
| Finite response, raw 5 s samples vs filtered 5 s samples | 13.94921 | 5.89940 |
| Filtered direct vs filtered finite response | 0.00086 | 0.01177 |
| Configured 5 s response vs filtered direct | 0.00546 | 3.94796 |

On source 3, 14.00794 of the 14.01340 raw residual norm lies below 1 mHz. The filtered 0.625 s direct signal agrees closely with the 5 s production replay even though filtering changes the raw direct samples by 14.01500. At 2.5, 1.25 and 0.625 s, the unweighted relative differences in merger-day XYZ samples decrease from 3.56e-6 to 2.45e-7 to 2.86e-8. The nonmonotone raw weighted residual is sensitive to frequency folding when retaining the 5 s labels. An incident mode's instantaneous frequency alone does not measure the spectrum of the complete XYZ transient.

For source 2 the 5 s residual contains 5.91247 below 1 mHz and 3.97874 above 20 mHz, added in quadrature with the middle bands. Anti-aliasing the aggregate XYZ output does not reproduce the configured 5 s response on this source. In the independent stage control, sampling the 1.25 s links on the 5 s grid and applying the original 5 s TDI combiner differed from the 5 s replay by only 0.05211 on source 2 and 0.00136 on source 3. These tests support retaining the actual delayed-link interpolation and physical input clock for production parity. They give no evidence for a shared time-label correction. The specific high-frequency features of each link and the cause of the injection residual intrinsic to production remain unmeasured.

## Reproduction

Follow the environment and checkout instructions in [the paired projection report](light-projection.md). Place both adjacent Python drivers in the frozen validation directory. Run each source in its own locked process with a fresh output path.

```bash
for row in 03 02; do
    python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -Bu \
        scripts/validation/response_parity/mbhb_tdi_clock.py \
        --index "$row" --direct-record "$DIRECT_CATALOGUE/row-$row.jsonl" \
        --out "row$row-clock.jsonl" || exit 1
done
```

The measured waveform revision is `17c94ebac8f77ed5c78fbe27146150bfabb355df`. The CPU binary SHA-256 is `73d16c765071ac2575f1633553c2e6fa8df7884accf9811ebcf4d54fe1c9dc73`. Its generated CPU `LISAResponse.cxx` matched the waveform revision's `LISAResponse.cu` byte for byte. The setup in each receipt includes the clock driver digest.
