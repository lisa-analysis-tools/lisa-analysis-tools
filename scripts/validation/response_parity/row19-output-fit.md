# MBHB 19 detector output fit

Both experiments use the Run 2 XYZ weights and detector samples at the reference parameters of MBHB 19. The reported norm is the square root of the noise-weighted squared residual, with no phase or time alignment. The sampled control evaluates the delayed TDI at each retained detector tick using the same intrinsic modes as the fitted waveform.

## Output grid density

The original sweep at `6b06df6f` subdivided each native interval longer than ten seconds times the subdivision factor, then applied the usual merger refinement. It used the same Phenom samples at all four factors within each parameter point. The proposal is the archived S2 random direction 0 at scale 1. Its change error is the weighted norm of the fitted template change minus the production template change, measured from each model's own reference.

| Subdivision factor | Reference fit vs sampled TDI | Reference fit vs production | Proposal change error vs production |
|---:|---:|---:|---:|
| 1 | 0.54937 | 0.56410 | 0.49383 |
| 2 | 0.39503 | 0.41882 | 0.36530 |
| 4 | 0.30129 | 0.33094 | 0.26997 |
| 8 | 0.23920 | 0.27822 | 0.20566 |

From the integration checkout, use the CPU environment and shared serial process wrapper described for the other response parity checks. Run `scripts/validation/response_parity/mbhb_output_density.py --index 19 --out NEW.jsonl` for the sweep or `scripts/validation/response_parity/mbhb_output_epoch.py --out NEW.jsonl` for the clock control. Both accept `--records` for the directory containing the archived direct-catalogue row. `row19-output-density.jsonl` preserves the recorded metrics and execution metadata.

## Same-knot clock translation

At `5d16b4f2` the diagnostic subtracted 132,796,800 seconds from the detector queries, padded source knots and both C++ orbit-table origins. Every supplied time round-tripped exactly. The orbit table values and spacings stayed fixed. Both output spline fits used the original absolute detector labels, identical knots and identical support. The sum of the unshifted diagnostic modes reproduced the public waveform with zero weighted difference. The CPU process peaked at 3,344,220,160 bytes RSS.

| Row 19 reference measurement | Original epoch | Local epoch |
|---|---:|---:|
| Fitted vs direct samples | 0.54937 | 0.33925 |
| Fitted vs configured production | 0.56410 | 0.36261 |
| Direct samples vs configured production | 0.15259 | 0.13342 |
| Fitted vs direct in segments 28–33 | 0.54535 | 0.33707 |

Moving the origin changed the fitted waveform by 0.45806 and the direct samples by 0.07808. The fit-versus-direct squared error fell by 61.9% with identical physics and output sampling. This establishes sensitivity to the clock used inside the delayed-response computation. The experiment changes the clock for both the orbit and intrinsic spline evaluation and does not isolate a particular subtraction. The remaining 0.33925 has no attribution from this control.

On the original clock, segments 28–33 account for 98.54% of the squared fit error. The largest single segment is 33 (norm 0.27209). Bins below 0.3 mHz account for 97.47%, and the strongest bin in each live segment was between 9 and 13 (0.104–0.150 mHz). The signed projection of the `(2,-2)` mode residual on the summed residual accounts for 96.51% of the squared error. The receipt includes independent mode norms as well as signed projections, which include interference between modes.

The smallest demonstrated change is a response-local time origin. It uses the existing node count and improves this reference against both controls. Hardware parity and finite proposal changes with that arithmetic remain unmeasured. As a bound on a more expensive option, replacing only the `(2,-2)` mode by direct samples in segments 28–33 would give 0.13312 against the original direct sample control. This follows from subtracting twice that mode's signed projection and adding its squared norm in those six segments. It supplies neither a general selection criterion nor a production comparison for that hybrid. The diagnostic applies no waveform or catalogue policy changes.
