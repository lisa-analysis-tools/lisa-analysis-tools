# Row 19 detector response at merger

With the configured Run 2 PhenomTHM polarizations, order-20 pyResponseTDI, detector clock, STFT window and XYZ covariance, the original on-the-fly fit differs by a weighted residual norm of **23.788** in merger segment 34. Evaluating the same response directly at the detector samples gives **0.1474** with the same coarse intrinsic modes. Segments 28–33 give 0.5400 and 0.0393 respectively. Segment 27 contains a separate onset discrepancy. All comparisons retain each pathway's own support.

| Change at fixed source | Comparator | Merger residual norm |
|---|---|---:|
| Original detector spline on intrinsic nodes | Configured production | 23.78793 |
| Direct detector samples, same coarse modes | Configured production | 0.14744 |
| Direct detector samples, same coarse modes | Original spline | 23.84527 |
| Production response, coarse modes reassembled on production clock | Configured production | 0.13202 |
| Direct detector samples, coarse modes | Production response using the same coarse modes | 0.06565 |
| Production response, coarse scale increased from 12 to 24 | Configured production | 0.01580 |
| Production response, production modes reassembled on its own clock | Configured production | 0.000000022 |
| Direct detector samples, same production modes | Configured production | 0.08804 |

Of the original merger discrepancy, 23.78574 lies below 1 mHz under the configured covariance. The linearized clock-lag diagnostic gives −0.01208 s and leaves a norm of 23.78740. Holding the reconstructed 5 s modes fixed and running the production projection at 2.5 s gives a 0.03909 residual against the direct same-mode response. Independently regenerating the polarizations at 2.5 s changes the result substantially (85.34 against the 5 s mode cubics projected at 2.5 s). That comparison changes the generator as well as the sampling and cannot measure detector interpolation in isolation.

The script and per-segment records are adjacent. The norms use the unmodified complex Run 2 pixels and convolved XYZ weights without amplitude, phase or time maximization. Each row of the JSONL records its comparator. The CPU run peaked at 3,122,102,272 bytes RSS.
