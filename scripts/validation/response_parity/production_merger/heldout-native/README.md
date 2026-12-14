# Held-out bounded-merger knot survey

## Results (all 20 Run 2 MBHB sources)

Each source has four held-out proposals: two new random directions at 1× and two at 10× the
archived S2 step. Every proposal is corrected on three knot grids. Each corrected waveform is scored
against the full independent fallback, i.e. the original bounded waveform at the same proposal. The
budget is 0.1 on the noise-weighted error of an *accepted* correction.

| Grid | Accepted | Refused (sent to fallback) | Accepted above 0.1 | Worst accepted error |
|---|---|---|---|---|
| full knots | 80 / 80 | 0 | 0 | 1.19e-9 (source 2, 10×) |
| stride 2 | 80 / 80 | 0 | 8: all four proposals of sources 17 and 19 | 0.509 (source 19, 10×) |
| keep 7 of 8 | 80 / 80 | 0 | 4: all four proposals of source 19 | 0.321 (source 19, 10×) |

- **Full knots pass everywhere.** The largest error is 1.19e-9.
- **Thinned grids pass on 18 of 20 sources.** Leaving out 17 and 19, the worst values are 0.0602
  for stride 2 and 0.0361 for keep 7 of 8, both on source 14. On source 17, keep 7 of 8 passes at
  ≤ 0.0752; only stride 2 fails there (0.124 to 0.132).
- **No proposal was refused on any grid.** The router accepted every over-budget thinned
  correction. It did not catch them.
- **JAX on source 18 matches native.** The paired JAX run takes the same routes and fits the same
  knot counts. Its pixels differ from native by at most 1.46e-8.
- The largest normalized mismatch of an accepted correction is 1.08e-8. No correction needed
  exact-phase samples.

The table gives the worst accepted error per source and grid over the two proposals at each scale,
as 1× / 10×. It also gives the fitted detector knots of the reference fit per mode. Bold marks values
above 0.1.

| Source | Full knots | Stride 2 | Keep 7 of 8 | Reference knots: full / stride 2 / keep 7 of 8 |
|---|---|---|---|---|
| 0 | 6.5e-10 / 8.3e-10 | 0.00308 / 0.00421 | 0.00195 / 0.00244 | 24,935 / 13,212 / 22,004 |
| 1 | 6.5e-10 / 5.5e-10 | 0.00997 / 0.0105 | 0.00542 / 0.00562 | 20,884 / 11,118 / 18,442 |
| 2 | 8.0e-10 / 1.2e-9 | 0.00601 / 0.00682 | 0.00303 / 0.00341 | 21,653 / 11,547 / 19,127 |
| 3 | 3.0e-10 / 4.8e-10 | 0.00711 / 0.00852 | 0.00376 / 0.00417 | 23,172 / 12,380 / 20,474 |
| 4 | 6.0e-10 / 6.8e-10 | 0.00846 / 0.0100 | 0.00524 / 0.00597 | 16,312 / 8,824 / 14,440 |
| 5 | 3.0e-10 / 2.6e-10 | 0.00242 / 0.00309 | 0.00128 / 0.00167 | 18,621 / 10,096 / 16,490 |
| 6 | 1.5e-10 / 2.0e-10 | 0.00939 / 0.00660 | 0.00435 / 0.00350 | 13,073 / 7,260 / 11,620 |
| 7 | 6.7e-10 / 8.7e-10 | 0.0187 / 0.0200 | 0.0107 / 0.0105 | 9,796 / 5,693 / 8,771 |
| 8 | 3.3e-10 / 3.1e-10 | 0.0146 / 0.0168 | 0.00717 / 0.00876 | 10,965 / 6,342 / 9,809 |
| 9 | 2.4e-10 / 2.4e-10 | 0.0222 / 0.0250 | 0.0125 / 0.0137 | 9,144 / 5,384 / 8,204 |
| 10 | 4.9e-10 / 4.4e-10 | 0.0368 / 0.0355 | 0.0170 / 0.0190 | 10,062 / 5,886 / 9,018 |
| 11 | 1.8e-10 / 1.5e-10 | 0.0223 / 0.0280 | 0.0120 / 0.0139 | 8,485 / 5,059 / 7,628 |
| 12 | 3.5e-11 / 4.2e-11 | 0.00745 / 0.00889 | 0.00470 / 0.00564 | 8,838 / 5,407 / 7,981 |
| 13 | 1.1e-10 / 8.6e-11 | 0.0458 / 0.0497 | 0.0284 / 0.0285 | 8,814 / 5,571 / 8,003 |
| 14 | 7.9e-11 / 7.9e-11 | 0.0541 / 0.0602 | 0.0296 / 0.0361 | 5,321 / 3,835 / 4,950 |
| 15 | 4.3e-11 / 4.2e-11 | 0.0222 / 0.0262 | 0.0127 / 0.0150 | 5,243 / 3,959 / 4,921 |
| 16 | 2.3e-11 / 1.7e-11 | 0.0174 / 0.0220 | 0.0110 / 0.0156 | 5,125 / 4,018 / 4,848 |
| 17 | 1.2e-10 / 7.4e-11 | **0.129 / 0.132** | 0.0661 / 0.0752 | 7,673 / 5,580 / 7,150 |
| 18 | 2.5e-11 / 2.7e-11 | 0.0454 / 0.0555 | 0.0279 / 0.0334 | 5,799 / 5,221 / 5,654 |
| 19 | 9.9e-11 / 1.1e-10 | **0.457 / 0.509** | **0.275 / 0.321** | 7,743 / 7,122 / 7,588 |

### Fixed local response epoch on sources 17 and 19

The survey above uses the ordinary response clock. The fixed-epoch repeats rerun the same four
held-out proposals of one source with a fixed local response epoch. The epoch is the day nearest the
reference merger. Both the corrections and their fallback use that clock. The receipts are
`../heldout-fixed-clock-17.jsonl` and `../heldout-fixed-clock-19.jsonl`. All 12 corrections were
accepted in each. Each table cell gives the range over the four proposals.

| Grid | Source 17, ordinary | Source 17, fixed epoch | Source 19, ordinary | Source 19, fixed epoch |
|---|---|---|---|---|
| full knots | 7.2e-11 to 1.2e-10 | 7.1e-11 to 9.7e-11 | 9.7e-11 to 1.1e-10 | 9.2e-11 to 1.1e-10 |
| stride 2 | **0.124 to 0.132** | 0.00201 to 0.00208 | **0.413 to 0.509** | 0.00345 to 0.0413 |
| keep 7 of 8 | 0.0654 to 0.0752 | 0.00115 to 0.00130 | **0.237 to 0.321** | 0.00165 to 0.0242 |
| Reference vs raw pyResponse, ordinary → fixed | 0.107 → 0.0203 | | 0.531 → 0.342 | |
| Fixed epoch | | 148,348,800 s | | 132,796,800 s |

The fixed epoch brings both sources within budget on every grid. Source 17's local reference
reproduces the bounded-local pixels of `../../mbhb_output_results/catalogue/row-17.jsonl` bit for
bit (SHA-256 `eb331e54…`). Its fixed epoch equals that receipt's `local_origin_s`.

### Audit

`../heldout_audit.py heldout-native` passes on all 20 receipts. It checks the following:

- One executable signature: the same seed, draws, correction backend, budget, edge windows, source,
  driver and binary digests, merger response and backend.
- Five independent waveform evaluations per source.
- Reference pixels equal to the archived bounded reference.
- Exact references and fallbacks.
- Consistent routes, labels, knot counts and outcome counts.

The 12 entries it lists under `violations` are the 12 accepted proposals above 0.1 shown above.

## Executable provenance

The frozen CPU snapshot started at `c344abdf` with the three thinned-Hermite
source files overlaid from `23781b04c07d0922d90b4d105439452c70b7949c`.
Those are the only differences in the LAT source tree between the two commits.
The complete numerical source tree for the physical run therefore matches
`23781b04`. The setup line of each receipt identifies the base commit and
records individual source, validation driver and extension digests.

All 20 receipts carry identical digests:
- `head` is `c344abdf8d25e21d5458fa357bb4018c315861bd`.
- The driver `heldout.py` is `1c1997ab81fc…`.
- The CPU native module `lisatools_backend_cpu.pycppdetector` is `73d16c765071…`. This is the
  staged build loaded through the overlay `sitecustomize`, not the integration `.venv` extension.
- The 12 recorded source digests are the same in every receipt.
- The software versions are NumPy 2.4.6 and JAX 0.8.3 on CPU.

Rows 0–6 and 17–19 ran on 2026-12-10 from the original queue (`run.py` / `continue.py` under the
serialising lock runner). The 2026-12-10 row 7 process stopped after 11 of 22 records. Rows 7–16
were run on 2026-12-11 by a different process: a fresh sequential driver on the same frozen snapshot.
It used the same environment, `start.py` and `heldout.py` invocation, without the lock runner, which
only serialises. The rerun of row 7 reproduces all 11 records of the stopped run bit for bit, apart
from timings. Each of rows 7–16 took 51–107 s.

The fixed-epoch repeats ran on a separate frozen snapshot at `f5d43a9b`. Its driver `heldout.py` is
`ed780457…`, its native module is the same `73d16c76…` and its local clock module is `37d80d5b…`.
Source 19 (2026-12-10) used `heldout_clock.py` `cd6f46b7…`. Source 17 (2026-12-11) used the
version with the `--row` argument, `03490ef7…`, in a copy of that snapshot that differs only in
this file. Run without `--row`, the new script reproduces the committed source 19 receipt.

## Inputs and comparison

Each source uses the catalogue parameters, Run 2 observation window, 5 s cadence,
one-day Tukey segments and the window-convolved filtered XYZ inverse covariance.
Phentax supplies the intrinsic modes with coarse-graining scale 12. The bounded
waveform uses the configured 15000 s buffer and the production-clock merger
response. The full independent waveform and its labels are evaluated once per
parameter vector. The CPU reference pixel digest must match the archived
bounded-waveform digest in the corresponding `row-NN.jsonl`.

For source index `i`, `SeedSequence([20261210, i])` initializes the NumPy random
generator. At each of the 1× and 10× archived S2 step scales, two new Gaussian
directions perturb all eleven physical parameters, divided by the square root
of eleven as in the repository's mixed-proposal harness. The 10× probes use
their own draws. The seed, physical vectors, step sizes, original table digest
and code digests are recorded per source.

The three corrections use full detector knots, one of every two interior
intrinsic knots, and seven of every eight. Both thinned policies retain the end
pairs, 3600 s edge windows, and the detector-start and merger clocks protected
by the waveform. The reported counts measure the fitted detector evaluation
times per mode, including any added merger nodes and excluding the two synthetic
spline anchors. The independent fallback always uses the original full grid.

An accepted error is the absolute noise-weighted norm of the corrected pixels
minus that source's original bounded waveform at the same proposal. The 0.1
budget is applied only to accepted proposals. References and routed fallback
outputs must match the independent pixels and both labels exactly. The zero-offset
control is excluded from all acceptance fractions. Each accepted result also
records its normalized mismatch, phase-guard count and error versus full-knot
Hermite. Instrumentation counts fitted knots without an extra fit. Identical
calls to the original public waveform share the last raw result, keyed by instance
and exact argument bytes. The independent waveform runs five times per source
(one reference and four proposals), even across knot policies.

## Reproduction on CPU

In the integration environment set the Mojito path, Phentax and BBHx overlays,
the matching local CPU extension, `JAX_PLATFORMS=cpu` and `JAX_ENABLE_X64=true`.
Run one source per fresh process and use a new output file. For example,

```sh
WAVEFORM_LOCK_RUNNER=/private/tmp/lat-waveform-acceptance.Ljbc6h/serial_waveform.py
heldout=scripts/validation/response_parity/production_merger/heldout.py
python3 "$WAVEFORM_LOCK_RUNNER" .venv/bin/python -B "$heldout" \
    --index 19 --backend cpu --correction-backend native --out native-19.jsonl
```

Add `--paired-jax` to compare each CPU JAX correction with native and the same
independently evaluated bounded waveform. The paired run requires the requested
route to agree on each physical input. The receipt contains synchronized call
times, including first-call compilation where applicable. These are diagnostic
single calls.

The fixed-epoch repeat reads a completed ordinary receipt of the same source. It needs a checkout
that has the local response clock (`f5d43a9b` or later). For example,

```sh
clock=scripts/validation/response_parity/production_merger/heldout_clock.py
python3 "$WAVEFORM_LOCK_RUNNER" .venv/bin/python -B "$clock" --row 17 \
    --ordinary heldout-native/row-17.jsonl --out heldout-fixed-clock-17.jsonl
```

To audit the survey and write the per-source, per-scale summary:

```sh
.venv/bin/python -B scripts/validation/response_parity/production_merger/heldout_audit.py \
    scripts/validation/response_parity/production_merger/heldout-native --out summary.csv
```

## CUDA execution

Use the bounded GPU implementation introduced in `f85ebfb8` and its matching compiled
LAT extension. Select a visible device and supply CUDA-enabled CuPy and JAX.
Use the same Run 2 data, intrinsic waveform generator, overlays and weights.
For example, the following invocation runs the original bounded fallback once
per physical input and compares both correction kernels on that device.

```sh
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_ENABLE_X64=true \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python3 "$WAVEFORM_LOCK_RUNNER" .venv/bin/python -B "$heldout" \
    --index 19 --backend cuda12x --merger-response production \
    --correction-backend native --paired-jax --out cuda-bounded-19.jsonl
```

The device selector checks that LAT, CuPy and JAX resolve to the requested GPU.
The driver records the platform, device, LAT binary digest and numerical source
digests, synchronizes calls, and compares CUDA outputs against the original
bounded waveform evaluated on that device. The paired selector changes the
Hermite correction implementation. Throughput and peak device memory require
separate hardware measurements.
