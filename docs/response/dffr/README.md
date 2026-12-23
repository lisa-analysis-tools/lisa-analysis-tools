# Direct Fast Fresnel Response for the STFT galactic-binary likelihood

The Direct Fast Fresnel Response (DFFR) is the default response of `STFTGBComputations`, the
short-time Fourier transform (STFT) likelihood of galactic binaries in GBGPU and lisaanalysistools
(LAT); `response="tdi_on_the_fly"` selects the response that existed before. DFFR was built into
both packages on the branch `feat-dffr` in October 2026, in steps that each kept the existing
response bit-identical, and then validated against the standalone package, a time-domain truth,
the Mojito-light data and the galactic-binary block of the global fit.

In December 2026 DFFR gained two speed-ups, both on the same branch: time nodes, which evaluate the
windowed transforms at a few node segments per panel and interpolate them in time (`get_ll`,
`fill_global`, the two-template F-statistic and the Fisher matrix; off by default), and an analytic
Fisher matrix, which replaces the finite differences of the templates as the default estimator.

| Document | Content |
| --- | --- |
| `README.md` | What DFFR computes and gains, how it is built in, how to select it, which settings matter, and which choices are tuned to an A100. |
| [`results.md`](results.md) | The measurements: regression of the existing response, accuracy and speed of DFFR, the global-fit comparison, kernel resources, tests, and the commands that reproduce them. |

The scripts behind `results.md` are in [`scripts/dffr/`](../../../scripts/dffr/), with one driver,
`run_dffr.sh`. The full record of the integration, step by step with every intermediate
measurement, is in the git history of this folder up to commit 8f56f00e (`plan.md`, `tests.md`).
Author: Coen Rondeel.

## What DFFR computes

`STFTGBComputations` evaluates the likelihood of galactic binaries on an STFT grid of one-day
segments. The existing response samples the TDI response on the fly three times per segment and
channel and evaluates a windowed Fresnel transform of seven terms per pixel.

DFFR computes the same pixels in another way. Within one segment the signal that reaches each
spacecraft is a linear chirp under a slowly varying envelope, so the windowed transform of the
segment has a closed form in Fresnel integrals. DFFR evaluates three spacecraft reception states
per pixel from a table of spacecraft kinematics at the segment midpoints, which does not depend on
the source, and folds them with eighteen TDI weights per segment, closed forms for the 1st and
the 2nd generation combinations with the light travel times carried to first order across the
segment. The cost per frequency bin does not depend on the sampling rate of an underlying time
series. The theory is in the standalone package (last section).

For fractional-frequency data each delay phasor includes a factor
`1 - dL/dt`, with the light travel time L in seconds. DFFR uses the arm
rate at the segment midpoint. With `first_order_delays` enabled, the
first moment also includes the derivative of this factor, `-d²L/dt²`.
The time-domain response evaluates the rate at each successive retarded time.

## What it gains

Measured on one full A100 and on the CPU of SURF Spider; the details and the conditions are in
`results.md`.

| Quantity | DFFR against the existing response |
| --- | --- |
| Speed of the likelihood methods on the A100 (a year of one-day segments, 10 side bins, 1000 to 10 000 sources) | 2.1 to 8.8 times faster; `get_ll` 7.7 µs per source instead of 63.5 at 10 000 sources |
| Speed of the Fisher matrix on the A100 | 1.6 to 2.0 times faster |
| Speed of the galactic-binary block of the global fit (56 binaries, 32 walkers, 24 temperatures, one A100) | an iteration in 17.2 min instead of 31.6; the in-model likelihood evaluations 3.4 times faster |
| Speed on the CPU, one thread | 0.28 to 0.40 of the time in the likelihood methods |
| Accuracy against a year of a time-domain truth (lisagwresponse and pytdi), 20 mHz | flat mismatch 4.8e-10 to 6.8e-10, as the standalone package; the existing response 7.6e-10 to 1.2e-9 |
| The same at 0.5 mHz, noise-weighted | mismatch 1.3e-7; the existing response 7.2e-6 to 1.4e-5, from its error in the combination X + Y + Z |
| Likelihood surfaces against the truth at SNR 100, eight parameters | every peak within 0.002σ of the truth with the widths of its Fisher matrix; the existing response within 0.010σ |
| Six waveforms on the Mojito-light data, five binaries of 15.6 to 20.4 mHz | mismatch 3.1e-8 to 5.8e-8 and peaks within 0.003σ, like the existing response; FastGB and jaxgb 6.8e-4 to 2.5e-3 and up to 1.3σ |
| Posteriors of the global fit, 56 binaries, equal iterations | the same within the sampling noise of the chains: widths within 1 % at the median, means within 0.24σ |
| Agreement with the standalone package on identical inputs | bit-identical templates on the CPU; inner products within 6.3e-15 of their peaks |
| The existing response after the integration | every output bit-identical on the CPU, within 1.2e-16 of its peak for the atomic `fill` on the GPU; timings within the run-to-run noise |
| Time nodes (8x96) against the direct DFFR response on the A100 (a year of one-day segments, 16 side bins, 10 000 sources) | `get_ll` 1.81 times faster (59.3 ms instead of 107.4), `fill_global` 2.12 times (43.8 ms instead of 93.0), the two-template F-statistic 1.62 times (118.6 ms instead of 192.4) |
| Time nodes against the direct response on likelihood surfaces against a time-domain truth (16 sources, ESA orbits, SNR 100 and 1000, 16 and 60 side bins) | ln L within 1.5e-6 of the direct response within 2σ at SNR 100 (1.6e-5 at SNR 1000); the same peaks and widths as the direct response |
| Analytic Fisher matrix against the finite differences on the A100 (a year, 12 side bins, the 8 parameters of the global fit, 10 000 sources) | 42.3 µs per source instead of 271.7 (6.4 times faster), 26.7 µs with time nodes (10.2 times) |
| Analytic Fisher matrix against the finite differences, 27 sources, two orbit files, two noise models | entries within 5e-6 to 7e-6 at the median and 4e-5 at most of sqrt(F_ii F_jj), the rounding error of the finite differences; with time nodes within 1.5e-7 of the analytic matrix without them |

## Where the pieces live

| Repository | Piece | Content |
| --- | --- | --- |
| LAT | `cutils/Detector.{hpp,cu}` | Five-point derivatives of the orbit tables (`get_velocity`, `get_acceleration`, `get_ltt_rate`, `get_ltt_acceleration`, a step of whole cells closest to 2000 s) and `Orbits::get_kinematics_table`, which fills the source-independent kinematics table at the segment midpoints. The existing response takes its spacecraft acceleration from `get_acceleration`. |
| LAT | `cutils/binding_detector.{hpp,cxx}` | `KinematicsTableWrap`, the table over arrays owned by Python; a required field of `LISAToolsBackendMethods`, which every downstream loader must pass (GBGPU does; BBHx needs the one line). |
| LAT | `domaincomputation.py` | `STFTComputationGroup.cpp_kinematics(cpp_orbits)` builds the table on the group's device on first use and keeps it, one per orbits object; `kinematics_fields` returns its arrays. |
| LAT | `cutils/lat_fresnel.hh` | The Fresnel integrals, their auxiliary functions and the derivatives of these, with DFFR's numerics, shared by `STFTFresnel` and DFFR, and the moments M0 to M3 of a windowed segment from a series in the chirp rate about the segment midpoint (`lat_accumulate_midpoint_moments`), which the analytic Fisher matrix uses. The header records its branches, their accuracy and its assumptions. |
| LAT | `cutils/lat_stft_kernels.hh` | The likelihood kernels, written against a tile of pixels so that both responses feed the same consumers (next section). `ColumnTile` feeds them the existing response; `StftBandBinMap` and the launch path above 48 kB of shared memory serve DFFR. The Fisher kernel of the existing response keeps its own loop. |
| LAT | `cutils/lat_dffr_kernels.hh` | DFFR settings, the source-model contract, the windowed transform, the closed-form TDI weights of both generations, the segment table, `DFFRTile`, the finite-difference DFFR Fisher matrix, and the two-template F-statistic of a galactic binary. The header records the definitions, conventions, accuracy and assumptions. |
| LAT | `cutils/lat_dffr_chebyshev_nodes.hh` | The time nodes. A generic part forms the node layout of an axis of uniform points from four numbers (Chebyshev points of the second kind per panel, moved to the nearest point; barycentric and leading-coefficient weights), which the kernels form where they need them. The DFFR part holds the time-node tile for `get_ll` and `fill_global`, the node kernel, the two-template F-statistic with time nodes and a diagnostic of the panel decisions. |
| LAT | `cutils/lat_dffr_analytic_fisher.hh`, `cutils/lat_dffr_dual.hh` | The analytic Fisher matrix: forward-mode dual numbers through the segment build, the table and pixel kernels, and the moments M0 to M3 at the node segments with time nodes. || LAT | `response/tdiconfig.py` | `TDIConfig.generation`: 1 or 2 for the stock combinations, `None` otherwise. |
| LAT | `globalfit/recipe.py` | The optional keys `response` and `first_order_delays` of `gb_stft_kwargs`. |
| GBGPU | `cutils/gb_physics.hh` | The GB phase, frequency and amplitude formulas, shared by `GBTDIonTheFly` and the DFFR source model. |
| GBGPU | `cutils/gb_dffr.{hh,cu}` | `GBDFFRSource`, the galactic-binary source model of DFFR, with the list of parameters that leave the reception states unchanged, and the DFFR entry points, bound as the `gb_dffr_*` methods of `GBComputationGroupWrap` next to the `gb_stft_*` methods of the existing response. Nothing DFFR enters `gb_tdi_on_the_fly.{hh,cu}`. |
| GBGPU | `gbcomps.py` | The `response` flag of `STFTGBComputations`, the DFFR settings, the checks at construction and the dispatch of the six likelihood methods and of `information_matrix`; the time-node settings with the calibrated classes of `"auto"` (`_TIME_NODE_AUTO`), and the sizes of the per-call buffers of the node sums and of the Fisher tables. |

## How it is built in

**Kinematics table.** A computation group builds the table from the comp's orbits on the first
DFFR call and keeps it: segment midpoints, spacecraft positions, velocities and accelerations,
light travel times with their rates and accelerations, and the link vectors. Every GPU split of the
residual container and of each band buffer has a group of its own, so each builds its table once
(0.35 ms at 32 segments on the CPU, 2.4 ms at 365; later calls find it in a few µs). The
derivatives are five-point central differences of the linearly interpolated orbit tables, with
samples that share their position within the table cells, so that the interpolation error cancels.

**The tile seam.** The likelihood kernels of `lat_stft_kernels.hh` are split into a producer of
pixel values, the tile, and the consumers that use them: `get_ll`, `fill_global`, `swap_ll`, the
F-statistic and the two gradients. A consumer runs over the STFT segments of a source in passes,
keeps the window mask of its cell, the factor 0.5 of the real signal, the fill factor and every
sum, and asks the tile for the values of the three channels at each pixel. A tile type provides:

| Member | Role |
| --- | --- |
| `Inputs` | The launch inputs of the response, a plain struct that the kernel receives by value and the consumers pass on to `Template::build`. |
| `BlockShared` | The response's static shared memory in a block. |
| `table_bytes()` | The dynamic shared memory of one template; a launch reserves it once per template, twice for `swap_ll`, its gradient and the F-statistic, which hold two. |
| `Map` | The pixel map: which thread evaluates which pixel of a pass. |
| `Context` | Built by every thread at the start of a kernel; `rows_per_pass()` gives the number of segments built per pass. |
| `Template` | One template: `load` reads the source parameters once per evaluation, `build` prepares the segments of a pass, `carrier_bin` places the band of a segment, `values` returns the three channels at one pixel. |

`ColumnTile<ColumnT>` adapts the column policy of the existing response to this contract: a pass
holds one segment per thread, each thread walks the band of its own segment in increasing
frequency, with the same calls and arguments as before, so the outputs stay bit-identical.
`DFFRTile` builds its segment tables in shared memory with all threads of a block, 32 segments per
pass, and maps one band bin to each warp. The 32 is the warp size of NVIDIA GPUs: the 32 threads of
a warp take the 32 segments of one band bin, so that the branch of the Fresnel functions, which
depends on the distance from the carrier, stays the same within a warp. One segment row holds 1012
bytes, so one template takes 32 672 bytes with its source constants and settings, under the 48 kB a
launch gets by default; the two templates of the swap kernels take 65 344 bytes, and the launch
path raises the kernel's limit within what the device allows a block. On the CPU a pass holds one
segment row.

**Source model.** `GBDFFRSource` loads the constants of a binary once (sky basis and
polarisation, amplitude, frequency and its two derivatives, initial phase, the plus and cross
weights of the inclination) and gives, per component, the quadratic phase expansion at a retarded
time, the amplitude ratio and its log-slope, with the formulas of `gb_physics.hh`. The contract
speaks in components so that a source with several harmonics fits it, but the tile evaluates one
component and requires a source with one: the harmonics of a binary lie f0 / df bins apart, 86
bins at 1 mHz on one-day segments, far outside a template of `2 n_side_bins + 1` bins, so each
belongs in a template of its own.

**Call path.** `comp.get_ll_stft` asks its group for the kinematics table
(`stft_comps.cpp_kinematics(cpp_orbits)`) and calls `GBComputationGroupWrap.gb_dffr_get_ll` with
the data index, the noise index, the parameters, `t_ref`, `n_side_bins`, the TDI generation, the
envelope, the delays and the window starts; the entry point launches
`stft_get_ll_launch<DFFRTile<GBDFFRSource, 32, symmetric_window>>`, the instantiation of the
window that the settings hold (`DFFR_WINDOW_DISPATCH`). The window settings come from the bound
`STFTFresnel`, the grid and data from `STFTDomain`.

**The analytic Fisher matrix.** For DFFR, `information_matrix` returns the analytic matrix by
default (`estimator=None`, or `"analytic"`). Every derivative of a pixel comes from one formula,

    dX_c = sum_s O [d(P W0_cs) K_s + d(P W1_cs) M1_s + P W0_cs dK_s + P W1_cs dM1_s],
    dK_s = 2 pi i M1_s df_s + i pi M2_s da_s,   dM1_s = 2 pi i M2_s df_s + i pi M3_s da_s,

with the derivatives of the per-segment tables (the reference phasors P, the TDI weights W, the
effective frequency f_s and chirp rate a_s of each reception state s) from forward-mode dual numbers
carried through the segment build (`lat_dffr_dual.hh`), and the moments M0 to M3 of the windowed
segment from a series in the chirp rate about the segment midpoint, with 4, 6 or 8 terms by the
source's largest x = π |a_s| (T/2)². The series is used up to x = 1.2
(`LAT_MIDPOINT_SERIES_LIMIT`), and its accuracy falls with x:

| x | Error of the moments (8 terms, of the largest moment) | Chirp rate on one-day segments |
| ---: | ---: | ---: |
| 0.06 | rounding (1e-15) | 1.0e-11 Hz/s |
| 0.2 | 2e-12 | 3.4e-11 Hz/s |
| 0.6 | 1e-8 | 1.0e-10 Hz/s |
| 1.2 | 3e-6 | 2.0e-10 Hz/s |
| 2 | 2e-4 (not used) | 3.4e-10 Hz/s |
| 4 | 6e-2 (not used) | 6.8e-10 Hz/s |

**Where the analytic matrix fails.** Beyond x = 1.2 the call raises `ValueError` and gives no
matrix; only `estimator="stencil"` serves such a source. On one-day segments this needs a chirp
rate above 2.0e-10 Hz/s. The GB prior stays below it: its lower ḟ bound gives x = 1.17 at 30 mHz
(0.59 at 26.35 mHz), and a gravitational-wave chirp at 30 mHz gives x = 0.02. Longer segments
move the limit down with the square of their length (5.1e-11 Hz/s on two-day segments), where the
lower ḟ bound of the prior passes it above 23 mHz. Between x = 0.2 and 1.2 the matrix is no
longer at rounding level: its entries move by up to 2e-7 of sqrt(F_ii F_jj) at x = 1.1 (measured
on six-hour segments), well below the rounding of the finite differences at their default steps
(5e-6 at the median), which a proposal covariance tolerates. The amplitude and the
initial phase need no tables: their derivatives are h / A and -i h exactly. The parameters in
`inds` with a step above zero are active, a step of zero or less freezes a parameter, as for the
finite differences; the steps set nothing else. Two kernels run per chunk of sources: a table
kernel (one block per source and pass) writes compact tables to a device buffer, about 0.82 MB per
source on a year of one-day segments, and pixel kernels, one per term count of the series, read
each pass into shared memory and contract the derivatives with the inverse CSD. The buffer is taken
per call, at most `_DFFR_ANALYTIC_TABLE_BYTES` (4 GiB), and a larger batch runs in chunks; each
chunk boundary costs up to the time of one source's block, so on 713 days the 4 GiB run within 2.4 %
of one chunk for 10 000 sources, where 1 GiB cost 16 %. The GB move computes its Fisher matrices
while its band buffers hold the device, so the tables come out of the memory those buffers leave
free (8 GiB, `STFT_BATCH_HEADROOM_BYTES`). The C++
matrix agrees with a Python reference of the same formula to 5.4e-15 of sqrt(F_ii F_jj) on the CPU
and 3.3e-10 on the GPU (fused multiply-adds).

**The finite-difference Fisher matrix.** `estimator="stencil"` gives the estimator of the existing
response, which stays the reference: four-point central differences of the template (two-point with
`easy_central_difference`) over the parameters in `inds` at the steps of
`_information_matrix_steps`, a step of zero or less freezing a parameter, and the four templates
of one derivative sharing the union of their bands. The parameters that change no reception state
share the windowed sums of the unperturbed source at each pixel; for a galactic binary these are A,
φ0, ι and ψ, so a pixel evaluates 17 sets of sums for the 32 stencil templates of the 8 parameters
of the global fit. The tables of a pass are built in waves straight into the Fisher tables, through
the build the tile uses (`dffr_build_rows`); every stencil template equals the template that
`fill_global_stft` writes for its shifted parameters, bit for bit, and the kernel agrees with a
reference that differences those templates to 3.3e-15 of sqrt(F_ii F_jj). On the GPU a pass holds
4 segment rows (66 kB of shared memory on 8 parameters, 77 kB on 9); the CPU uses one.

**The two-template F-statistic.** `dffr_get_fstat_kernel`, behind `comp.get_fstat_terms_stft`
(DFFR only), computes the F-statistic of a galactic binary from two templates, T+ and Tx, the
templates at A = 2, ι = π/2, φ0 = 0 and ψ = 0 or π/4. The four filters of `get_fstat_ll_stft` are
T+, -Tx, i T+ and -i Tx, since φ0 enters a template only as exp(-iφ0), so N and M follow from the
five products (d|T+), (d|Tx), (T+|T+), (Tx|Tx) and (T+|Tx), and 2F from the closed form of the
same problem with two complex amplitudes. ψ changes no reception state, so Tx is a variant of the
Fisher matrix's build that reads the states of T+, and a pixel evaluates its windowed sums once for
both. The kernel contracts the five products itself, in the term order of the swap, rather than
through `add_ip_swap_contrib`, whose registers would bind it to two blocks per SM. N and M equal
those assembled from `get_swap_ll_stft(T+, Tx)` bit for bit on the CPU and to rounding on the GPU.
The method returns N and M in the layout of `get_fstat_ll_stft`, and 2F. One body,
`dffr_fstat_blocks`, serves this kernel and the time-node kernel (`dffr_time_nodes_fstat_kernel`):
a pixel source says where the windowed sums of a pixel come from (evaluated directly, or
interpolated from the node sums of its panel) and where a thread keeps its running products.

**Time nodes.** Within a panel of consecutive segments the windowed sums K_s and M1_s of a reception
state change only through its carrier and chirp, slowly over months. With time nodes on, a node
stage evaluates them exactly at degree + 1 node segments per panel (the Chebyshev points of the
second kind of the panel, moved to the nearest segment) over the node band, the union of the bands
of the node segments widened by one guard bin on each side. Every segment of the panel takes K_s
and M1_s from the nodes with barycentric weights; its reference phasors, its origin phasor and its
eighteen TDI weights stay its own, and at a node segment the pixel equals the direct pixel bit for
bit. A panel takes its nodes only where the leading Chebyshev coefficient of its channels stays
below 1e-6 of their largest value at the nodes (`_TIME_NODE_TOLERANCE`) and its node band fits the
reserved 2 n_side_bins + 5 bins; otherwise, and for pixels outside the node band, the kernel
evaluates the direct pixel in the same launch. The decision depends on the source alone, so a
source gets the same values in any batch. Panels hold whole passes of 16 segments, at most
`time_node_panel_days` long; the last panel takes the rest.

The node stage is a kernel of its own, one block per source and panel. It writes the node sums of
a chunk of sources to a device buffer, and the consumer kernel reads them one panel at a time into
shared memory. The buffer takes 125 kB per source on a year of one-day segments (degree 8, 16 side
bins) and 250 kB on 713 days. A call takes at most `_TIME_NODE_SCRATCH_BYTES` (2 GiB) and runs a
larger batch in chunks; at 713 days that costs at most 1.1 % against one chunk for the whole batch
(100 000 sources, A100), and below about 4000 sources per chunk the cost grows (`results.md`). The
band buffers of the GB move leave 8 GiB of the device free for these per-call buffers, the Fisher
tables among them, and the transients around them (`STFT_BATCH_HEADROOM_BYTES` in
`globalfit/moves/gbbands.py`). Every
per-call buffer comes from CuPy's memory pool. The consumer kernels form the barycentric weights of
each pass themselves: a table of the weights per call, from a CUDA memory pool of its own, was 3 % to
4 % faster, but the CUDA driver takes such a pool's idle memory back when an ordinary allocation
fails on a full device, and the next call then failed in a global-fit run (2026-12-12).

The consumers are `get_ll_stft`, `fill_global_stft`, `get_fstat_terms_stft` (the node sums of T+
serve Tx, since ψ changes no reception state) and the analytic Fisher matrix, which interpolates M0
to M3 at the node segments in shared memory, M3 in single precision. The swap likelihood, the
gradients, the four-filter F-statistic and the finite-difference Fisher matrix stay on the direct
tile.

## How to select it

```python
from gbgpu.gbcomps import STFTGBComputations

comp = STFTGBComputations(
    stft_comps, T, t_ref=t_ref, orbits=orbits, tdi_config="2nd generation",
    n_side_bins=10, response="dffr",  # the default; "tdi_on_the_fly" is the other response
)
```

In a global-fit recipe, `gb_stft_kwargs` takes the same optional keys. The comp's methods, outputs
and attributes are the same for both responses, so the band engine and the device replicas need no
change; a replica keeps the response and its settings, which are part of the recorded constructor
arguments.

| Setting | Default | Meaning for DFFR |
| --- | --- | --- |
| `response` | `"dffr"` | `"tdi_on_the_fly"` selects the response that existed before. |
| `first_order_delays` | `True` | `True` carries every light travel time to first order across a segment, the setting of every validation number of `results.md`. `False` holds them constant: every DFFR method is 2.6 % to 6.6 % faster on an A100 at 1000 to 10 000 sources (about 15 s of a 17 minute iteration of the GB block), the templates of the production fixtures change by up to 1.0e-4 of their peak and (d\|h) by 8.5e-5, and against a time-domain truth the mismatch at 0.5 mHz grows from 1.3e-7 to 3.3e-5 to 4.1e-5 (about 0.35 in ln L at SNR 100), while at 20 mHz both settings give 3e-8 (eight validation sources, 60 side bins, 2026-10-24). `False` was the default from 2026-10-23 to 2026-10-24. |
| `linear_envelope` | `True` | Must equal the `linear_envelope` of the bound computation group, `True` by default as well since the review of this effort; the group's value is the one the kernels use (the amplitude and antenna slopes within a segment). An explicit mismatch raises `ValueError`. |
| `linear_envelope` of the gradients and the Fisher | `RESPONSE_DEFAULT` | The group's setting for DFFR, `False` for the existing response, as before. The existing response turns the envelope off in its derivatives because its slope comes from its TDI stencil, whose rounding would enter the differences; DFFR's slopes are closed forms, and with the envelope on its finite-difference noise in f0, ḟ, f̈, φ0, λ and β is unchanged. `True`, `False` and `None` apply to both responses. |
| steps of the gradients (`param_eps=None`) | the shared table of `_GBGradEpsMixin`, for DFFR with f0 and ḟ times 10 and every other step times 3 (`_DFFR_GRADIENT_STEP_FACTORS`) | Measured on the eight validation sources at SNR 100 (2026-10-24, `global_fit_dev/plans/gradients/dffr_derivative_checks.md`): the shared table leaves 7.1e-5 of the 1σ score in the f0 component and 2.3e-3 in the Fisher metric at 20 mHz, these steps, with the division below, 4.3e-6 and 5.2e-5, a decade inside every plateau. The gradient kernels of both responses divide by the distance of the two shifted parameter values they used (`lat_stft_kernels.hh`, since 2026-10-24), since the shift f0 ± 2e-14 Hz rounds to the nearest double, 3.5e-18 Hz apart at 20 mHz, and that rounding was the whole f0 error of the shared table. The Fisher steps are unchanged. |

The time nodes and the Fisher estimator have settings of their own:

| Setting | Default | Meaning |
| --- | --- | --- |
| `time_node_degree` | `None` | `None` runs the direct response. An integer from 1 is the degree of the interpolant, degree + 1 nodes per panel. `"auto"` takes the calibrated layout of each source's f0 on the current device (below); a call then runs one launch per class. |
| `time_node_panel_days` | `96.0` | The longest panel in days for an integer degree, rounded down to whole passes of 16 segments. |
| `time_node_f0_limit` | `None` | For `"auto"` only: a source at or above this f0 [Hz] takes the direct response. `None` is the standard, 10 mHz (`_TIME_NODE_AUTO_F0_LIMIT`); `math.inf` lifts the limit. `set_time_node_f0_limit` replaces it on a built comp. |
| `time_nodes` of a call | `None` | `None` keeps the comp's setting, `False` runs the direct response for this call. Taken by `get_ll_stft`, `fill_global_stft`, `get_fstat_terms_stft` and `information_matrix`. |
| `estimator` of `information_matrix` | `None` | `"analytic"` for DFFR and `"stencil"` for the existing response; `"stencil"` gives the finite differences for DFFR as well. |

In a global-fit run, the GB block's `stft` mapping (`GBSTFTSettings` in `globalfit/stock/erebor.py`)
takes `time_node_degree` and `time_node_panel_days`; the time nodes stay off unless it names them,
for example `stft: {time_node_degree: auto}`.

The classes of `"auto"` (`_TIME_NODE_AUTO`) were calibrated on 2026-12-09 on a year of one-day
segments, 16 side bins and the Mojito L1 orbits, with `get_ll` at 10 000 sources: per class the
fastest layout that keeps its panels on the nodes, with one step of margin at each bound. On an
A100: 8x128 below 10 mHz, 8x96 from 10 to 25 mHz and 8x64 above. On an H100: 10x192, 8x96 and
12x128. A single layout trades the share of panels on the nodes, which falls with frequency,
against its cost: 8x96 keeps every panel below 20 mHz on the nodes, but only 0.58 to 0.83 of them
at 30 mHz and 0.12 to 0.25 at 40 mHz. On the surface sources, the two at the lower ḟ bound of the
GB prior at 20 mHz fall back to the direct response in every panel, the two at the upper bound in
up to a quarter; at 0.5 mHz both bounds keep the nodes. The H100 classes have not been re-timed on
the kernels of 2026-12-11.

Since 2026-12-13 `"auto"` uses these classes below `time_node_f0_limit` only, 10 mHz as the
standard, and the direct response from there on. This is a temporary rule. The classes above
10 mHz were calibrated on slow chirps and at 10 000 sources per call. The lower ḟ bound of the GB
prior moves the carrier by half a bin within 64 days at 11.2 mHz and within 4 days at 19 mHz, so
its fast chirps keep no panel there. The cells of the GB move above 10 mHz hold a few sources per
call, where the kernel time is that of one block and every class of a call adds a launch: a pick
round of the widest band took 1.53 s with the classes against 1.09 s with the direct response
(two A100s, 713 days). A global-fit run replaces the limit by its highest band edge at or below
it, so that no band lies across it (`align_time_node_limit` in `globalfit/moves/gbspecialmove.py`).
`setup_gb_waveform` does so where it builds the comp, before the sources of the start state are
subtracted, so that the subtraction, the moves and the search share one limit. Every GB move
repeats the call and warns when a width class of its cells holds bands on both sides.

The floor on the local chirp rate of a reception state is not a setting: DFFR applies
`STFT_FDOT_FLOOR`, 1e-22 Hz/s, the sign-preserving floor of the existing response, which changes
the phase by at most π floor (dt / 2)², 6e-13 rad on a one-day segment.

DFFR reads from the bound computation group the taper `window_alpha` of its `STFTFresnel` and,
for the symmetric window, the number N of samples per segment and their spacing h, the
grid, data and inverse covariance of its `STFTDomain`, its `linear_envelope` and its kinematics
table. It does not read `T`, `freq_from_tdi_phase` (how the existing response estimates its chirp)
and for the same reason the `astro_track` argument of `information_matrix`, `use_midpoint` (DFFR
always expands about the segment midpoint), and `window_factor`, which scales the templates of
the existing response when `window_alpha` is 0 to approximate the power a taper removes; DFFR
models the window through `window_alpha`, so tapered data need `window_alpha`, not this factor.

Limits, checked at construction with `ValueError`: XYZ channels only, so a group or domain of
another TDI set raises; the combinations of `TDIConfig("1st generation")` or `("2nd generation")`
only, in any order, also when the `TDIConfig` is set later. A group without `cpp_kinematics`
raises `TypeError`.

## Settings that set the accuracy and the speed

These apply to both responses and were measured in the validation.

- Side bins (`n_side_bins`). With the production taper of 0.1157 (1e4 s on a one-day segment), 10
  side bins leave 1.3e-3 (20 mHz) to 1.7e-3 (0.5 mHz) of a source's noise-weighted power outside
  the template: a mismatch of 6.4e-4 to 8.8e-4 against time-domain data and a loss of 6 to 9 in
  ln L at the true parameters for a source of SNR 100. A tone keeps 1.3e-6 to 5.8e-6 of its power
  beyond 30 bins and 4e-8 to 1e-7 beyond 60; the validation used 60. The benchmarks of this effort
  ran at 10 side bins; the full-band global fit runs 16 (`N_SIDE_BINS` of
  `galaxy_psd_dffr_global_fit_settings.py`). On an A100 80 GB at 713 segments and 24 000 sources,
  10 / 12 / 16 side bins cost 15.0 / 17.0 / 20.5 µs per `get_ll`, 12.6 / 14.2 / 17.1 µs per
  `fill_global` and 514 / 529 / 750 µs per 8-parameter Fisher matrix. The likelihood grows by
  about 0.46 µs per bin of the 2 n_side_bins + 1 per segment; the Fisher matrix jumps from 12 to 16,
  where a pass of 4 segment rows exceeds the 128 threads of a block. The GB move therefore computes
  its Fisher matrix at 12 side bins (`FISHER_N_SIDE_BINS`), 4e-4 smaller than at 16 with the same
  shape, and keeps the settings' side bins for every likelihood.
- The window taper. A taper of 1/(14 mHz) = 71 s, as the tracked high-frequency settings had,
  leaves up to 1.9e-2 of a tone's power outside 10 side bins; 1e4 s leaves 1.4e-3. The taper also
  sets the width of the store windows and so the memory per cell of the GB block.
- The window convention. The global fit windows the data with LAT's Tukey window (`tukey()`,
  scipy's `sym=True`), zero on the first and the last of a segment's N samples and (N - 1) h long.
  Since 2026-11-16 both responses integrate this symmetric window by default
  (`STFTComputationGroup(use_sym_window=True)`), with N and h from the settings' `sample_cadence`,
  which `get_stft_settings` sets; a tapered group without it raises. `use_sym_window=False` gives
  the periodic window (scipy's `sym=False`, N h long) that both integrated before. Against a
  30-day time-domain truth, templates of the data's window match as before: a flat mismatch of
  6.5e-10 to 1.2e-9 for DFFR in either window. Templates of the other window leave 3.5e-8 to 3.8e-8
  and a median segment error of 6.2e-5 to 1.0e-4, which production carried until then. The
  symmetric window costs DFFR 1.6 % in `get_ll` and 3.6 % in `fill_global` (365 segments, 1024
  sources, an A100 MIG slice) and the existing response nothing; the periodic window runs as fast
  as before.
- `linear_envelope`. With it, DFFR and the existing response agree to a median mismatch of 5.6e-10
  on the production fixtures; without it each holds the amplitude constant over a segment in its
  own way, and they differ by about 1e-5. The TDI generation changes nothing between them. Since
  the review that closed the effort, both `STFTComputationGroup` and the comp default to the
  envelope on, as production runs it.
- Batches of the GB block. A cell of the GB move, one (temperature, walker, band), holds its band's
  store window of the residual, its own copy of the inverse 3 × 3 CSD and a template twin: about
  153 MiB for a window of 555 bins over 713 days. With 32 walkers (15 GiB) the A100's 40 GiB held 64
  cells per proposal batch and 2 rows per tempering batch, where the settings file's 512 and 128
  ran out of memory. Since each binary is one thread block and the A100 holds 216 to 324 at once, a
  likelihood call of 64 binaries costs about as much as one of 200 to 300, so the batch size sets
  most of the time per iteration, for both responses.

## Choices tuned to an A100

Every GPU timing and resource gate was taken on one A100-PCIE-40GB (sm_80: 108 SMs, 65 536
registers and 164 kB of shared memory per SM, 163 kB of dynamic shared memory per block after the
opt-in). These choices follow from it and may change on another device:

- 32 segment rows per pass in the DFFR tile: the warp size, and 32 rows of 1012 bytes fit the 48 kB
  a launch gets by default. The two-template kernels (swap, its gradient, the F-statistic) are
  built for 32 and for 16 rows and take `rows_per_pass`; `STFTGBComputations` passes 32
  (`_DFFR_ROWS_PER_PASS`): on the A100, 16 rows are 5 % to 17 % slower at 10 000 sources, since
  the registers hold both at 2 blocks per SM.
- 4 segment rows per pass in the DFFR Fisher (`_DFFR_FISHER_ROWS_PER_PASS`); 8 rows are built as
  well. At 4 rows two blocks share an SM, at 8 one block fills its shared memory. 8 rows are faster
  while a batch has fewer sources than the device has SMs (0.54 to 0.93 of the 4-row time) and
  slower from 1000 sources (1.25 to 1.32). A choice by batch size would need the SM count at launch.
- Blocks per SM, from the linked registers: the one-template DFFR kernels (154 to 164 registers) run
  3 blocks of 128 threads per SM, the two-template ones (220 to 254) and every kernel of the
  existing response (244) run 2, the DFFR Fisher (176) 2. A register cap of 168 on `domains.cu`
  gives the existing response a third block and 4 % to 15 % more speed, but slows two DFFR methods
  by up to 1 % through spills and changes rounding; it is left out. Device link-time optimisation
  would give the DFFR two-template kernels a third block, but needs `libnvvm` next to nvlink, which
  the pip toolkit does not provide.
- Time nodes: at degree 8 and 16 side bins the time-node `get_ll` keeps 3 blocks per SM (164
  linked registers, and the shared memory of a panel's node sums). Degree 9 and more costs a block
  per SM on the A100 (164 kB of shared memory per SM), not on the H100 (228 kB), which is why the
  H100 classes take higher degrees.
- The analytic Fisher matrix: 32 segment rows per pass (`_DFFR_ANALYTIC_ROWS_PER_PASS`), 16 with
  time nodes (`_DFFR_ANALYTIC_NODE_ROWS_PER_PASS`), so that a panel's node sums fit next to the
  tables of a pass: 81.5 kB per block at degree 8 and 12 side bins, two blocks per SM. With M3 in
  double precision a block took 88.7 kB, one block per SM. At 16 side bins the node path runs one
  block per SM.
- One block per source: a batch needs about 430 sources to occupy the A100 at 4 blocks per SM (530
  on an H100 with 132 SMs); below that a call costs about as much as for one source.
- The launch path takes the shared-memory limit from the device
  (`cudaDevAttrMaxSharedMemoryPerBlockOptin`), so larger tables launch on an H100 (227 kB per
  block); the block size, 128 threads (`NUM_THREADS_HERE`), is one value for every device.
- H100 (sm_90). The install script compiles machine code for Spider's A100s and PTX of that
  generation, so an H100 runs translated code unless 90 is added to `CUDA_ARCH`. The same source
  gives other register counts there (222 instead of 244 for the existing kernels), so
  `kernel_resources.py --arch 90` goes with `--arch 80` for any change of the kernels, and speed
  claims need the benchmarks repeated on an H100. What could pay there: the two-template DFFR
  kernels fit 3 blocks per SM by shared memory, the 64 FP64 units per SM (32 on the A100) want more
  work in flight per SM, and clusters of blocks with distributed shared memory could share the add
  and remove tables of swap. None of this was measured.
- GPU memory: the GB-block batch sizes above are set by the 40 GiB of this A100; a device with more
  memory takes larger batches and fewer, cheaper likelihood calls per iteration.

## Open items

The items left open at the end of the effort are tracked by the author outside the repository.
Their themes: the build and checks on H100 nodes, multi-device runs (unchecked), the `-Os` of
GBGPU's CPU module, two CUDA tests that fail by design of the GPU build, the open questions of the
DFFR Fisher matrix and its validation, properties of LAT's orbit classes and of `pyResponseTDI`
found on the way, the side bins and the window taper of the production settings, the amplitude
bias of the preprocessing's low-pass filter, and the observations on the galactic-binary block
from the global-fit runs (memory per cell, prior births whose tracks leave their store window, the
edge of the sampled f0 range, the leaf order, the slow spread of the phase parameters). BBHx needs
the one-line change that passes `KinematicsTableWrap` in its loader before it loads against this
branch.

## The standalone package

DFFR was developed and validated as a standalone package:
<https://github.com/coen-rondeel/direct-fast-fresnel-response>. The integration ports its compiled
kernels as of commit `01530a5`, and the package gained a CUDA 13 backend for the GPU comparison.

- [Theory and derivation](https://github.com/coen-rondeel/direct-fast-fresnel-response/blob/main/docs/theory.md)
- [Conventions](https://github.com/coen-rondeel/direct-fast-fresnel-response/blob/main/docs/conventions.md):
  source parameters, time frames, STFT and likelihood conventions, and the mapping to
  lisagwresponse and lisatools.
- [Validation](https://github.com/coen-rondeel/direct-fast-fresnel-response/blob/main/docs/validation.md):
  the package's own tests and comparisons.
