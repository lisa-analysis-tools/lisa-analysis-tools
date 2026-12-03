# Templates heterodyned with a reference (EMRIs and MBHBs): design

**Status:** APPROVED by the user (2026-12-03). Implementation plan:
`docs/superpowers/plans/2026-12-03-reference-heterodyned-templates.md`. Its section "Decisions taken
while planning" refines 5.2, 5.3 and 5.5 of this document (a row axis on the tracks; the EMRI
envelope is `a`, the factor 1/2 sits in backend 1; exact segments use `X(proposal) - X(reference)`;
the reference's node values come from a proposal-style call; every template is placed on the data
grid; MBHB span tolerance).
**Branch / worktree:** `feat-emri-device-frontend-l2d`, `erebor_org_setup/wt-emri-l2d-integration`.
**Replaces:** `2026-11-24-emri-envelope-heterodyne-design.md` (the variant that never builds a
template; kept for its measurements).
**Evidence:** the throwaway scripts `scripts/emri/harmonic_ratio_spike.py`,
`ratio_spectrum_spike.py`, `ratio_spectrum_tdi_spike.py`, `scripts/mbh/mbh_ratio_spike.py`,
`mbh_ratio_grid_spike.py` and their tables in the `ratio_spike_out/` folders. Every number below is
from those tables (CPU) unless marked *not measured*.

---

## 1. Intent

Inside one visit of a source, the walkers sit close to one template. A proposal is then the
reference template plus a small, slowly varying correction, and the correction is cheap: it needs
the proposal's tracks only on a sparse set of nodes. The template still goes to the standard
likelihood, so nothing about the likelihood changes.

Success: for proposals near a reference, the rebuilt template matches the one the fallback
generator would produce to well below 1 in `logL`, for EMRIs and MBHBs, through one small shared
core; far from the reference the fallback is used and the result is exactly the fallback's.

## 2. Goals, non-goals, anti-goals

**Goals**

- One source-agnostic core with thin EMRI and MBHB adapters, easy to reuse for another source.
- A fallback template that is always computable: the reference-free sparse template of each
  source, or today's dense `h+`, `hx` plus response. The caller chooses; both stay available.
- Works on any STFT grid described by segment starts, segment length and window: contiguous
  today, overlapping (`feat/stft-overlap`) without redesign.
- A validation harness that compares, per source, the current template, the heterodyned one and
  the fallback (mismatches, `logL` errors, timings).
- Array-module code (NumPy / CuPy) in this round.

**Non-goals (this round)**

- Wiring into `EMRISpecialMove` / `TDMBHSpecialMove` (the object keeps their call signature so
  that it can be wired later).
- Native CUDA / C++ kernels and JAX: after the mismatches are established.
- Likelihoods without a template (data sums and pair sums: the November draft).
- The paper's direct time-frequency construction for MBHBs: a separate prototype is being built
  on the side and can become one more fallback generator.

**Anti-goals**

- A second likelihood definition, or a value that silently differs from the fallback far from the
  reference.
- Source-specific logic in the core, or bending GB code.
- A design that assumes contiguous segments.

## 3. What exists today

- EMRI: `EMRISparseSTFTWaveform.__call__` returns `(template (B, 3, NT, NF), start_freqs,
  start_times)`; its `_track_source` gives an `EMRITrackSource` whose response output evaluates,
  per harmonic and channel, a signed amplitude, a residual phase and the exact carrier
  (`eval_spline_vals`), and the exact channel series (`td_channels`). Never built on a GPU.
- MBHB: `PhenomTHMTDIOnFlyWaveform.compute_tdi_channels` builds a `TDTDIOutput` (per mode and
  channel a complex envelope and a carrier on about 5000 nodes) and immediately evaluates it at
  every data sample. The per-mode output is not exposed. Checked against the dense reference on
  the CPU for a few systems; its GPU gate has never run.
- Dense: `EMRITDIWaveform`, `PhenomTHMTDIWaveform` (`h+`, `hx` then `pyResponseTDI`).
- Overlap branch: `STFTSettings(overlap, sym_window)`; `overlap` segments cover each sample
  (1, or 3 and more), hop = segment / overlap, Hann window, segment `k` holds samples
  `k nhop .. k nhop + nperseg - 1`.

## 4. Approaches

| | A. Rebuild the template (chosen) | B. No template | C. No reference (the fallback) |
|---|---|---|---|
| How | reference + correction -> template -> standard likelihood | sums with the data and between tracks, per reference | each proposal builds its own sparse template |
| Likelihood definitions | one | two | one |
| Valid | near the reference | near the reference | everywhere |
| Measured | EMRI `logL` error ~1e-3, MBHB 3e-4 - 2e-3 at one step | November spike, not redone | MBHB tracks alone on a 236-node grid: 0.38 |

The user chose A with C as the fallback (2026-12-03). B's contraction is the same order of work as
A's and adds a second likelihood and the per-walker noise problem; A's tables are what B would use,
so B stays possible later.

## 5. Design

### 5.1 The three pieces

```
template generator      params -> template on the analysis grid        (exists: any waveform __call__)
carrier tracks          params -> per component and channel, E(t), Psi(t) on demand   (thin adapter)
correction backend      reference tracks + grid -> tables; proposal tracks -> dh       (two, shared)
```

- A **template generator** is what the waveform classes already are. The fallback is one.
- **Carrier tracks** are the only thing a source has to provide for heterodyning. Convention,
  fixed by the adapter so that the core never sees a sign rule: channel `X` of component `c` is
  `Re[E_cX(t) exp(i Psi_cX(t))]` with `Psi_cX` increasing in time. `Psi` holds everything that
  varies fast and is smooth (EMRI: the carrier plus the response's residual phase of that channel;
  MBHB: the mode's carrier, the same for the three channels); `E` is complex, slow, and passes
  smoothly through zeros (EMRI: the signed amplitude; MBHB: the Cartesian envelope).
- Everything below uses one quantity, the proposal's envelope relative to the reference's phase:
  `zeta_cX = E_cX exp(i (Psi_cX - Psi0_cX))`, with `zeta0 = E0`.
- A **correction backend** turns "reference tracks + proposal tracks" into `dh = h - h0` on the
  analysis grid. Two backends, chosen per source by where the signal is compact.

### 5.2 Interfaces (names are proposals)

```python
class CarrierTracks(Protocol):          # one template's tracks; adapters: EMRI, MBHB
    num_components: int
    def envelope(self, t): ...          # (C, nch, M) complex
    def carrier(self, t): ...           # (C, nch, M) real, radians, DOUBLE precision
    def span(self): ...                 # (t_lo, t_hi): where the tracks are defined
    def exact_channels(self, t): ...    # optional: exact (nch, M) series, for segments kept exact
# A REFERENCE is asked at every sample (backend 2) or at every sample of a segment (backend 1).
# A PROPOSAL is only ever asked at the reference's nodes, which are known at set_reference:
# tracks_of(params, nodes) may therefore evaluate the source there and nowhere else.

class Correction(Protocol):             # backends: SegmentTables, DenseTracks
    def set_reference(self, tracks0): ...
    def drift(self, tracks): ...        # largest phase advance of the ratio between nodes [rad]
    def delta(self, tracks): ...        # dh on the analysis grid (single precision allowed)

class HeterodynedTemplate:              # the object callers use
    def __init__(self, fallback, tracks_of, correction, max_drift): ...
    def set_reference(self, params): ...   # h0 = fallback(params) in double; correction.set_reference
    def __call__(self, *params): ...       # same return as the waveform __call__: (template, f0, t0)
    def fallback(self, *params): ...       # always available
    last_path: ...                         # per row: "heterodyned" or "fallback"; counters
```

`__call__` per row: build the tracks; if they have the reference's components, cover its span and
`drift <= max_drift`, return `h0 + delta`; otherwise return `fallback(params)` unchanged. At the
reference itself `delta` is exactly zero, so the result equals the fallback's. One reference at a
time per object; all rows of a call share it. `drift` is the largest change of `arg(zeta / zeta0)`
between adjacent nodes over the components that carry signal; starting value of `max_drift`:
0.6 rad (the 0.2 bin per segment of the November measurements), to be calibrated in validation.

### 5.3 Backend 1: segment tables (time-frequency; EMRIs)

For signals with many components over long data, where a component fills a few bins per segment.

- Per component, channel and segment, three spectra of the reference's phase factor:
  `M_p[k] = FT[w tau^p exp(i Psi0)]`, `p = 0, 1, 2`, `tau` from the segment centre, `w` the
  segment window. One FFT per reference and segment; kept only on the bins around the component's
  frequency (half its sweep plus a margin, as `track_half_width` does today). The nodes are the
  two ends and the centre of every segment.
- Per proposal: `zeta - zeta0` at those three nodes; the quadratic through them gives three
  complex numbers `q_p`; `dh = sum_c sum_p q_p M_p` (the positive-frequency half, as the real
  transform keeps it).
- **Segments kept exact:** those the reference's tracks do not cover to the end, plus a tail
  before the reference's tracks stop (a duration, default 12 h, not a segment count). There the
  template is the proposal's own `exact_channels`, windowed and transformed; `h0 + dh` is not
  used. 99% of the error of the tables sits there.
- Measured (36 d plunging EMRI, 80 harmonics, 6 h segments, SNR 50, all 12 parameters):
  `logL` error ~1e-3 at one step, <= 5e-3 at ten, with the tail exact; 1.2e-2 / 0.1 without it.
  8 d without plunge: <= 6e-5 / 6e-4.

### 5.4 Backend 2: dense tracks (time domain; MBHBs)

For signals with few components over short data, with time-localised structure (the merger).

- Per reference: the reference tracks at every data sample of its span, `E0(t) exp(i Psi0(t))`,
  and a node grid built from the reference by the forward-marching rule of Cornish,
  arXiv:2609.28316, Sec. II.3 (frequency excursion, midpoint curvature and curvature phase error
  per interval, checked at the delays 0, L, 2L, 4L; amplitude midpoint test with a floor; growth
  1.2; a failing step bisected), with its tolerances scaled by one factor `a`.
- Per proposal: the ratio `zeta / E0` at the nodes, splined; `dh = Re[(ratio - 1) E0 exp(i Psi0)]`
  on the samples, then the analysis-domain transform of the waveform base class (so the STFT grid,
  contiguous or overlapping, is whatever the settings say). Nodes where `|E0|` is below 3% of its
  local maximum are left out of the spline (the ratio is undefined at a zero of the reference).
- Where the saving comes from: for a proposal the on-the-fly response is evaluated at the
  reference's nodes only (141 instead of 4976). On the CPU that kernel is 0.97 s of the 1.66 s of
  one template. The modes themselves are still generated on phentax's grid in this round.
- Measured (1e6 + 5e5, 30 d at 5 s, SNR 1737, 4976 nodes per mode today): `a = 2`, 141 nodes:
  3e-4 at one step, 3e-3 at ten; `a = 4`, 92 nodes: 2e-3 / 2e-2. Thinning phentax's grid instead
  needs 6-9 times more nodes for the same error.

### 5.5 Adapters

- **EMRI** (`sources/emri/`): `CarrierTracks` over `EMRITrackSource`: `E = a / 2` (the signed
  amplitude), `Psi = s (Phi + r)` with `Phi` the carrier, `r` the residual phase of the channel
  and `s` the sign of the carrier rate; `exact_channels = td_channels`. The proposal is built with
  the reference's harmonic list.
- **MBHB** (`sources/bbh/`): `CarrierTracks` over `TDTDIOutput`: `E` and `Psi` from its envelope
  and carrier, conjugated where needed for `Psi` to increase. Needs two small changes in the
  on-the-fly base class: split `compute_tdi_channels` into "build the tracks" and "evaluate them
  densely", so that the tracks are reachable without evaluating every sample; and let the caller
  give the evaluation times (the hook `get_evaluation_times` exists), so that a proposal's
  response runs on the reference's nodes.

### 5.6 The fallback, and approach C for MBHBs

- The fallback is a constructor argument: any template generator. Defaults: the sparse EMRI
  template; the on-the-fly MBH template. The dense classes are the other option and the
  validation reference.
- `h0` is built by the same generator as the fallback, so the heterodyned value and the fallback
  agree exactly at the reference.
- Hardening C for MBHBs in this round: the tracks hook above, a pluggable node grid for the
  on-the-fly template (phentax's coarse grid, or the marching grid), and its comparison against
  the dense template in the validation harness. The direct time-frequency prototype is separate.

### 5.7 Precision

Single precision for the correction and for what multiplies it (tables, dense reference tracks,
coefficients, the ratio spline); double for `h0`, for carriers up to their subtraction, for time
offsets (measured from interval starts) and for inner-product sums. Measured cost of single: 7e-7
(EMRI) and 3e-6 (MBHB) on `logL` at one step; subtracting single-precision carriers instead costs
0.1 - 5.

### 5.8 Grids

One helper turns the domain settings into `(segment start samples, nperseg, window, band)`; it is
the only place that knows whether the grid is contiguous or overlapping. Backend 1 loops over
whatever segments it is given; backend 2 never sees segments. Tails and margins are durations.

## 6. Validation

A harness (`scripts/validation/`) runs a list of sources through three generators (current dense,
fallback, heterodyned) and writes one table per source:

- mismatch of each against the mojito signal, and of the two new ones against the current one;
- for the heterodyned one, the reference at the catalogue parameters and proposals at set
  distances (1, 10, 100 steps of `<dh|dh> = 1`): `logL` error and the share served by each path;
- timings, reported per backend (meaningful only on the GPU).

It runs on synthetic sources now and on the mojito MBHBs and EMRIs once the disk is mounted
(parameters and signals are read from a path given on the command line).

**Acceptance for this round (CPU):** at the reference the template equals the fallback's exactly;
outside the validity rule it is the fallback's exactly; the spike numbers of 5.3 and 5.4 are
reproduced by the package code within a factor 2; single precision adds less than 1e-4.

## 7. What I am not sure about

- **Gain on a GPU: not measured.** The EMRI front end stays in every likelihood; for MBHBs only
  the response nodes are thinned in this round (the modes are still generated on phentax's grid).
- **Share of proposals inside the validity rule: not measured.** Hot chains and burn-in will use
  the fallback.
- **EMRI harmonic list:** pinned to the reference inside, free in the fallback: a small jump at
  the boundary. To be measured in validation.
- **The fallback's own error is frozen at the reference.** With the sparse EMRI template as
  fallback, its linear-chirp fill differs from the exact fill by 0.15 in `logL` at SNR 50 (36 d
  case), moving by up to 0.05 over ten steps. Inside the validity rule that error is the
  reference's; outside it is the proposal's: a second small jump at the boundary. With the dense
  template as fallback there is none.
- **The marching grid needs an amplitude** that is not in the per-mode output today (the spike
  took the modes' intrinsic amplitudes from `get_amp_phase`); the adapter has to supply one.
- **`max_drift` and the tail duration** are calibrated on two EMRI cases and one MBHB.
- **Overlap** multiplies the segment count, so backend 1's tables and work grow by the same factor.
- **MBHB reference span:** proposals that start earlier or merge later than the reference's tracks
  fall back; the reference may need a margin at both ends.

## 8. Left to the builder

Names and module layout (a small package next to `stft_tracks.py` is suggested); the storage
layout of the banded tables; batching over rows; the exact form of the drift measure; test
fixtures (FEW- and phentax-backed, one file per process).

## 9. Order of work (for the team; tests and review with each)

1. Protocols, the grid helper, `HeterodynedTemplate` with a trivial backend.
2. Backend 1 and the EMRI adapter, against `ratio_spectrum_tdi_spike.py`.
3. The marching grid, backend 2, the tracks hook and the MBHB adapter, against
   `mbh_ratio_grid_spike.py`.
4. The pluggable node grid of the on-the-fly MBH template.
5. The validation harness on synthetic sources; then on the mojito sources.
6. A short user guide; whole-branch review.

One heavy process at a time on the laptop: the team works in sequence where tests are involved.
