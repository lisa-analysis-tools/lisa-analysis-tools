# EMRI heterodyned likelihood on summed tracks (envelope model): design

> **Superseded (2026-12-03)** by `2026-12-03-reference-heterodyned-templates-design.md`: the user
> chose to rebuild the template and keep the standard likelihood, for EMRIs and MBHBs. This
> draft (a likelihood from data sums and pair sums, no template) is kept for its measurements.

**Status:** DRAFT, design only, ON HOLD (user, 2026-11-24): no heterodyne code until parameter
estimation with the sparse waveform has run on a GPU and its timings are back (section 12). The
sparse-waveform branch stays free of the heterodyne.
**Date:** 2026-11-24. **Branch / worktree:** `feat-emri-sparse-stft`, `erebor_org_setup/wt-emri-sparse-stft`
(HEAD `06c7136d`).
**Sources:** the spike `scripts/emri/het_inner_products_spike.py` (throwaway, untracked; its module
docstring defines the model), its logs in `scripts/emri/het_spike_out/`, `docs/emri/sparse_stft/`
(`README.md`, `results.md`), `erebor_org_setup/tasks/todo.md` (sections of 2026-11-23 and 2026-11-24).

Every number below is from those logs unless it says *projected* or *not measured*. Setting of the
measurements: CPU (laptop), 6 h segments, `dt` 10 s, band 0.1 - 30 mHz (646 bins), `eps` 1e-3,
SNR 50, equal-arm orbits, presets "8 d no plunge" (48 components) and "36 d plunging" (80 components).

---

## 1. Intent

A likelihood of `EMRISparseSTFTWaveform` costs 58 ms of front end (FEW holder, sparse response,
tracks) plus 0.8 s of fill on the 36 d preset, and 2.2 - 7.8 s of fill at 180 d (`results.md`, CPU
profile). The fill and the inner products scale with the pixels the harmonics touch. Inside a
visit of one source by `EMRISpecialMove`, all walkers sit close to one template. The heterodyne
uses that: one reference per visit supplies the phase of every harmonic, a proposal enters as a
low-degree polynomial per segment of the difference of the complex envelopes, and the likelihood
is expanded about the reference. A likelihood then costs the front end plus a few times 1e4
multiply-adds per segment, with no fill and no pass over the data.

Success: the sampler of one EMRI in the global fit takes the same decisions as with the exact
template (errors of `logL` differences well below 1 where the chains are), at roughly the cost of
the front end.

## 2. Goals, non-goals, anti-goals

**Goals**

- A heterodyned `logL` for the STFT domain that reproduces the exact-fill template's `logL` to the
  budget of section 8 within its validity region, and says when a proposal is outside it.
- Reference refreshed once per visit of a source; per-walker residuals and noise handled.
- A source-agnostic core (any `SparseTrackSource` that can also give its envelope), with EMRI as a
  thin adapter.
- The existing path unchanged and selectable: the heterodyne is a switch on the move.

**Non-goals (first version)**

- More than one reference per visit, or a wider-radius variant for hot chains.
- A JAX implementation.
- Overlapping segments, 1-day segments, `eps` 1e-5, 2 yr data, several sources at once: the design
  must not prevent them, but none is measured and none is an acceptance criterion.
- Changing the shared kernel's null detection (GB / MBH), or porting the null fix to dev.

**Anti-goals**

- Two likelihood definitions in one visit (heterodyne about one template, fallback or residuals
  from another): section 6.6.
- Bending GB code or the generic move for EMRI.
- A heterodyne that silently returns a wrong number far from the reference.

## 3. What exists today

- `EMRISparseSTFTWaveform.__call__` (`sources/emri/waveform.py`) builds an `EMRITrackSource` per
  template (`_track_source`) and fills the STFT grid with `stft_templates_from_tracks`
  (`stft_tracks.py`): per (row, segment) *tracks* (linear chirp, Fresnel kernel), *dense* (window +
  FFT of `source.td_channels`, the exact time series) or *zero*. A segment is dense when
  `cubic_phase_error > cubic_tol` or a track does not cover it. `stft_tracks.py` is source-agnostic
  (`SparseTrackSource` protocol).
- The splines behind the tracks (`SplinedTDIOutput`, `sources/emri/sparse_tracks.py`) hold, per
  (component, channel), a signed amplitude and a residual phase on the response grid, and a carrier
  phase per component. Since `06c7136d` a response null is a sign change of the amplitude, and all
  133 covered segments of the 36 d preset are within 7.1e-5 of the exact per-harmonic series.
- `ResidualAddOneRemoveOneMove.propose` (`globalfit/moves/addremovemove.py`), per source (leaf):
  add the cold-chain templates back into each walker's residual, call
  `setup_likelihood_here(cold coords)`, score all `ntemps x nwalkers` points with `compute_like`,
  then `num_repeats` rounds of proposals and temperature swaps, each scored with
  `compute_like(coords, data_index)`; finally subtract the new cold-chain templates. Walker `w` of
  every temperature is scored against walker `w`'s residual and noise (`data_index`).
- `EMRISpecialMove` overrides only `_compute_like_chunk`: one template per row from scalar floats
  (`waveform_like_method="__call__"`), then `acs.cpp_signal_likelihood`. Residual operations use
  `get_signals_for_residuals`, which returns the same templates.
- `MBHSpecialMove` is the precedent for the hooks: it builds a heterodyned likelihood about one
  walker in `setup_likelihood_here` and evaluates it in `compute_like`.

"Visit" below is one pass of that loop for one source. The handoff calls its length
`num_inner_proposals`; in the code it is `num_repeats`.

## 4. Decisions

**Taken by the user**

| # | Decision | Date |
|---|---|---|
| U1 | Reference = best walker, refreshed per source per visit, with a drift check (read here as: per proposal) | 2026-11-23 (brainstorm) |
| U2 | Likelihood expanded about the reference: `logL = logL0 + <d - h0\|dh> - 1/2 <dh\|dh>` | 2026-11-23 |
| U3 | The reference is the exact-fill template, computed once per visit | 2026-11-24 |
| U4 | Track-null fix committed (`06c7136d`), not ported to dev yet | 2026-11-24 |

**Calls made in this document (mine; correct any of them)**

| # | Call | Why |
|---|---|---|
| C1 | The last two heterodyned segments before a plunge stay exact | The recommended option of the open question, not answered. A cubic envelope cannot rebuild the reference itself there (3e-4 / 9e-4 relative, 3.5e-5 median elsewhere) and 80 - 90% of the heterodyne error sits there |
| C2 | Exact fill is the likelihood of this move everywhere: reference, fallback evaluations, residual add / remove | Follows from U3, section 6.6 |
| C3 | Outside the validity region the proposal is scored with the exact template; no second reference | Simplest thing that is never wrong; counters tell whether more is needed |
| C4 | Pair sums once, at the reference walker's noise; a measurement decides whether a per-walker correction is added | Section 6.7 |
| C5 | Best walker = the cold walker with the largest log-likelihood of the source against its own residual | `MBHSpecialMove` takes the argmax of the residual likelihood after the source was added back, which is not the likelihood of the source itself (its own TODO raises the question) |
| C6 | Heterodyned proposals use the reference's FEW mode list; fallback and residual templates keep their own mode selection | Needed for a component-by-component model; the jump at the boundary is a validation item |
| C7 | Cubic envelope (4 Legendre coefficients from 6 Gauss nodes per segment), pair list = bands within 5 bins | The settings the spike numbers were measured with |
| C8 | Source-agnostic core beside `stft_tracks.py`, EMRI adapter, kernels in the single-source `.cu` pattern | Standing rules: other sources generic; GPU C++ leads, CPU mirrors |

**Still the user's** (section 9): the spread of the walkers' noise in a real run (decides C4), and
whether the GPU profile of today's template is taken before the kernel work.

## 5. Approaches considered

**A. Envelope heterodyne about an exact-fill reference (chosen).** The reference supplies only its
phase (carrier plus residual phase). The proposal enters through `z - z0`, the difference of the
complex envelopes, which is smooth through response nulls. Measured: 1e-4 - 6e-3 at one step,
2e-4 - 2e-2 at ten steps on the 36 d preset; <= 2e-4 and <= 4e-3 on the 8 d preset; fast-chirp
segments (45% of SNR^2 before the null fix, 40% after) handled like track segments.

**B. Ratio model.** The proposal as the reference times `r0 [1 + x tau + ...]` built from
`(amp, phase, f, fdot)`, basis from the Fresnel kernel. Same accuracy in the bulk of the 8 d
preset, about 1 at 0.3 bin, and 0.03 - 0.25 per segment at one step near a plunge: `f` and `fdot`
of weak components spike at response nulls. Rejected.

**C. No heterodyne: make the exact template fast.** Keeps one exact likelihood and no validity
logic. The cost stays proportional to the pixels touched, and the inner products run over the
grid. Its GPU cost is not known (the CUDA path of this branch was never compiled). It remains the
fallback path of A, so its speed still matters; it is not the main path because inside a visit
almost all cold and warm proposals are within the heterodyne's radius.

**D. Several references per visit (per temperature, or a cover of the walkers).** Multiplies the
per-reference work and the per-walker data sums. Deferred until the fallback counters of A say
hot chains dominate the cost.

## 6. Design

### 6.1 Model

For component `c` (a harmonic), channel `X`, with `s_c = +-1` the sign of the carrier rate:

    positive-frequency signal of (c, X) = z_cX(t) exp(i s_c (Phi_c(t) + r_cX(t)))

`Phi_c` is the carrier phase of the harmonic, `r_cX` the splined residual phase, `amp_cX` the
splined signed amplitude. Relative to a reference (index 0):

    z_cX  = (amp_cX / 2) exp(i s_c ((Phi_c - Phi0_c) + (r_cX - r0_cX)))
    z0_cX = amp0_cX / 2                                   (real)
    dh_cX = FT[ w (z_cX - z0_cX) exp(i s_c (Phi0_c + r0_cX)) ]

In a segment of length `T` with `u in [-1, 1]` the scaled time from its midpoint, `z - z0` is
fitted by Legendre polynomials `L_p`, `p < P`:

    z_cX - z0_cX ~= sum_p g_pcXt L_p(u),      g from a Gauss-Legendre projection on N_g nodes
    H_pcXt[k]    = FT[ w L_p(u) exp(i s_c (Phi0_c + r0_cX)) ][k]          (basis, per reference)
    dh[X, t, k]  = sum_c sum_p g_pcXt H_pcXt[k]

`P = 4`, `N_g = 6`. The residual phase must be in the basis: against the bare carrier the error is
0.3 - 1 at one step, because the Doppler-delay phase runs through several radians per segment near
a plunge.

The envelope is read from the package splines as they are (`SplinedTDIOutput.eval_spline_vals`).
The spike re-unwrapped the knots with its own rule; on the patched package that only does harm
(one row: `<dh|dh>` error 9e-3 with it, 8e-4 without). The spike evaluated a scipy cubic spline
through the package knots; the package's own evaluation is what the templates use, and item 2 of
section 8 checks it.

The proposal's components must be the reference's, in the same order: its track source is built
with `mode_selection = ` the reference's FEW mode list (bit-identical to the unpinned template at
the reference itself).

### 6.2 Likelihood

Per walker `w`, with `r_w` its residual with the source added back and `<.|.>_w` its noise:

    logL_w(theta) = logL0_w + <r_w - h0 | dh>_w - 1/2 <dh | dh>_w
    <r_w - h0 | dh>_w = 2 Re sum_{t in S_het} sum_{p,c,X} g_pcXt D^w_pcXt
    <dh | dh>_w       = 2 Re sum_{t in S_het} sum_{(c,c') in pairs(t)} sum_{p,q,X,Y}
                             conj(g_pcXt) B_t[X, Y, p, c, q, c'] g_qc'Yt

    D^w_pcXt             = sum_k conj(u^w_Xtk) H_pcXt[k],    u^w = W_w (r_w - h0)     (data sums)
    B_t[X,Y,p,c,q,c']    = sum_k conj(H_pcXt[k]) W[X,Y](t,k) H_qc'Yt[k]               (pair sums)

`W_w` is walker `w`'s inverse noise matrix (3 x 3 per pixel in XYZ). The factor 2 is the spike's
convention; the implementation takes the convention and the constant terms (`<d|d>`, noise
normalisation) of `compute_signal_likelihood`, so that at `g = 0` it returns exactly what that
kernel returns for the reference template. `logL0_w` comes from that kernel.

Only `<dh|dh>` needs pair sums, and it tolerates about 1e-4 relative error. The linear term is
exact per walker and carries every cross term with the reference.

**Pair list.** `pairs(t)` = pairs of components (symmetric, a component with itself included)
whose bands in segment `t` are within 5 bins, the band of a component being its mean frequency
plus or minus half its sweep. On the 36 d preset:
3.8 partners per component and segment (itself included) of 80, and `<dh|dh>` within 1e-4
relative of all pairs. Same-component only is not enough (1%: the `+m` and `-m` partners share a
track).

### 6.3 Segments

From the reference, per segment:

- `S_het` (heterodyned): the reference has signal, its tracks cover the whole segment, and the
  segment is not in the exact tail.
- `S_exact` (exact per proposal): the last `K_tail = 2` covered segments when the reference's
  tracks end inside the data; every segment in which the reference has signal and its tracks do
  not cover the whole segment (the plunge segment); and one more segment after the reference's
  last, so that a proposal plunging slightly later stays inside. Without a plunge inside the data
  only the second kind can occur.
- zero: the rest.

On `S_exact` the proposal's contribution is exact: window + FFT of its `td_channels` on those
segments, scored with the existing kernel on that block, minus the same for the reference (per
walker, computed once). Segments do not overlap, so the two parts add exactly. With `K_tail = 2`
and 6 h segments that is the final 12 h, plus the plunge segment and one margin: 4 segments.

`K_tail` is a number of segments because the measurement is; for another segment length it has to
be measured again.

### 6.4 Per visit (reference)

1. Pick the reference walker (C5): with the cold-chain likelihoods of the residual taken before
   and after the source is added back, `argmax (L_before - L_after)`.
2. Reference track source with its own mode selection; record the mode list; exact-fill template
   `h0`; `S_het`, `S_exact`; `s_c`; the band `[k_lo, k_hi](c, t)` of every component (mean
   frequency, half sweep, `n_side`); the pair list.
3. Basis, streamed over segments and never stored whole: per segment, FFT of
   `w L_p exp(i s (Phi0 + r0))` for all `(p, c, X)`, cut to the bands.
4. From each chunk of the basis: the data sums of every walker (`P x C x 3 x NT` complex per
   walker), and the pair sums at the reference walker's noise.
5. Per walker: `logL0_w` and the reference's exact-tail term.
6. Reference envelope at the Gauss nodes (`a0`, `r0`, `Phi0` at `NT x N_g` times).

### 6.5 Per likelihood

1. Front end with the pinned mode list: the proposal's track source (as today, 58 ms on 36 d).
2. Validity (6.6). If it fails: exact template through the existing path.
3. Envelope at the nodes, `z - z0`, projection: `g[p, c, X, t]`.
4. The two sums of 6.2 with the walker's `D^w`, plus the exact-tail term.

### 6.6 Validity and fallback

A heterodyned value is returned only if all hold:

- the proposal's tracks cover every segment of `S_het`, and it has no signal outside
  `S_het + S_exact`;
- the drift `max |f - f0| T` over `S_het` and over the components above 1% of the segment's
  largest reference amplitude is at most `delta_max`.

Otherwise the proposal is scored with the exact-fill template through today's path. Both are
deterministic functions of the parameters, so within a visit the sampler has one fixed target.

`delta_max = 0.2` bin to start. In the post-fix table every row with a drift up to 0.2 bin has an
error of at most 0.04 (largest: `ra` at 0.087 bin, 3.9e-2 on a `logL` difference of -2063), with
the tail still heterodyned in that table. Beyond: 0.06 at 0.21 bin, 0.058 at 0.26, 0.13 at 0.29,
0.35 at 0.40, 0.66 at 0.58, up to 45 beyond 0.9 bin. At a fixed parameter offset the `logL`
difference and its error both go as SNR^2, so a threshold in bins bounds the relative error at any
SNR, which is what a tempered chain needs (a scaling argument: no other SNR was measured). The
value is re-calibrated once the tail is exact.

The move counts heterodyned and fallback evaluations per temperature. The difference between the
cubic and the quadratic result (free: partial sums over `p`) is logged as a monitor; it is not a
gate, since it is not conservative (`e0` at 0.9 bin: difference 0.1, error 1.7).

**One likelihood definition (C2).** The heterodyne expands about the exact fill (U3). Today's
template (Fresnel in track segments) differs from the exact fill by a mismatch of 9.2e-6 on the
36 d preset: 0.15 in `logL` at SNR 50, moving by up to 0.05 between proposals ten steps away, and
`SNR^2 x mismatch` about 9 at SNR 980. If fallback evaluations or the residual add / remove used
today's template, the target would jump at the validity boundary, and at high SNR the move's
expose check (`_verify_entry_vs_acs`) would see the offset. So with the heterodyne on, the waveform
fills every in-signal segment from the exact time series: a keyword of
`stft_templates_from_tracks` / `EMRISparseSTFTWaveform` (not a negative `cubic_tol`), used by
`__call__` and `get_signals_for_residuals` alike. It is a setting of the waveform, so the engine's
residual rebuild uses it too. Cost on the CPU, 36 d preset, with the production-response fallback
(measured 2026-11-24 with `cubic_tol = -1`, which already sends every segment to the exact fill
and reproduces the dense production template to 1e-16): 1.40 s per template, against 0.95 s for
today's sparse template and 1.5 s for the dense production template. On the CPU the exact-fill
template is therefore no cheaper than the dense one.

### 6.7 Pair sums and the per-walker noise

The pair sums depend on the noise, and each walker has its own. Per walker they are
`NT x pairs x P^2 x 9` complex: 98 MB at 36 d, 2.2 GB at 2 yr *(projected, C = 80)*. Not storable
per walker.

- **Stage 1 (built first):** one set of pair sums, at the reference walker's noise. The error of
  walker `w`'s `<dh|dh>` is the relative difference of its noise to the reference's over the
  signal band, so the `logL` error is about `eps_noise x <dh|dh> / 2`: 5e-3 for 1% at
  `<dh|dh>` = 1, 0.5 at `<dh|dh>` = 100.
- **Measurement:** exact per-walker `<dh|dh>` against the shared sums, for noise draws with the
  spread of a real run (not known here: section 9).
- **Stage 2 (only if the measurement exceeds the budget):** first-order correction
  `B^w ~= B + sum_XY (W_w - W)[X,Y](t, f_cc') U_t[X,Y,...]` with `U` the unweighted pair sums and
  the noise difference taken at the pair's band centre. Doubles the stored sums, exact for the
  reference walker, first order in a difference that is smooth across a band.

The pair sums sit behind one function (`quad(g, walker)`), so stage 2 changes nothing else.

### 6.8 The move

`EMRISpecialMove` gets a switch (off by default until the box run):

- records the cold-chain residual likelihoods around the add-back (for C5);
- `setup_likelihood_here`: the base `(d|d)` terms, then 6.4;
- `_emri_signal_op` / `_compute_like_chunk`: per row the front end, the validity test, then either
  the heterodyned value or a template for the existing kernel; the rows of a chunk are merged in
  input order;
- at the end of a visit the base move generates every cold walker's exact template to subtract
  it. The change of the residual likelihood across that subtraction is the exact `logL` of the
  final cold state: the move logs its difference to the heterodyned value (median, max). This is
  the production monitor of the heterodyne error (the effect of C6 included), at no extra
  template.

Temperature swaps that permute walkers re-score coordinates on another walker's data through
`compute_like`; the data sums exist for every walker, so nothing changes.

### 6.9 Code layout and backends

- `src/lisatools/stft_het.py` (working name): the source-agnostic core. Input: an accumulator-like grid, a
  reference source, residual / noise access per walker. A source must provide, beyond
  `SparseTrackSource`, `eval_envelope(t) -> (amp (C, nch, M), r (C, nch, M), carrier (C, M))`.
- `sources/emri/sparse_tracks.py`: `EMRITrackSource.eval_envelope` (delegates to the splined
  output); nothing else EMRI-specific in the core.
- `sources/emri/waveform.py`, `stft_tracks.py`: the exact-fill keyword.
- `globalfit/moves/emrispecialmove.py`: 6.8.
- `cutils/`: kernels for the three contractions (data sums over walkers, pair sums, batched
  evaluation), single-source `.cu` compiled for CPU and GPU, exposed through
  `LISAToolsBackendMethods`. The FFT basis and the spline evaluations stay in array-module code
  (`xp`). Developed and validated on the CPU build here; GPU compile, parity and timing on the box.

## 7. Budgets

| Quantity | 36 d, C = 80 | 2 yr, C = 80 *(projected)* |
|---|---|---|
| Data sums per walker (`P C 3 NT` complex), times the number of walkers | 2 MB | 45 MB |
| Pair sums, one set (`NT x 4C x P^2 x 9` complex) | 98 MB | 2.2 GB |
| Basis | streamed | streamed |
| Spike as measured (full band, all pairs, stored basis) | 3.5 GB | not feasible |

Time on the CPU, 36 d, measured in the spike unless marked:

| Step | Cost |
|---|---|
| Today's sparse template (`cubic_tol` 0.03) | 58 ms front end + 0.8 s fill (spike); 0.95 s per call (comparison script) |
| Exact-fill template (fallback, residuals) | 1.40 s per call (comparison script, `cubic_tol = -1`) |
| Dense production template | 1.5 s per call (comparison script) |
| Heterodyned likelihood | 58 ms front end + 10 - 16 ms coefficients (numpy) + sums + exact tail, about 40 ms for 4 segments *(projected)* |
| Per reference | basis 3.9 s, pair sums 3.3 - 4.3 s (all pairs, full band), data sums 0.1 - 0.3 s per walker (full band) |

The front end is the floor of both paths. Projected gain on the CPU at 36 d: about 8x against
today's template, more for longer data (180 d: 64 ms front end against 2.2 s of fill). On the GPU
nothing is measured.

## 8. Validation and acceptance

Reference numbers are the spike's (logs of 2026-11-24, package splines as they are).

1. At the reference (`g = 0`) the heterodyned value equals `compute_signal_likelihood` of the
   exact-fill template to 1e-10 relative, for walkers with different residuals and noise.
2. Envelope model against the exact template per segment of `S_het`: within 1e-4 relative
   (spike: 9e-7 - 4.6e-5).
3. Scan of the 12 parameters and random directions, both presets, heterodyned minus exact
   `logL - logL0`: at one step <= 7e-3 (36 d) and <= 2e-4 (8 d); at ten steps <= 2e-2. With the
   exact tail the 36 d numbers should drop (before the null fix the other 131 segments gave
   <= 4e-4 at ten steps); the measured values replace these bounds.
4. Pair list within 5 bins against all pairs: `<dh|dh>` within 1e-4 relative.
5. Validity: every scanned proposal beyond `delta_max` is sent to the exact path, and the value
   returned for it is bit-identical to the existing path with exact fill.
6. Jump at the boundary: exact `logL` with the reference's mode list minus with the proposal's own
   selection, for proposals near `delta_max` (C6). Reported; if it exceeds the heterodyne error the
   pinning is revisited.
7. Noise: the measurement of 6.7.
8. Move level, FEW-backed small configuration: `propose()` runs with the switch on; the end-of-visit
   monitor (6.8) stays within the bounds of item 3; a run with the switch off is unchanged
   (existing tests green: targeted suite 103 passed, 27 skipped, 97 subtests today).
9. On the box: CUDA build of this branch, CPU / GPU parity of the kernels on inner products
   (<= 1e-12 relative), timings of both paths.

## 9. Open, unmeasured, risks

- **The user's:** the spread of the walkers' noise in a real run. It decides whether stage 1 of 6.7
  is enough. Background jobs cannot read the external volume, so a measurement on real chains is
  an interactive or box task.
- **The user's:** whether to take the GPU profile of today's template (compile the CUDA path) before
  the kernel work. It is cheap and tells how much the heterodyne buys on the box; it needs the box.
- **Gain on the GPU is not measured.** If the GPU fill is cheap, both paths sit at the front end,
  and the heterodyne mostly saves memory traffic.
- **Hot chains.** Far from the reference every evaluation is a fallback, at 1.40 s for the
  exact-fill template instead of 0.95 s today (CPU, 36 d). The counters say how many; approach D
  is the answer if they dominate.
- **Not explained:** at ten steps `<dh|dh>` is off by 2e-5 - 5e-5 relative in `p0` and `e0`, the
  same for every pair list (inside the tolerance); the heterodyne got worse on a 1 h response grid
  for `a` and `p0` (4e-2 at one step) while the tracks got better. The design keeps
  `sparse_dt` = 43200 s.
- **Not measured:** 2 yr, `eps` 1e-5 (148 components at 180 d), 1-day segments, overlapping
  segments, several sources, ESA orbits for the heterodyne (tracks only), `K_tail` and `delta_max`
  at other segment lengths.
- **`dev`** has the same splines in `wdm_direct.py` without the null fix (U4: not ported).

## 10. Left to the builder

- Names and signatures of the core class, the kernels and the exact-fill keyword.
- The padded-band layout of the basis chunks and the pair list (index arrays), and the chunk size.
- How the move captures the residual likelihoods around the add-back and the subtraction.
- Calibration of `delta_max` and of the amplitude threshold of the drift measure with the exact
  tail in place.
- Matching the kernel's constants (item 1 of section 8 is the test).

## 11. Order of work

1. Exact-fill keyword; `eval_envelope`; tests against the existing templates.
2. Core in array-module code on the CPU: reference, basis, sums, evaluation, validity. Section 8
   items 1 - 6 against the spike.
3. Kernels for the three contractions (single-source `.cu`), CPU parity with step 2.
4. Move integration behind the switch; item 8.
5. Noise measurement (item 7) and stage 2 if needed.
6. Box: CUDA build, parity, timings (item 9); then the switch default.

The implementation plan follows approval of this document.

## 12. Awaited from the GPU run (the design is on hold until then)

What decides whether, and in which form, this gets built:

1. Whether the CUDA path of the sparse-waveform branch builds, and sparse against dense on the GPU
   (`scripts/emri/compare_sparse_stft_vs_dense.py --backend ...`).
2. The time of one likelihood at the configuration of the run, split into front end (FEW holder,
   sparse response, tracks), fill of the track segments, fill of the dense segments and the
   likelihood kernel; with the number of components and the fraction of dense segments.
3. The same with `cubic_tol = -1`: the cost of the exact-fill template, i.e. of every fallback
   evaluation and residual operation under C2.
4. From the chains, per temperature: how far the walkers sit from the best cold walker, as the
   largest `|f - f0| T` in bins over the strong harmonics (the chains are enough to compute it).
   It gives the fraction of evaluations a heterodyne would serve at `delta_max`.
5. The spread of the walkers' noise (section 6.7), and the GPU memory headroom per device.

Reading: if fill plus kernel are small against the front end on the GPU, the heterodyne is not
worth building. If the fill dominates and most evaluations are within `delta_max`, it is, as
designed here. If most evaluations are outside, approach D comes first.
