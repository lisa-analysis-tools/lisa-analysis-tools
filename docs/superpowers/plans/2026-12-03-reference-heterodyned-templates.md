# Templates Heterodyned With a Reference: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A source-agnostic core that rebuilds a proposal's STFT template as "reference template + cheap correction", with an EMRI and an MBHB adapter, an always-available fallback, and a validation harness.

**Architecture:** A small package `lisatools.reftemplate` holds the tracks protocol, the segment-grid helper, the caller-facing `HeterodynedTemplate`, and two correction backends (`SegmentTables` for EMRIs, `DenseTracks` for MBHBs). Each source adds one thin adapter module that turns its existing track objects into the protocol and wraps its waveform as the fallback. Array-module code (NumPy / CuPy), no native kernels in this round.

**Tech Stack:** Python 3.12, NumPy (CuPy through the `xp` pattern, untested here: no GPU), SciPy on the host for one-off spline operators, FEW (EMRI), phentax (MBHB), `unittest` run through pytest.

**Spec:** `docs/specs/2026-12-03-reference-heterodyned-templates-design.md` (approved 2026-12-03). Read it first. Evidence scripts: `scripts/emri/ratio_spectrum_tdi_spike.py`, `scripts/mbh/mbh_ratio_grid_spike.py`.

## Global Constraints

- Work only in the worktree `erebor_org_setup/wt-emri-l2d-integration` (branch `feat-emri-device-frontend-l2d`). No push, no merge.
- Implementers and reviewers do not run git commands that change state (`add`, `commit`, `checkout`, `stash`, `reset`). They report the files they touched; the orchestrator runs each task's commit step.
- One heavy process at a time on this 24 GB machine. One test file per pytest process; never `pytest tests`. A FEW waveform holds about 5.5 GB while alive: build one per test class and release it in `tearDownClass`.
- Run commands (from the worktree root):
  - synthetic tests: `.venv/bin/python -m pytest tests/<file> -q`
  - FEW tests: `FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS="$HOME/Library/Application Support/few/v2.1.0/download" .venv/bin/python -m pytest tests/<file> -q`
  - phentax tests: `PYTHONPATH=/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/bbhx_overlay:/Users/alessandrosantini/reps/packages/Phentax/src .venv/bin/python -m pytest tests/<file> -q`
- Convention (fixed by the adapters, the core never sees a sign rule): channel `X` of component `c` is `Re[E_cX(t) exp(i Psi_cX(t))]`, `Psi` increasing in time, `E` complex and slow.
- Precision (spec 5.7): everything at the nodes is formed in double, including `Psi - Psi0` and `zeta - zeta0`; only the tables, the dense reference tracks, the spline coefficients and the large multiply-adds may be single. `h0` and inner-product sums stay double.
- Nothing in `lisatools.reftemplate` may import from `lisatools.sources`. No change to GB code.
- No assumption of contiguous segments in the core: segments are whatever `SegmentGrid.start` says; tails and margins are durations in seconds.
- Follow the `xp` pattern; black, line length 100. Docstrings say what and why in a few lines, no essays.
- A numeric threshold in a test that fails is reported with the measured value. It is not loosened silently.

## Decisions taken while planning (they refine the spec; listed for the reviewer)

1. **Envelope normalisation.** With the convention above the EMRI envelope is the signed amplitude `a`, not `a / 2`; the factor 1/2 of the positive-frequency half is applied once, inside `SegmentTables` (as `STFTTrackAccumulator` does with `scale=0.5`).
2. **Rows.** Tracks carry a leading row axis: `(R, C, nch, M)`. The reference has `R = 1`.
3. **Exact segments.** There `dh = X(proposal) - X(reference)`, `X` the windowed transform of `exact_channels`; so `h0 + dh` reproduces the fallback exactly at the reference even where the fallback fills such a segment from tracks.
4. **Reference values at the nodes** come from the same call a proposal makes (`tracks_of(params, nodes)`), so `zeta - zeta0` is exactly zero at the reference for both sources.
5. **One output grid.** The adapters place every template (fallback and correction) on the full data STFT grid, `start_times = data_t0`, as the sparse EMRI template already does. The core then only adds arrays of equal shape. Local MBHB grids are an optimisation for the wiring round.
6. **MBHB spans.** A proposal whose track span differs from the reference's by more than `edge_margin` (default 300 s, uncalibrated) at either end falls back.
7. **Drift.** Phase advance of `zeta / zeta0` between the node pairs a backend names, from the unwrapped `Psi - Psi0` plus the wrapped envelope phase, over the (component, channel, pair) entries where `|E0|` exceeds `signal_floor = 1e-2` of the largest `|E0|` at those nodes.
8. **STFT only.** The factories raise for a waveform whose analysis domain is not STFT.

## Review Focus

1. `__call__` before `set_reference`: a `RuntimeError` that says so, not an attribute error (Task 1).
2. A batch mixing rows inside and outside the validity rule: every row comes from its own path, in the caller's order (Task 1, Task 3).
3. A row whose tracks are missing or not finite at a node (EMRI that ends before the window, plunge inside the tables): that row falls back, the others are untouched, no NaN leaves the object (Task 1, Task 2).
4. A reference component or channel that is zero everywhere (the 21 mode of an equal-mass binary, a TDI null): the ratio is undefined there; the output stays finite and that entry contributes zero (Task 4).
5. Parameters the generator refuses (`WaveformDomainError` of FEW): the same exception the fallback raises reaches the caller (Task 3).

---

## File structure

| File | Responsibility |
|---|---|
| `src/lisatools/reftemplate/__init__.py` | exports of the core (Task 1; backends added in Task 9) |
| `src/lisatools/reftemplate/tracks.py` | `CarrierTracks` protocol, `NodeTracks` |
| `src/lisatools/reftemplate/grid.py` | `SegmentGrid`, `segment_grid` |
| `src/lisatools/reftemplate/core.py` | `NodeValues`, `Correction` (shared base), `HeterodynedTemplate` |
| `src/lisatools/reftemplate/segment_tables.py` | backend 1 |
| `src/lisatools/reftemplate/marching.py` | `marching_grid`, `marching_node_grid` |
| `src/lisatools/reftemplate/dense_tracks.py` | backend 2 |
| `src/lisatools/sources/emri/reftemplate.py` | EMRI adapter and factory |
| `src/lisatools/sources/bbh/reftemplate.py` | MBHB adapter and factory |
| `src/lisatools/sources/emri/sparse_tracks.py` | add `EMRITrackSource.eval_envelope`, `component_mkn` |
| `src/lisatools/sources/waveformbase.py` | split `compute_tdi_channels`; caller-given nodes; `node_grid` |
| `tests/_reftemplate_synthetic.py` | analytic chirp tracks shared by the synthetic tests |
| `tests/test_reftemplate_core.py`, `test_reftemplate_segment_tables.py`, `test_reftemplate_dense_tracks.py` | synthetic, no FEW / phentax |
| `tests/test_emri_heterodyned_template.py` | FEW |
| `tests/test_mbh_onfly_tracks.py`, `tests/test_mbh_heterodyned_template.py` | phentax |
| `scripts/validation/heterodyned_templates.py` | validation harness, tables in `scripts/validation/heterodyned_out/` |
| `docs/reftemplate/guide.md` | short user guide |

---

### Task 1: Core (protocol, grid, `HeterodynedTemplate`)

**Files:**
- Create: `src/lisatools/reftemplate/{__init__,tracks,grid,core}.py`, `tests/_reftemplate_synthetic.py`
- Test: `tests/test_reftemplate_core.py`

**Interfaces (produced):**

```python
# tracks.py
@runtime_checkable
class CarrierTracks(Protocol):
    num_rows: int                       # R
    num_components: int                 # C per row
    ok: np.ndarray                      # (R,) host bool: the row has its C components
    def envelope(self, t): ...          # (R, C, nch, M) complex128; any t, values outside span() are ignored
    def carrier(self, t): ...           # (R, C, nch or 1, M) float64 [rad], increasing in t
    def span(self): ...                 # (t_lo, t_hi), each (R,) host float64: where the tracks are defined
    def signal_span(self): ...          # (t_lo, t_hi), each (R,) host: outside it the row's signal is zero
    # optional: exact_channels(row: int, t) -> (nch, M) float64; native_nodes -> (N,) host times

class NodeTracks:                       # tracks known only at fixed nodes (what a proposal provides)
    def __init__(self, nodes, envelope, carrier, span, signal_span, ok=None, exact_channels=None): ...
    # envelope(t), carrier(t) return the stored arrays; t must have the stored nodes' shape (ValueError otherwise)

# grid.py
@dataclass(frozen=True)
class SegmentGrid:
    t0: float; dt: float
    start: np.ndarray                   # (NT,) int64 first sample of each segment
    nperseg: int
    window: np.ndarray                  # (nperseg,) host float64
    bin_lo: int; num_freqs: int         # template bin k is rfft bin bin_lo + k
    duration: float                     # property: nperseg * dt
    def times(self, segments) -> np.ndarray    # (len(segments), nperseg): t0 + (start[s] + j) * dt
    def transform(self, x, xp=np)       # (..., nperseg) real -> (..., num_freqs): dt * rfft(window * x)[band]
    def place(self, template, start_times, xp=np)   # (B, nch, NT_loc, NF) at start_times (B,) -> (B, nch, NT, NF)

def segment_grid(waveform, overlap: int = 1, window=None) -> SegmentGrid

# core.py
@dataclass
class NodeValues:
    dz: Any        # (R, C, nch, K) complex128: zeta - zeta0 at the nodes
    dpsi: Any      # (R, C, nch or 1, K) float64: Psi - Psi0
    ok: np.ndarray # (R,) host bool

class Correction:                        # shared base of the backends
    def __init__(self, precision: str = "single", signal_floor: float = 1e-2, xp=np): ...
    nodes: Any                           # (K,) float64, set by set_reference
    def set_reference(self, tracks0, at_nodes) -> None
    def relative_envelope(self, tracks) -> NodeValues
    def drift(self, values) -> np.ndarray          # (R,) host float64 [rad]; inf where not ok
    def delta(self, values, tracks, rows): ...     # abstract: dh of the rows, (len(rows), nch, ...)
    # hooks for a backend: _prepare(tracks0) -> host nodes (K,); sets self._pairs (P, 2) int,
    # self._need and self._limit ((t_lo, t_hi) each); _anchor() optional, after E0 / Psi0 are stored

class HeterodynedTemplate:
    def __init__(self, fallback, tracks_of, correction, max_drift: float = 0.6): ...
    def set_reference(self, *params, **kwargs) -> None
    def __call__(self, *params, **kwargs)          # same tuple as fallback(*params, **kwargs)
    def fallback(self, *params, **kwargs)
    last_heterodyned: np.ndarray; last_drift: np.ndarray    # (B,) of the last call
    num_heterodyned: int; num_fallback: int                 # running counters
```

- `fallback(*params, **kwargs) -> (template (B, nch, ...), *per_row_arrays)`; `tracks_of(params: tuple, nodes, **kwargs) -> CarrierTracks`, `nodes=None` for a reference that answers at any time.
- `segment_grid`: `nperseg = waveform.nperseg`; `hop = nperseg // overlap`; `start = arange((N - nperseg) // hop + 1) * hop`; default window `tukey(nperseg, waveform.tukey_alpha)` (ones for alpha 0); band by `searchsorted` on `rfftfreq(nperseg, dt)` with `freq_min`, `freq_max` exactly as `TDWaveformBase.fft`. Raises `ValueError` when `waveform.analysis_domain != "STFT"` or `nperseg % overlap`.
- `SegmentGrid.place` is for contiguous grids: segment offset `rint((start_time - t0) / duration)`, rows cropped to the grid.
- `Correction.set_reference`: `nodes = self._prepare(tracks0)`; `ref = at_nodes(nodes)`; store `E0 = ref.envelope(nodes)[0]`, `Psi0 = ref.carrier(nodes)[0]`; `self._anchor()`.
- `relative_envelope`: `dpsi = Psi - Psi0` in double; `dz = E * exp(1j * dpsi) - E0`; `ok = tracks.ok & (C matches) & span covers self._need & signal_span inside self._limit & all finite`.
- `drift`: decision 7 over `self._pairs`.
- `HeterodynedTemplate.__call__`: `use = ok & (drift <= max_drift)`. All rows used: `h0 + delta`, extras repeated from the reference. No row used: `return fallback(*params, **kwargs)` unchanged. Mixed: fallback on the other rows only, merged in the caller's order. `h0` and `delta` must have equal tail shapes (`ValueError` otherwise).
- `tests/_reftemplate_synthetic.py`: `ChirpTracks(offsets, *, t_lo=0.0, t_hi=6 * 86400.0, t_end=None, f0=(2e-3, 3.1e-3, 4.7e-3), fdot=(2e-10, -1e-10, 5e-10), amp=(1.0, 0.6, 0.3), ok=None)` implementing `CarrierTracks` with `nch = 3`: `offsets (R, 3)` = (relative amplitude change, frequency offset [Hz], phase offset [rad]); `E_cX = amp_c g_X (1 + da) exp(i (X + c))`, `g = (1.0, 0.7, -1.3)`; `Psi_c = 2 pi ((f0_c + df) tau + fdot_c tau^2 / 2) + dphi`, `tau = t - t_lo`; `exact_channels` is the sum of `Re[E exp(i Psi)]`, multiplied by a raised-cosine taper over the last 600 s before `t_end` (default: no end). `span()` and `signal_span()` end at `t_end` when it is given. Host helpers for the node grids of Task 4: `frequency(t) -> (C, M)` [Hz] and `amplitude(t) -> (C, M)` of row 0. `stub_waveform(N, dt, nperseg, *, t0=0.0, tukey_alpha=0.5, freq_min=1e-4, freq_max=3e-2)` returns an object with the attributes `segment_grid` reads (`nperseg`, `domain_settings.N`, `dt`, `data_t0`, `tukey_alpha`, `freq_min`, `freq_max`, `analysis_domain = "STFT"`). `toy_fallback(tracks_factory, grid)` returns a generator `params -> (grid.transform of exact_channels on every segment, start_freqs, start_times)`.

- [ ] **Step 1: Write the failing tests** (`tests/test_reftemplate_core.py`, `unittest`). The parameters of the toy source are the three offsets `(da, df, dphi)`, each a scalar or a `(B,)` array; `theta0 = (0.0, 0.0, 0.0)`. A `_LinearBackend(Correction)` defined in the test: nodes = 5 equally spaced times; `_pairs` consecutive; `delta` returns `values.dz.sum(axis=(1, 3))[rows][:, :, None, None] * ones(<tail of the toy fallback's template>)` (a made-up linear rule: only the plumbing is under test).

```python
def test_call_before_reference_raises(self):
    with self.assertRaisesRegex(RuntimeError, "set_reference"):
        self.het(*self.theta0)

def test_reference_returns_the_fallback_bit_for_bit(self):
    self.het.set_reference(*self.theta0)
    out = self.het(*self.theta0)
    np.testing.assert_array_equal(out[0], self.fallback(*self.theta0)[0])
    self.assertTrue(self.het.last_heterodyned.all())

def test_far_row_is_the_fallback_bit_for_bit(self):       # frequency offset giving a drift of 3 rad per node pair
    self.het.set_reference(*self.theta0)
    out = self.het(*self.far)
    np.testing.assert_array_equal(out[0], self.fallback(*self.far)[0])
    self.assertFalse(self.het.last_heterodyned.any())

def test_mixed_batch_keeps_the_order(self):               # rows: near, far, near
    self.het.set_reference(*self.theta0)
    out = self.het(*self.batch)
    np.testing.assert_array_equal(self.het.last_heterodyned, [True, False, True])
    np.testing.assert_array_equal(out[0][1], self.fallback(*self.far)[0][0])
    np.testing.assert_array_equal(out[0][2], self.het(*self.near)[0][0])
    self.assertEqual(self.het.last_drift.shape, (3,))

def test_row_not_ok_or_not_finite_falls_back(self):       # ok=False row; a row with NaN in its envelope
    ...                                                   # both: last_heterodyned False, output finite, equals the fallback

def test_drift_is_not_aliased(self):                      # frequency offset of exactly one cycle per node spacing
    self.assertGreater(self.backend.drift(self.backend.relative_envelope(self.one_cycle))[0], 6.0)

def test_segment_grid_contiguous_and_overlapping(self):   # a stub with nperseg=64, N=640, dt=5, tukey_alpha=0.5
    g = segment_grid(stub); np.testing.assert_array_equal(g.start, np.arange(10) * 64)
    g4 = segment_grid(stub, overlap=4); np.testing.assert_array_equal(g4.start, np.arange(37) * 16)
    self.assertEqual(g4.times([1])[0, 0], stub.data_t0 + 16 * 5.0)

def test_place_puts_a_local_template_on_the_grid(self):   # (1, 3, 2, NF) starting at segment 3 -> rows 3:5, zeros elsewhere
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_reftemplate_core.py -q`. Expected: FAIL, `ModuleNotFoundError: lisatools.reftemplate`.
- [ ] **Step 3: Implement** the four modules and the synthetic helper as specified above.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/reftemplate tests/_reftemplate_synthetic.py tests/test_reftemplate_core.py
git commit -m "(feat) reftemplate: tracks protocol, segment grid and the heterodyned template"
```

---

### Task 2: Backend 1, `SegmentTables`

**Files:**
- Create: `src/lisatools/reftemplate/segment_tables.py`
- Test: `tests/test_reftemplate_segment_tables.py`

**Interfaces:**
- Consumes: `Correction`, `NodeValues`, `SegmentGrid`, `ChirpTracks` (Task 1).
- Produces:

```python
class SegmentTables(Correction):
    def __init__(self, grid: SegmentGrid, *, tail: float = 43200.0, n_side: int = 30,
                 max_width: int | None = None, block: int = 64, precision="single",
                 signal_floor=1e-2, xp=np): ...
    segment_mode: np.ndarray     # (NT,) int8 after set_reference: 0 zero, 1 tables, 2 exact
    def delta(self, values, tracks, rows)   # (len(rows), nch, NT, NF) complex128
```

- `_prepare(tracks0)`, with `(t_lo, t_hi) = tracks0.span()` and `(s_lo, s_hi) = tracks0.signal_span()` of row 0:
  - mode 1 (tables): segments inside `[t_lo, t_hi - tail]`; mode 2 (exact): the other segments that intersect `[s_lo - tail, s_hi + tail]`; mode 0 otherwise. Without `exact_channels` on `tracks0` a mode-2 segment is an error (`ValueError`).
  - nodes: start, centre and end of every mode-1 segment, as sample offsets (kept as integers of half samples so that shared ends are one node), sorted and unique; `_pairs`: (start, centre) and (centre, end) of each mode-1 segment.
  - `_need`: first start to last end of the mode-1 segments. `_limit`: extent of the mode-1 and mode-2 segments, with `-inf` / `+inf` when the grid's first / last segment is among them.
  - tables, per mode-1 segment (in blocks of `block` segments): `u = (t - centre) / (duration / 2)`; `M_p = dt * fft(window * u**p * exp(1j * Psi0))`, `p = 0, 1, 2`, kept on `W` columns starting at `band_lo[j, c]`, where the band of `(j, c)` is `[floor(f_min T) - n_side, ceil(f_max T) + n_side]` in rfft bins, `f = diff(Psi0) / (2 pi dt)` over the segment and channels, `W` the widest band, columns outside the template band zeroed. Stored as `(NT_tab, C, nch, 3, W)` (`complex64` for `"single"`) and `band_lo (NT_tab, C)`. A band wider than `max_width` turns the segment into mode 2.
  - `X_ref (nch, NE, NF)`: `grid.transform` of `tracks0.exact_channels(0, t)` on the mode-2 segments, double.
- `delta`: per mode-1 segment the three node values `v_-, v_0, v_+` of `dz` give `q = (v_0, (v_+ - v_-) / 2, (v_+ + v_- - 2 v_0) / 2)`; `dh[r, X, j, band] += 0.5 * sum_p q_p M_p`, added one component at a time (no duplicate index inside one component). Mode-2 segments: `grid.transform(tracks.exact_channels(r, t)) - X_ref`. Mode 0: zero.

- [ ] **Step 1: Write the failing tests.** Fixture: `ChirpTracks`, data of 6 d at 10 s, `nperseg = 2160` (6 h), Hann window, band 1e-4 to 3e-2 Hz, `t_end` at 5.3 d (so tail and exact segments exist), `tail = 43200`, `n_side = 60`. Truth: `grid.transform` of the exact series of the proposal minus that of the reference, on every segment. `rel(seg)` = norm of (delta - truth) over norm of truth on the segments `seg`.

```python
def test_reference_gives_exactly_zero(self):
    self.assertEqual(np.abs(self.delta(self.ref_offsets)).max(), 0.0)

def test_tables_follow_a_small_change(self):       # df with pi * df * T = 0.15 rad per half segment, da = 1e-3
    self.assertLess(self.rel(self.near, self.tab), 5e-3)

def test_error_scales_as_the_cube_of_the_phase(self):   # ten times smaller df: relative error about 100 times smaller
    self.assertLess(self.rel(self.nearer, self.tab), 3e-4)

def test_exact_segments_are_exact(self):
    self.assertLess(self.rel(self.near, self.exact), 1e-12)

def test_modes(self):                               # segments past the taper + tail are 0; the 12 h before t_hi are 2
    ...

def test_overlapping_grid(self):                    # segment_grid(stub, overlap=4): same two accuracy bounds hold
def test_single_precision_adds_little(self):        # norm(delta32 - delta64) / norm(delta64) < 1e-5
def test_row_that_stops_early_is_not_ok(self):      # proposal with t_hi inside the tables: values.ok False, drift inf
def test_rows_are_independent(self):                # delta of a batch equals the deltas of its rows, bit for bit
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_reftemplate_segment_tables.py -q`. Expected: FAIL, no module `segment_tables`.
- [ ] **Step 3: Implement** `SegmentTables`.
- [ ] **Step 4: Run** the same command. Expected: all pass. Also rerun `tests/test_reftemplate_core.py`.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/reftemplate/segment_tables.py tests/test_reftemplate_segment_tables.py
git commit -m "(feat) reftemplate: segment tables of the reference's phase (backend 1)"
```

---

### Task 3: EMRI adapter

**Files:**
- Create: `src/lisatools/sources/emri/reftemplate.py`
- Modify: `src/lisatools/sources/emri/sparse_tracks.py` (class `EMRITrackSource`, after `eval_tracks`)
- Test: `tests/test_emri_heterodyned_template.py` (FEW)

**Interfaces:**
- Consumes: `HeterodynedTemplate`, `SegmentTables`, `segment_grid`, `NodeTracks`; `EMRISparseSTFTWaveform._track_source(*params, mode_selection=..., **kwargs) -> (source, num, batched)`; `EMRISparseResponse.few_holder`.
- Produces:

```python
# sparse_tracks.py, EMRITrackSource
def eval_envelope(self, t):   # (amp (C, nch, M), residual (C, nch, M), carrier (C, M)); times clipped to each
                              # template's track span, as eval_tracks; each template from the output of its group
component_mkn: np.ndarray     # (C, 3) host: (m, k, n) of every component, in component order

# sources/emri/reftemplate.py
class EMRICarrierTracks:      # CarrierTracks over an EMRITrackSource
    def __init__(self, source, expected_mkn=None): ...
def emri_heterodyned_template(waveform, *, fallback=None, max_drift=0.6, tail=43200.0, n_side=None,
                              precision="single", overlap=1) -> HeterodynedTemplate
```

- `EMRICarrierTracks`: `E = amp` (signed, as complex), `Psi = s * (carrier[:, None, :] + residual)`, `s` per component the sign of the carrier's change between the ends of its track span; `ok[r]`: the row has components and its `(m, k, n)` list equals `expected_mkn` (when given); rows reshaped from the source's flat component axis; `span` the intersection over a row's components; `signal_span` and `exact_channels` (`td_channels`) from the source.
- `emri_heterodyned_template`: `tracks_of(params, nodes, **kw)`: for the reference (`nodes is None`) it reads the reference's mode list with one `few_holder` call (as `Setup.modes_of` in `scripts/emri/het_inner_products_spike.py`) and keeps it; every call then builds `waveform._track_source(*params, mode_selection=<kept list>, **kw)` and wraps it. `fallback` defaults to `waveform`; another generator (the dense `EMRITDIWaveform`) is wrapped so that its template lands on the data grid (`grid.place`). `n_side` defaults to `waveform.n_side`. `ValueError` unless `waveform` is an `EMRISparseSTFTWaveform`.

- [ ] **Step 1: Write the failing tests.** Fixture as `tests/test_emri_sparse_stft_waveform.py` (6 d at 10 s, 6 h segments, `PAR`, `KW = dict(mode_selection_threshold=1e-2)`, skip without FEW, release in `tearDownClass`), ONE waveform: `EMRISparseSTFTWaveform(..., cubic_tol=-1.0, fallback_via_polarizations=True)` (every segment from the exact series, so the truth has no chirp-model error). `near`: `p0 + 1e-6`, `Phi_phi0 + 1e-3`, `dist * 1.001`. `far`: `m1 * 1.01`.

```python
def test_reference_reproduces_the_fallback(self):
    self.het.set_reference(*PAR, **KW)
    np.testing.assert_array_equal(self.het(*PAR, **KW)[0], self.h0)

def test_near_proposal(self):          # own: the waveform's template of `near` with the reference's mode list
    out = self.het(*near, **KW)[0]
    self.assertTrue(self.het.last_heterodyned[0])
    self.assertLess(np.linalg.norm(out - own) / np.linalg.norm(own - self.h0), 1e-2)

def test_far_proposal_is_the_fallback(self):
    out = self.het(*far, **KW)[0]
    self.assertFalse(self.het.last_heterodyned[0])
    np.testing.assert_array_equal(out, self.wf(*far, **KW)[0])

def test_batch(self):                  # arrays (near, far): last_heterodyned == [True, False]; rows equal the single calls
def test_single_precision(self):       # a second object with precision="double" on the same waveform:
                                       # norm(out32 - out64) / norm(own - h0) < 1e-4
def test_refused_parameters_raise_as_the_fallback(self):   # parameters the waveform refuses (try e0 = 0.95): the
                                                           # exception type of self.wf(*bad, **KW) is the one het raises
def test_eval_envelope_agrees_with_eval_tracks(self):      # at 50 times inside the track span: amp equal, and
                                                           # cos(carrier[:, None] + residual) == cos(phase of eval_tracks) to 1e-9
```

- [ ] **Step 2: Run** the FEW command on `tests/test_emri_heterodyned_template.py`. Expected: FAIL at the import of `lisatools.sources.emri.reftemplate`.
- [ ] **Step 3: Implement** `eval_envelope`, `component_mkn`, the adapter and the factory.
- [ ] **Step 4: Run** the same command; then `tests/test_emri_sparse_driver.py` and `tests/test_emri_track_evaluation.py` (one process each). Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/sources/emri/reftemplate.py src/lisatools/sources/emri/sparse_tracks.py tests/test_emri_heterodyned_template.py
git commit -m "(feat) emri: templates heterodyned with a reference (adapter over the sparse track source)"
```

---

### Task 4: Marching grid and backend 2, `DenseTracks`

**Files:**
- Create: `src/lisatools/reftemplate/marching.py`, `src/lisatools/reftemplate/dense_tracks.py`
- Test: `tests/test_reftemplate_dense_tracks.py`

**Interfaces:**
- Consumes: `Correction`, `NodeValues`, `ChirpTracks`.
- Produces:

```python
# marching.py (host, NumPy)
ARM_DELAY = 2.5e9 / 299792458.0
def marching_grid(freq, amp, t_lo, t_hi, *, a=1.0, delays=(0.0, ARM_DELAY, 2 * ARM_DELAY, 4 * ARM_DELAY),
                  cap=1.0e4, grow=1.2, f_floor=1e-5, amp_tol=0.02, amp_floor=1e-3, dq_min=0.25) -> np.ndarray
    # freq(t) -> (S, len(t)) [Hz], amp(t) -> (S, len(t)); returns increasing nodes from t_lo to t_hi

# dense_tracks.py
class DenseTracks(Correction):
    def __init__(self, sample_times, node_grid, to_domain, *, lo=0.03, half_width=16, edge_margin=300.0,
                 precision="single", signal_floor=1e-2, xp=np): ...
    # sample_times(tracks0) -> (M,) times where dh is built; node_grid(tracks0) -> (K,) host nodes;
    # to_domain(times (M,), dh (R, nch, M)) -> (R, nch, ...) on the grid of h0
    def delta(self, values, tracks, rows)
```

- `marching_grid` is the rule of `march` in `scripts/mbh/mbh_ratio_grid_spike.py` (Cornish, arXiv:2609.28316, Sec. II.3), with the same defaults: an interval `[q0, q0 + dq]` passes when, for every carrier and every delay, `|f1 - f0| / fs <= 0.05 a`, `dfm / fs <= 0.02 a`, `(pi / 2) dfm dq <= 0.25 a` (`fs = max(|f0|, |fm|, |f1|, f_floor)`, `dfm = |fm - (f0 + f1) / 2|`), and `|A_m - (A_0 + A_1) / 2| <= amp_tol a max(A_0, A_m, A_1, amp_floor * max_t A)`; a passing step may grow by `grow`, a failing one is bisected (40 halvings) down to `dq_min`, steps are capped at `cap * a`. `max_t A` is taken over `linspace(t_lo, t_hi, 2049)`.
- `DenseTracks._prepare`: nodes from `node_grid`; `E0(t)` and `exp(i Psi0(t))` of the reference at the samples (`complex64` for `"single"`, zero outside the reference's span); `_need = (t_lo + edge_margin, t_hi - edge_margin)`, `_limit = (t_lo - edge_margin, t_hi + edge_margin)`; `_pairs`: consecutive nodes.
- `_anchor` (needs `E0` at the nodes): per (component, channel) the usable nodes are those with `|E0| > lo *` its local maximum, the local maximum taken over `+- half_width` of the reference's `native_nodes` (of the node grid itself without them) and interpolated linearly to the nodes; per distinct mask, the linear operator "node values -> cubic coefficients" from `scipy.interpolate.CubicSpline(nodes[mask], eye).c` and the interval index and offset of every sample (times clipped to the first and last usable node; offsets in `float32` for `"single"`). Fewer than 4 usable nodes: the difference form for that (component, channel).
- `delta`: `rho - 1 = dz / E0` at the usable nodes (double, then cast); coefficients by the operator; `dh += Re[(rho - 1)(t) E0(t) exp(i Psi0(t))]`; difference form: `Re[spline(dz)(t) exp(i Psi0(t))]`; then `to_domain`.

- [ ] **Step 1: Write the failing tests.** Fixture: `ChirpTracks` with a fourth component whose amplitude is zero (`amp=(1.0, 0.6, 0.3, 0.0)`), 2 d at 5 s; `node_grid`: `marching_grid` on the tracks' analytic frequency and `|E|`; `to_domain`: identity (the time series). Truth: exact series of the proposal minus the reference's.

```python
def test_marching_grid_bounds(self):          # linear chirp 1e-3 Hz -> 2e-3 Hz over 2 d, constant amplitude
    g = marching_grid(freq, amp, 0.0, T)
    self.assertEqual((g[0], g[-1]), (0.0, T)); self.assertTrue((np.diff(g) > 0).all())
    self.assertLessEqual(np.diff(g).max(), 1.0e4)
    f = freq(g)[0]; self.assertLessEqual((np.abs(np.diff(f)) / np.maximum(f[1:], f[:-1])).max(), 0.05 * 1.0001)

def test_marching_grid_loosens_with_a(self):  # fewer nodes with a=4 than with a=1
def test_marching_grid_resolves_an_onset(self):   # amplitude ramping from 0 over 3000 s: at least 8 nodes inside the ramp,
                                                  # and fewer than 200 nodes in total (the floor ends the bisection)
def test_reference_gives_exactly_zero(self):
def test_ratio_follows_a_small_change(self):  # da = 1e-3, df giving 0.1 rad between nodes at most: rel error < 1e-3
def test_zero_component_is_harmless(self):    # output finite; the zero component adds nothing
def test_single_precision_adds_little(self):  # norm(d32 - d64) / norm(d64) < 1e-5
def test_span_rule(self):                     # proposal spans shifted by 100 s: ok; by 1000 s: not ok
def test_rows_are_independent(self):
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_reftemplate_dense_tracks.py -q`. Expected: FAIL, no module `marching`.
- [ ] **Step 3: Implement** both modules.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/reftemplate/marching.py src/lisatools/reftemplate/dense_tracks.py tests/test_reftemplate_dense_tracks.py
git commit -m "(feat) reftemplate: marching node grid and dense reference tracks (backend 2)"
```

---

### Task 5: Split the on-the-fly base class

**Files:**
- Modify: `src/lisatools/sources/waveformbase.py` (`TDTDIOnFlyWaveformBase.compute_tdi_channels`, lines 1654-1808)
- Test: `tests/test_mbh_onfly_tracks.py` (phentax)

**Interfaces (produced):**

```python
@dataclass
class OnFlyTracks:
    output: TDTDIOutput        # x (num_sub, N); tdi_amp, tdi_phase (num_sub, nch, N); phase_ref (num_sub, N)
    num_binaries: int
    num_modes: int
    eval_times: Any            # (num_sub, N) detector-frame response nodes, before the STFT zero anchors
    mode_times: Any            # (num_sub, n) detector-frame times of the mode samples (input times + delay)
    mode_amplitudes: Any       # (num_sub, n) processed mode amplitudes at mode_times
    inside: Any = None         # (num_sub, N) bool, only with evaluation_times: the node is inside the sub-source's span

def build_tdi_tracks(self, *args, inclination=None, psi=None, ra=None, dec=None, merger_time=None,
                     evaluation_times=None, fill_splines=True, **kwargs) -> OnFlyTracks
def evaluate_tdi_tracks(self, tracks: OnFlyTracks) -> Tuple[NDArrayLike, NDArrayLike]   # (dense_times, tdi_channels)
```

- `build_tdi_tracks` is steps 1 to 4 and 5.5 of today's `compute_tdi_channels`, moved without change; `evaluate_tdi_tracks` is steps 5 and 6; `compute_tdi_channels` becomes `return self.evaluate_tdi_tracks(self.build_tdi_tracks(...))` and returns bit-identical arrays.
- `evaluation_times` `(K,)`: the response runs at these detector-frame times for every sub-source, clipped to `[mode_times[:, 0], mode_times[:, -1]]`; `inside` marks the unclipped ones; `get_evaluation_times` is not called and no zero anchors are added. `fill_splines=False` skips the output's splines.

- [ ] **Step 1: Capture the current output.** Before any edit, run a script (`/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/onfly_before.py`) that builds the fixture below and saves `compute_tdi_channels(*THETA)` to `onfly_before.npz` in that folder.
- [ ] **Step 2: Write the failing tests.** Fixture: `_phentax_onfly()` of `tests/test_tdionfly_wrapper_conditioning.py` (30 d at 5 s, coarse grained), one source `THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * 86400.0)`; skip without phentax.

```python
def test_split_reproduces_compute_tdi_channels(self):
    t, x = self.wf.evaluate_tdi_tracks(self.wf.build_tdi_tracks(*THETA))
    t2, x2 = self.wf.compute_tdi_channels(*THETA)
    np.testing.assert_array_equal(x, x2); np.testing.assert_array_equal(t, t2)

def test_tracks_fields(self):                 # num_binaries 1, num_modes 8; shapes; mode_times increasing

def test_nodes_given_by_the_caller(self):     # nodes = every 40th of tracks.eval_times[0]
    sub = self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes, fill_splines=False)
    c = lambda o: o.tdi_amp * np.exp(-1j * o.tdi_phase)
    np.testing.assert_allclose(c(sub.output), c(full.output)[..., ::40], rtol=1e-9, atol=1e-30)
    np.testing.assert_allclose(sub.output.phase_ref, full.output.phase_ref[..., ::40], rtol=0, atol=1e-6)
    self.assertTrue(sub.inside.all())

def test_nodes_outside_the_span_are_flagged(self):   # nodes extended by 5000 s at both ends: inside False there, values finite
```

- [ ] **Step 3: Run** the phentax command on `tests/test_mbh_onfly_tracks.py`. Expected: FAIL, no `build_tdi_tracks`.
- [ ] **Step 4: Implement** the split.
- [ ] **Step 5: Run** the same command, then compare against `onfly_before.npz` with `np.array_equal` (a three-line script), then `tests/test_tdionfly_wrapper_conditioning.py` and `tests/test_tdionfly_td_envelope.py`. Expected: all pass, arrays identical.
- [ ] **Step 6: Commit**

```bash
git add src/lisatools/sources/waveformbase.py tests/test_mbh_onfly_tracks.py
git commit -m "(refactor) tdi on the fly: tracks reachable without the dense evaluation; nodes given by the caller"
```

---

### Task 6: MBHB adapter

**Files:**
- Create: `src/lisatools/sources/bbh/reftemplate.py`
- Test: `tests/test_mbh_heterodyned_template.py` (phentax)

**Interfaces:**
- Consumes: `build_tdi_tracks`, `OnFlyTracks` (Task 5); `DenseTracks`, `marching_grid` (Task 4); `HeterodynedTemplate`, `NodeTracks`, `segment_grid` (Task 1).
- Produces:

```python
class MBHCarrierTracks:       # CarrierTracks over an OnFlyTracks with splines (the reference; any time)
    def __init__(self, tracks: OnFlyTracks): ...       # the array module is read from the tracks
    native_nodes: np.ndarray                      # (N,) host: eval_times of mode 0
    def frequency(self, t) -> np.ndarray          # (C, len(t)) [Hz], host, from scipy splines of phase_ref
    def amplitude(self, t) -> np.ndarray          # (C, len(t)), host, from scipy splines of |mode_amplitudes|
def mbh_heterodyned_template(waveform, *, fallback=None, max_drift=0.6, a=2.0, lo=0.03, edge_margin=300.0,
                             precision="single") -> HeterodynedTemplate
```

- Convention: the kernel's channel is `Re[c exp(-i phi)]`, `c = tdi_amp exp(-i tdi_phase)`, `phi = phase_ref`. Per sub-source, when `phi` increases over its nodes: `E = conj(c)`, `Psi = phi`; otherwise `E = c`, `Psi = -phi`. `carrier` returns `(R, C, 1, M)`. The reference's envelope is zero outside its span (the anchored splines, `error_out_of_bounds=False`).
- Proposals: `build_tdi_tracks(*params, evaluation_times=nodes, fill_splines=False)` wrapped in a `NodeTracks`, the envelope zeroed where `inside` is false; `span` from `mode_times`.
- The factory: `sample_times = waveform.get_dense_times(tracks.eval_times)[0]` of the reference; `node_grid = marching_grid(frequency, amplitude, *span, a=a)`; `to_domain`: `waveform.build_common_grid` and `waveform.transform_to_domain`, then `grid.place`; the fallback (default `waveform`; the dense `PhenomTHMTDIWaveform` is the other option) wrapped with `grid.place`, so every template is `(B, nch, NT, NF)` on the data grid with `start_times = data_t0`. `ValueError` for a waveform that is not STFT.

- [ ] **Step 1: Write the failing tests.** Fixture: the on-the-fly waveform of Task 5 with `stft_dt = 86400.0`, `freq_min = 1e-5`, `freq_max = 0.1`; `THETA` as Task 5. `near`: `m1 * (1 + 1e-6)`, `phi + 1e-3`, `dist * 1.001`. `far`: `m1 * 1.01`. `late`: `t_merge + 2000.0`.

```python
def test_reference_reproduces_the_fallback(self):     # array_equal with grid.place of the waveform's template
def test_near_proposal(self):                         # last_heterodyned; norm(out - own) / norm(own - h0) < 1e-2
def test_far_proposal_is_the_fallback(self):          # array_equal
def test_late_merger_falls_back(self):                # by the span rule or by the drift: last_heterodyned False, array_equal
def test_proposal_runs_the_response_on_the_nodes(self):   # spy on build_tdi_tracks: evaluation_times has the
                                                          # correction's node count, and fewer than 400 nodes
def test_single_precision(self):                      # norm(out32 - out64) / norm(own - h0) < 1e-4
```

- [ ] **Step 2: Run** the phentax command on `tests/test_mbh_heterodyned_template.py`. Expected: FAIL at the import.
- [ ] **Step 3: Implement** the adapter and the factory.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/sources/bbh/reftemplate.py tests/test_mbh_heterodyned_template.py
git commit -m "(feat) mbh: templates heterodyned with a reference (adapter over the TDI-on-the-fly tracks)"
```

---

### Task 7b: A source's on-the-fly template does not depend on its batch companions

Added on 2026-12-04, after Task 6 found the dependence. Requirement, in the user's words: "the result for an
individual system should be identical either run alone or inside a batch". This task comes BEFORE Task 7.

**Files:**
- Modify: `src/lisatools/sources/waveformbase.py` (`TDTDIOnFlyWaveformBase`: `pad`, `get_tdi_buffers`,
  `build_tdi_tracks`, `evaluate_tdi_tracks`), and, only if the cause is there,
  `src/lisatools/sources/bbh/waveform.py` (`PhenomTHMWaveformBase.trim_and_shift_times`, the onset ramp,
  `_extend_phase_into_padding`, `PhenomTHMTDIOnFlyWaveform.get_amp_phase`)
- Test: `tests/test_mbh_onfly_tracks.py` (new class `BatchIndependenceTest`)

**What was observed (Task 6, fixture below):** in the batch `(NEAR, FAR)` the TDI envelope of row NEAR changes
by order one over the first ~1800 s of its signal compared with NEAR computed alone (its heterodyne drift goes
from 0.003 to 0.89 rad). Suspected, not proven: `get_tdi_buffers` takes the batch-minimum first interval for the
padding, and the shorter row of a batch is left-padded with nodes 5 s apart, which changes the splines of its
amplitude and phase at the onset. phentax's own batched output differs from a single call only at rounding level
(amplitudes 8e-17 relative, phases 9e-13 rad).

**Fixture:** `PhenomTHMTDIOnFlyWaveform` as in `tests/test_mbh_heterodyned_template.py` (30 d at 5 s,
`start_freq=2e-4`, coarse-grained phentax, `T0 = 97729089.327664`), once without `stft_dt` and once with
`stft_dt=86400.0`. Sources: `NEAR` (`THETA` with `m1 * (1 + 1e-6)`), `FAR` (`m1 * 1.01`: its signal starts
2.4 h later), `LATE` (`t_merge + 2000 s`), `LIGHT` (`m1 = 3e5, m2 = 1.5e5`: a much longer signal).

- [ ] **Step 1: Measure and locate.** A scratch script (outside the worktree) that, for the batches
  `(NEAR, FAR)`, `(FAR, NEAR)`, `(NEAR, LATE)`, `(NEAR, LIGHT)`, compares every row with its single call at each
  stage: phentax's output per row (times, mask, amplitude, phase), `get_amp_phase` (after trimming, ramp, phase
  extension), the padded input, the evaluation times, the kernel's node values (complex envelope and carrier),
  the dense channels on the common samples, the STFT template. Report per stage the largest relative difference
  and where along the signal it sits, and the template-level numbers `norm(row - single) / norm(single)` and,
  with the noise shape of `scripts/mbh/mbh_onfly_vs_pyresponse_repro.py` (`lisa_psd_x`), `sqrt(<d|d>)`.
- [ ] **Step 2: Write the failing test** `BatchIndependenceTest`:

```python
def test_a_row_equals_its_single_call(self):      # subTest over the four batches and both waveforms (FD, STFT)
    # tracks: complex envelope c = tdi_amp * exp(-1j * tdi_phase) and phase_ref at the row's own nodes
    # channels: compute_tdi_channels of the batch row against the single call, on the samples they share
    #           (the single call's samples must all be present in the batch row, and the batch row must be
    #           zero on its other samples)
    # bound: 1e-9 of the row's peak for the channels and the envelope, 1e-9 rad for phase_ref
    #        (phentax's batch rounding is 8e-17 / 9e-13; do not loosen: report instead)

def test_the_template_of_a_row_equals_its_single_call(self):   # STFT waveform, the waveform's __call__
    # the batch row placed on the data grid (start_times) equals the single call placed on the data grid,
    # to 1e-9 of the largest pixel
```

- [ ] **Step 3: Run** the phentax command on `tests/test_mbh_onfly_tracks.py`. Expected: the new class fails on
  the batches with rows of different length.
- [ ] **Step 4: Fix it.** Rule: every quantity that shapes a row's result is computed from that row alone
  (its own first / last interval, its own valid samples), never from a minimum, maximum or length taken over
  the batch; batch padding entries of a row must not enter that row's splines or evaluation nodes in a way that
  changes its result. The single-source result must stay what it is today: `compute_tdi_channels` of a single
  source bit-identical to `/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/onfly_before.npz` (FD and STFT,
  the script `onfly_before.py check` in that folder) and to a snapshot of the Task 6 fixture you take before
  editing. If no fix can keep the single-source result unchanged, implement the per-row rule anyway, measure
  how much the single-source result moves (`norm(new - old) / norm(old)` and `sqrt(<d|d>)`), and report
  DONE_WITH_CONCERNS with those numbers.
- [ ] **Step 5: Run** `tests/test_mbh_onfly_tracks.py`, `tests/test_tdionfly_wrapper_conditioning.py`,
  `tests/test_tdionfly_td_envelope.py`, `tests/test_mbh_heterodyned_template.py` (one process each), and the
  bit-identity checks of Step 4. Expected: all pass.
- [ ] **Step 6: Report** the Step 1 table before and after the fix, and list the files for the commit:

```bash
git add src/lisatools/sources/waveformbase.py src/lisatools/sources/bbh/waveform.py tests/test_mbh_onfly_tracks.py
git commit -m "(fix) tdi on the fly: a source's template does not depend on its batch companions"
```

---

### Task 7: Node grid of the on-the-fly MBH template (hardening of the fallback)

**Files:**
- Modify: `src/lisatools/sources/waveformbase.py` (`TDTDIOnFlyWaveformBase.__init__`, `wrapper_kwargs`, `get_evaluation_times`, its call in `build_tdi_tracks`), `src/lisatools/reftemplate/marching.py`, `src/lisatools/utils/utility.py` (new home of `pad_grid`), `src/lisatools/sources/emri/sparse_tracks.py` (imports `pad_grid` from there)
- Test: `tests/test_mbh_onfly_tracks.py` (add a class)

**Interfaces (produced):**

```python
TDTDIOnFlyWaveformBase.__init__(..., node_grid=None)      # None: the input grid, as today
def get_evaluation_times(self, input_times, input_amplitudes=None, input_phases=None)
# node_grid(times (n,), frequencies (S, n), amplitudes (S, n)) -> (K,) increasing host times inside [times[0], times[-1]]
def marching_node_grid(a=1.0, **marching_kwargs)          # marching.py: such a callable, on scipy splines of its inputs
def pad_grid(g, N)                                        # utils/utility.py, moved unchanged
```

- With a `node_grid`: per binary, on the host, `frequencies = |gradient(phase, times)| / (2 pi)` and `|amplitude|` of its modes; the binaries' grids are grown to one length with `pad_grid` and repeated over the modes.

- [ ] **Step 1: Write the failing tests.**

```python
def test_default_grid_is_unchanged(self):          # node_grid=None: compute_tdi_channels equals Task 5's fixture output
def test_marching_grid_template(self):             # node_grid=marching_node_grid(a=1.0)
    self.assertLess(num_nodes, 600)                # phentax's grid has about 5000
    self.assertLess(mismatch(x_march, x_default), 1e-6)     # white-noise mismatch of the summed channels
def test_batch_of_two_shares_a_length(self):       # two sources: output finite, each equal to its single call to 1e-9
```

- [ ] **Step 2: Run** the phentax command on `tests/test_mbh_onfly_tracks.py`. Expected: the new class fails (`node_grid` unknown).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command, then `tests/test_emri_sparse_response.py` with the FEW command (`pad_grid` moved). Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/lisatools/sources/waveformbase.py src/lisatools/reftemplate/marching.py src/lisatools/utils/utility.py src/lisatools/sources/emri/sparse_tracks.py tests/test_mbh_onfly_tracks.py
git commit -m "(feat) tdi on the fly: pluggable response node grid (marching grid)"
```

---

### Task 8: Validation harness

**Files:**
- Create: `scripts/validation/heterodyned_templates.py`; outputs in `scripts/validation/heterodyned_out/`

**Interfaces:**
- Consumes: both factories; the dense classes `EMRITDIWaveform`, `PhenomTHMTDIWaveform`; presets of `scripts/emri/compare_sparse_stft_vs_dense.py` (`PRESETS`, `PARAM_NAMES`, `PARAM_DEFAULTS`, `noise_weights`) and the MBHB setting of `scripts/mbh/mbh_ratio_grid_spike.py` (`rep.BASE_PHENTAX`, `rep.lisa_psd_x`).
- Produces: `python scripts/validation/heterodyned_templates.py --source {emri,mbh} [--preset NAME] [--fallback {sparse,exact,dense}] [--scales 1 10 100] [--num-random 3] [--precision {single,double,both}] [--mojito PATH --index I] [--out DIR]`, one text table per run.

- Per source: (a) noise-weighted mismatch of the fallback and of the heterodyned template (at the reference) against the current dense template, and against the mojito signal when `--mojito` is given; (b) proposals at the scales given, one step being `<dh|dh> = 1`, along every sampled parameter and `--num-random` random directions: `sqrt(<delta|delta>)` of the heterodyned template against the fallback's own template of the proposal, the drift, and the share served by each path; (c) with `--precision both`, what single adds; (d) wall time of the reference set-up, of a heterodyned call and of a fallback call (labelled CPU).
- EMRI fallbacks: `sparse` (the default sparse template), `exact` (the same class with `cubic_tol=-1.0`: every segment from the exact series, what the spike measured against), `dense`. One FEW waveform alive at a time: the dense reference is computed first and released.
- `--mojito`: loader copied from `scripts/validation/gf_signal_gen_vs_mojito.py`; it cannot be run now (the disk is not mounted) and the script says so in its help.

- [ ] **Step 1: Implement** the script (no unit test: it is the measurement tool; keep it under 400 lines, functions per metric).
- [ ] **Step 2: Run, one process at a time, and save the tables:** EMRI `--preset nonplunging --fallback exact`, EMRI `--preset plunging --fallback exact`, EMRI `--preset plunging --fallback sparse`, MBHB default; each with `--precision both --scales 1 10`.
- [ ] **Step 3: Compare with the spike numbers** (spec 5.3, 5.4): EMRI 8 d: 6e-5 / 6e-4; EMRI 36 d plunging: 1e-3 / 5e-3; MBHB `a = 2`: 3e-4 / 3e-3; single adds less than 1e-4. Within a factor 2: accepted. Otherwise: stop and report the table.
- [ ] **Step 4: Commit**

```bash
git add scripts/validation/heterodyned_templates.py
git add -f scripts/validation/heterodyned_out
git commit -m "(validation) heterodyned templates against the fallback and the dense template, synthetic sources"
```

---

### Task 9: Exports, user guide, whole-branch review

**Files:**
- Modify: `src/lisatools/reftemplate/__init__.py` (export `SegmentTables`, `DenseTracks`, `marching_grid`, `marching_node_grid`)
- Create: `docs/reftemplate/guide.md`, `docs/reftemplate/porting.md`

- [ ] **Step 1: Write the guide** (at most 120 lines): what the object does in three sentences; a ten-line example for an EMRI and one for an MBHB (`het = emri_heterodyned_template(wf)`, `het.set_reference(*theta, **kw)`, `het(*proposal, **kw)`, `het.last_heterodyned`); choosing the fallback; the validity rule and its two knobs (`max_drift`, tail or `edge_margin`); precision; what is not measured (GPU, share of proposals inside the rule); how to add a source (the protocol and one factory).
- [ ] **Step 1b: Write the porting inventory** `docs/reftemplate/porting.md` (user, 2026-12-04: "fold in the final
  output which pieces of code would have to be moved from array library to c++/cuda/jax for production runs, so
  that we don't lose track of them"). One table row per piece of array-library (NumPy / CuPy / SciPy) code added
  in this work: file and function; when it runs (per reference, per proposal, per batch row); what it does and
  what makes it slow or host-bound today (Python loops, host round trips, SciPy, ragged batches); the native
  target under the repository's backend hierarchy (CUDA kernel with its CPU mirror; the JAX counterpart) and the
  existing kernel it resembles; a priority. Include the existing native pieces the new code relies on, and the
  code paths that exist but were never run on a GPU or with JAX. Seed list: the ledger entry "PORTING INVENTORY".
- [ ] **Step 2: Run every test file of this plan**, one process each, with its command. Expected: all pass.
- [ ] **Step 3: Whole-branch review** of `d5211612..HEAD` against the spec and this plan (a fresh reviewer): correctness, the Review Focus list, source-agnostic core, no contiguity assumption, docstrings.
- [ ] **Step 4: Apply the review's fixes, rerun the affected test files, commit**

```bash
git add src/lisatools/reftemplate/__init__.py docs/reftemplate/guide.md
git commit -m "(docs) reftemplate: user guide and exports"
```
