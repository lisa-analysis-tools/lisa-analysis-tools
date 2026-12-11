# Task: generalize `to_lisa_frame` / `from_lisa_frame` to batched sources

Crash: `np.dot((1,3),(1,3)) not aligned` at `sources/utils.py:862` from
`mbh_catalogue_to_sampling_basis`. Root cause: the HEAD version was scalar-only
(`get_pos(float, ...)` squeezes to `(3,)`, so `np.dot(vec3, vec3)` was a plain
inner product). The batching change routes inputs through `np.atleast_1d`, so
every vector becomes `(N,3)` and `np.dot` turns into a matrix multiply.
Latent batch bugs beyond the crash (correct only coincidentally at N=1):
- axis-less `np.linalg.norm` on `(N,3)` normalizations (also in
  `_get_orbital_quantities`),
- `(N,) * (N,3)` broadcasts: `p = cp*u + sp*v`, and
  `k = -cb*cl*x_lisa - ...` in `from_lisa_frame`.

## Plan
- [ ] Add tiny helpers next to `_get_orbital_quantities`: `_dot(a,b)` =
      row-wise dot over last axis; `_unit(v)` = axis-aware normalization.
- [ ] `_get_orbital_quantities`: norms -> `axis=-1, keepdims=True`.
- [ ] `to_lisa_frame`: `k = np.stack([...], axis=-1)`; all `np.dot` -> `_dot`;
      `_unit` for u/u_lisa; `cp[..., None]`/`sp[..., None]` in p.
- [ ] `from_lisa_frame`: `(cb*cl)[..., None] * x_lisa` etc.; all `np.dot` ->
      `_dot`; `_unit`; `cp[..., None]`.
- [ ] Verify (scratchpad script):
      - scalar path == HEAD implementation (loaded from `git show HEAD:`),
      - batched (N=8) == HEAD looped source-by-source,
      - round trip `from(to(x)) ~= x` for scalar + batch.

## Review
(to fill after verification)

## Team 3 bounded STFT executor

- [x] Tile spline evaluation inside full-cadence and decimated cells, including oversized
      families. Tile FFT buffers and first-round reference storage. Forward the budget from MBH.
- [x] Check singleton and reordered CPU batches, actual evaluation and FFT shapes, retries,
      reference storage and the pre-change executor. Prepare strict CuPy checks for the box.

### Review

The bounded test file passed 13 CPU cases at 404 MB peak RSS. Two native CUDA cases require
CuPy on the box. Six selected executor regressions and the hand-counted statistics test passed
in separate processes. The measured allocation and the single-transform, reference, planner
and output memory terms are in `docs/direct_stft/porting.md`.

## Bounded production-clock direct MBHB STFT

- [x] Bring the scoped e0371f04 physical replay and its required clock/mode hooks into this branch.
- [x] Carry row-specific corrected samples through cached direct and dense transforms, sharing samples across overlapping windows.
- [x] Check overlap, support edges, mixed and reordered singletons, and sources 3 and 19 against independent dense bounded waveforms under the serial lock.
- [x] Record measurements, scope and local revisions.

### Review

31 focused CPU tests passed. The two 47-day physical controls and their measured residuals are archived in `docs/direct_stft/bounded-response.md`.

## Portable bounded receiver on direct

- [x] Carry Ohm's tested f85ebfb8 receiver, required stream and owner hooks by exact source.
- [x] Keep bounded samples/FFTs on the owner and test shared detector samples in overlapping windows.
- [x] Exercise the CPU portable path, provide a strict physical CUDA driver with provenance, and document the box commands and limits.

### Review

The three portable receiver tests and eight direct CPU tests passed. The full source 3 JAX receiver/native-family run matched its cached public outputs and reordered fields. Both 47-day CPU controls and the CUDA box commands are in `docs/direct_stft/bounded-response.md`. This host has no GPU.
