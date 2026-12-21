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

## 2026-12-18 · Recursive TDI delays on l2d-dev

For every signed term, walk links_for_delay in the given order, evaluating each
light travel time at the time reached by the previous link. Preserve the empty
chain, the base-link geometry, and the public API. The CPU and CUDA kernels
share the same native logic. Mirror it in the JAX projection.

- [x] Isolate codex/recursive-tdi at 68b9d05c and inspect the four paths.
- [x] Build a private CPU backend and check the existing response tests.
- [x] Demonstrate failing tests for flexing arms, reversed order and stock XYZ.
- [x] Update direct, spline and cached native paths plus JAX and document order.
- [x] Rebuild and compare with independent nested timing and projection references.
- [x] Check the wider response suite, available backends and the final diff.

### Review

Built the CPU module with CMake in a separate build directory. Used a temporary
jaxlib 0.8.3 wheel from the local cache and disabled unrelated pytest plugin
autoload. The existing installation and original checkout are unchanged.

- The original code failed all seven initial comparisons, including a pair of
  reversed chains on the same link. The final tests exercise both generations
  and that commutator on the direct, spline and JAX paths.
- On the 13 mHz unit-amplitude ESA example, the largest absolute XYZ error
  against the independent reference was 3.12e-13 or less. CPU and JAX squared
  norms agreed within 5.6e-15 relative for both generations.
- A separate native check with a linear light-time cache and seven delays
  reduced the complex response error from 1.64e-5 to zero at double precision.
  A direct link ramp also verified chain lengths 0, 1, 2 and 7.
- pytest on test_tdi_delays, test_batched_response, test_quintic_response,
  test_response_alignment, test_response_lagrange_prefactor, test_orbits and
  test_orbit_kinematics passed 34 tests and 9 subtests. All 17 skips required
  CUDA, unavailable on this host. The diff passed git diff --check.
- Rebuild any downstream extension that compiles its own copy of the native
  on-the-fly source before using these changes there.

## Doppler weights on codex/recursive-tdi

Keep this patch based on cc897fb5. For frequency data a delay maps y(t) to
(1 - dL/dt) y(t - L(t)), with L in seconds. Accumulate that product at
successive reception times. Leave empty chains and the base projection alone.

- [x] Check the branch's direct, on-the-fly, cached, JAX and frequency-domain consumers.
- [x] Add failing independent flexing-arm tests including a slope change inside a chain.
- [x] Reuse the two linear samples or cubic coefficients for both time and slope in one lookup.
- [x] Mirror weighting on this branch's JAX path and use midpoint rates for DFFR delay phasors.
- [x] Rebuild and verify CPU, JAX, cached and midpoint outputs, check source 19 and record limitations.

### Review

The unweighted code failed the independent XYZ checks on both generations and
the changing-slope link test. The CMake CPU build passed 43 focused tests and
21 subtests. All 18 skips required CUDA, which is unavailable here. The JAX
wrapper now reads separate spacecraft and light-time grids in native order.
CPU and JAX tone squared norms differed by at most 5.4e-15 relative. Separate
native checks of the cubic seven-link chain and the first-order DFFR derivative
gave absolute errors below 5e-15 and 1.3e-14 respectively.

The six saved source 19 projections at a 30 microhertz start reproduced the
optimized prototype exactly. Against Mojito, the full XYZ one-day STFT gave
3.43202e-9 mismatch and 0.2872474 residual SNR. This checks the direct delay
stage using existing projected links. The feature-only dense EMRI and JAX
direct frontends were not brought into this branch.
