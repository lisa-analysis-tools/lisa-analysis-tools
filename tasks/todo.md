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

## Mojito correction parity

- [x] Gate backend residuals in individual pixels and in the Run 2 weighted norm.
- [x] Check the mixed step moves toward its own independent fallback proposal.
- [x] Demonstrate acceptance of small perturbations and rejection of zero and reversed corrections.
- [x] Flush comparison and failure records before exiting.
- [x] Run the real fixtures in the assigned slot and retain failed attempts.
- [x] Repeat EMRI source 0 after the JAX reference identity fix.
- [x] Measure full native knots at the identical shifted S4 source 18 proposal.
- [x] Complete direct reference sensitivity for the two worst catalogue sources.
- [x] Compare actual Fresnel pixels, sampled midpoint chirps, sampled fitted harmonics and production dense pixels on sources 3 and 6.
- [x] Measure sampled signed linear-amplitude errors against the fitted-amplitude oracle and production dense.

Nine synthetic checks passed, including independent weighted and maximum-pixel failures.
Each injected zero or sign reversal failed both parity gates even though its absolute
error was below 0.1.
The initial EMRI run passed all numerical gates and failed JAX reference identity.
The S4 source 18 run passed both gates and all repeat and reference identity checks.
Its deliberately shifted mixed proposal differed from full fallback by 0.364 in the Run 2 norm.
The EMRI CPU FFT fix passed all six singleton repeats and three reference identities.
All five additional JAX reference calls after the mixed proposal matched the pinned fallback byte-for-byte.
All three final fixtures passed on the same rebuilt CPU binary. The complete setup of the two
MBHB runs matched except for knot selection. Retaining all 834 knots lowered the error from
0.364182 at 627 knots to 0.00216638 on array, native and JAX.

## Direct EMRI acceptance on the exact-support CPU build

- [x] Require the source 0 and 5 reference routes and compare both implementations' reordered rows to their own singletons.
- [x] Verify the GPU commands, CUDA discovery, precision descriptions and guard readbacks against their entry points.
- [x] Verify and archive both locked physical fixtures on the same binary.

The source 0 reference used 36 track days. Source 5 used 32 track days and four
exact days. The two mixed proposals on source 5 had three and zero exact days.
For each source all six native and six JAX reordered rows matched their own
singletons in pixels, labels and segment classifications. The largest cross-backend
weighted differences were 6.85e-12 and 1.56e-11. The parent’s completed source 5 run
matched the driver and binary hashes from source 0, so its record was reused.
