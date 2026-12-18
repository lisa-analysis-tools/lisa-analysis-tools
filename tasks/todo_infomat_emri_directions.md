# Information matrix along chosen directions: EMRI test

Asked 2026-12-18: implement the linear-directions information matrix for `gf_dev/infomat/dev_infomat_emri.py`,
without a basis picked for this one EMRI.

## Plan

- [x] `gf_dev/infomat/infomat_directions.py`: `x = point + D u`, derivatives along `u`, covariance mapped back.
      Directions scaled to unit waveform distance, so the derivative steps need no per-parameter tuning.
- [x] `refine`: directions found by the matrix itself (principal axes of the previous pass), no source input.
- [x] `emri_measured_coordinates`: the physically chosen directions, with epochs taken from the source's own
      plunge time (0.5 and 0.93 of it) instead of fixed 0.9 and 1.7 yr.
- [x] `gf_dev/infomat/dev_infomat_emri_directions.py`: runner that imports the set-up of `dev_infomat_emri.py`
      (the user's file is in the main checkout and is not edited from here).
- [x] `gf_dev/infomat/check_infomat_directions.py`: CPU check.
- [ ] Run on a card (the user's step; nothing here ran on a GPU).

## Review

Checked on CPU only, against the lisatools of the main checkout (the one the venv imports):

- Toy with a known covariance (smallest eigenvalue 1.3e-7, phase error 1e-4 rad per waveform, SNR 50): the plain
  axes give variances wrong by a factor 0.095 to 12.7; refined, pass 2 gives 0.983 to 1.013, pass 3 0.998 to 1.002.
- Rehearsal of `run_emri_test` with the real prior, transforms, chain and trajectory code and a stand-in waveform
  whose true covariance is the chain's (third part of the check script): with a 1e-4 rad phase error the plain
  axes give 0.044, the refined matrix 1.000 after three passes; measured-quantities directions 1.000 after one.
- Chain of source 7: smallest eigenvalue 2.99e-7 along the plain axes, 8.69e-3 along the measured-quantities
  directions. First half of the chain against the second: variance ratios 0.837 to 1.132 (the resolution of any
  comparison with this chain).

- The runner logs, besides the comparison with the chain, each pass against the previous one and the two routes
  against each other. In the rehearsal the two routes agree to 1.0000 to 1.0000.

Not checked: any real EMRI waveform; the runner's main block (it only compiles, its calls were rehearsed through
`run_emri_test`); `WAVEFORM_KWARGS` reaching the EMRI waveform (read in `waveformbase.py`, not run). Whether the refined matrix matches the chain is what the card run shows.

## Follow-up 2026-12-18: a figure, and seeding walkers from the matrix

- [x] `gf_dev/infomat/plot_emri_directions.py`: chain, covariances and seed walkers, from the saved results or,
      without them, from the chain's own covariance (best case). CPU only.
- [x] Draw numerics: `np.random.multivariate_normal` on the raw covariance (eigenvalue ratio 2.3e-16), as
      `draw_from_point_value` calls it, gives variance ratios 0.979 to 1.01 over 100000 draws. No change needed.
- [x] Walkers against the chain (chi2 with the chain covariance, 11.3 expected): 11.8 for a Gaussian with the
      chain's covariance at the max-likelihood sample, 1.9e5 for the run's diagonal spread (1e-6 and 1e-3).
- [ ] After the card run: seed with the refined covariance as a 2-D `spread`, or wire the refined directions into
      `InfoMatrixGenerator` so that `spread: "info_matrix"` works for the EMRI. Not started; waits for the run.
