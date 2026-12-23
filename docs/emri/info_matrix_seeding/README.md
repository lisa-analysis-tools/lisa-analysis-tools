# Seeding EMRI walkers from the information matrix

An EMRI block can scatter its starting walkers with the covariance of the information matrix at each source's
starting point, in place of one spread per parameter: `search.spread: info_matrix`, with `refine_passes` in the
block's `info_matrix` section. The matrix comes from `InfoMatrixGenerator`
(`src/lisatools/globalfit/infomatrix.py`), which takes it along directions it finds itself
(`refine_info_matrix`, `src/lisatools/diagnostic.py`); the search interface
(`src/lisatools/globalfit/searches.py`) is its only caller, so all of this acts on the seeding and on nothing
else. The same walkers can be written as sample files, one per source, so that a run seeds every EMRI through a
`samples` search and the file of a source is replaced once a real search of it exists. The numbers behind the
settings are in [`results.md`](results.md).

## Why the matrix along the parameters fails

The information matrix is $M_{ij} = \langle \partial_i h | \partial_j h \rangle$ and the scatter is the inverse of
$M$ plus the prior precision. For an EMRI the parameters are strongly correlated: a weakly measured direction is
a near-cancellation between large derivatives along the parameters, and it comes out right only if the relative
error of those derivatives is well below the square root of the smallest eigenvalue of $M$ scaled to unit
diagonal. On the test source that eigenvalue is 6.5e-6, so the derivatives would have to be good to better than
2.5e-3. Taken along the parameters with steps of unit waveform distance, the matrix gives a `p0` sigma at 0.07 of
the posterior's. (The generator's route without `refine_passes`, with its ladder of steps, was not run on the
real waveform; on the toy of the unit tests it fails in the same way.)

## How it works

1. **Directions.** The matrix is taken in coordinates $u$ along a set of directions, the columns of $D$:
   $x = x_0 + D u$, with $x$ the sampling parameters and $x_0$ the starting point, and
   $M_u = \langle \partial_{u_i} h | \partial_{u_j} h \rangle$. In exact arithmetic every invertible $D$ gives the
   same matrix; $D$ decides how accurate the derivatives have to be. The first pass takes the parameters' own
   axes.
2. **Scaling.** Each direction is scaled so that one unit of $u_i$ moves the waveform by one unit of distance
   ($\langle \partial_{u_i} h | \partial_{u_i} h \rangle = 1$). The step $s$ is the fixed point of
   $s \rightarrow 1/\sqrt{N(s)}$, with $N(s)$ the norm of the two-point derivative at step $s$; it stops when two
   successive steps agree within a factor 2. A step far too long shrinks by about the SNR per iteration; a step
   below the resolution of the waveform grows by 100; a step whose stencil leaves the prior, or at which the
   transform or the waveform fails, is divided by 10. After 12 iterations without an answer the matrix fails.
   No ladder of steps is needed: `steps` and `eps_every` are not used.
3. **Derivatives.** With the scaled directions the derivatives are taken at steps of 1 and 3 units of waveform
   distance, with the five-point stencil (`more_accurate`). The matrix of the last step is kept; the largest
   relative change of a standard deviation between the two steps is reported as the step change.
4. **Passes.** The principal axes of the result, each one standard deviation long, are the directions of the next
   pass. Along them the derivatives no longer cancel. The passes stop when the smallest eigenvalue of $M_u$
   scaled to unit diagonal exceeds 0.1 (the directions are then close to uncorrelated) or when `refine_passes`
   are spent, then with a warning. The directions of a source are kept on the generator and start its next call.
5. **Back to the parameters.** $M_x = D^{-\top} M_u D^{-1}$. The rows of $D$ carry the units of the parameters
   (1e-7 for an eccentricity, 0.1 for a distance), so each row is divided by its length before the inversion and
   the inverse is rescaled after it.
6. **What stays as before.** The covariance is the inverse of $\beta M_x$ plus the prior precision, one per
   temperature; with `distance_cap` each principal axis of the scatter is shortened until one sigma along it
   changes the waveform by at most that $\langle \delta h | \delta h \rangle$; walkers drawn outside the prior are
   redrawn.

## Settings

```yaml
search:
  search_type: catalog            # or point_estimate
  spread: info_matrix
  fallback_spread: [1.0e-06, 1.0e-06, 1.0e-06, 1.0e-06, 1.0e-06, 1.0e-03, 1.0e-03, 1.0e-03, 1.0e-03, 1.0e-03, 1.0e-03, 1.0e-03]
info_matrix:
  refine_passes: 5
  distance_cap: 1.0
  waveform_kwargs: {mode_selection_threshold: 1.0e-05}
```

| key | default | meaning |
| --- | --- | --- |
| `search.spread: info_matrix` | | the scatter of each source is its information-matrix covariance |
| `search.fallback_spread` | none | the numeric spread of a source whose matrix cannot be computed (a point on the edge of the prior, for instance); without it that source stops the run |
| `info_matrix.refine_passes` | 0 | largest number of passes of the refined directions; 0 takes the matrix along the parameters with a ladder of steps |
| `info_matrix.distance_cap` | none | target waveform distance at one sigma of the scatter; 1 is the natural value |
| `info_matrix.waveform_kwargs` | none | keywords added to every waveform call of the matrix and of the cap, not to the likelihood |
| `info_matrix.more_accurate` | true | five-point stencil (three-point without) |

`waveform_kwargs` is there for the mode threshold. With the threshold of the likelihood (1e-3) the set of modes
changes inside the derivative stencils and the matrix depends on the step; at 1e-5 it does not. The likelihood
keeps its own threshold.

## What a run logs

One line per source, from the search interface:

```
Information-matrix covariance of emri source 0: 276.99 s, 3 passes, smallest eigenvalue 0.933, step change 0.00823, condition number 3.832e+07, 0 directions capped, smallest extent 1
```

- `passes`: passes taken in this call (the plain route reports its steps here).
- `smallest eigenvalue`: of $M_u$ scaled to unit diagonal, along the last directions. Above 0.1 they count as
  uncorrelated. Below it the generator also warns that the directions "are still correlated" and that more
  `refine_passes` may help.
- `step change`: nothing warns on a large one. At the likelihood's mode threshold it was 12.7 % on the test source.
- `directions capped`, `smallest extent`: what the distance cap shortened.

With `fallback_spread`, a failure of the matrix is a warning that ends in "Seeding this source with
fallback_spread instead", and that source is seeded with the numbers.

## Sample files

For a run in which some EMRIs come from a real search and the others from their catalogue values, every EMRI is
seeded through a `samples` search and the catalogue ones get a file drawn from the information matrix.

1. **Write the files.** `write_seed_samples(curr, priors, directory, num_samples=5000)` of the search interface
   draws, for a `catalog` or `point_estimate` search, the walkers the cold chain of a run is seeded with (the same
   covariance, cap and redraws as above), takes them to the waveform basis with the forward transform of the
   block and saves one file per source:

   ```python
   from mpi4py import MPI
   from lisatools.globalfit.run import GlobalFit
   from lisatools.globalfit.stock.l2d.io import load_run
   from lisatools.globalfit.stock.l2d.load_settings import build_curr_info

   curr = build_curr_info(load_run("run_config.yaml"))  # search: catalog, spread: info_matrix
   gf = GlobalFit(curr, MPI.COMM_WORLD)
   priors = {}
   for name in gf.engine_info.branch_names:
       priors.update(curr.source_info[name].priors)
   gf.search_interfaces()["emri"].write_seed_samples(curr, priors, "emri_seeds")
   ```

   `build_curr_info` writes into the folders of the configuration it is given and rewrites the prior files it
   names. Give it a copy with `run.output_dir` and `run.submission_dir` moved and `priors.output_file: null` in
   every block, never the saved configuration of a run. `gf_dev/infomat/write_emri_seed_samples.py` makes that
   copy from a run YAML, writes the files and reads the folder back as a run would;
   `gf_dev/infomat/emri_seed_samples.yaml` is such a YAML for the eight EMRIs of the mojito light data.
2. **The files.** `emri_000_source_7.npy`, `emri_001_source_12.npy`, ...: the leaf number first, then the
   catalogue id. Each is a float64 array of shape (rows, 14) with the columns
   `m1, m2, a, p0, e0, xI0, d_L, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, alpha, delta` (`d_L` in Gpc), at the
   block's `time_reference`. The writer logs, per file, how exactly the file comes back to the sampling basis, and
   warns above 1e-2 of the samples' spread (a prior that samples final quantities goes through the trajectory and
   is not exact).
3. **Replace.** The samples of a real search of a source take the place of its file, with the same columns and
   **the same file name**: a `samples` search reads the files of a folder in the order of their names, and that
   order decides the leaf. A file may also hold 12 columns, without `xI0` and `Phi_theta0`; the two kinds can
   share a folder. In a 12-column file the spin is signed (negative for a retrograde orbit); in a 14-column file
   `a` is positive and `xI0` is -1 for that orbit. The angles are angles (`qK`, `delta`), not their cosine or
   sine, and `m1` is the mass, not its logarithm.
4. **Run.** The `samples` search replaces the whole `search` section, and the block's `info_matrix` section
   comes out: the configuration is refused with `spread: info_matrix`, `fallback_spread` or an `info_matrix`
   section next to `search_type: samples`.

   ```yaml
   search:
     search_type: samples
     search_path: /path/to/emri_seeds
   ```

What a `samples` search does with the folder:

- It fits one Gaussian mixture per source and draws the walkers from it. The fit runs on samples scaled to zero
  mean and unit spread per parameter: its regularisation (`reg_covar`, 1e-10) is added to the variances, and on
  raw samples it swamped every parameter with a spread below 1e-5.
- The smallest file sets the number of rows used for every source (the others are subsampled to it), and the fit
  takes the first 5000 of them. A real-search file of a few rows therefore narrows the seeds of every source:
  next to a 64-row file, the walkers of a 5000-row source came out at about 0.7 of its width
  ([`results.md`](results.md)).
- One mixture serves all temperatures: the hot walkers are not drawn wider, unlike with `spread: info_matrix`.
- One file seeds one leaf. A folder with fewer files than the block has leaves keeps the other leaves off,
  with a warning. A block with per-source priors (`proposal_priors`) needs one file per prior, in their order,
  and raises otherwise.

The writer refuses a folder that already holds sample files (it would overwrite a real search put there, or
leave a stale file to be read as a source) and writes nothing when a source was drawn with `fallback_spread`.

## Limits

- Seeding only. The calls of a proposal (`in_proposal_basis`) keep the matrix along the parameters.
- Measured on one source and one noise realisation. Several EMRIs, `point_estimate` searches and temperatures
  other than 1 are covered by unit tests on a toy, not on the real waveform.
- No sampling run has started from these seeds yet.
- Cost: about 5 minutes per source on an A100 (3 passes), once per source.
- A source next to a prior edge or a periodic edge gets a one-sided scatter: walkers outside the prior are
  redrawn, not wrapped.
- The matrix is a Gaussian. Along the extrinsic parameters the posterior of the test source has heavier tails
  than one, and the two disagree there by a factor 0.6 in variance.

## Code

| piece | place |
| --- | --- |
| the matrix along directions, the passes | `info_matrix_along_directions`, `refine_info_matrix`, `_unit_distance_step`, `_principal_directions` in `src/lisatools/diagnostic.py` |
| the generator | `InfoMatrixGenerator` (`refine_passes`, `waveform_kwargs`, `distance_cap`) in `src/lisatools/globalfit/infomatrix.py` |
| the seeding, the log line, the sample files | `info_matrix_covariances`, `write_seed_samples`, `fit_gmm_to_samples` of `BaseSearchInterface` in `src/lisatools/globalfit/searches.py` |
| the block's settings | `InfoMatrixSpec` in `src/lisatools/globalfit/stock/l2d/blocks/base.py` |
| tests | `tests/test_diagnostic_info_matrix_directions.py`, `tests/test_globalfit_infomatrix.py`, `tests/test_l2d_info_matrix.py`, `tests/test_search_info_matrix.py`, `tests/test_search_seed_samples.py` |
