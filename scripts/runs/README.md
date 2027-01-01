# The runs of October again, with the repairs

This branch is the code of the October runs (`milestone/aspen`) with repairs only. Nothing of the
scientific work since then is in it, and no native code has changed.

| Repair | What it changes in a run | From |
|---|---|---|
| Density of births from the warm start | it was 1000 times too large: faint binaries were refused or removed | #134 |
| Temperature swaps of galactic binaries | every neighbouring pair is tried, from the hottest down; empty temperatures no longer block; a restart keeps the adapted ladder | #106 |
| Noise in the estimation stage | gets the 25 steps that were asked for, not 10 | #121 |
| Verification binaries | the eight below 0.42 mHz are sampled in all parameters; one information matrix through the estimation stage | #121 |
| Galactic binaries | the prior counts in the width of a step, which removes the shift below 2 mHz | #131 |
| Hot temperatures of the noise | no step is longer than the prior is wide | #133 |
| F-statistic grid | the reference comb no longer drifts (a crash at 12 months) | #86 |
| Fit of the F-statistic grid | one group at a time on the GPU, so that it fits into 80 GB | this branch |
| Restart, error paths, submission files | the cold chain is checked; no debugger stops; no source is lost in the files | #114 |

`GB_WARM_OLD_DENSITY=1` brings the first fault back. It exists for the comparison below and for nothing else.

## How to run

Fill in `site.cfg`. `settings.py` holds what was decided against the settings of October.

```
python scripts/repaired_runs/launch.py check
python scripts/repaired_runs/launch.py run 3mo
python scripts/repaired_runs/launch.py run 12mo --gpus 4
python scripts/repaired_runs/launch.py density
python scripts/repaired_runs/launch.py continue --walkers 16 --steps 6
```

The other packages have to be at their commits of October; `check` says if one is not. Their development branches will move on,
so take the branch `milestone-aspen` in GPUBackendTools, Eryn, GBGPU and BBHx, and install the package again:
`git -C PACKAGE fetch origin && git -C PACKAGE checkout milestone-aspen`.

- `run 3mo` starts from nothing and needs no other run. It has no warm start, so it does not test the density.
- The 3-month run is stopped by hand after 200 steps of the estimation stage; `compare.py` shows the number of steps in every stage.
- `run 12mo` starts from the 9-month run named in `site.cfg`.
- `--gpus 4` takes two nodes with two GPUs each. `--dry` submits nothing.
- Calling `run` again continues a run that has stopped.
- `changes.txt` in the folder of a run lists every line of the launcher that differs from the original.

Read the results with

```
python scripts/repaired_runs/compare.py FOLDER [FOLDER ...] [--since ROW]
```

## Is it the density?

`density` continues two copies of the stored 9-month run for 40 steps, from the same state and with the same seed. The warm
start is fitted again every 8 steps and used at once, which makes the effect large. In the stored run the number of
binaries in a walker changed by -8.0 +- 1.4 over the three rows after such a refit. Expected: about that with the
old density, and zero within the error with the new one. Give `--since` the last row of the stored run.

If both jobs show the same, the density is not the cause of the falls. The repair is still right.

## Memory on an A100 with 80 GB

Measured on the 9-month run with one walker on a GPU: 66 GB at most, in the estimation stage. A second walker adds little
(0.4 GB each); most of it is fixed. `settings.py` makes the batches smaller where it is needed. Calculated peaks in
estimation: 65 GB with 2 walkers on a GPU, 68 with 8, 71 with 16, and 17 less without the grid of the whole Galaxy.
None of this has been measured with more than one walker on a GPU. The first job shows it:
`gpu_util_*.csv` in the folder of the run, and `compare.py`.

## More walkers

Noise and sources keep the proposals of the original: with 3 or more walkers on a GPU the noise would otherwise silently
get another one. The warm start is fitted to about 200 samples for any number of walkers. A band closes in the search only
when all its walkers agree, so the search takes longer with more of them.
