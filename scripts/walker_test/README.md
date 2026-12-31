# The 9-month run again, with 4, 16 and 32 walkers

This branch is the code of the 9-month run (`milestone/aspen`) with repairs only. Nothing of the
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
| Restart, error paths, submission files | the cold chain is checked; no debugger stops; no source is lost in the files | #114 |

`GB_WARM_OLD_DENSITY=1` brings the first fault back. It exists for the comparison below and for nothing else.

## Steps

Fill in `site.cfg`. Then, from the root of this checkout:

```
python scripts/walker_test/launch.py check        # paths, stores, disk, environment
python scripts/walker_test/launch.py density      # 1. two short jobs from the stored 9-month run
python scripts/walker_test/launch.py memory 16    # 2. a short job for memory and time; also 32
python scripts/walker_test/launch.py run 4        # 3. the runs; also 16 and 32
```

`--gpus 4` takes two nodes with two GPUs each. `--dry` submits nothing. Calling `run N` again continues a
run that has stopped. `changes.txt` in the folder of a run lists every line of the launcher that differs
from the original.

Read the results with

```
python scripts/walker_test/compare.py FOLDER [FOLDER ...] [--since ROW]
```

## 1. Is it the density?

Both jobs continue a copy of the stored run for 40 steps from the same state and the same seed. The warm start is
fitted again every 8 steps and is used at once, which makes the effect large. In the stored run the number of
binaries in a walker changed by -8.0 +- 1.4 over the three rows after such a refit. Expected: about that with the
old density, and zero within the error with the new one. Give `--since` the last row of the stored run.

If both jobs show the same, the density is not the cause of the falls. The repair is still right.

## 2. Does it fit?

The memory settings for A100 cards are being worked out; `launch.py` refuses to submit until they are in `memory.py`.

## 3. What the runs are for

- **4 walkers** against the stored 9-month run: binaries found against SNR, foreground, time to the estimation
  stage. The stored run was made while its settings still changed, and it had one walker on each of four GPUs.
  So a difference is the sum of all repairs and of those changes. Step 1 isolates the density.
- **16 and 32 walkers** against 4: samples per day, the spread between walkers, and how long the search takes when
  a band closes only after all its walkers agree.
