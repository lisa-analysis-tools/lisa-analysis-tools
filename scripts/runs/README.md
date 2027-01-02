# Start a long run

One command that makes a launcher for your cluster from `scripts/flagship`, puts in what was decided since,
and submits it to Slurm. You need the mojito data, nodes with two GPUs of 80 GB, and about 500 GB of disk.

## Once, before the first run

**1. The code.** In the Python environment of the runs, on a machine with the CUDA compiler:

```
git clone https://github.com/lisa-analysis-tools/lisa-analysis-tools.git
cd lisa-analysis-tools
./install.sh
```

It gets the other packages and compiles them all, which takes a while. **Do this again after every update that
changes C++ or CUDA code.** That includes an environment that was used for the runs of October 2026:
nothing stops you from using its old compiled parts, except the command `check` below.

`versions.txt` lists the branches and commits that the runs are meant to use. While that branch is not `dev` but, for example,
`batch-2`, tell the installer:
`FORKED="GPUBackendTools Eryn BBHx GBGPU lisa-analysis-tools" FORK_ORG=lisa-analysis-tools FORK_BRANCH=batch-2 ./install.sh`.

FastEMRIWaveforms has to be the branch `gpu_backend`, which `install.sh` takes. Version 3 works too, but it has never run on a GPU.

**2. Your cluster.** Fill in `site.cfg`. The comments say what belongs there.

## Three commands

```
python scripts/runs/launch.py check
python scripts/runs/launch.py run 3mo --dry
python scripts/runs/launch.py run 3mo
```

1. `check` looks at everything that can be seen without a GPU: the folders, the data, the packages, their commits, and whether
   they were compiled from the code that is there now. Go on when every line begins with `ok`.
2. `--dry` writes the launcher and submits nothing. `changes.txt`, in the folder of the run, has every line that is not as in `scripts/flagship`.
3. Without `--dry` it is submitted.

**A job ends after 24 hours at most. Give the same command again, and the run goes on** from its last saved step. It is the
same after a job that was stopped or that failed. While a job of the run is in the queue, a second one is refused.

Settings of your shell do not get into the run. Use `--set NAME=VALUE`, and then every time: a run that would go on with other
settings than it was started with is refused.

## Is it running well?

The log is `r3mo_walkers4_JOB.log` in the output folder. In the first minutes the job checks itself and stops with
`REFUSING` and a reason if something is wrong. What it writes later is explained in
[Run on a cluster](../../docs/source/howto/run_on_a_cluster.md).

```
python scripts/runs/compare.py FOLDER_OF_THE_RUN
```

shows the stages with their number of stored steps, the time of a step, the number of binaries and the highest memory on a GPU. It needs
the environment of the runs, and can be used while the run writes.

**How long it takes is not known.** No run of this kind was made on GPUs of this type. Expect several jobs. The stages are the
search for single sources, the noise, two searches for galactic binaries, and the estimation (`full_pe`). A search ends by
itself, when nothing more is found. Stop the 3-month run by hand when `full_pe` has 200 steps.

## What to send back

- what `check` printed
- `gf_prod_3mo_walkers4_snapshot.tar.gz` from the output folder. The run writes it anew every few steps. It has the last samples, the
  settings and the logs, and it does not have the large files
- the newest `gpu_util_*.csv` from the folder of the run, and what `compare.py` printed
- if it stopped: the last 200 lines of the log

## The other runs

- **`run 12mo --gpus 4`** is one year, on two nodes with two GPUs each. It starts from a finished 9-month run, named in
  `site.cfg`. The new run has a store of its own, and takes the galactic binaries and the level of the instrument noise from the
  old one. The other sources start at the values of the catalogue. A 9-month run of October 2026 should do, because only its
  samples are read, but nobody has tried that yet. `check 12mo` looks for it.
- **`continue --steps 6`** goes on with a copy of that 9-month run for a few steps, to measure the memory and the time of a longer
  run. The code of today computes the log-likelihood a little differently, and the log says so with a warning. So the new steps do not
  belong to the same posterior as the old ones. Use them for nothing else.
- `--walkers 16` is possible. Memory was never measured with more than one walker on a GPU. A search takes longer with more
  walkers, because all of them have to agree before it ends.

## For whoever changes the code

- `settings.py` has what was decided, with reasons. What is a default of lisatools is not repeated there.
- `launch.py versions dev` writes the newest commits of the other packages into `versions.txt`. Do it when everything is merged,
  and commit the file with it.
- `launch.py` replaces single lines of the launchers in `scripts/flagship` and stops if it does not find them.
  `tests/test_run_scripts.py` looks at all of this.
