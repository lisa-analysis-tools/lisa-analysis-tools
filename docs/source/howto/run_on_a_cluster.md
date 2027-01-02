# Run on a cluster

From a fit that works on a laptop to a job with one or several GPUs: how to start it, what to look at, and
what to do when it stops. You should have done the [Quickstart](../start/quickstart.md), and it helps
to have read [How the global fit works](../concepts/how_the_global_fit_works.md).

**What is experimental.** All of the global fit is. Of the shapes on this page:

| Shape | State |
|---|---|
| one process, with or without a GPU | the best tested |
| one process for each GPU, one or more walkers each, on one or two computers | the shape of the developers' long runs |
| more GPUs than walkers (`GF_GPU_ROUTING=1`) | works in tests, rarely used |
| one process that drives several GPUs | refused by the default settings for galactic binaries |
| CUDA 12 and 13 | both are built. The long runs use 13 |

Many corrections of December 2026 have been tested on CPUs only. So compare a first run on your GPU with the
same small run on a CPU.

## The short version

- One process for each GPU, **plus one** that writes the output. With 4 GPUs: `mpiexec -n 5`.
- The number of walkers is a multiple of the number of GPUs. Four walkers on four GPUs is a good start.
- Say which GPUs there are: `GPUS=0,1,2,3`. Without it, every process takes the first one.
- To continue, submit the same job again.

## 1. Make it run small, on the cluster

Install lisatools for the CUDA version of the cluster ([Install](../start/install.md)). `mpi4py` has to be built
for the MPI library of the cluster. Ask the help desk which module that is, then

```sh
module load YOUR_MPI
pip install --no-binary mpi4py mpi4py
mpiexec -n 2 python -c \
    "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size())"
```

It must print `0 2` and `1 2`, in any order. If it prints `0 1` twice, `mpi4py` belongs to another MPI.

Put your fit into a script that ends with `fit.run()`. This one fits noise and foreground to simulated
data:

```py
# my_fit.py
from lisatools.globalfit.stock import erebor

fit = erebor.get_stock("noise_only_lite", data_mode="synthetic")
fit.run()
```

`erebor` is the name of the family of ready-made fits. The ones that end in `_lite` are small and use the CPU unless
you say `USE_GPU=1`. Everything that you do *not* set in the script can be set by the job:
[Configure a run](configure_a_run.md#which-one-wins).

Now try it in an interactive session, without MPI, with two processes, and on the GPU:

```sh
export FILE_STORE_DIR=try_cpu                # the folder of the run
python my_fit.py
mpiexec -n 2 python my_fit.py                # goes on from the first one

export FILE_STORE_DIR=try_gpu USE_GPU=1 GPUS=0
mpiexec -n 2 python my_fit.py
```

### Which way to start

| You start | With several processes |
|---|---|
| a script of your own that ends with `fit.run()` | every GPU gets a process. **Take this one** |
| `scripts/run_global.py --stock NAME` | the same. All settings come from variables |
| `scripts/run_global.py -sfp my_settings.py`, a settings file | **only one process computes**, whatever you ask for. Good for one GPU |

For a settings file on several GPUs, three things are needed: the variable `GF_LEGACY_RANK_LAYOUT=0`, and in
the file the two lines with `prepare_rank`:

```py
from mpi4py import MPI
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.stock import erebor


def get_global_fit_settings():
    fit = erebor.noise_only_lite(data_mode="synthetic")
    prepare_rank(fit, MPI.COMM_WORLD)            # which GPU and which walkers; before build()
    return fit.build()
```

```sh
GF_LEGACY_RANK_LAYOUT=0 mpiexec -n 5 \
    python LISAanalysistools/scripts/run_global.py -sfp my_settings.py
```

`fit.sample()` is for one process. Under `mpiexec` with several of them it stops with a message: use `fit.run()`.

## 2. The job script

For Slurm, one computer with four GPUs. Lines with capital names are for you to fill in.

```sh
#!/bin/bash
#SBATCH --job-name=global_fit
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gres=gpu:4                  # four GPUs
#SBATCH --ntasks=5                    # one process for each of them, and one that saves
#SBATCH --cpus-per-task=2
#SBATCH --mem=0                       # all memory of the computer
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log            # the screen output of all processes

module load YOUR_MPI YOUR_CUDA
source YOUR_ENVIRONMENT/bin/activate

export FILE_STORE_DIR=my_run
export USE_GPU=1
export GPUS=0,1,2,3                   # the GPUs of one computer
export NWALKERS=4                     # one for each GPU
export NUM_ITERATIONS=1000            # of this job, not in total
export OMP_NUM_THREADS=1              # processes, not threads, share the work
export MAKE_DIAGNOSTIC_PLOTS=0

mpiexec -n "$SLURM_NTASKS" python -u my_fit.py
```

- **One GPU:** `--gres=gpu:1 --ntasks=2`, `GPUS=0`. Four walkers on one GPU are fine, if the memory allows it.
- **The saver** keeps writing away from the processes that compute. It needs no GPU of its own. Without the
  extra process, the last GPU has no work or the start fails, see the [table below](#when-it-stops).
- **Do not bind GPUs to tasks** (`--gpus-per-task`, `--gpu-bind`). lisatools gives each process its GPU, and for that
  each has to see all of them. If your cluster always binds, leave `GPUS` out: then each process takes the only
  one that it sees.
- **Several computers:** `GPUS` lists those of *one* computer. Processes have to go to the computers in turn, so
  that each gets as many as it has GPUs, and one of them the saver. Two computers with two GPUs each are
  `--nodes=2 --gres=gpu:2 --ntasks=5`, with `GPUS=0,1` and `NWALKERS=4`. "In turn" is said to the program that
  starts the processes:

  | | |
  |---|---|
  | `srun` | `#SBATCH --distribution=cyclic` |
  | `mpiexec` of Open MPI | `mpiexec --map-by node -n 5 ...` |
  | `mpiexec` of Intel MPI | `export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=0`, then `mpiexec -ppn 1 -n 5 ...` |

  Without it, three computing processes land on the first computer, and the start stops with `3 compute ranks but
  the per-node GPU pool [0, 1] supports at most 2`. Look at the table of the dry run below, inside the job, before you
  use the GPUs: `node=` has to change from line to line. Get one computer running first.
- `srun python -u my_fit.py` in place of `mpiexec` is what some clusters want.

**Check the job without a GPU.** With `GF_LAYOUT_DRY_RUN=1`, `run_global.py` prints who would do what, and
stops. It needs neither GPUs nor data, so you can try a job on a laptop. (If Open MPI says that there are not enough
slots, add `--oversubscribe`.)

```sh
GF_LAYOUT_DRY_RUN=1 GPUS=0,1,2,3 NWALKERS=4 \
    mpiexec -n 5 python LISAanalysistools/scripts/run_global.py --stock all_sources
```

```text
walker-block layout: size=5 n_compute=4 nwalkers=4 n_blocks=4 block=1 ...
  r0   head    node=NAME local=0 devices=[0] slot=0 walkers=[0,1) ...
  r1   compute node=NAME local=1 devices=[1] slot=0 walkers=[1,2) ...
  r2   compute node=NAME local=2 devices=[2] slot=0 walkers=[2,3) ...
  r3   compute node=NAME local=3 devices=[3] slot=0 walkers=[3,4) ...
  r4   saver   node=NAME local=4 devices=[0] slot=0 walkers=[0,0) ...
```

`r0` is *rank* 0, which is what MPI calls a process. `walkers=[1,2)` means walker 1. The head computes too, and
decides which step is next.

## Before you queue a long run

A misspelt variable, a full disk, a missing file, an operator of your own that leaves a wrong residual: you want to
know before the job has waited a day for its GPUs. `fit.check()` finds out. It takes the place of `fit.run()`, with the
same processes and the same settings:

```py
# my_fit.py
import sys
from lisatools.globalfit.stock import erebor

fit = erebor.get_stock("noise_only_lite", data_mode="synthetic")
if "--check" in sys.argv:
    sys.exit(not fit.check().ok)        # the exit code is 1 if something failed
fit.run()
```

Do it twice:

1. **On the login node or your laptop, in seconds:** `fit.check(level="fast")` looks at the settings, the recipe, the
   processes, the files and the memory. It needs neither the data nor a GPU.
2. **In the job, in some minutes, just before the run.** With `&&`, the run starts only if nothing failed. A test queue with
   a short time limit is a good place for a first one.

   ```sh
   mpiexec -n "$SLURM_NTASKS" python -u my_fit.py --check && \
       mpiexec -n "$SLURM_NTASKS" python -u my_fit.py
   ```

For the staged run of the developers: `lisatools_globalfit --check=fast`, and
`mpiexec -n 5 lisatools_globalfit --check`.

The check builds a copy of the fit in a temporary folder where the run will write, and runs each stage for one or two
iterations. If there is a store already, it begins where the run would go on. The store is only read, and the
temporary folder is removed. This is what it prints, a line for each step as soon as it is done:

```text
Check of noise_only_lite: 1 process, 4 walkers, 1000 iterations
  ok          settings      the branches are psd, galfor. To see all settings: fit.describe(full=True)
  ok          recipe        noise_pe (psd_pe, galfor_pe)
  ok          ranks         one process computes all 4 walkers, on the CPU
  ok          files         'my_run' can be written, 5.54 GB are free
  ok          files         a new run: there is no store yet
  ok          memory        15,104 pixels: 2.66 MB for the residual and the noise of a walker, 10.6 MB for the 4 in
                            the main memory, and for a moment twice that; this computer has: 8.59 GB. Not in it:
                            the data, waveforms and tables.
  ok          build         SyntheticNoiseProcessingStep loaded 11.4 days of data (0 s)
  ok          start         log-likelihood of the walkers: 2093441.0 to 2129419.4
  ok          operators     one or two iterations of noise_pe
  ok          residuals     after every operator they are the data minus the templates of the parameters

  stage            operator                 runs per row     first     later
  noise_pe         psd_pe                              1    0.21 s    0.16 s
                   galfor_pe                           1    0.25 s    0.11 s
  A row of noise_pe takes about 0.27 s
  1000 iterations at the pace of noise_pe: about 4.5 min
  The store grows by about 4.92 kB with every row: 4.92 MB for 1000, and a copy of the same size. Free: 5.54 GB
  Highest memory of a process: 318 MB

This fit can run. (3 s)
```

- **`FAILED`**: the run would stop, or go wrong. The line says what to do. If it was an error in the program, its
  `Traceback` is below the table.
- **`warning`**: the run would start, but perhaps it does not do what you want: a stage that is never reached, a variable that
  has no effect.
- **`not checked`**: the line says why. It has not been passed.
- **The times** are those of a single iteration, without saving and plots, so they are rough. The first iteration also
  compiles code and builds tables. If it took less than a minute, there is a second one, which counts. Of a search one round
  is run, and the table says how many there can be for a row. The whole time is that of the last stage, where a long run
  stays.
- **`residuals`**: after every operator, each walker's residual is compared with the data minus the templates of its
  parameters. That is the mistake that an operator of your own makes most easily. To test one without a fit around it, see
  [Check your plug-in](check_your_plugin.md).
- **With several processes** every one of them checks its part. If one fails, all stop, and the report says which one it was.

If one iteration of every stage takes too long, `fit.check(level="first")` runs only the stage in which the run begins. To
look at the files of the check, its store and its logs, name a folder for them: `fit.check(keep="my_checks")`.

What it cannot see: whether the chain will converge, and memory that grows over days.

## 3. The first ten minutes

The files are in the folder of the run:

| File | What is in it |
|---|---|
| `*_testing.h5` | the store: all results. [Read the output of a fit](read_a_store.md) |
| `*_artifacts/global_fit.log` | the start: who does what, new or continued |
| `*_artifacts/globalfit_run.log` | what the head does, step by step. The other processes have `globalfit_run.rank1.log` and so on |
| `*_artifacts/run_settings.log` | all settings of this start, as text. The store has them as well, see [What did a run really use?](configure_a_run.md#what-did-a-run-really-use) |
| `*_testing_residual_snapshot.npz` | data and residuals of one of the last iterations |
| `*_testing_running_backup_copy.h5` | a copy of the store, in case the store is damaged in the middle of a write |

Look at these things, in this order:

1. **The table of processes** at the top of `global_fit.log`. Every compute process has another number in
   `devices`, and the walkers are all there, once.
2. **`FRESH START` or `RESUMING`** in the same file. A new run that says `RESUMING` has found an old store in its
   folder.
3. **`nvidia-smi`** on the computer of the job. Every GPU has a process and is busy. If all processes are on GPU
   0, `GPUS` is missing.
4. **`initial log likelihood:`** in `globalfit_run.log`, one number for each walker. They are finite. If the
   sources start at given parameters, the numbers are nearly equal. Noise parameters start at random values: then
   differences of some ten thousand are normal at first, and shrink in the first iterations.
5. **The first `[SAVE]`** line. Before it, the first iteration compiles code, builds tables and searches
   for galactic binaries. That takes longer than any later one. From the second on, the time between two `[SAVE]` lines
   is the time of an iteration. Multiply it by the number that you want.
6. **Warnings:** `grep -hE "WARNING|ERROR" my_run/*_artifacts/*.log | cut -d" " -f4- | sort | uniq -c | sort -n | tail`

[A run to read](../concepts/how_the_global_fit_works.md#a-run-to-read) explains the lines of the log. With
`GF_MOVE_TIMING=1` the screen output also has the time of every operator.

## 4. While it runs

You can read the store at any time. It does not disturb the run:

```sh
lisatools_store my_run/noise_smoke_test_testing.h5
```

**The status page.** One command makes an HTML page with the log-likelihood and the number of sources over
time, the state of the other sources, and the noise:

```sh
python -m lisatools.globalfit.monitor --short-page my_run
```

It writes `my_run_monitor_short.html` next to the folder, takes some seconds, and works for every fit. Boxes that
say `unavailable` belong to sources that your fit does not have. Without `--short-page` you get a much longer page, if
the fit has noise, foreground, galactic binaries and verification binaries. For any other fit it is the short one as
well.

To get the page during the run, every tenth time that the run saves:

```sh
export GF_MONITOR_AFTER_SAVE=1 GF_MONITOR_PAGE_SHORT=1
export GF_MONITOR_ITER=10 GF_MONITOR_SNAPSHOT=0
```

The saver makes it, so this needs at least three processes (or two with one GPU). In a small run, whose
iterations take only seconds, the log warns that the page is `HOLDING THE SAVER RANK UP`. Build it less often.

What to watch over hours: the log-likelihood of all walkers rises and becomes flat, at about the same height; the
number of galactic binaries becomes steady; memory stays the same. [Has the fit
settled?](read_a_store.md#3-has-the-fit-settled) says more.

## 5. Stop, and go on

Stop a job whenever you like, with `scancel` or through its time limit. Every finished iteration is in the store, so you
lose at most the one that was running. To go on, submit the same script again. It adds `NUM_ITERATIONS` more
iterations.

To queue the next job at once:

```sh
first=$(sbatch --parsable job.sh)
sbatch --dependency=afterany:$first job.sh
```

- At the start, the run computes the log-likelihood of the last iteration anew and compares it with the stored
  one. The line `The largest difference from the stored one is ...` should say less than 1. More means that the data or
  the templates are not the same as before, for example after an update of lisatools.
- You may go on with another number of processes or GPUs, as long as it still divides the number of walkers.
- The number of walkers is fixed. What else has to stay:
  [What can be changed in a run that has begun](configure_a_run.md#what-can-be-changed-in-a-run-that-has-begun).
- Never let two jobs write into the same folder.
- Finish a run with the version of lisatools that started it. If you work from a checkout, do not update it while a
  job runs.

## Memory

[Memory and scaling](../concepts/memory.md) has numbers and a tool to measure your fit. For a GPU:

- More walkers on a GPU, longer data and a wider band need more.
- If it is full, first lower `gb.n_subbands` (`GB_N_SUBBANDS`), for example from 1024 to 512. The result is the same, the
  run is slower.
- If there is room, raise it, and the run is faster.
- `fit.check()` says how much was in use after one iteration, see [above](#before-you-queue-a-long-run).

The main memory matters too. Every process loads the data, and with EMRIs also a file of 5.1 GB.

## When it stops

If one process fails, it stops all others, and the others print errors as well. So look for the **first** `Traceback` or
`[MPI-ABORT]` in the output.

| Message | Cause | What to do |
|---|---|---|
| `OutOfMemoryError` | the memory of the GPU is full | see [Memory](#memory) |
| `Killed`, `oom-kill` | the main memory is full | fewer processes on a computer, `--mem=0`, or leave out the EMRIs |
| `... compute ranks but the per-node GPU pool [0] supports at most 1` | more processes than GPUs plus one; or, on several computers, processes that do not go to them in turn | `-n` is the number of GPUs plus one; [the job script](run_on_a_cluster.md#2-the-job-script) |
| `nwalkers=4 is not divisible by the 3 compute ranks` | | take a multiple |
| `device pool ids ... index the inherited CUDA_VISIBLE_DEVICES` | Slurm shows each process only its own GPU | no `--gpus-per-task`, or leave `GPUS` out |
| `This process drives 4 GPUs ... works with one GPU per process only` | too few processes: one has got all GPUs | start one for each GPU, and one more |
| `Cannot resume ...: it was made with 4 walkers, and this run has 8`, `...: stored noise-model identity differs`, or `... was made with other data or on another grid` | the folder holds a run with other settings | a new folder, or the old settings |
| `Unable to synchronously open file (unable to lock file ...)` | once in a while: harmless, it tries again. Always: the file system cannot lock files | `export HDF5_USE_FILE_LOCKING=FALSE` |
| `submission residual dump SKIPPED` | a file for a data challenge is only written by runs with one process | harmless |
| `All points entering likelihood have a log prior of minus inf` | all proposals of one step were outside the prior | harmless: they are refused |
| `DUE TO TIME LIMIT` | | submit it again |

[Troubleshooting](../start/troubleshooting.md) has the messages that are not about clusters. If yours is in neither list,
open an [issue](https://github.com/lisa-analysis-tools/lisa-analysis-tools/issues) with the first `Traceback`, the top of
`global_fit.log` and the output of `lisatools_store`.

## More

- [Ranks and GPUs in an operator](ranks_and_gpus.md): for somebody who writes an operator.
- [Launching the global fit](../devguides/global-fit-launch.md): every switch, for developers.
- `scripts/flagship` in the source code has the launch scripts of the developers' long runs. They are made for one
  cluster and one set of simulated data, with some hundred settings, and are not meant as an example.
