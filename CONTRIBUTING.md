# Contributing

You do not need to be a programmer to contribute. A bug report, a question, a corrected
sentence in the documentation or a physics check all help.

## Where to ask

Open an [issue](https://github.com/lisa-analysis-tools/lisa-analysis-tools/issues) for a
question, a bug or an idea. If you do not know which package it belongs to, open it there and
we will move it.

**We aim to give a first response within five working days.** If you hear nothing after that,
leave a comment on the issue. A reminder is welcome.

For a security problem, see [SECURITY.md](SECURITY.md). For a problem with someone's
behavior, see the [code of conduct](CODE_OF_CONDUCT.md).

**Before a larger change,** open an issue and describe what you want to do. It can save you
work. For a small fix, go straight to a pull request. A pull request is a proposed change that
others look at before it becomes part of the code.

## Which repository, which branch

The code is a family of repositories. A branch is a parallel version of one repository.
Changes go to `dev`, where the next version is prepared. The branch that GitHub shows first
holds the released version.

| Your change is about | Repository | Branch |
|---|---|---|
| orbits, response, noise, signals, likelihoods, the global fit | lisa-analysis-tools | `dev` |
| the sampler | Eryn | `dev` |
| galactic binary waveforms | GBGPU | `dev` |
| massive black hole and stellar-origin binary waveforms | BBHx | `dev` |
| shared CPU and GPU tools | GPUBackendTools | `spline` |
| tutorials | LATW | `dev` |
| EMRI waveforms | [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms), a separate project | ask there |

## Correct a page without installing anything

Open the file on GitHub, choose `dev` in the branch menu, and click the pencil. GitHub makes a
copy for you and offers to open a pull request.

## Set up your computer

You need Linux or macOS (on Windows, use WSL2), [git](https://git-scm.com),
[conda](https://conda-forge.org/download/) and about 4 GB of disk space. You do not need a GPU.

Start in a new, empty folder: the install script puts the other packages next to this one.

```sh
conda create -n lisatools_env -y -c conda-forge --override-channels \
    python=3.12 cxx-compiler pkgconfig conda-forge/label/lapack_rc::liblapacke
conda activate lisatools_env

git clone https://github.com/lisa-analysis-tools/lisa-analysis-tools.git LISAanalysistools
cd LISAanalysistools
git switch dev
SKIP_PHENTAX=1 SKIP_FEW=1 ./install.sh
```

This compiles several packages and takes a while. `SKIP_PHENTAX=1` leaves out a massive black
hole waveform package and `SKIP_FEW=1` the EMRI waveforms. Drop them if you need those sources.

Check it:

```sh
python -c 'import lisatools, eryn, bbhx, gbgpu, gpubackendtools; print("all import OK")'
```

To work on the global fit you also need `mpi4py`, which the script does not install:

```sh
conda install -c conda-forge mpi4py
```

If something fails, open an issue and paste the last 30 lines of the output.

## Make a change

1. On GitHub, click **Fork** on the repository page. This makes your own copy.
2. Connect your copy and start a branch with a name that says what it is for:

   ```sh
   git remote add myfork https://github.com/YOUR_GITHUB_NAME/lisa-analysis-tools.git
   git switch -c explain-orbit-frame
   ```

3. Edit the files. Python changes take effect the next time you start Python. After a change
   to compiled code (`.cu`, `.cxx`, `.hh`, `.hpp`), build again:

   ```sh
   export PIP_CONSTRAINT="$PWD/constraints/sprint.txt"
   pip install --no-build-isolation -e . \
       --config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG
   ```

4. Save your work as a commit, naming the files you changed, and send it to your copy:

   ```sh
   git add src/lisatools/detector.py
   git commit -m "Explain the frame argument of Orbits"
   git push myfork explain-orbit-frame
   ```

To get everyone else's latest changes, commit your work first and then run
`./install.sh --pull-only`. It switches every package back to its shared branch. Return to
yours with `git switch explain-orbit-frame`.

### A few rules for the code

- Describe every public function in a docstring: what it does, its arguments with their
  units, and what it returns.
- Take physical constants from `lisatools.utils.constants`. Do not type the numbers.
- Choose the CPU or GPU when you create an object (`force_backend="cpu"`), not in each call.
- Do not keep `numpy` or `cupy` itself as an attribute of an object. Such an object cannot be
  copied or saved.
- Do not reformat code you are not changing. It hides your change from the reader.

The reasons, and the rules for compiled code, are in
[docs/conventions.md](docs/conventions.md). To add a source to the global fit, read
"Add a source" in the documentation.

## Run a few tests

Tests are short programs that check that the code still gives the right answer. Run them from
the top folder of the repository:

```sh
python -m unittest tests.test_detector
python -m unittest tests.test_sensitivity
```

Pick the ones that match your change. The files in `tests/` are named after their subject, and
this lists the ones that mention a function:

```sh
grep -l get_sensitivity tests/*.py
```

The tests of the library without the global fit take a few minutes:

```sh
python tests/run_each.py -j 3 --tier library
```

**Do not run all of them on a laptop.** There are more than 400 files. Some need a GPU, and
some need up to 8 GB of memory.

If you fix a bug, add a test that fails without your fix. Any existing file in `tests/` can
serve as a pattern.

GitHub runs all tests that need no GPU on every pull request to `dev`.

For Eryn, also run `ruff check src/eryn` and `ruff format --check src/eryn`.

## Open the pull request

Go to your copy on GitHub and click **Compare & pull request**. Set the base branch to the one
in the table above: GitHub suggests the release branch, and that is not the right one.

A good pull request

- does one thing;
- says what changed and why, in words a colleague would follow;
- says how you checked it: which tests, and a number or a plot if results change;
- updates the documentation it affects, and adds a line to `CHANGELOG.md` if users will notice;
- contains no data files, no run output, and nothing you are not free to share.

It does not have to be finished. Open it as a draft and ask.

Do not write words of the form `[ci:...]` in a commit message or in the title or text of a pull
request. They start builds and releases.

## What happens next

A scientific or core developer answers within the five working days above. They may ask for changes. That is
normal and not a judgment of your work. When it is approved, they merge it.

Everybody who contributes is listed as an author of the software. Write in the pull request how
your name is spelled and, if you have one, your ORCID. If you would rather not be listed, say so.
How roles and decisions work is in [GOVERNANCE.md](GOVERNANCE.md).

Your contribution is released under the license of that repository: GPL 3 for BBHx, Apache 2.0
for the others.
