# Making a release

A release is a git tag. Pushing the tag `vX.Y.Z` builds all files, tests them, and waits for the
owner's approval before anything reaches PyPI. The workflow is `.github/workflows/publish.yml`.

No file holds the version: it is read from the tag. Beta versions look like `v2.0.0b1`, without a
hyphen. A tag that differs from the package version stops the workflow at once. Tags that are not
releases must not contain a digit: the version is counted from the nearest tag that has one.

| Project on PyPI | Files |
|---|---|
| `lisaanalysistools` | wheels for Python 3.12 to 3.14 on Linux x86-64, Linux arm64 and macOS arm64 (15 or later); the source distribution |
| `lisaanalysistools-cuda12x`, `lisaanalysistools-cuda13x` | wheels for Python 3.12 to 3.14 on Linux x86-64; each requires exactly the same version of `lisaanalysistools`, CuPy, and the matching plug-in of `gpubackendtools` |

## Order

GPUBackendTools, Eryn, lisa-analysis-tools, then BBHx and GBGPU, then the LATW tutorials. A release
of this package is built with `gpubackendtools` from PyPI and stops at once if the version that
`pyproject.toml` asks for is not there.

## Before the release

- `dev` is merged into `main` by pull request, and the tests pass there.
- The requirements in `pyproject.toml` name the versions of the other packages that are released with
  this one. `nanobind` has the same exact version in all compiled packages: they share compiled types.
- The changelog has the version and the date.

## Steps

1. **Try the build.** On GitHub: Actions, "Build and publish wheels", "Run workflow", on the branch
   to be released. This never publishes, and its files carry a version ending in `.post1.dev<run>`.
2. **Test on a GPU,** which GitHub's machines do not have. Download `dist-cpu-Linux-x86_64` and the
   CUDA files from the run, install the two wheels that fit, run `python tools/smoke_cuda.py cuda12x`,
   and follow `GPU_VALIDATION_CHECKLIST.md`. The result goes into the release notes.
3. **Push the tag** from an up-to-date `main`:
   `git tag -a v2.0.0b1 -m "lisaanalysistools 2.0.0b1"`, then `git push origin v2.0.0b1`.
4. **Approve.** When the job "All files of a release" is green, the job "Publish on PyPI" waits in
   the run: "Review deployments", `pypiconf`. **A version on PyPI can be withdrawn, never replaced.**
5. **Check** in a new environment: `pip install lisaanalysistools==2.0.0b1`, then
   `python tools/smoke_cpu.py`. With uv add `--prerelease allow`, or it does not find the beta
   versions of the other packages.
6. **Write the release page:** `gh release create v2.0.0b1 --verify-tag --prerelease --generate-notes`.
   This also publishes the documentation, after an approval of its own.
7. Merge `main` back into `dev`, so that versions there count from the new tag.

## Setup at PyPI, once

Publishing uses PyPI's trusted publishing: PyPI knows this workflow, and there is no password. Until
that is set up, the last job fails with "Trusted publishing exchange failure" and uploads nothing.
The four values are the same for all three projects:

> owner `lisa-analysis-tools`, repository `lisa-analysis-tools`, workflow `publish.yml`, environment `pypiconf`

1. `lisaanalysistools` and `lisaanalysistools-cuda12x` exist: on the page of each choose Manage,
   Publishing, and add a GitHub publisher.
2. `lisaanalysistools-cuda13x` does not exist yet: in the account settings choose Publishing, and add
   a *pending* publisher with this project name. PyPI creates the project at the first upload.

After the first release delete `TWINE_PASSWORD`, `TWINE_USERNAME` and `TWINE_REPOSITORY` from the
environment `pypiconf` on GitHub, and the token at PyPI. The environment must keep its required
reviewer. It should allow tags `v*.*.*` only.

## When a job fails

If it is any job but the last, nothing has been published. Correct the cause, delete the tag
(`git push --delete origin v2.0.0b1`, `git tag -d v2.0.0b1`) and push it again on the new commit. Once
a file has reached PyPI, keep the tag: repeat the last job, which skips the files that are there, or
use the next version if the code has to change.
