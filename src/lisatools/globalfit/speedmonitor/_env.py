"""What the numbers were measured on: host, GPU, library versions, git state."""

from __future__ import annotations

import os
import platform
import subprocess
import sys

__all__ = ["configure_process", "resolve_backend", "env_info"]


def configure_process(backend: str) -> None:
    """The benchmarks' process environment; call BEFORE numpy / jax are imported.

    One BLAS/OpenMP thread (threading is owned at the run level), JAX allocating
    on demand (otherwise it preallocates 75 % of the GPU and every device-memory
    number is that constant), and on the CPU backend JAX on the CPU with one XLA
    thread for execution and codegen (scripts/mbh/mbh_batched_gpu_benchmark.py).
    Existing values are kept.
    """
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if backend == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault(
            "XLA_FLAGS",
            "--xla_cpu_multi_thread_eigen=false --xla_cpu_parallel_codegen_split_count=1")


def resolve_backend(name: str) -> str:
    """``auto`` -> the first available CUDA backend name, else ``cpu``; others are checked."""
    import lisatools

    if name in ("auto", "", None):
        for cand in ("cuda13x", "cuda12x", "cuda11x"):
            if lisatools.has_backend(cand):
                return cand
        return "cpu"
    if not lisatools.has_backend(name):
        raise SystemExit(f"backend {name!r} is not available on this host")
    return name


def _git(cwd: str, *cmd) -> str | None:
    try:
        r = subprocess.run(["git", *cmd], cwd=cwd, capture_output=True, text=True, timeout=120)
    except Exception:  # noqa: BLE001
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def env_info(backend: str, git_snapshot: bool = True) -> dict:
    import numpy as np

    import lisatools

    here = os.path.dirname(os.path.abspath(lisatools.__file__))
    info = dict(
        python=sys.version.split()[0], platform=platform.platform(), hostname=platform.node(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
        xla_preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        backend=backend, argv=list(sys.argv), numpy=np.__version__,
        lisatools_file=lisatools.__file__,
        lisatools_version=getattr(lisatools, "__version__", None),
    )
    for mod in ("jax", "few", "bbhx", "phentax", "eryn"):
        m = sys.modules.get(mod)
        if m is None:
            try:
                m = __import__(mod)
            except Exception:  # noqa: BLE001
                info[mod] = None
                continue
        info[mod] = getattr(m, "__version__", "unknown")
    if backend != "cpu":
        try:
            import cupy

            props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
            name = props["name"]
            info.update(cupy=cupy.__version__,
                        gpu_name=name.decode() if isinstance(name, bytes) else str(name),
                        gpu_total_mem_gb=props["totalGlobalMem"] / 1e9,
                        cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(),
                        cuda_driver=cupy.cuda.runtime.driverGetVersion())
        except Exception as exc:  # noqa: BLE001
            info["cupy_error"] = repr(exc)
    git = dict(head=_git(here, "rev-parse", "HEAD"),
               branch=_git(here, "rev-parse", "--abbrev-ref", "HEAD"),
               describe=_git(here, "log", "-1", "--format=%h %s"))
    status = _git(here, "status", "--porcelain", "--untracked-files=no")
    git["n_modified_tracked"] = (None if status is None
                                 else len([s for s in status.splitlines() if s.strip()]))
    # `git stash create` writes a commit object for the working tree WITHOUT touching
    # the stash list (no ref is updated); empty output = clean tree
    git["stash_create"] = (_git(here, "stash", "create") or None) if git_snapshot else "skipped"
    git["snapshot"] = (git["stash_create"] if git["stash_create"] not in (None, "skipped")
                       else git["head"])
    info["git"] = git
    return info
