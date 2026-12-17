"""The move's own threaded likelihood path (``compute_like``) on one card with the real generator.

For the EMRI move (per-source templates, ``batch_size_per_gpu`` 5 as in the run) or the TD MBH move (one
batched call per split, no batching, as in the run): three calls on the same rows, their times and what the
card's memory pool holds after them. ``save`` keeps the likelihoods, ``compare`` checks them bit for bit
against kept ones, e.g. before and after a change to the threaded path.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/threads_path_gpu_check.py \
        emri|mbh <physical card> save|compare <likelihoods.npy>
"""

import os
import sys

# Only the card under test is visible, as device 0 (see move_path_gpu_check.py). Set before cupy or JAX load.
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emri_common as sc

from lisatools.analysiscontainer import AnalysisContainerArray as ACA
from lisatools.globalfit.moves.emrispecialmove import EMRISpecialMove
from lisatools.globalfit.moves.mbhspecialmove import TDMBHSpecialMove
from lisatools.globalfit.moves.multigpumove import MultiGPUMoveBase

WALKERS = 6  # containers on the card


class Host(sc.MainSide):
    """One card, one split, with the container's own methods for what the threaded path calls."""

    unpack_indices = ACA.unpack_indices
    unpack_coords = ACA.unpack_coords
    place_on_device = ACA.place_on_device
    _loop_operation = ACA._loop_operation
    device_context = ACA.device_context
    free_gpu_memory = ACA.free_gpu_memory
    _to_host = ACA._to_host
    synchronize = ACA.synchronize
    _compute_group_likelihood = ACA._compute_group_likelihood
    cpp_signal_likelihood = ACA.cpp_signal_likelihood
    thread_pool = ACA.thread_pool
    _thread_pool = None

    @property
    def cpp_splits(self):
        return [self.group]

    def _ensure_cpp_splits(self):
        self._cpp_splits = [self.group]


def main():
    import cupy as cp

    from lisatools.domaincomputation import STFTComputationGroup

    kind, mode, path = sys.argv[1], sys.argv[3], sys.argv[4]
    with cp.cuda.Device(0):
        if kind == "emri":
            cls, make, like_kwargs, batch = EMRISpecialMove, sc.make_generator, sc.RUNTIME, 5
            rows = np.asarray(sc.load_rows()[:12], dtype=float)
        else:
            import mbh_common as mc

            cls, make, like_kwargs, batch = TDMBHSpecialMove, mc.make_generator, mc.LIKE_KWARGS, None
            rows = np.asarray(mc.load_rows(36))
        index = (np.arange(len(rows)) % WALKERS).astype(np.int32)
        rng = cp.random.default_rng(3)
        shape = (WALKERS, sc.NCH, sc.NT, sc.NF_ACTIVE)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
        invC = cp.zeros((WALKERS, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40 * (1.0 + rng.random((WALKERS, sc.NT, sc.NF_ACTIVE)))
        host = Host(sc.make_settings(), data, invC, WALKERS, device=0)
        host.split_map = host.ac_to_split = np.zeros(WALKERS, dtype=int)
        host.ac_to_intra = np.arange(WALKERS)
        host.xp = cp
        host.group = STFTComputationGroup(host, split_index=0, tdi_type="XYZ", force_backend="cuda12x")
        host.group.d_d = cp.asarray(np.linspace(1.0, 2.0, WALKERS) * 1e3)

        # the parts of the move its likelihood path reads, without the sampler around it
        move = cls.__new__(cls)
        MultiGPUMoveBase.__init__(move, acs=host, run_async=True, run_threaded=True, batch_size_per_gpu=batch)
        move._waveform_generators = [make()]
        move.waveform_like_method = "__call__"
        move.waveform_like_kwargs = like_kwargs

        out, times = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            out.append(move.compute_like(rows, index))
            times.append(time.perf_counter() - t0)
        ll = out[0]
        print(f"{kind}: {len(rows)} rows, batch_size_per_gpu {batch}; the three calls identical: "
              f"{all(np.array_equal(ll, o) for o in out[1:])}; finite {bool(np.all(np.isfinite(ll)))}, spread "
              f"{np.ptp(ll):.3e}; times {', '.join(f'{t:.2f}' for t in times)} s (the first compiles); pool holds "
              f"{cp.get_default_memory_pool().total_bytes() / 2**30:.2f} GiB", flush=True)
        if mode == "save":
            np.save(path, ll)
            print("saved", path)
        else:
            kept = np.load(path)
            print(f"identical to {path}: {np.array_equal(ll, kept)} (max abs diff {np.max(np.abs(ll - kept)):.3e})")


if __name__ == "__main__":
    main()
