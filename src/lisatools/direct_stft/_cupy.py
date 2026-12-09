"""Ordered CuPy reductions used by the direct STFT. Imported only on the device path."""

import cupy as cp

sum_members = cp.ElementwiseKernel(
    "raw float64 terms, int64 width, int64 nch, float64 carry",
    "float64 result",
    """result = carry;
       for (long long j = 0; j < width; ++j)
           result += terms[(i / nch * width + j) * nch + i % nch];""",
    "direct_stft_sum_members",
)


_add_runs = cp.ElementwiseKernel(
    "raw int64 keys, raw T values, int64 n",
    "raw T target",
    """
    if (i == 0 || keys[i] != keys[i - 1]) {
        const long long key = keys[i];
        T sum = target[key];
        for (long long j = i; j < n && keys[j] == key; ++j) sum += values[j];
        target[key] = sum;
    }
    """,
    "direct_stft_add_runs",
)


def add_at(out, index, values):
    """One writer per target. Include the old value first, also across tile boundaries."""
    index = index if isinstance(index, tuple) else (index,)
    coords = cp.broadcast_arrays(*index)
    keys = cp.ravel_multi_index(coords, out.shape, mode="wrap").ravel()
    if not keys.size:
        return
    order = cp.lexsort(cp.stack((cp.arange(keys.size), keys)))
    values = cp.broadcast_to(cp.asarray(values, dtype=out.dtype), coords[0].shape)
    _add_runs(keys[order], values.ravel()[order], keys.size, out, size=keys.size)
