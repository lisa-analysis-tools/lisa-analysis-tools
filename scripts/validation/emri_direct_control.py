"""Score two independently generated EMRI templates on the same windowed XYZ grid."""

import numpy as np

from mbh_knot_sweep import norm, normalized_mismatch, squared_norm


def direct_control(inner, direct_pixels, dense_pixels):
    """Compare placed singleton pixels. The caller verifies the time and frequency labels.

    `inner` is the real Run 2 noise-weighted product. The error is the absolute
    norm of direct minus dense. Mismatch is one minus their normalized overlap
    at the supplied time and phase, or None if either has zero weighted power.
    """
    direct = np.asarray(direct_pixels, dtype=np.complex128)
    dense = np.asarray(dense_pixels, dtype=np.complex128)
    if direct.shape != dense.shape or dense.ndim != 3 or dense.shape[0] != 3 or not dense.size:
        raise ValueError(
            f"Expected matching nonempty (3, NT, NF) pixels, got {direct.shape}, {dense.shape}"
        )
    delta = direct - dense
    err = norm(inner, delta)
    power = squared_norm(inner, dense)
    direct_norm = norm(inner, direct)
    mismatch = normalized_mismatch(inner, direct, dense, delta, err, power) if direct_norm else None
    if mismatch is not None and not np.isfinite(mismatch):
        raise FloatingPointError("Nonfinite normalized overlap")
    return dict(
        err=err, mismatch=mismatch, dense_norm=float(np.sqrt(power)), direct_norm=direct_norm
    )
