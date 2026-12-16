"""Prepare the selected family sampler once per STFT execution."""

import numpy as np


def native_kernel(xp):
    from .. import get_backend, has_backend

    backends = ("cpu",) if xp is np else ("cuda13x", "cuda12x", "cuda11x")
    for name in backends:
        if has_backend(name):
            kernel = getattr(get_backend(name), "mbh_direct_family_track", None)
            if kernel is not None:
                return kernel
    raise RuntimeError(
        f"Rebuild the {xp.__name__} owner's lisatools backend with mbh_direct_family_track"
    )


def prepare_family_track(tracks, summary, backend):
    xp = tracks.xp
    if backend == "native":
        kernel = native_kernel(xp)
    knots = xp.ascontiguousarray(tracks.knots, dtype=xp.float64)
    envelope = xp.ascontiguousarray(xp.stack(tracks.envelope, axis=-1), dtype=xp.complex128)
    phase = xp.ascontiguousarray(xp.stack(tracks.phase, axis=-1), dtype=xp.float64)
    members = xp.ascontiguousarray(summary.members, dtype=xp.int64)
    conjugate = xp.ascontiguousarray(summary.conj, dtype=xp.bool_)
    if backend == "jax":
        from . import _jax

        return _jax.prepare_family_track(knots, envelope, phase, members, conjugate)

    def evaluate_tile(sums, family, times, het, start, stop):
        kernel(sums, knots, envelope, phase, members, conjugate, family, times, het, start, stop)
        return sums

    return evaluate_tile
