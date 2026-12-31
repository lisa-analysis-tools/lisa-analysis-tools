"""One small set of orbits for tests."""

import functools


@functools.lru_cache(maxsize=1)
def small_orbits():
    """Equal-arm orbits on a grid of 600 s, shared by all tests of a process.

    The default grid has a step of 50 s over five years and takes 1 to 2 GB for every
    object. The coarser one changes a galactic-binary waveform by about 1e-8.
    """
    from lisatools.detector import EqualArmlengthOrbits

    return EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=600.0)
