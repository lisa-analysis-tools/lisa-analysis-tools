"""Stored proposal streams that hold on every machine.

Some tests compare the proposal stream of a real move with a stored one, to
show that a new option leaves the default stream alone. The eigen moves step
along the eigenvectors of an information matrix, which another machine does not
reproduce: the sign of an eigenvector is free, and so is the basis of an
eigenvalue that occurs more than once. The toy waveforms of these tests do not
depend on two of their parameters, so their matrices have such an eigenvalue
(zero); the linear algebra library and rounding decide which axes come out, and
every later draw depends on it. The matrices are second differences besides,
which turn rounding in the waveform into 1e-3 of a step size.

So the axis tables are stored with the stream. :func:`replayed_tables` hands
them to the move in place of its own, and checks that the matrix the move
computed is the stored one. Everything else runs as it is, and the stream then
agrees with the stored one up to rounding (:func:`assert_streams_match`).

:func:`recorded_tables` makes such a file. Use it only with code that still
reproduces the stored stream.
"""

import threading
from collections import Counter
from contextlib import contextmanager
from unittest import mock

import numpy as np

from lisatools.globalfit.moves import eigen_refresh

#: agreement of the stream (relative, absolute), and of the information
#: matrices in units of the prior box, relative to their largest entry
RTOL, ATOL = 1e-8, 1e-10
INFO_TOL = 1e-4


def _whitened(info, widths):
    info, widths = np.asarray(info, dtype=float), np.asarray(widths, dtype=float)
    return info * widths[None, :, None] * widths[None, None, :]


@contextmanager
def _tables(handle):
    """``eigen_refresh`` builds its tables with ``handle(key, build, info, widths)``.

    ``key`` counts the calls of each thread: one thread is one rank here, and
    the order within a rank is fixed, the order between ranks is not.
    """
    build = eigen_refresh._tables_from_info_batch
    calls, lock = Counter(), threading.Lock()

    def wrapped(info, widths, sigma_max_frac=1.0):
        name = threading.current_thread().name
        with lock:
            key = f"{name}/{calls[name]:04d}"
            calls[name] += 1
        return handle(key, lambda: build(info, widths, sigma_max_frac), info, widths)

    with mock.patch.object(eigen_refresh, "_tables_from_info_batch", wrapped):
        yield calls


@contextmanager
def recorded_tables(tape, prefix):
    """Store every table that is built inside in the dict ``tape``."""

    def handle(key, build, info, widths):
        axes, sigmas = build()
        tape[f"{prefix}/{key}/info"] = _whitened(info, widths)
        tape[f"{prefix}/{key}/axes"] = np.array(axes)
        tape[f"{prefix}/{key}/sigmas"] = np.array(sigmas)
        return axes, sigmas

    with _tables(handle):
        yield


@contextmanager
def replayed_tables(tape, prefix):
    """Use the tables of ``tape`` (an open ``.npz``); all of them, in order.

    The comparison of the matrices is reported at the end: a move catches any
    error of a table build and goes on with a default table.
    """
    differ = {}

    def handle(key, build, info, widths):
        stored = tape[f"{prefix}/{key}/info"]
        off = np.abs(_whitened(info, widths) - stored).max() / np.abs(stored).max()
        if not off <= INFO_TOL:
            differ[key] = off
        return tape[f"{prefix}/{key}/axes"].copy(), tape[f"{prefix}/{key}/sigmas"].copy()

    with _tables(handle) as calls:
        yield
    assert not differ, f"{prefix}: information matrices differ from the stored ones: {differ}"
    n_stored = sum(k.startswith(prefix + "/") and k.endswith("/info") for k in tape.files)
    assert sum(calls.values()) == n_stored, (prefix, dict(calls), n_stored)


def assert_streams_match(got, want, msg="", atol=None):
    """Two ``{name: array}`` streams agree: counts and flags exactly, floating
    point to ``RTOL`` / ``ATOL``, or to the absolute tolerance ``atol[name]``."""
    assert sorted(got) == sorted(want), (msg, sorted(got), sorted(want))
    for key in want:
        a, b = np.asarray(got[key]), np.asarray(want[key])
        assert a.shape == b.shape, (msg, key, a.shape, b.shape)
        if np.issubdtype(b.dtype, np.floating):
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=(atol or {}).get(key, ATOL),
                                       err_msg=f"{msg}/{key}")
        else:
            np.testing.assert_array_equal(a, b, err_msg=f"{msg}/{key}")
