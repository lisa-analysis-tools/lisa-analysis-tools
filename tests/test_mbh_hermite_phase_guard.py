"""One occupied Hermite cell, with its phase bound at a binary64 routing boundary."""

import numpy as np
import pytest

from lisatools import get_backend, has_backend
from lisatools.sources.bbh.native_heterodyne import (
    _Row, _cells, _interval, _phase_cache, _shared_signal,
)


def _endpoint_phase(slope):
    return (241.23784046280684, slope, 0.009740448000464893, 0.005362490579415683)


REFERENCE = _endpoint_phase(-0.07042331205749038)


def _row(xp, phase):
    row = object.__new__(_Row)
    row.xp, row.nch, row.modes, row.first = xp, 1, 1, 0
    row.x = xp.array([0.0, 5.0])
    row.times = xp.array([1.875])  # Midpoint of the occupied quarter [1.25, 2.5].
    row.phase = tuple(xp.array([[coefficient, 0.0]]) for coefficient in phase)
    row.env = tuple(xp.zeros((1, 2, 2)) for _ in phase)
    row.env[0][0, 0, :] = 1.0
    row.prepare_cells = None
    return row


def _sample(xp, reference, proposal, backend=None):
    ref, prop = _row(xp, reference), _row(xp, proposal)
    left, right, gather, u = _cells(ref.x, ref.times, xp)
    interval = _interval(ref.x, left, xp)
    project = None
    if backend is not None:
        prop.prepare_cells = backend.mbh_hermite_cells
        project = backend.mbh_hermite_project
        assert callable(prop.prepare_cells) and callable(project)
    signal, peak, direct = _shared_signal(
        ref, prop, 0, left, right, interval, interval, gather, u,
        xp.arange(1), _phase_cache(ref, 1), project,
    )
    return signal.item(), peak, direct


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cpu":
        return np, get_backend("cpu")
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if count:
        for name in ("cuda13x", "cuda12x", "cuda11x"):
            if has_backend(name):
                return cp, get_backend(name)
    pytest.skip("CUDA backend and device required")


@pytest.mark.parametrize(
    "reference,proposal,bound,direct",
    [
        pytest.param(REFERENCE, _endpoint_phase(0.4095766879425095),
                     np.nextafter(0.6, -np.inf), 0, id="below"),
        pytest.param(REFERENCE, _endpoint_phase(0.40957668794250957), 0.6, 0, id="equal"),
        pytest.param(REFERENCE, _endpoint_phase(0.4095766879425096),
                     np.nextafter(0.6, np.inf), 1, id="above"),
        # The endpoint controls each contribute only ~0.345 radians here.
        pytest.param((0.0,) * 4, (0.0, -0.5396680880934858, 0.48944068228487314,
                                  -0.08701167685064412), 0.6, 0, id="equal-middle-control"),
    ],
)
def test_native_phase_guard(device, reference, proposal, bound, direct):
    oracle_sample, oracle_bound, oracle_direct = _sample(np, reference, proposal)
    assert (oracle_bound, oracle_direct) == (bound, direct)

    xp, backend = device
    sample, native_bound, native_direct = _sample(xp, reference, proposal, backend)
    assert native_direct == oracle_direct
    assert native_bound == oracle_bound
    np.testing.assert_allclose(sample, oracle_sample, rtol=0, atol=1e-13)
