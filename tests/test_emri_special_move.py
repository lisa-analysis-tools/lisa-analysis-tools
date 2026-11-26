"""Equivalence tests for :class:`EMRISpecialMove`'s host-float likelihood path.

EMRI waveforms take host floats, so :class:`EMRISpecialMove` overrides
:meth:`_compute_like_chunk` to generate each split's templates from numpy floats:
in one call with the split's rows when the waveform's ``accepts_batch`` is true,
otherwise one source at a time, concatenating the single-source templates into
the batched array the C++ likelihood consumes. These tests drive that production
override against the **real C++ FD / STFT kernels** (via the ``_ACSHost`` fixture
from ``test_aca_cpp_likelihood_backend``) and assert both modes reproduce the
existing **batched** forwarder (``cpp_template_likelihood``) elementwise, and
each other bit for bit.

A fake generator returns, for coordinates ``c == batch rows b``, the templates
``templ[b]`` (+ start_freqs / start_times), with the ``(1, ch, ...)`` leading
axis of a real single-source ``__call__`` for a scalar. Encoding the global
batch-row index in the coordinate lets the move land each template at the
correct flat position regardless of split routing or ``batch_size_per_gpu``
chunking.
"""

from __future__ import annotations

import unittest

import numpy as np

from lisatools.globalfit.moves.emrispecialmove import EMRISpecialMove

# Import the kernel-fixture module as a namespace (NOT `from ... import Test...`):
# that keeps its TestCase classes out of this module's namespace so unittest does
# not re-collect/re-run them here. Robust to both `unittest discover` (tests.<mod>)
# and in-directory (<mod>) layouts.
try:
    import tests.test_aca_cpp_likelihood_backend as _kernels
except ImportError:
    import test_aca_cpp_likelihood_backend as _kernels


class _FakeEMRIGen:
    """Generator of the templates of rows ``c``: ``__call__(c) -> (templ[c], sf[c][, st[c]])``.

    A scalar ``c`` (one row, as the per-row loop calls it) gives a single-source leading axis
    ``(1, ch, ...)``; an array of rows (a batching waveform's call) gives ``(len(c), ch, ...)``.
    Every call is recorded in ``calls`` as ``(rows, columns are host numpy arrays)``; a call that
    contains a row of ``refuse`` raises ``refusal`` (FEW refusing that row).
    """

    def __init__(self, templ, sf, st=None, accepts_batch=False, refuse=(), refusal=None):
        self.templ = templ  # (nb, ch, ...)
        self.sf = sf        # (nb,)
        self.st = st        # (nb,) or None
        self.xp = np
        self.accepts_batch = accepts_batch
        self.refuse = set(refuse)
        self.refusal = refusal
        self.calls = []

    def __call__(self, c, **kw):
        rows = [int(round(float(v))) for v in np.atleast_1d(c)]
        self.calls.append((tuple(rows), type(c) is np.ndarray))
        refused = self.refuse.intersection(rows)
        if refused:
            raise self.refusal(f"row {min(refused)} refused")
        b = np.array(rows)
        sig = self.templ[b]
        sfb = np.asarray(self.sf[b], dtype=np.float64)
        if self.st is not None:
            return sig, sfb, np.asarray(self.st[b], dtype=np.float64)
        return sig, sfb


def _make_move(host, gen, batch_size_per_gpu, run_threaded):
    """Production EMRISpecialMove bound to the host fixture (attributes set directly).

    Bypasses ``__init__`` because ``_ACSHost`` carries its own ``.acs`` attribute
    that the constructor's DCGA-unwrap would misread; we only need the handful of
    attributes the per-source likelihood path touches.
    """
    m = EMRISpecialMove.__new__(EMRISpecialMove)
    m.acs = host
    m._waveform_generators = [gen for _ in range(host.num_splits)]
    m.waveform_like_method = "__call__"
    m.waveform_like_kwargs = {}
    m._run_async = False
    m._run_threaded = run_threaded
    m.batch_size_per_gpu = batch_size_per_gpu
    return m


def _split_chunks(move, data_index, coords_in):
    """The rows of every (``batch_size_per_gpu`` chunk, split) pair the move scores, as tuples."""
    chunks = []
    for sub in move.iter_gpu_batch_positions(data_index):
        rows = coords_in[sub, 0]
        positions_per_split, _, _ = move.acs.unpack_indices(data_index[sub])
        chunks += [tuple(int(r) for r in rows[p]) for p in positions_per_split if len(p)]
    return chunks


class _BatchedCallsMixin:
    """A batching generator is called once per split chunk, with that chunk's rows as host numpy
    columns; a per-row generator once per row. Both give the same templates, start frequencies,
    start times and likelihoods, bit for bit, and match the batched forwarder."""

    def _check(self, host, data_index, templ, sf, st, sizes):
        ref = host.cpp_template_likelihood(data_index, templ, sf, start_times=st)
        coords_in = np.arange(len(data_index), dtype=float).reshape(-1, 1)
        for B in sizes:
            for threaded in (False, True):
                with self.subTest(batch_size_per_gpu=B, run_threaded=threaded):
                    out = {}
                    for batch in (False, True):
                        gen = _FakeEMRIGen(templ, sf, st=st, accepts_batch=batch)
                        move = _make_move(host, gen, B, threaded)
                        out[batch] = move.compute_like(coords_in, data_index)
                        chunks = _split_chunks(move, data_index, coords_in)
                        rows = [(c,) for chunk in chunks for c in chunk]
                        self.assertEqual(sorted(r for r, _ in gen.calls), sorted(chunks if batch else rows))
                        self.assertTrue(all(host_array is batch for _, host_array in gen.calls))
                    np.testing.assert_array_equal(out[True], out[False])
                    np.testing.assert_allclose(out[True], ref, rtol=1e-10, atol=1e-10)

        # the split's outputs themselves: one call against the per-row concatenation
        coords_split = np.array([[3.0], [0.0], [5.0]])
        per_row, batched = (_make_move(host, _FakeEMRIGen(templ, sf, st=st, accepts_batch=batch), None, False)
                            ._emri_signal_op(coords_split, 0) for batch in (False, True))
        self.assertEqual(len(batched), 2 if st is None else 3)
        for a, b in zip(batched, per_row):
            np.testing.assert_array_equal(a, b)


class TestEMRISpecialMoveFD(_BatchedCallsMixin, unittest.TestCase):
    """EMRISpecialMove == batched forwarder over the real FD kernel."""

    def test_matches_batched_forwarder(self):
        fixt = _kernels.TestFDForwarderRealKernel()
        host = fixt._make_host(num_acs=6, num_splits=3)
        data_index, templ, sf = fixt._batch(6, nb=20)  # tiled walker-ids (prev_logl)
        self._check(host, data_index, templ, sf, None, sizes=(None, 1, 2, 7, 1000))


class TestEMRISpecialMoveSTFT(_BatchedCallsMixin, unittest.TestCase):
    """EMRISpecialMove == batched forwarder over the real STFT kernel."""

    def test_matches_batched_forwarder(self):
        fixt = _kernels.TestSTFTForwarderRealKernel()
        host = fixt._make_host(num_acs=4, num_splits=2)
        data_index, templ, sf, st = fixt._batch(4, nb=14)
        self._check(host, data_index, templ, sf, st, sizes=(None, 1, 2, 3, 1000))


class TestEMRIRefusedRow(unittest.TestCase):
    """A batch FEW refuses is redone row by row: the refused row raises as it does without
    batching, after the same rows; no other exception falls back."""

    def setUp(self):
        fixt = _kernels.TestSTFTForwarderRealKernel()
        self.host = fixt._make_host(num_acs=4, num_splits=2)
        _, self.templ, self.sf, self.st = fixt._batch(4, nb=14)
        self.coords_split = np.array([[3.0], [0.0], [5.0], [2.0]])

    def _run(self, accepts_batch, refusal):
        gen = _FakeEMRIGen(self.templ, self.sf, st=self.st, accepts_batch=accepts_batch,
                           refuse={5}, refusal=refusal)
        move = _make_move(self.host, gen, None, False)
        with self.assertRaises(refusal) as caught:
            move._emri_signal_op(self.coords_split, 0)
        return str(caught.exception), gen.calls

    def test_refused_row_surfaces_as_without_batching(self):
        from lisatools.utils.exceptions import WaveformDomainError

        message, calls = self._run(True, WaveformDomainError)
        message_rows, calls_rows = self._run(False, WaveformDomainError)
        self.assertEqual(message, message_rows)
        self.assertEqual(calls_rows, [((3,), False), ((0,), False), ((5,), False)])
        self.assertEqual(calls, [((3, 0, 5, 2), True)] + calls_rows)

    def test_other_errors_are_not_caught(self):
        _, calls = self._run(True, ValueError)
        self.assertEqual(calls, [((3, 0, 5, 2), True)])

    def test_batching_flag_of_the_waveforms(self):
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform, EMRITDIWaveform

        self.assertIs(EMRITDIWaveform.accepts_batch, False)
        self.assertIs(EMRISparseSTFTWaveform.accepts_batch, True)


class _FakeBookkeepingGen:
    """Deterministic per-source generator that logs which replica ran each source."""

    def __init__(self, replica_id, log):
        self.replica_id = replica_id
        self.log = log

    def __call__(self, c, **kw):
        self.log.append((int(round(float(c))), self.replica_id))
        return np.full(4, float(c) + 1.0)


class _FakeBookkeepingHost:
    """Minimal ACS stand-in for the cold-chain bookkeeping path.

    Contiguous entry -> split map (like ``AnalysisContainerArray.gpu_splits``),
    per-entry residual buffers, and an ``_loop_operation`` that mirrors the
    real one (per-split dispatch, optional threading, empty splits skipped).
    """

    def __init__(self, num_entries, num_splits):
        self.gpus = None  # exercise the CPU branch (no device contexts / frees)
        self.num_splits = num_splits
        self._splits = np.array_split(np.arange(num_entries), num_splits)
        self.residuals = np.zeros((num_entries, 4))

    def unpack_indices(self, data_index):
        data_index = np.asarray(data_index)
        positions = [np.where(np.isin(data_index, s))[0] for s in self._splits]
        intra = [data_index[p] for p in positions]
        return positions, intra, None

    def _loop_operation(
        self, operation, operation_args_per_split, positions_per_split=None,
        run_threaded=False, **kw,
    ):
        import concurrent.futures as cf

        live = [i for i in range(self.num_splits) if len(positions_per_split[i])]
        if run_threaded:
            with cf.ThreadPoolExecutor(max_workers=max(1, len(live))) as ex:
                futures = {i: ex.submit(operation, *operation_args_per_split[i]) for i in live}
                return [futures[i].result() if i in futures else None
                        for i in range(self.num_splits)]
        return [operation(*operation_args_per_split[i]) if i in live else None
                for i in range(self.num_splits)]

    def signal_operation(self, sign, templates, data_index=None):
        for t, di in zip(templates, np.asarray(data_index)):
            self.residuals[int(di)] += sign * t


class TestEMRIColdChainBookkeeping(unittest.TestCase):
    """Split-parallel `_apply_cold_chain_sources` (on `MultiGPUResidualAddRemoveMove`,
    inherited by the EMRI/MBH moves): correct routing, values, replica ownership."""

    def _run(self, run_threaded, move_cls=EMRISpecialMove, num_entries=7, num_splits=3):
        host = _FakeBookkeepingHost(num_entries, num_splits)
        log = []
        move = move_cls.__new__(move_cls)
        move.acs = host
        move._waveform_generators = [
            _FakeBookkeepingGen(i, log) for i in range(num_splits)
        ]
        move.waveform_gen_method = "__call__"
        move.waveform_gen_kwargs = {}
        move._run_threaded = run_threaded
        coords = np.arange(num_entries, dtype=float).reshape(-1, 1)

        move._apply_cold_chain_sources(coords, sign=+1)
        expected = np.stack([np.full(4, i + 1.0) for i in range(num_entries)])
        np.testing.assert_allclose(host.residuals, expected, rtol=0, atol=0)

        # every source generated exactly once, on the replica owning its split
        self.assertEqual(sorted(s for s, _ in log), list(range(num_entries)))
        owner = {int(e): k for k, s in enumerate(host._splits) for e in s}
        for source, replica in log:
            self.assertEqual(replica, owner[source])

        # subtracting the same sources restores a zero residual
        move._apply_cold_chain_sources(coords, sign=-1)
        np.testing.assert_allclose(host.residuals, 0.0, rtol=0, atol=0)

    def test_serial(self):
        self._run(run_threaded=False)

    def test_threaded(self):
        self._run(run_threaded=True)

    def test_parent_class(self):
        from lisatools.globalfit.moves.addremovemove import (
            MultiGPUResidualAddRemoveMove,
        )

        for threaded in (False, True):
            with self.subTest(run_threaded=threaded):
                self._run(run_threaded=threaded, move_cls=MultiGPUResidualAddRemoveMove)


if __name__ == "__main__":
    unittest.main()
