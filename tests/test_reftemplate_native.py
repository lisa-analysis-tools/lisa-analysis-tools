"""Small native correction fixtures with collisions, clipped support and different node masks."""

import numpy as np
import pytest


def segment_case(dtype, carrier_channels):
    rng = np.random.default_rng(42)

    def z(shape, dtype):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)

    dz = z((3, 5, 2, 7), np.complex128)
    tables = z((2, 5, carrier_channels, 3, 6), dtype)
    segment = np.array([1, -1, 0, -1], dtype=np.int64)
    nodes = np.array([[0, 3, 5], [2, 4, 6]], dtype=np.int64)
    bands = np.array([[-3, 2, 2, 9, -99], [1, 0, -1, 7, 3]], dtype=np.int64)
    expected = np.zeros((3, 2, 4, 9), np.complex128)
    for t, s in enumerate(segment):
        if s == -1:
            continue
        for c, lo in enumerate(bands[s]):
            left, mid, right = np.moveaxis(dz[:, c, :, nodes[s]].transpose(1, 2, 0), -1, 0)
            q = (0.5 * np.stack((mid, (right-left)/2, (right+left-2*mid)/2))).astype(dtype)
            for w in range(6):
                if 0 <= lo + w < 9:
                    terms = q * tables[s, c, :, :, w].T[:, None, :]
                    expected[:, :, t, lo+w] += terms[0] + terms[1] + terms[2]
    return "reftemplate_segment_tables", [dz, tables, segment, nodes, bands], expected


def dense_case(dtype):
    rng = np.random.default_rng(24)
    def z(shape):
        return (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(dtype)
    offsets = np.array([0, 2, 5, 8, 10, 12, 15], dtype=np.int64)
    spline_id = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int64)
    interval = np.stack([rng.integers(n, size=47) for n in (2, 3)]).astype(np.int64)
    coeff = z((3, 4, 15))
    factors = z((3, 2, 47))
    u = rng.normal(size=(2, 47)).astype(coeff.real.dtype)
    expected = np.zeros((3, 2, 47), u.dtype)
    for c, h in np.ndindex(spline_id.shape):
        s = spline_id[c, h]
        k = offsets[2*c+h] + interval[s]
        a, b, d, e = (coeff[:, p, k] for p in range(4))
        expected[:, h] += ((((a*u[s]+b)*u[s]+d)*u[s]+e) * factors[c, h]).real
    return "reftemplate_dense_reconstruct", [coeff, factors, offsets, spline_id, interval, u], expected


def cases():
    for dtype in (np.complex64, np.complex128):
        yield dense_case(dtype)
        for channels in (1, 2):
            yield segment_case(dtype, channels)


def check_cases(backend, xp, stream=None):
    for name, inputs, expected in cases():
        kernel = getattr(backend, name)
        args = [xp.asarray(v) for v in inputs]
        out = xp.full(expected.shape, np.nan, expected.dtype)
        kernel(out, *args)
        if stream is not None:
            # Graph replay also detects launches on the legacy stream and blocking host transfers.
            stream.begin_capture()
            kernel(out, *args)
            graph = stream.end_capture()
            out.fill(np.nan)
            graph.launch(stream)
        single = any(a.dtype == np.complex64 for a in args)
        xp.testing.assert_allclose(out, xp.asarray(expected), rtol=2e-6 if single else 2e-14,
                                   atol=1e-5 if single else 2e-14)
        # Reordered singleton and mixed batches use the same component order.
        select = xp.asarray([2, 0, 1])
        reordered = xp.empty_like(out)
        kernel(reordered, args[0][select], *args[1:])
        xp.testing.assert_array_equal(reordered, out[select])
        zero = xp.empty_like(out[:1])
        kernel(zero, xp.zeros_like(args[0][:1]), *args[1:])
        xp.testing.assert_array_equal(zero, 0)


def test_native_cpu_corrections():
    from lisatools import get_backend
    backend = get_backend("cpu")
    check_cases(backend, np)
    check_emri_nodes(backend, np)


def test_native_cuda_corrections():
    cp = pytest.importorskip("cupy")
    from lisatools import get_backend, has_backend
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not count:
        pytest.skip("CUDA device unavailable")
    backend = next((name for name in ("cuda13x", "cuda12x", "cuda11x") if has_backend(name)), None)
    assert backend, "Install the local CUDA backend on the GPU acceptance runner"
    with cp.cuda.Stream(non_blocking=True) as stream:
        native = get_backend(backend)
        check_cases(native, cp, stream)
        check_emri_nodes(native, cp, stream)
    # The producer and consumer are ordered explicitly. A C-contiguous
    # temporary allocated in the consumer arena can be recycled immediately
    # after enqueue; writes on that stream must still follow the native read.
    name, inputs, ref = dense_case(np.complex128)
    producer = cp.cuda.Stream(non_blocking=True)
    with producer:
        source = cp.asfortranarray(cp.asarray(inputs[0]))
        rest = [cp.asarray(a) for a in inputs[1:]]
        ready = producer.record()
    with stream:
        stream.wait_event(ready)
        out = cp.empty(ref.shape, dtype=ref.dtype)
        getattr(native, name)(out, cp.ascontiguousarray(source), *rest)
        for _ in range(8):
            cp.empty(source.shape, dtype=source.dtype).fill(cp.nan)
        done = stream.record()
    with producer:
        producer.wait_event(done)
        cp.testing.assert_allclose(out, cp.asarray(ref), rtol=2e-14, atol=2e-14)



def emri_sources(xp):
    """Two response widths, interleaved components, unequal trajectory lengths within a group."""
    from types import SimpleNamespace
    from lisatools.sources.emri.sparse_tracks import ExactPhaseTDIOutput, EMRITrackSource

    rng = np.random.default_rng(108)
    groups = []
    for owners, width in (([0, 0, 1], 6), ([0], 5)):
        out = object.__new__(ExactPhaseTDIOutput)
        out.xp, out.nch, out.num_sub = xp, 2, len(owners)
        out._temp = np.asarray(owners, dtype=np.int64)
        out._mkn_host = rng.integers(-4, 5, (out.num_sub, 3)).astype(np.float64)
        out._mkn = xp.asarray(out._mkn_host)
        out.x = xp.asarray(np.arange(width)[None, :] + 0.125*out._temp[:, None])
        out._tk = [xp.asarray(np.linspace(0.25, 4.5, 3+b)) for b in range(max(owners)+1)]
        out._C = [xp.asarray(rng.normal(size=(tk.size-1, 3, 8))) for tk in out._tk]
        def spline():
            return SimpleNamespace(**{
                name: xp.asarray(rng.normal(size=out.num_sub*2*width))
                for name in ("y_flat", "c1_flat", "c2_flat", "c3_flat")})
        out._amp_spl, out._res_spl = spline(), spline()
        groups.append(out)
    src = object.__new__(EMRITrackSource)
    src.xp, src._outs = xp, groups
    src.response = SimpleNamespace(tdi_config=SimpleNamespace(nchannels=2))
    src._temp = np.array([0, 0, 1, 2])
    src._sub = np.array([0, 1, 0, 2])
    src._group = np.array([0, 0, 1, 0])
    src._track_span = (np.array([0, 0, 0, 0.125]), np.array([5, 5, 4, 5.125]))
    return src


def check_emri_nodes(backend, xp, stream=None):
    kernel = backend.reftemplate_emri_nodes
    src = emri_sources(xp)
    times = xp.asarray([-np.inf, 0.25, 2.0, np.nextafter(3.0, 0.0), 4.5, np.inf])
    expected = src.eval_envelope(times)
    actual = src.native_eval_envelope(times, kernel=kernel)
    for result, ref in zip(actual, expected):
        xp.testing.assert_allclose(result, ref, rtol=2e-14, atol=2e-14)
    out = src._outs[0]
    args = list(out._node_kernel_inputs())
    result = xp.empty((3, 5, len(times)))
    if stream is not None:
        stream.begin_capture()
        kernel(result, times, *args)
        graph = stream.end_capture()
        result.fill(np.nan)
        graph.launch(stream)
        xp.testing.assert_allclose(result[:, -1], actual[2][xp.asarray([0, 1, 3])],
                                   rtol=2e-14, atol=2e-14)
    args[3] = xp.full(3, -1, dtype=xp.int64)
    kernel(result, times, *args)
    xp.testing.assert_array_equal(xp.isnan(result), True)


def test_native_invalid_metadata():
    from lisatools import get_backend
    cpu = get_backend("cpu")
    for case in (segment_case(np.complex64, 1), dense_case(np.complex128)):
        name, args, expected = case
        kernel = getattr(cpu, name)
        out = np.empty_like(expected)
        with pytest.raises((TypeError, ValueError)):
            kernel(out[..., ::-1], *args)
        with pytest.raises((TypeError, ValueError)):
            kernel(out, args[0].astype(np.complex64), *args[1:])
        with pytest.raises(ValueError, match="overlap"):
            storage = np.empty(max(out.nbytes, args[0].nbytes), dtype=np.uint8)
            alias = np.ndarray(out.shape, dtype=out.dtype, buffer=storage)
            input_alias = np.ndarray(args[0].shape, dtype=args[0].dtype, buffer=storage)
            kernel(alias, input_alias, *args[1:])
        if name.endswith("tables"):
            args[3][1, 1] = args[0].shape[-1]
            args[2][1] = -2
            kernel(out, *args)
            assert np.isnan(out[:, :, :2]).all()
        else:
            args[4][1, :3] = np.iinfo(np.int64).max
            kernel(out, *args)
            assert np.isnan(out[:, :, :3]).all()


def test_native_dispatch_cpu():
    from lisatools import get_backend
    from tests import test_reftemplate_dense_tracks as dense
    from tests import test_reftemplate_segment_tables as seg

    cpu = get_backend("cpu")
    proposal = [(0.01, 1e-8, -0.003), (0., 0., 0.), (-0.02, 2e-8, 0.002)]
    for precision, tol in (("single", 4e-6), ("double", 2e-14)):
        for factory, proto, kernel in (
            (lambda **kw: dense._with_reference(dense._dense(precision, **kw),
                                                dense._chirps([0, 0, 0])), dense._chirps,
             cpu.reftemplate_dense_reconstruct),
            (lambda **kw: seg._referenced(seg._grid(), precision=precision, **kw), seg._chirps,
             cpu.reftemplate_segment_tables),
        ):
            ref, native = factory(), factory(native_kernel=kernel)
            tracks = proto(proposal)
            rows = np.array([2, 0, 1])
            actual = native.delta(native.relative_envelope(tracks), tracks, rows)
            expected = ref.delta(ref.relative_envelope(tracks), tracks, rows)
            np.testing.assert_allclose(actual, expected, rtol=tol,
                                       atol=tol * np.max(np.abs(expected)))
            np.testing.assert_array_equal(actual[-1], 0)
            for i, row in enumerate(rows):
                single = proto([proposal[row]])
                np.testing.assert_array_equal(actual[i], native.delta(native.relative_envelope(single),
                                                                      single, [0])[0])
