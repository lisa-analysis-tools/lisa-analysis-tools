"""Three-channel delayed TDI for mixed layouts, using each row's original spline fit."""

from copy import copy

from gpubackendtools.interpolate import CubicSplineInterpolant

from .local_clock import at_epoch, fixed_epoch
from .tdionfly import TDIonTheFly, TDTDIOutput, waveform_stream


def with_ragged_response(waveform):
    """Select the native batch response on a correction-only copy of a standard waveform."""
    from ..sources.waveformbase import TDTDIOnFlyWaveformBase

    if not isinstance(waveform, TDTDIOnFlyWaveformBase):
        return waveform
    for name in ("_build_rows", "_response_at_nodes"):
        if getattr(getattr(waveform, name), "__func__", None) is not getattr(TDTDIOnFlyWaveformBase, name):
            return waveform
    if not callable(getattr(waveform.backend, "mbh_ragged_tdi", None)):
        return waveform
    result = copy(waveform)
    result._batch_responses = _batch_responses
    return result


def _fit_pair(x, amplitude, phase, xp, backend):
    # Both fields have the same knots. GBT fits its independent rows in one call.
    fit = CubicSplineInterpolant(xp.concatenate((x, x)), xp.concatenate((amplitude, phase)),
                                 force_backend=backend)
    coefficients = [getattr(fit, key).reshape(2, *x.shape)
                    for key in ("y_flat", "c1_flat", "c2_flat", "c3_flat")]
    return (fit.x_flat.reshape(2, *x.shape)[0], tuple(c[0] for c in coefficients),
            tuple(c[1] for c in coefficients), fit.spline_type)


def _batch_responses(waveform, inputs, fill_splines, epochs=None):
    """Delayed TDI of each input group, in input order. ``epochs``: each group's response origin
    in absolute seconds (``None`` entries: the ordinary clock); ``None``: all on the ordinary
    clock. One orbit origin and one grouped kernel call per distinct origin, first seen first."""
    xp = waveform.xp
    backend = waveform.backend.name.split("_")[-1]
    if epochs is None:
        epochs = [None] * len(inputs)
    by_origin = {}
    for i, (_, epoch) in enumerate(zip(inputs, epochs, strict=True)):
        by_origin.setdefault(fixed_epoch(epoch), []).append(i)
    outputs = [None] * len(inputs)
    # The GBT fits and existing orbit/config objects use the legacy CUDA stream.
    # Both directions of the handoff precede release of the original input owners.
    with waveform_stream(xp):
        for epoch, members in by_origin.items():
            response = TDIonTheFly(waveform.sampling_frequency,
                                   sum(inputs[i][0].shape[0] for i in members),
                                   tdi_config=waveform.tdi_config, orbits=waveform.orbits,
                                   force_backend=backend, _orbit_epoch=epoch)
            groups = []
            for i in members:
                times, x, amplitude, phase, sky = inputs[i]
                # Fit on each original physical grid. Extra knots change the boundary conditions.
                rows, n = times.shape
                groups.append((xp.empty((rows, 7, n), dtype=xp.float64),
                               xp.empty((rows, 5, n), dtype=xp.complex128),
                               xp.ascontiguousarray(at_epoch(times, epoch)), xp.stack(sky, axis=1),
                               *_fit_pair(at_epoch(x, epoch), amplitude, phase, xp, backend)))
            waveform.backend.mbh_ragged_tdi(response.cpp_orbits, response.cpp_tdi_config,
                                            tuple(groups))
            for i, (out, *_) in zip(members, groups, strict=True):
                outputs[i] = TDTDIOutput(inputs[i][0], out[:, :3], out[:, 3:6], out[:, 6],
                                         fill_splines=fill_splines, force_backend=backend)
    return outputs
