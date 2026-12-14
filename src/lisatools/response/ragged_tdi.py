"""Three-channel delayed TDI for mixed layouts, using each row's original spline fit."""

from copy import copy

from gpubackendtools.interpolate import CubicSplineInterpolant

from .local_clock import at_epoch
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


def _batch_responses(waveform, inputs, fill_splines):
    xp = waveform.xp
    backend = waveform.backend.name.split("_")[-1]
    # The GBT fits and existing orbit/config objects use the legacy CUDA stream.
    # Both directions of the handoff precede release of the original input owners.
    with waveform_stream(xp):
        epoch = getattr(waveform, "response_epoch", None)
        response = TDIonTheFly(waveform.sampling_frequency, sum(v[0].shape[0] for v in inputs),
                               tdi_config=waveform.tdi_config, orbits=waveform.orbits,
                               force_backend=backend, _orbit_epoch=epoch)
        groups = []
        for times, x, amplitude, phase, sky in inputs:
            # Fit on each original physical grid. Extra knots change the boundary conditions.
            rows, n = times.shape
            groups.append((xp.empty((rows, 7, n), dtype=xp.float64),
                           xp.empty((rows, 5, n), dtype=xp.complex128),
                           xp.ascontiguousarray(at_epoch(times, epoch)), xp.stack(sky, axis=1),
                           *_fit_pair(at_epoch(x, epoch), amplitude, phase, xp, backend)))
        waveform.backend.mbh_ragged_tdi(response.cpp_orbits, response.cpp_tdi_config, tuple(groups))
        outputs = [
            TDTDIOutput(original[0], out[:, :3], out[:, 3:6], out[:, 6],
                        fill_splines=fill_splines, force_backend=backend)
            for original, (out, *_) in zip(inputs, groups, strict=True)
        ]
    return outputs
