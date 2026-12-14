"""Coordinates used only inside the delayed response, in detector seconds."""
from math import isfinite
from numbers import Real


def fixed_epoch(value):
    """Freeze a user-supplied clock origin before evaluating any parameter rows."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("response_epoch must be a finite scalar in absolute seconds or None")
    return float(value)


def at_epoch(times, epoch):
    return times if epoch is None else times - epoch


def orbit_arguments(arguments, epoch):
    """Translate the two distinct table origins, sharing their spacings and buffers."""
    if epoch is None:
        return arguments
    sc_t0, sc_dt, sc_n, ltt_t0, *rest = arguments
    return (sc_t0 - epoch, sc_dt, sc_n, ltt_t0 - epoch, *rest)


def response_at_epoch(waveform, times, knots, amps, phases, sky, fill_splines):
    """Fit/project on the local clock, then fit the output on its original labels."""
    from contextlib import nullcontext
    from .tdionfly import TDTDIonTheFly, TDTDIOutput, waveform_stream

    epoch = waveform.response_epoch
    guard = waveform_stream(waveform.xp) if hasattr(waveform.xp, "cuda") else nullcontext()
    with guard:
        generator = TDTDIonTheFly(
            times - epoch, amps, phases, t_input=knots - epoch, _orbit_epoch=epoch,
            sampling_frequency=waveform.sampling_frequency, num_sub=times.shape[0],
            tdi_config=waveform.tdi_config, orbits=waveform.orbits, force_backend=waveform.force_backend,
        )
        raw = generator(*sky, return_spline=False)
        return TDTDIOutput(times, raw.tdi_amp, raw.tdi_phase, raw.phase_ref,
                           fill_splines=fill_splines, force_backend=waveform.force_backend)
