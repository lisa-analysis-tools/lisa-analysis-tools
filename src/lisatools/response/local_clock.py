"""Coordinates used only inside the delayed response, in detector seconds."""
from math import isfinite
from numbers import Real

import numpy as np

from ..utils.utility import asnumpy

MERGER_DAY = "merger_day"


def epoch_setting(value):
    """A waveform's ``response_epoch``: :data:`MERGER_DAY` (each parameter row on the day boundary
    nearest its own merger), a fixed origin in absolute seconds, or ``None`` (the ordinary clock)."""
    if isinstance(value, str):
        if value == MERGER_DAY:
            return MERGER_DAY
        raise ValueError(
            f"response_epoch must be '{MERGER_DAY}', a finite scalar in absolute seconds or None"
        )
    return fixed_epoch(value)


def merger_day_origin(waveform_t0, merger_time):
    """Host ``float64`` origins ``(rows,)``: the day boundary nearest each row's absolute merger
    ``waveform_t0 + merger_time`` (``np.rint``: a tie goes to the even day). ``merger_time`` is a
    scalar or an array (0-d or 1-d, NumPy or CuPy)."""
    merger = np.atleast_1d(np.array(asnumpy(merger_time), dtype=np.float64))
    return np.rint((waveform_t0 + merger) / 86400.0) * 86400.0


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


def response_at_epoch(waveform, times, knots, amps, phases, sky, fill_splines, epoch):
    """Fit/project on the local clock with origin ``epoch`` (absolute seconds), then fit the output
    on its original labels."""
    from contextlib import nullcontext
    from .tdionfly import TDTDIonTheFly, TDTDIOutput, waveform_stream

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
