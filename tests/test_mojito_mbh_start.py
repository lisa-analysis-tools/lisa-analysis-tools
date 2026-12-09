"""The automatic Mojito start must leave the complete onset ramp before the data."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts.validation import mojito_sources as ms


def source():
    return SimpleNamespace(dt=2.5, theta=(1.0,), t_event=2e7, t0=1.8e7)


def probe(src, start):
    return SimpleNamespace(
        get_amp_phase=lambda *_: (np.array([[src.t0 - src.t_event + start]]), None, None),
        onset_taper_time=3000.0,
        tdi_buffer_time=600.0,
    )


def test_retry_if_either_cadence_starts_late():
    src = source()
    attempts = []

    def build(src, orbit, *, sampling_dt, lead):
        attempts.append((sampling_dt, lead))
        start = 1.5 * ms.DAY if sampling_dt == 5 and lead == 3 * ms.DAY else -ms.DAY
        return probe(src, start)

    with patch.object(ms, "mbh_waveform", side_effect=build):
        lead = ms.verified_mbh_lead(src, 5)
    assert lead > 3 * ms.DAY
    assert attempts == [(dt, trial) for trial in (3 * ms.DAY, lead) for dt in (2.5, 5)]


def test_keep_valid_start_and_only_probe_distinct_cadences():
    src = source()
    with patch.object(ms, "mbh_waveform", return_value=probe(src, -ms.DAY)) as build:
        assert ms.verified_mbh_lead(src, src.dt) == 3 * ms.DAY
    assert build.call_count == 1


@pytest.mark.parametrize("start", [np.nan, 0.0, -2000.0])
def test_report_unverifiable_start(start):
    src = source()
    with patch.object(ms, "mbh_waveform", return_value=probe(src, start)):
        with pytest.raises(ValueError, match="onset"):
            ms.verified_mbh_lead(src, None)
