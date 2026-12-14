from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import emri_run2_timing as bench

sys.path.pop(0)


@pytest.mark.parametrize("method,misplace", [("dense", False), ("direct", False), ("direct", True)])
def test_timing_validates_singletons_and_routes(monkeypatch, method, misplace):
    class Waveform:
        xp = np
        store = np.zeros(1)

        def __call__(self, value):
            param = np.atleast_1d(value)
            if len(param) == 1:  # scalar calls share storage, as a generator is allowed to do
                self.store[:] = param
                param = self.store
            start = np.zeros(len(param))
            if misplace and len(param) > 1:
                start[-1] = 1.0
            return param[:, None, None, None], np.zeros(len(param)), start

    proposals = [("random 0", 1, [1.0]), ("random 0", 10, [2.0])]
    monkeypatch.setattr(
        bench.sweep,
        "prepare",
        lambda _: (SimpleNamespace(index=0), Waveform(), None, proposals, {}, lambda: None, {}),
    )
    monkeypatch.setattr(bench.sweep, "proposals", lambda *_: ([], {}))
    args = SimpleNamespace(
        method=method, backend="cpu", correction_backend="array", track_backend="native",
        repeat=1, batches=[1, 4]
    )
    records = []
    if misplace:
        with pytest.raises(ValueError, match="differs"):
            bench.run(args, records.append)
        assert records[-1]["identical"] is False
    else:
        bench.run(args, records.append)
        assert records[-1]["kind"] == "complete"
        assert [r["reasons"] for r in records if r["kind"] == "timing"] == [
            [method],
            [method],
            [method] * 4,
        ]
