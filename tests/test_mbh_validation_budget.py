from types import SimpleNamespace

import numpy as np

from scripts.validation.heterodyned_templates import summarize


def test_budget_uses_unrounded_errors_at_each_scale():
    lines = []
    ctx = SimpleNamespace(
        table=lines.append, args=SimpleNamespace(source="mbh", noise="backend"), het64=None
    )
    rows = [
        dict(scale=1, path="heterodyned", forced=False, err=value)
        for value in (0.1, np.nextafter(0.1, 1.0), np.nan)
    ]
    rows.append(dict(scale=10, path="fallback: drift", forced=True, err=4.0, equal=True))
    summarize(ctx, rows, [1, 10])
    assert "  accepted MBHB errors above 0.1 or nonfinite: 2/3" in lines
    assert "  accepted MBHB errors above 0.1 or nonfinite: 0/0" in lines
