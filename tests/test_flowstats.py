"""Per-iteration counts of a flow move, per source (lisatools.globalfit.moves.flowstats)."""
from __future__ import annotations

import numpy as np

from lisatools.globalfit.moves.flowstats import FlowStats, fit_summary_lines


def test_counts_cold_chain_and_voids():
    stats = FlowStats(ntemps=2)
    factors = np.array([[0.3, -np.inf, np.nan, -1.0], [np.nan, np.nan, 0.0, 0.0]])
    keep = np.array([[True, False, False, False], [False, False, True, False]])
    stats.add(5, factors, keep)
    stats.add(5, factors, keep)
    s = stats.summary()
    assert s["sources"][5] == {"cold_proposed": 8, "cold_no_mode": 2, "cold_accepted": 2}
    np.testing.assert_allclose(s["void_share"], [0.25, 0.5])
    np.testing.assert_allclose(s["no_mode_share"], [0.25, 0.0])


def test_sources_are_counted_separately_and_listed_in_order():
    stats = FlowStats(ntemps=1)
    stats.add(7, np.array([[0.0, 0.0]]), np.array([[True, True]]))
    stats.add(2, np.array([[0.0, -np.inf]]), np.array([[False, False]]))
    s = stats.summary()
    assert list(s["sources"]) == [2, 7]
    assert s["sources"][7] == {"cold_proposed": 2, "cold_no_mode": 0, "cold_accepted": 2}
    assert s["sources"][2] == {"cold_proposed": 2, "cold_no_mode": 1, "cold_accepted": 0}


def test_lines_have_the_documented_format():
    stats = FlowStats(ntemps=2)
    stats.add(5, np.array([[0.3, -np.inf], [0.0, np.nan]]), np.array([[True, False], [False, False]]))
    assert stats.lines("mbh") == [
        "mbh flow move source 5: accepted 1/1 with a mode (1.0000), without a mode 1/2",
        "mbh flow move void draws per temperature: 0.000 0.500",
        "mbh flow move walkers without a mode per temperature: 0.500 0.000",
    ]


def test_hot_walkers_without_a_mode_are_reported():
    # hot walkers roam: the share the flow cannot move, per temperature, over all sources
    stats = FlowStats(ntemps=3)
    factors = np.array([[0.0, 0.0, 0.0, 0.0], [-np.inf, 0.0, 0.0, 0.0], [-np.inf, -np.inf, -np.inf, np.nan]])
    stats.add(0, factors, np.zeros((3, 4), dtype=bool))
    stats.add(1, np.zeros((3, 4)), np.zeros((3, 4), dtype=bool))
    np.testing.assert_allclose(stats.summary()["no_mode_share"], [0.0, 0.125, 0.375])
    assert stats.lines("mbh")[-1] == "mbh flow move walkers without a mode per temperature: 0.000 0.125 0.375"


def test_rate_is_nan_when_no_walker_has_a_mode():
    stats = FlowStats(ntemps=1)
    stats.add(3, np.array([[-np.inf, -np.inf]]), np.array([[False, False]]))
    assert stats.lines("mbh")[0] == "mbh flow move source 3: accepted 0/0 with a mode (nan), without a mode 2/2"


def test_reset_and_empty():
    stats = FlowStats(ntemps=3)
    assert stats.lines("mbh") == []
    stats.add(0, np.zeros((3, 2)), np.ones((3, 2), dtype=bool))
    stats.reset()
    assert stats.summary()["sources"] == {}
    assert stats.lines("mbh") == []


def test_fit_summary_lines():
    summary = {3: {"rows": 500, "modes": [300, 150], "far": [2, 0], "no_mode": 48, "cuts": {8: 1, 9: 1}}}
    assert fit_summary_lines("mbh", 7, summary) == [
        "mbh flow fit v7 source 3: modes [300, 150] far [2, 0] no mode 48 cuts {8: 1, 9: 1}"
    ]


def test_fit_line_says_when_a_source_has_one_map_for_want_of_rows():
    # no cell holds enough rows yet: one map on all rows, as plain whitening. The line says so, with the cuts found
    summary = {
        7: {"rows": 154, "modes": [154], "far": [0], "no_mode": 0, "cuts": {}, "fallback": True, "cuts_found": {9: 1}},
        8: {"rows": 154, "modes": [154], "far": [0], "no_mode": 0, "cuts": {}, "fallback": False, "cuts_found": {}},
        9: {"rows": 154, "modes": [154], "far": [0], "no_mode": 0, "cuts": {}, "fallback": True},  # an older Eryn
    }
    assert fit_summary_lines("mbh", 3, summary) == [
        "mbh flow fit v3 source 7: modes [154] far [0] no mode 0 cuts {} (no cell is a mode yet: one map; cuts found {9: 1})",
        "mbh flow fit v3 source 8: modes [154] far [0] no mode 0 cuts {}",
        "mbh flow fit v3 source 9: modes [154] far [0] no mode 0 cuts {} (no cell is a mode yet: one map)",
    ]
