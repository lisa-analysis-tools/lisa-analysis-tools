"""The add/remove move reports its flow moves: counts per source, the trainer's rows, the transform's fit."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from eryn.moves import StretchMove
from eryn.prior import ProbDistContainer, uniform_dist

from lisatools.globalfit.moves.addremovemove import ResidualAddOneRemoveOneMove
from lisatools.globalfit.moves.flowstats import FlowStats
from lisatools.utils.utility import set_attribute

NTEMPS, NWALKERS, NLEAVES, NDIM = 4, 6, 2, 3
SUMMARY = {3: {"rows": 500, "modes": [300, 150], "far": [2, 0], "no_mode": 48, "cuts": {8: 1, 9: 1}}}
FIT_LINE = "gb flow fit v3 source 3: modes [300, 150] far [2, 0] no mode 48 cuts {8: 1, 9: 1}"
LOGGER = "lisatools.globalfit.moves.addremovemove"


def _build_move():
    """The move with inert collaborators: ``__init__`` only stores them (and checks the prior's dimension)."""
    return ResidualAddOneRemoveOneMove(
        branch_name="gb",
        coords_shape=(NTEMPS, NWALKERS, NLEAVES, NDIM),
        waveform_gen=lambda *args, **kwargs: None,
        waveform_gen_kwargs={},
        waveform_like_kwargs={},
        acs=None,
        num_repeats=1,
        transform_fn=None,
        priors={"gb": ProbDistContainer({i: uniform_dist(0.0, 1.0) for i in range(NDIM)})},
        inner_moves=[StretchMove()],
    )


def _flow_move(version, summary=SUMMARY):
    transform = SimpleNamespace() if summary is None else SimpleNamespace(fit_summary=summary)
    return SimpleNamespace(_loaded_version=version, flow=SimpleNamespace(data_transform=transform))


def test_the_move_keeps_flow_statistics_for_its_temperatures():
    move = _build_move()
    assert isinstance(move._flow_stats, FlowStats)
    assert move._flow_stats.ntemps == NTEMPS


def test_buffer_dump_is_off_by_default_and_settable_as_a_stage_attribute(tmp_path):
    move = _build_move()
    assert move.flow_buffer_dump_dir is None
    set_attribute(move, "flow_buffer_dump_dir", str(tmp_path))
    assert move.flow_buffer_dump_dir == str(tmp_path)


def test_dump_writes_the_rows_of_every_source_in_order(tmp_path):
    move = _build_move()
    rows = {1: np.full((4, NWALKERS, NDIM), 1.0), 0: np.full((4, NWALKERS, NDIM), 0.0)}
    move._dump_flow_buffer(rows)
    assert list(tmp_path.iterdir()) == []  # off: nothing written anywhere

    move.flow_buffer_dump_dir = str(tmp_path)
    move._dump_flow_buffer(rows)
    dumped = np.load(tmp_path / "gb_buffer_00000.npy")
    assert dumped.shape == (NLEAVES, 4, NWALKERS, NDIM)
    np.testing.assert_array_equal(dumped[0], 0.0)
    np.testing.assert_array_equal(dumped[1], 1.0)


def test_dump_creates_its_folder(tmp_path):
    move = _build_move()
    move.flow_buffer_dump_dir = str(tmp_path / "not" / "there" / "yet")
    move._iterations = 3
    move._dump_flow_buffer({0: np.zeros((2, NWALKERS, NDIM))})
    assert (tmp_path / "not" / "there" / "yet" / "gb_buffer_00003.npy").exists()


def test_fit_summary_is_logged_once_per_loaded_version(caplog):
    move = _build_move()
    flow_move = _flow_move(3)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        move._log_flow_fit(flow_move)
        move._log_flow_fit(flow_move)
    assert [r.getMessage() for r in caplog.records] == [FIT_LINE]

    caplog.clear()
    flow_move._loaded_version = 4
    with caplog.at_level(logging.INFO, logger=LOGGER):
        move._log_flow_fit(flow_move)
    assert [r.getMessage() for r in caplog.records] == [FIT_LINE.replace("v3", "v4")]


def test_a_transform_without_a_fit_summary_logs_nothing(caplog):
    move = _build_move()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        move._log_flow_fit(_flow_move(3, summary=None))
    assert caplog.records == []
