"""What a run needs besides its state, so that it goes on after a restart as if it had not stopped.

The state has the parameters, the temperatures and the log-likelihoods. Some operators remember more from one
step to the next: a table of step sizes that serves for ten steps, how far the adaptation of the temperatures
has come, when something that is done now and then is due. And the random numbers go on from where they are.

An operator hands out what it remembers in
:meth:`~lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.for_restart`, and gets it back in
:meth:`~lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.after_restart`. Both return or take two dicts
of numbers, short texts and arrays:

* ``shared``: the same on every rank. The one of the head is kept, and every rank gets it back.
* ``own``: what belongs to the walkers of a rank. Each rank gets back its own, if the walkers are divided as
  before. If not, it is left out, and the operator begins it anew.

The head collects this from all ranks whenever a row is saved, and it goes into the store with the row
(:func:`~lisatools.globalfit.store_record.write_restart`). It counts only together with that row: a store that was
written by an older version, or brought back to an earlier row, has nothing to offer, and its operators begin anew.

Not kept: the random numbers of CuPy, and what the operators of the galactic binaries remember. A run with these
goes on after a restart correctly, but not with the same numbers.
"""

from __future__ import annotations

import logging

import numpy as np

from ..utils.utility import asnumpy
from .branchview import had_for_restart, take_back_had

logger = logging.getLogger(__name__)

__all__ = ["RESTART_OP", "RestartValues"]

#: The command with which the head asks the other ranks for their part.
RESTART_OP = "for_restart"


class RestartValues:
    """Collects and hands back what the operators of a run remember, on one rank.

    Args:
        recipe: The recipe of the run, with its operators built.
        layout: How the walkers are divided (:class:`~lisatools.globalfit.communication.ranks.WalkerBlockLayout`).
        rank: This rank.
        seed: ``general.random_seed``. The random numbers are not handed back to a run with another one.
        containers: The residuals of this rank. They know which sources an operator with ``stay_open`` has had.
        random: The generator that the operators of this rank get as ``model.random``. ``None`` on the head, where
            the sampler keeps it in the store itself.
    """

    def __init__(self, recipe, layout, rank, seed=None, containers=None, random=None):
        self.recipe, self.rank, self.seed, self.random = recipe, int(rank), seed, random
        self.containers = containers
        ranks = list(layout.compute_ranks)
        self.place = str(ranks.index(self.rank))
        self.walkers = " ".join("{}-{}".format(*layout.block_of(r)) for r in ranks)
        self.failed = set()

    def collect(self, fanout=None):
        """On the head: everything, for the row that is about to be saved.

        Args:
            fanout (WalkerFanout, optional): To reach the other ranks.
        """
        shared, own = self.collect_here()
        if fanout is None or fanout.single:
            own = {self.place: own}
        else:
            places = {r: str(i) for i, r in enumerate(fanout.layout.compute_ranks)}
            own = fanout.run(RESTART_OP, per_rank_payload=lambda *_: None, local_body=lambda *_: own,
                             merge=lambda parts: {places[r]: part for r, part in parts.items()})
        return {"walkers": self.walkers, "shared": shared, "ranks": own}

    def collect_here(self):
        """``(shared, own)`` of this rank, each ``{operator: dict}``."""
        shared, own = {}, {"random numbers": _numbers_now(self.seed, self.random),
                           "sources that were handed over": had_for_restart(self.containers)}
        for name, operator in _operators(self.recipe).items():
            if name in self.failed:
                continue
            try:
                parts = _ask(operator)
            except Exception:  # noqa: BLE001 -- a row is saved in any case
                self.failed.add(name)
                logger.warning("[RESTART] %s could not say what it remembers. The store goes on without it: after a "
                               "restart this operator begins anew.", name, exc_info=True)
                continue
            for all_of_it, part in zip((shared, own), parts):
                if part:
                    all_of_it[name] = part
        return shared, own

    def hand_back(self, values):
        """Give the operators of this rank back what :meth:`collect` has collected, just before the first step."""
        if not values:
            return
        own = values["ranks"][self.place] if values["walkers"] == self.walkers else {}
        for name, operator in _operators(self.recipe).items():
            parts = values["shared"].get(name, {}), own.get(name, {})
            if any(parts):
                try:
                    _give(operator, *parts)
                except Exception:  # noqa: BLE001 -- it can always begin anew
                    logger.warning("[RESTART] %s cannot use what the store has of it, and begins anew.", name,
                                   exc_info=True)
        take_back_had(self.containers, own.get("sources that were handed over", {}))
        _numbers_as_then(own.get("random numbers"), self.seed, self.random)

    def describe(self, values):
        """For the log of a run that goes on: what :meth:`hand_back` can do with ``values``."""
        if not values:
            return ("The store does not say what the operators remembered at the last row. They begin as in a new "
                    "run: tables of step sizes, clocks of the temperatures, random numbers.")
        if values["walkers"] != self.walkers:
            return (f"The walkers were divided over the ranks in another way ({values['walkers']}; now {self.walkers}). "
                    "The clocks of the temperatures go on, and the tables of step sizes and the random numbers begin "
                    "as in a new run.")
        binaries = any(getattr(operator, "branch_name", None) == "gb" for operator in _operators(self.recipe).values())
        return ("The operators and the random numbers go on from where they were at the last row."
                + (" Only the operators of the galactic binaries begin as in a new run." if binaries else ""))


def _operators(recipe):
    """``{name: operator}``, the same names on every rank: each object once, and the stages themselves."""
    found, seen = {}, set()

    def visit(move, stage):
        move = move[0] if isinstance(move, tuple) else move
        if id(move) in seen:
            return
        seen.add(id(move))
        name = str(getattr(move, "gf_move_name", None) or type(move).__name__).replace("/", "_")
        if getattr(move, "gf_is_stage_combine", False):
            name = f"stage {stage}"
        elif name in found:
            name = f"{name} of stage {stage}"
        found.setdefault(name, move)
        for inner in getattr(move, "moves", None) or [] if hasattr(move, "gf_move_every") else []:
            visit(inner, stage)

    for step in getattr(recipe, "recipe", None) or []:
        stage = str(step.get("name") if isinstance(step, dict) else None).replace("/", "_")
        try:
            moves = (step.get("adjust") if isinstance(step, dict) else step).moves
        except (AttributeError, ValueError):  # a step without operators
            continue
        for move in moves:
            visit(move, stage)
    return found


# ----------------------------------------------------------------------
# Random numbers
# ----------------------------------------------------------------------


def _numbers_now(seed, random):
    """Where the random numbers of this process are: those of NumPy, and ``random``."""
    def now(generator):
        state = generator.get_state()
        if not isinstance(state, tuple):  # somebody has given NumPy another kind of generator
            return None
        return {"key": np.array(state[1]), "place": np.array(state[2:], dtype=float)}

    return {"seed": None if seed is None else int(seed), "numpy": now(np.random),
            "operators": None if random is None else now(random)}


def _numbers_as_then(then, seed, random):
    """Go on with the random numbers of :func:`_numbers_now`, unless the run has another seed now."""
    if not then or then["seed"] != (None if seed is None else int(seed)):
        return
    for generator, kept in ((np.random, then["numpy"]), (random, then["operators"])):
        if generator is not None and kept is not None:
            place, has_gauss, gauss = kept["place"]
            generator.set_state(("MT19937", kept["key"], int(place), int(has_gauss), float(gauss)))


# ----------------------------------------------------------------------
# The verification binaries. tools/split_gb_moves.py writes the files in moves/gb, so this pair stands here for
# now; its place is in VGBSpecialStretchMove.
# ----------------------------------------------------------------------


def _ask(operator):
    """``operator.for_restart()``; two empty dicts for an operator that has none."""
    if getattr(operator, "branch_name", None) == "vgb" and hasattr(operator, "_kept_matrices"):
        return _vgb_for_restart(operator)
    return operator.for_restart() if hasattr(operator, "for_restart") else ({}, {})


def _give(operator, shared, own):
    """``operator.after_restart(shared, own)``."""
    if getattr(operator, "branch_name", None) == "vgb" and hasattr(operator, "_kept_matrices"):
        _vgb_after_restart(operator, shared, own)
    else:
        operator.after_restart(shared, own)


#: The matrices that an estimation stage keeps, and what goes with them (``VGBSpecialStretchMove._kept_matrices``).
_KEPT = ("taken", "steps", "rho", "chol", "table")


def _vgb_steps(move):
    """What the kept matrices depend on, apart from the shape."""
    return f"{move._inmodel_kind()}, {move._obs_eigen_mode()}"


def _vgb_for_restart(move):
    """The counters of the operator, and the matrices that it keeps through an estimation stage."""
    shared = {"time": int(move.time), "proposals": int(move.num_proposals),
              "proposals of the branch": int(move._branch_propose_counts.get("vgb", 0)),
              "last swaps of the branch": move._branch_last_temper.get("vgb")}
    own = {"accepted": np.asarray(asnumpy(move.accepted), dtype=float)}
    kept, swaps = getattr(move, "_kept", None), getattr(move, "_temper_rng", None)
    if kept is not None and kept["chol"] is not None:
        own["matrices"] = {"stage": kept["stage"], "steps": _vgb_steps(move),
                           "scales": asnumpy(move._proposal_param_scales),
                           **{f"kept {k}": None if kept[k] is None else asnumpy(kept[k]) for k in _KEPT}}
    if swaps is not None:
        state = swaps.bit_generator.state
        words = [state["state"][k] >> shift & (2**64 - 1) for k in ("state", "inc") for shift in (64, 0)]
        own["swaps"] = np.array([*words, state["has_uint32"], state["uinteger"]], dtype=np.uint64)
    return shared, own


def _vgb_after_restart(move, shared, own):
    """The counterpart of :func:`_vgb_for_restart`."""
    move.time, move.num_proposals = shared["time"], shared["proposals"]
    move._branch_propose_counts["vgb"] = shared["proposals of the branch"]
    if shared["last swaps of the branch"] is not None:
        move._branch_last_temper["vgb"] = shared["last swaps of the branch"]
    if np.shape(own.get("accepted")) == np.shape(move.accepted):
        move.accepted = own["accepted"]  # else the fraction of the accepted steps would be wrong
    kept, swaps = own.get("matrices"), own.get("swaps")
    if kept is not None and kept["steps"] == _vgb_steps(move):
        move._kept = {"stage": kept["stage"], **{
            k: None if kept[f"kept {k}"] is None else move.xp.asarray(kept[f"kept {k}"]) for k in _KEPT}}
        # these two come with a new matrix, and now there may be none
        move._proposal_param_scales = move.xp.asarray(kept["scales"])
        if move._kept["table"] is not None:
            move._obs_eigen_table = move.xp.full_like(move._kept["table"], move.xp.nan)
    if swaps is not None:
        words = [int(word) for word in swaps]
        generator = np.random.default_rng(0)
        generator.bit_generator.state = {
            "bit_generator": "PCG64", "has_uint32": words[4], "uinteger": words[5],
            "state": {"state": words[0] << 64 | words[1], "inc": words[2] << 64 | words[3]}}
        move._temper_rng = generator
