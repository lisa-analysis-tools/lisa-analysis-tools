"""The former path of :mod:`lisatools.globalfit.moves.gb.bands`: both names give the same module."""

import sys
from typing import TYPE_CHECKING

from .gb import bands

if TYPE_CHECKING:
    from .gb.bands import *  # noqa: F401,F403

sys.modules[__name__] = bands
