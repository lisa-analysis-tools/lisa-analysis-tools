"""The former path of :mod:`lisatools.globalfit.moves.gb.chol_cache`: both names give the same module."""

import sys
from typing import TYPE_CHECKING

from .gb import chol_cache

if TYPE_CHECKING:
    from .gb.chol_cache import *  # noqa: F401,F403

sys.modules[__name__] = chol_cache
