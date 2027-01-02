"""The notice that the global fit is experimental, given once when it is first imported."""

import warnings

from ..utils.env_register import read_env
from ..utils.exceptions import ExperimentalWarning

#: Where the MPI launchers and Slurm put the number of a process.
_RANK_VARIABLES = ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK", "SLURM_PROCID")


def warn_experimental() -> None:
    """Warn, unless this is a further process of an MPI job (rank 1, 2, ...)."""
    ranks = (read_env(name, None) for name in _RANK_VARIABLES)
    rank = next((rank for rank in ranks if rank is not None), "0")
    if rank == "0":
        warnings.warn(
            "lisatools.globalfit is experimental: its interface may change in any release. "
            "See the page \"Stability\" of the documentation, also for how to silence this.",
            ExperimentalWarning, stacklevel=3)
