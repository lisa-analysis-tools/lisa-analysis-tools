"""The notice that the global fit is experimental, given once when it is first imported."""

import os
import warnings

from ..utils.exceptions import ExperimentalWarning

#: Where the MPI launchers and Slurm put the number of a process.
_RANK_VARIABLES = ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK", "SLURM_PROCID")


def warn_experimental() -> None:
    """Warn, unless this is a further process of an MPI job (rank 1, 2, ...)."""
    rank = next((os.environ[name] for name in _RANK_VARIABLES if name in os.environ), "0")
    if rank == "0":
        warnings.warn(
            "lisatools.globalfit is experimental: its interface may change in any release. "
            "See the page \"Stability\" of the documentation, also for how to silence this.",
            ExperimentalWarning, stacklevel=3)
