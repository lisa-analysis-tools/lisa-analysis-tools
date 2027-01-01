"""``python -m lisatools.globalfit.staged``: see :func:`.command.command`."""

import sys

from .command import command

if __name__ == "__main__":
    sys.exit(command())
