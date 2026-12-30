"""Get the tutorials that the documentation shows.

    python docs/fetch_latw.py

Copies the notebooks ``NOTEBOOKS`` of the LISA Analysis Tools Workshop (LATW) into
``docs/source/latw/``, at the commit that ``docs/latw_ref.txt`` names. Run it before
``sphinx-build``. It needs the network, and stops with an error if anything is missing.

The site shows the outputs that are stored in the notebooks; it does not run them. So before you
name another commit, look at its outputs: they become public pages.
"""

import os
import shutil
import subprocess
import sys
import tempfile

LATW_REPO = "https://github.com/lisa-analysis-tools/LATW"
DOCS = os.path.dirname(os.path.abspath(__file__))
#: Not among them: 09, which was made from data that are not public.
NOTEBOOKS = [
    "00_SetupAndAtlas.ipynb",
    "01_GlobalFitQuickstart.ipynb",
    "02_StockGlobalFitsInDepth.ipynb",
    "03_StockGlobalFitGallery.ipynb",
    "04_Foundations.ipynb",
    "05_ResponseAndTDI.ipynb",
    "06_SourceWaveforms.ipynb",
    "07_ErynSmallToLarge.ipynb",
    "08_BackendsAndDevWorkflow.ipynb",
    "10_JointEMGW.ipynb",
]


def wanted_commit():
    """The full commit hash in ``docs/latw_ref.txt``."""
    with open(os.path.join(DOCS, "latw_ref.txt"), encoding="utf-8") as handle:
        return handle.read().strip()


def fetched_commit(folder=os.path.join(DOCS, "source", "latw")):
    """The commit of the notebooks that are there, or ``None``."""
    try:
        with open(os.path.join(folder, "COMMIT"), encoding="utf-8") as handle:
            return handle.read().strip()
    except FileNotFoundError:
        return None


def fetch(folder=os.path.join(DOCS, "source", "latw"), repository=LATW_REPO):
    """Replace ``folder`` by the notebooks at the wanted commit.

    Raises:
        subprocess.CalledProcessError: The commit could not be fetched.
        FileNotFoundError: One of ``NOTEBOOKS`` is not in that commit.
    """
    commit = wanted_commit()
    with tempfile.TemporaryDirectory(prefix="latw_") as tmp:
        for command in (
            ["init", "--quiet"],
            ["fetch", "--quiet", "--depth", "1", repository, commit],
            ["checkout", "--quiet", "FETCH_HEAD"],
        ):
            subprocess.run(["git", "-C", tmp, *command], check=True)
        sources = [os.path.join(tmp, "tutorials", name) for name in NOTEBOOKS]
        for source in sources:
            if not os.path.isfile(source):
                raise FileNotFoundError(
                    f"{os.path.basename(source)} is not in LATW at {commit}. Correct NOTEBOOKS "
                    "in docs/fetch_latw.py and the list in docs/source/index.rst."
                )
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        for source in sources:
            shutil.copy(source, folder)
    with open(os.path.join(folder, "COMMIT"), "w", encoding="utf-8") as handle:
        handle.write(commit + "\n")
    print(f"{len(NOTEBOOKS)} tutorials of LATW {commit[:7]} are in {folder}")


if __name__ == "__main__":
    try:
        fetch()
    except (subprocess.CalledProcessError, OSError) as error:
        sys.exit(f"The tutorials were not fetched: {error}")
