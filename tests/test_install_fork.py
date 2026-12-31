"""install.sh with packages from a fork. `git` and `pip` are stubs that note their arguments."""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent

GIT = """#!/bin/sh
echo "git $*" >> "$LOG"
case "$*" in
    clone*) name=$(basename "$2" .git); mkdir "$name"; echo "$2" > "$name/origin" ;;
    *"remote get-url origin") cat "$2/origin" ;;
esac
"""
PIP = """#!/bin/sh
echo "pip $* in $(basename "$PWD")" >> "$LOG"
"""


@unittest.skipUnless(os.name == "posix" and (REPO / "install.sh").exists(), "needs a checkout")
class InstallForkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        lat = self.root / "LISAanalysistools"
        (lat / "constraints").mkdir(parents=True)
        shutil.copy(REPO / "install.sh", lat)
        shutil.copy(REPO / "constraints" / "sprint.txt", lat / "constraints")
        (self.root / "bin").mkdir()
        for name, text in (("git", GIT), ("pip", PIP)):
            (self.root / "bin" / name).write_text(text)
            (self.root / "bin" / name).chmod(0o755)

    def install(self, *args, **settings):
        """Run it. Returns what was cloned, the branch of each package, and the whole result."""
        log = self.root / "log"
        log.write_text("")
        env = {"PATH": f"{self.root / 'bin'}:/usr/bin:/bin", "LOG": str(log), **settings}
        done = subprocess.run(["bash", str(self.root / "LISAanalysistools" / "install.sh"), *args],
                              env=env, capture_output=True, text=True)
        calls = log.read_text().splitlines()
        cloned = [x.removeprefix("git clone https://github.com/") for x in calls if " clone " in x]
        pulled = {pathlib.Path(x.split()[2]).name: x.split()[-1] for x in calls if " pull " in x}
        return cloned, pulled, done

    def test_without_the_settings_all_is_as_usual(self):
        cloned, pulled, done = self.install()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(cloned, [
            *(f"lisa-analysis-tools/{name}.git"
              for name in ("GPUBackendTools", "Eryn", "BBHx", "GBGPU", "LATW")),
            "BlackHolePerturbationToolkit/FastEMRIWaveforms.git"])
        self.assertEqual(pulled, {
            "GPUBackendTools": "spline", "Eryn": "dev", "LISAanalysistools": "dev", "BBHx": "dev",
            "GBGPU": "dev", "LATW": "dev", "FastEMRIWaveforms": "gpu_backend"})
        self.assertNotIn("fork", done.stdout)

    def test_two_packages_from_a_fork(self):
        cloned, pulled, done = self.install(FORK_ORG="group", FORKED="GBGPU\n Eryn")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x for x in cloned if x.startswith("group/")],
                         ["group/Eryn.git", "group/GBGPU.git"])
        self.assertEqual(len(cloned), 6)
        self.assertEqual(pulled["GBGPU"], "dev")

    def test_a_branch_of_the_fork(self):
        _, pulled, done = self.install(
            FORK_ORG="group", FORK_BRANCH="ours", FORKED="lisa-analysis-tools GPUBackendTools LATW")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual({name for name, branch in pulled.items() if branch == "ours"},
                         {"LISAanalysistools", "GPUBackendTools", "LATW"})
        self.assertEqual((pulled["Eryn"], pulled["GBGPU"]), ("dev", "dev"))

    def test_a_folder_that_came_from_elsewhere(self):
        self.install("--pull-only")
        _, pulled, done = self.install("--pull-only", FORK_ORG="group", FORKED="GBGPU")
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("GBGPU", pulled)
        self.assertIn("remote set-url origin https://github.com/group/GBGPU.git", done.stderr)
        # GitHub takes capital and small letters for the same, and there are two kinds of address
        for address in ("https://github.com/Group/GBGPU.git", "git@github.com:group/GBGPU.git"):
            (self.root / "GBGPU" / "origin").write_text(address + "\n")
            _, pulled, done = self.install("--pull-only", FORK_ORG="group", FORKED="GBGPU")
            self.assertEqual((done.returncode, pulled["GBGPU"]), (0, "dev"), done.stderr)

    def test_settings_that_make_no_sense(self):
        for settings in ({"FORKED": "GBGPU"}, {"FORK_ORG": "group"}, {"FORK_BRANCH": "ours"},
                         {"FORK_ORG": "group", "FORKED": "gbgpu"},
                         {"FORK_ORG": "group", "FORKED": "GBGPU,Eryn"}):
            cloned, pulled, done = self.install(**settings)
            self.assertEqual((done.returncode, cloned, pulled), (1, [], {}), settings)
            self.assertIn("ERROR: FORK", done.stderr)


if __name__ == "__main__":
    unittest.main()
