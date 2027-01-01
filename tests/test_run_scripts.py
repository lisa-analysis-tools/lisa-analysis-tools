"""scripts/runs: the launchers that it makes, what reaches the driver, and the checks before a job."""

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "scripts", "runs")


def load(name):
    spec = importlib.util.spec_from_file_location(f"run_scripts_{name}", os.path.join(RUNS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = load("launch")

#: stand-ins: sbatch runs the script as on the first node, python skips the checks inside the launcher, and
#: mpiexec writes down the environment that the driver would get
STANDINS = {
    "sbatch": """#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in
  --nodes=*) n=${1#*=};; --ntasks=*) t=${1#*=};; --gres=gpu:*) g=${1#*:};;
  --export=*) IFS=, read -ra kv <<< "${1#--export=}"; for x in "${kv[@]}"; do [ "$x" = ALL ] || export "$x"; done;;
  -*) ;; *) break;; esac; shift; done
export SLURM_JOB_ID=1 SLURM_NNODES=$n SLURM_NTASKS=$t SLURM_GPUS_ON_NODE=$g
exec bash "$@"
""",
    "python": '#!/bin/bash\n[ "$1" = - ] && cat > /dev/null; exit 0\n',
    "nvidia-smi": '#!/bin/bash\ncase "$*" in *memory.total\\ *) echo 81920;; esac\n',
    "mpiexec": '#!/bin/bash\nenv -0 > "$SEEN"\n',
}


class RunScripts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="run_scripts_")
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        os.makedirs(os.path.join(self.folder, "bin"))
        for name, text in {**STANDINS, "activate": f"export PATH={self.folder}/bin:$PATH\n"}.items():
            path = os.path.join(self.folder, "bin", name)
            with open(path, "w") as f:
                f.write(text)
            os.chmod(path, 0o755)
        self.site = dict(activate=os.path.join(self.folder, "bin", "activate"), before="", sbatch="--account=me",
                         output=self.folder, mojito=self.folder, partition="two", partition_two_nodes="four",
                         gpu_memory="80", nine_month="nine", six_month="six")
        self.site_file = os.path.join(self.folder, "site.cfg")
        with open(self.site_file, "w") as f:
            f.write("[site]\n" + "".join(f"{k} = {v}\n" for k, v in self.site.items()))

    def call(self, *arguments, **environment):
        """``launch.py`` with these arguments; what it prints."""
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["launch.py", *arguments, "--site", self.site_file]), \
                mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(out):
            launch.main()
        return out.getvalue()

    def driver_environment(self, *arguments, **environment):
        """Submit to the stand-ins; the environment that the driver gets."""
        seen = os.path.join(self.folder, "seen")
        path = os.path.join(self.folder, "bin") + os.pathsep + os.environ["PATH"]
        run = subprocess.run

        def quiet(command, **more):    # no pipe: a `sleep` of the launcher would hold it for 30 s
            no = subprocess.DEVNULL if str(command[0]).endswith("launcher.sh") else None
            return run(command, **more, stdout=no, stderr=no)

        with mock.patch.object(launch.subprocess, "run", quiet):
            self.call(*arguments, SEEN=seen, PATH=path, **environment)
        with open(seen) as f:
            return dict(x.split("=", 1) for x in f.read().split("\0") if "=" in x)

    def test_the_three_month_run(self):
        env = self.driver_environment("run", "3mo", EMRI_EPS="1e-3", GB_PERMUTE_EVERY="7")
        meant = dict(TOBS_TARGET="7776000", NWALKERS="4", GPUS="0,1", GB_PE_RJ_FSTAT_RESIDUAL_SPLIT="1",
                     PSD_INNER_MOVE_KIND="eigen", GALFOR_INNER_MOVE_KIND="eigen", MBH_PERMUTE_EVERY="0",
                     BASE_FILE_NAME="gf_prod_3mo", FILE_STORE_DIR=os.path.join(self.folder, "gf_prod_3mo_walkers4") + "/")
        self.assertEqual({k: env.get(k) for k in meant}, meant)
        for name in ("EMRI_EPS", "GB_PERMUTE_EVERY"):
            self.assertNotIn(name, env, "a setting of the shell went into the run")

    def test_a_setting_of_the_run(self):
        self.assertEqual(self.driver_environment("run", "3mo", "--set", "EMRI_EPS=1e-4")["EMRI_EPS"], "1e-4")

    def test_every_launcher_can_be_made(self):
        for run in launch.RUNS:
            for walkers, gpus in ((4, 2), (4, 4), (32, 2)):
                sets = launch.settings_for(run, 80, walkers, gpus)
                text, changes = launch.launcher(self.site, run, "name", sets)
                self.assertEqual(subprocess.run(["bash", "-n"], input=text, text=True).returncode, 0)
                # a setting that nobody reads would be given for nothing
                with open(launch.KNOWN) as f:
                    known = f.read()
                for name in set(sets) - launch.exports(text):
                    self.assertIn(f'"{name}"', known, f"{name} is neither in the launcher nor read by lisatools")
                self.assertNotIn("/shared/", "\n".join(x for x in changes.split("\n") if x.startswith("+")))

    def test_the_copy_of_the_nine_month_run_starts_its_noise_from_itself(self):
        """Without a start the recipe has two noise stages more than the store, which refuses it."""
        self.call("continue", "--dry")
        with open(os.path.join(self.folder, "gf_prod_9mo_memory_walkers4", "changes.txt")) as f:
            own = os.path.join(self.folder, "gf_prod_9mo_memory_walkers4", launch.STORE)
            self.assertIn(f"GF_SEED_STORE={own}", f.read())

    def test_other_settings_than_at_the_start(self):
        store = os.path.join(self.folder, "gf_prod_3mo_walkers4", "gf_prod_3mo_testing.h5")
        self.driver_environment("run", "3mo", "--set", "EMRI_EPS=1e-4")
        self.call("run", "3mo", "--dry")                      # no store: nothing has run yet
        open(store, "w").close()
        with self.assertRaisesRegex(SystemExit, "EMRI_EPS: 1e-4 -> -"):
            self.call("run", "3mo", "--dry")
        self.call("run", "3mo", "--dry", "--changed")
        with self.assertRaisesRegex(SystemExit, "EMRI_EPS: 1e-4 -> -"):
            self.call("run", "3mo", "--dry")                  # --dry has changed nothing
        self.driver_environment("run", "3mo", "--changed")
        self.call("run", "3mo", "--dry")

    def test_one_job_at_a_time(self):
        path = os.path.join(self.folder, "bin", "squeue")
        with open(path, "w") as f:
            f.write('#!/bin/bash\n[[ "$*" = *"--name r3mo_walkers4 "* ]] && echo "17 RUNNING"\n')
        os.chmod(path, 0o755)
        with self.assertRaisesRegex(SystemExit, "has a job already .17 RUNNING"):
            self.driver_environment("run", "3mo")

    def test_site_cfg_has_to_be_filled_in(self):
        self.site_file = os.path.join(RUNS, "site.cfg")
        with self.assertRaisesRegex(SystemExit, "fill in activate, output"):
            self.call("run", "3mo", "--dry")


class CheckPackages(unittest.TestCase):
    """A package at another commit, and one whose compiled part is older than its C++ code."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="run_scripts_")
        self.addCleanup(folder.cleanup)
        self.package = os.path.join(folder.name, "eryn")
        os.makedirs(os.path.join(self.package, "cutils"))
        self.git("init", "-q")
        self.first = self.commit("cutils/a.cu", "1")

    def git(self, *arguments):
        who = ["-c", "user.name=a", "-c", "user.email=a@b.c", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", "-C", self.package, *who, *arguments], capture_output=True, text=True,
                              check=True).stdout.strip()

    def commit(self, name, text):
        with open(os.path.join(self.package, name), "w") as f:
            f.write(text)
        self.git("add", name)
        self.git("commit", "-qm", "a")
        return self.git("rev-parse", "HEAD")

    def messages(self, wanted, made):
        look = f"LOOK eryn {self.package} {self.git('rev-parse', 'HEAD')[:8]} {made[:9]}\n"
        run, said = subprocess.run, []

        def answer(command, **more):
            return types.SimpleNamespace(stdout=look, stderr="") if command[0] == "bash" else run(command, **more)

        with mock.patch.object(launch, "versions", lambda: {"eryn": ("x/Eryn", "dev", wanted[:8])}), \
                mock.patch.object(launch.subprocess, "run", answer):
            launch.check_packages(dict(before="", activate=""), lambda ok, what: ok or said.append(what))
        return said

    def test_it(self):
        self.assertEqual(self.messages(self.first, self.first), [])
        python = self.commit("a.py", "1")
        self.assertEqual(self.messages(python, self.first), [], "Python code needs no new build")
        self.assertRegex(self.messages(self.first, self.first)[0], "versions.txt has " + self.first[:8])
        native = self.commit("cutils/a.cu", "2")
        self.assertRegex(self.messages(native, self.first)[0], "install it again")
        self.assertRegex(self.messages(native, "0123456789")[0], "install it again")

    def test_versions(self):
        found = launch.versions()
        self.assertEqual(set(found), {"gpubackendtools", "eryn", "gbgpu", "bbhx", "few"})
        for repository, branch, commit in found.values():
            self.assertRegex(commit, "^[0-9a-f]{8}$")

    def test_what_is_looked_up(self):
        out = subprocess.run([sys.executable, "-", "lisatools", "no_such_package"], input=launch.LOOK,
                             capture_output=True, text=True, cwd=RUNS).stdout.split("\n")
        self.assertTrue(re.match(r"LOOK lisatools \S+lisatools ", out[0]), out)
        self.assertEqual(out[1], "LOOK no_such_package - - -")


class Compare(unittest.TestCase):
    def test_a_small_store(self):
        from lisatools.globalfit.recipe import Recipe
        from tests._stores import make_store

        with tempfile.TemporaryDirectory() as folder:
            backend = make_store(os.path.join(folder, "small_testing.h5"), rows=6)
            recipe = Recipe([])
            for name in ("search", "full_pe"):
                recipe.add_recipe_component(None, name=name)
            backend.add_recipe(recipe)
            # a newer file that the page of a run leaves there
            open(os.path.join(folder, "small_testing_extract.h5"), "w").close()
            with open(os.path.join(folder, "slurm_stdout_1.log"), "w") as f:
                for i in range(4):
                    f.write(f"[GF_TIMING] stage=search move=a it={i} wall_s=1.0\n"
                            f"2027-01-01 10:00:{10 * i:02d},123 - lisatools - INFO - [SAVE] save_step 0.00 s (handoff)\n")
            out, compare = io.StringIO(), load("compare")
            with mock.patch.object(sys, "argv", ["compare.py", folder]), contextlib.redirect_stdout(out):
                compare.main()
        self.assertIn("stages: search 6 rows from row 0, not finished", out.getvalue())
        self.assertIn("search: 3 rows timed, 0.0 h, 10 s for a row", out.getvalue())


if __name__ == "__main__":
    unittest.main()
