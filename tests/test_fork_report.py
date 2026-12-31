"""tools/fork_report.py, on small repositories in a temporary folder."""

import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

TOOLS = str(pathlib.Path(__file__).resolve().parent.parent / "tools")


def setUpModule():
    global fork_report
    sys.path.insert(0, TOOLS)
    try:
        import fork_report
    finally:
        sys.path.remove(TOOLS)


class ForkReportTest(unittest.TestCase):
    """`main` is the main repository, `fork` its fork, `clone` a clone of the fork."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = pathlib.Path(tmp.name)
        # No settings of the person who runs the tests
        env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        for who in ("AUTHOR", "COMMITTER"):
            env |= {f"GIT_{who}_NAME": "Test", f"GIT_{who}_EMAIL": "test@example.org"}
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)

        self.git(".", "init", "-q", "--bare", "-b", "dev", "main")
        self.git(".", "init", "-q", "-b", "dev", "work")
        self.git("work", "remote", "add", "origin", str(self.folder / "main"))
        (self.folder / "work" / "code.py").write_text("one\n")
        self.git("work", "add", "code.py")
        self.git("work", "commit", "-q", "-m", "start")
        self.git("work", "push", "-q", "origin", "HEAD:refs/heads/dev")
        self.git(".", "clone", "-q", "--bare", "main", "fork")
        self.git(".", "clone", "-q", "fork", "clone")

    def git(self, folder, *args):
        return subprocess.run(["git", "-C", str(self.folder / folder), *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, folder, branch, file, text, days_ago=0, start="origin/dev"):
        """Commit a file on a branch, which is made if it is not there, and push it."""
        if branch not in self.git(folder, "branch", "--format=%(refname:short)").split():
            self.git(folder, "switch", "-q", "--no-track", "-c", branch, start)
        self.git(folder, "switch", "-q", branch)
        (self.folder / folder / file).write_text(text)
        self.git(folder, "add", file)
        date = f"{int(time.time()) - days_ago * 86400} +0000"
        with mock.patch.dict(os.environ, GIT_COMMITTER_DATE=date):
            self.git(folder, "commit", "-q", "-m", f"{file} on {branch}")
        self.git(folder, "push", "-q", "origin", branch)

    def report(self, **options):
        return fork_report.report(str(self.folder / "clone"), main=str(self.folder / "main"),
                                  **{"integration": "group", "sync": True, **options})

    def dev(self, repository):
        return self.git(repository, "rev-parse", "refs/heads/dev")

    def test_clean(self):
        self.commit("clone", "group", "ours.py", "ours\n")
        self.commit("work", "dev", "code.py", "two\n")
        before = self.git("clone", "for-each-ref"), self.git("clone", "status", "--short", "-b")
        group = self.git("fork", "rev-parse", "group")
        text, well = self.report()
        self.assertTrue(well)
        self.assertIn("`dev` of the fork was brought up to date: 1 commit.", text)
        self.assertIn("`group` has 1 commit that `dev` does not have, and lacks 1 commit of", text)
        self.assertIn("without a conflict", text)
        self.assertIn("No branch has waited", text)
        self.assertEqual(self.dev("fork"), self.dev("main"))
        self.assertEqual(self.git("fork", "rev-parse", "group"), group)
        # The clone is as it was, apart from what `git push` itself notes about the remote
        after = self.git("clone", "for-each-ref"), self.git("clone", "status", "--short", "-b")
        self.assertNotIn("fork-report", after[0])
        self.assertEqual([x for x in after[0].splitlines() if "origin/" not in x],
                         [x for x in before[0].splitlines() if "origin/" not in x])
        self.assertEqual(after[1], before[1])
        self.assertIn("`dev` of the fork is up to date.", self.report()[0])

    def test_without_sync_nothing_is_pushed(self):
        self.commit("work", "dev", "code.py", "two\n")
        before = self.dev("fork")
        text, well = self.report(sync=False)
        self.assertTrue(well)
        self.assertIn("is 1 commit behind", text)
        self.assertEqual(self.dev("fork"), before)

    def test_somebody_committed_to_dev(self):
        self.commit("clone", "dev", "mine.py", "mine\n")
        self.commit("work", "dev", "code.py", "two\n")
        before = self.dev("fork")
        text, well = self.report()
        self.assertFalse(well)
        self.assertIn("**Somebody has committed to `dev` of the fork.** It has 1 commit", text)
        self.assertIn("Test: mine.py on dev", text)
        self.assertEqual(self.dev("fork"), before)

    def test_a_commit_in_the_last_moment_is_kept(self):
        self.commit("work", "dev", "code.py", "two\n")
        run = fork_report.Clone.run

        def slow_run(clone, *args, **options):
            if args[0] == "push":
                self.commit("clone", "dev", "mine.py", "mine\n")
            return run(clone, *args, **options)

        with mock.patch.object(fork_report.Clone, "run", slow_run):
            text, well = self.report()
        self.assertFalse(well)
        self.assertIn("could not be brought up to date", text)
        self.assertEqual(self.git("fork", "log", "-1", "--format=%s", "dev"), "mine.py on dev")

    def test_a_push_that_is_refused(self):
        self.commit("work", "dev", "code.py", "two\n")
        hook = self.folder / "fork" / "hooks" / "pre-receive"
        hook.write_text("#!/bin/sh\necho no entry >&2\nexit 1\n")
        hook.chmod(0o755)
        text, well = self.report()
        self.assertFalse(well)
        self.assertIn("could not be brought up to date", text)
        self.assertIn("no entry", text)
        self.assertNotIn("Sync fork", text)
        # GitHub refuses a workflow that pushes changes of workflows
        (self.folder / "work" / ".github" / "workflows").mkdir(parents=True)
        self.commit("work", "dev", ".github/workflows/tests.yml", "on: push\n")
        self.assertIn("Sync fork", self.report()[0])

    def test_conflict(self):
        self.commit("clone", "group", "code.py", "ours\n")
        self.commit("clone", "group", "ours.py", "ours\n")
        self.commit("work", "dev", "code.py", "two\n")
        text, well = self.report()
        self.assertFalse(well)
        self.assertIn("conflicts** in 1 file:\n\n```text\ncode.py\n```\n", text)
        self.assertEqual(self.dev("fork"), self.dev("main"))

    def test_old_branches(self):
        self.commit("clone", "forgotten/idea", "idea.py", "1\n", days_ago=50)
        self.commit("clone", "forgotten/idea", "idea.py", "2\n", days_ago=40)
        self.commit("clone", "fresh", "fresh.py", "1\n", days_ago=20)
        self.commit("clone", "group", "ours.py", "ours\n", days_ago=40)
        # In the main repository already: merged into dev, or a branch that came with the fork
        self.commit("work", "merged", "merged.py", "1\n", days_ago=60)
        self.commit("work", "theirs", "theirs.py", "1\n", days_ago=60)
        for name in ("merged", "theirs"):
            self.git("work", "push", "-q", str(self.folder / "fork"), name)
        self.git("work", "switch", "-q", "dev")
        self.git("work", "merge", "-q", "--no-ff", "-m", "Merge", "merged")
        self.git("work", "push", "-q", "origin", "dev")
        text, well = self.report()
        self.assertTrue(well)
        rows = [line for line in text.splitlines() if line.startswith("| `")]
        date = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 40 * 86400))
        self.assertEqual(rows, [f"| `forgotten/idea` | {date} | 2 |"])
        self.assertIn("`fresh`", self.report(days=10)[0])

    def test_no_integration_branch(self):
        text, well = self.report()
        self.assertTrue(well)
        self.assertIn("The fork has no branch `group`, so there was nothing to try.", text)

    def test_the_command(self):
        def command(*args):
            with mock.patch.object(sys, "argv", ["fork_report.py", *args]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    return fork_report.main(), out.getvalue(), err.getvalue()

        where = ["--repo", str(self.folder / "clone"), "--main", str(self.folder / "main")]
        self.assertEqual(command(*where)[0], 0)
        self.commit("clone", "dev", "mine.py", "mine\n")
        self.assertEqual(command(*where)[0], 1)
        code, out, err = command(*where, "--fork", str(self.folder / "nowhere"))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("The report could not be made.", err)


if __name__ == "__main__":
    unittest.main()
