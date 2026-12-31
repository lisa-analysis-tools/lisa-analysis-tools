#!/usr/bin/env python3
"""Is a fork of lisatools still close to the main repository? One report, in Markdown.

    python tools/fork_report.py            # in a clone of the fork: only looks
    python tools/fork_report.py --sync     # also brings `dev` of the fork up to date

It answers three questions:

1. Is `dev` of the fork the same as `dev` of the main repository? With --sync it is brought up to
   date, but only if nobody has committed to it: commits are never thrown away.
2. Can `dev` be merged into the branch that the fork runs (--integration)? The merge is tried
   in memory. No branch and no file changes. Files in conflict are listed.
3. Which branches of the fork have waited for more than 30 days without reaching `dev`?

The exit code is 0 if all is well, 1 if `dev` could not be brought up to date or if there are
conflicts, and 2 if the report could not be made. The workflow `fork-report.yml` runs this once a
week in a fork; docs/source/howto/work_in_a_fork.md says how to work with it.
"""

import argparse
import subprocess
import sys
import time

MAIN = "https://github.com/lisa-analysis-tools/lisa-analysis-tools.git"
PAGE = (
    "https://github.com/lisa-analysis-tools/lisa-analysis-tools/blob/dev/"
    "docs/source/howto/work_in_a_fork.md"
)
# Both repositories are fetched into names of our own, which are deleted at the end. The branches
# of the clone, and what it knows about its remotes, stay as they are.
REFS = "refs/fork-report"
FORK_DEV, MAIN_DEV = f"{REFS}/fork/dev", f"{REFS}/main/dev"
LONGEST_LIST = 50


class GitError(Exception):
    pass


class Clone:
    def __init__(self, folder):
        self.folder = folder

    def run(self, *args, ok=(0,), stdin=None):
        done = subprocess.run(
            ["git", "-C", self.folder, *args], input=stdin, capture_output=True, text=True
        )
        if done.returncode not in ok:
            raise GitError(f"git {' '.join(args)}\n{done.stderr.strip()}")
        return done

    def lines(self, *args):
        return self.run(*args).stdout.splitlines()

    def count(self, *args):
        """Number of commits."""
        return int(self.run("rev-list", "--count", *args).stdout)

    def has(self, ref):
        return self.run("show-ref", "--verify", "--quiet", ref, ok=(0, 1)).returncode == 0

    def forget(self):
        refs = self.lines("for-each-ref", "--format=delete %(refname)", REFS)
        self.run("update-ref", "--stdin", stdin="".join(f"{line}\n" for line in refs))


def commits(number):
    return "1 commit" if number == 1 else f"{number} commits"


def block(lines):
    """A code block. Nothing in it is read as a link, a name or an issue number."""
    more = [f"... and {len(lines) - LONGEST_LIST} more"] if len(lines) > LONGEST_LIST else []
    return ["```text", *lines[:LONGEST_LIST], *more, "```"]


def look_at_dev(clone, fork, sync):
    """Compare `dev` of the fork with `dev` of the main repository. Returns text, all_well."""
    if not clone.has(FORK_DEV):
        return ["The fork has no branch `dev`. Make it: "
                "`git push origin upstream/dev:refs/heads/dev`"], False
    own = clone.count(FORK_DEV, f"^{MAIN_DEV}")
    behind = clone.count(MAIN_DEV, f"^{FORK_DEV}")
    if own:
        return [
            f"**Somebody has committed to `dev` of the fork.** It has {commits(own)} that the main "
            "repository does not have, so it was left as it is:",
            "",
            *block(clone.lines("log", "--format=%h %cs %an: %s", FORK_DEV, f"^{MAIN_DEV}")),
            "",
            f"[How to move them to a branch of their own]({PAGE}#somebody-has-committed-to-dev)",
        ], False
    if not behind:
        return ["`dev` of the fork is up to date."], True
    if not sync:
        return [f"`dev` of the fork is {commits(behind)} behind. Nobody has committed to it, so "
                "it can be brought up to date (`--sync`)."], True
    new = clone.run("rev-parse", MAIN_DEV).stdout.strip()
    try:
        # Without --force, git itself refuses everything that is not a pure addition.
        clone.run("push", "--quiet", fork, f"{new}:refs/heads/dev")
    except GitError as error:
        text = [f"**`dev` of the fork could not be brought up to date.** It is {commits(behind)} "
                "behind."]
        workflows = clone.lines("diff", "--name-only", FORK_DEV, MAIN_DEV, "--",
                                ".github/workflows")
        if workflows:
            text += ["The new commits change files in `.github/workflows`. GitHub does not let a "
                     "workflow do that; a person can. Press **Sync fork** on the page of the "
                     "branch `dev`, or run `git push origin upstream/dev:dev`."]
        return [*text, "", "Git says:", "", *block(str(error).splitlines()[1:])], False
    return [f"`dev` of the fork was brought up to date: {commits(behind)}."], True


def try_merge(clone, name):
    """Try to merge `dev` into the branch that the fork runs. Returns text, all_well."""
    branch = f"{REFS}/fork/{name}"
    if not clone.has(branch):
        return [f"The fork has no branch `{name}`, so there was nothing to try."], True
    own, missing = clone.count(branch, f"^{MAIN_DEV}"), clone.count(MAIN_DEV, f"^{branch}")
    text = [f"`{name}` has {commits(own)} that `dev` does not have, and lacks {commits(missing)} "
            "of `dev`."]
    if not missing:
        return text, True
    # Writes the merged files into the database of git, and touches no branch and no folder.
    tried = clone.run("merge-tree", "--write-tree", "--name-only", "--no-messages", "-z",
                      branch, MAIN_DEV, ok=(0, 1, 129))
    if tried.returncode == 129:
        raise GitError("git 2.38 or newer is needed.")
    if tried.returncode == 0:
        return [*text, "`dev` can be merged into it without a conflict."], True
    files = list(dict.fromkeys(file for file in tried.stdout.split("\0")[1:] if file))
    return [*text, f"**Merging `dev` into it gives conflicts** in {len(files)} "
            f"file{'s' * (len(files) != 1)}:", "", *block(files)], False


def old_branches(clone, integration, days):
    """List the branches that have waited for long. Returns text."""
    rows = []
    for line in clone.lines("for-each-ref", "--sort=committerdate",
                            "--format=%(committerdate:unix) %(committerdate:short) %(refname)",
                            f"{REFS}/fork"):
        seconds, date, ref = line.split(" ", 2)
        name = ref.removeprefix(f"{REFS}/fork/")
        if name in ("dev", integration) or time.time() - int(seconds) < days * 86400:
            continue
        # A new fork has a copy of every branch of the main repository. They are nobody's work here.
        if clone.count(ref, "--not", f"--glob={REFS}/main/*") == 0:
            continue
        rows.append(f"| `{name}` | {date} | {clone.count(ref, f'^{MAIN_DEV}')} |")
    if not rows:
        return [f"No branch has waited for more than {days} days."]
    return [f"These branches are not in `dev`, and their last commit is more than {days} days old. "
            "Open a pull request, or delete them.", "",
            "| Branch | Last commit | Commits ahead of `dev` |", "|---|---|---|", *rows]


def report(folder, fork="origin", main=MAIN, integration="nsgs", days=30, sync=False):
    """The whole report. Returns text, all_well."""
    clone = Clone(folder)
    if clone.run("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        raise GitError("This clone does not have the whole history. Run: git fetch --unshallow")
    clone.forget()
    try:
        for url, name in ((fork, "fork"), (main, "main")):
            clone.run("fetch", "--quiet", "--no-tags", "--no-write-fetch-head", url,
                      f"+refs/heads/*:{REFS}/{name}/*")
        dev, dev_well = look_at_dev(clone, fork, sync)
        merge, merge_well = try_merge(clone, integration)
        text = ["## Fork report", "", f"Of {time.strftime('%d %B %Y')}. "
                f"[How to work in a fork]({PAGE})", "",
                "### `dev`", "", *dev, "",
                f"### `{integration}`, the branch that the fork runs", "", *merge, "",
                "### Branches that wait", "", *old_branches(clone, integration, days)]
        return "\n".join(text) + "\n", dev_well and merge_well
    finally:
        clone.forget()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=".", help="folder of the clone (default: this one)")
    parser.add_argument("--fork", default="origin",
                        help="the fork: a remote of the clone, or an address (default: origin)")
    parser.add_argument("--main", default=MAIN, help="the main repository (default: %(default)s)")
    parser.add_argument("--integration", default="nsgs", metavar="BRANCH",
                        help="the branch that the fork runs (default: %(default)s)")
    parser.add_argument("--days", type=int, default=30,
                        help="a branch is old after this many days (default: %(default)s)")
    parser.add_argument("--sync", action="store_true", help="bring `dev` of the fork up to date")
    args = parser.parse_args()
    try:
        text, all_well = report(
            args.repo, args.fork, args.main, args.integration, args.days, args.sync)
    except GitError as error:
        print(f"The report could not be made.\n{error}", file=sys.stderr)
        return 2
    print(text, end="")
    return 0 if all_well else 1


if __name__ == "__main__":
    sys.exit(main())
