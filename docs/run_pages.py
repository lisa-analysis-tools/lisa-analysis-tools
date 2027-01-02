"""Run the Python code of documentation pages, to find out whether it still works.

    python docs/run_pages.py                       # the pages of PAGES
    python docs/run_pages.py docs/source/start/quickstart.md

Every page runs in a process and an empty folder of its own, its ``python`` blocks in the order of
the page, as if a reader typed them one after the other. Blocks in other languages (``sh``,
``text``) are not run. In an ``.rst`` page the blocks are those of ``.. code-block:: python``. Put ``<!-- not run: the reason -->`` on the line before a ``python`` block
that cannot run here, for example because it needs a GPU.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback

DOCS = os.path.dirname(os.path.abspath(__file__))
#: The pages that must run, relative to the top folder of the repository.
PAGES = [
    "README.md",
    "docs/source/start/install.md",
    "docs/source/start/quickstart.md",
    "docs/source/start/troubleshooting.md",
    "docs/source/howto/add_a_source.md",
    "docs/source/howto/three_ways_in.md",
    "docs/source/howto/check_your_plugin.md",
    "docs/source/howto/configure_a_run.md",
    "docs/source/howto/ranks_and_gpus.md",
    "docs/source/concepts/how_the_global_fit_works.md",
    "docs/source/concepts/memory.md",
    "docs/source/about/coming_from_1.2.md",
    "docs/source/user/sensitivity.rst",
    "docs/source/user/domains.rst",
    "docs/source/user/response.rst",
]

BLOCK = re.compile(
    r"^(?:<!-- not run: (?P<why>[^\n]*?) -->\n)?```python[^\n]*\n(?P<code>.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
#: The same in reStructuredText: the lines after the directive that are empty or indented.
BLOCK_RST = re.compile(
    r"^\.\. code-block:: python[ \t]*\n(?:[ \t]*\n)*(?P<code>(?:[ \t]+\S[^\n]*\n|[ \t]*\n)+)", re.MULTILINE)


def blocks(path):
    """The ``python`` blocks of a page: ``(first line, code, reason not to run it or None)``."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    if path.endswith(".rst"):
        return [(text.count("\n", 0, m.start("code")) + 1, textwrap.dedent(m.group("code")), None)
                for m in BLOCK_RST.finditer(text)]
    return [
        (text.count("\n", 0, m.start("code")) + 1, m.group("code"), m.group("why"))
        for m in BLOCK.finditer(text)
    ]


def run_page(path):
    """Run one page in this process. Returns ``False`` at the first block that fails."""
    names = {"__name__": "__main__"}
    for line, code, why in blocks(path):
        if why:
            print(f"--- line {line}: not run, {why}", flush=True)
            continue
        start = time.perf_counter()
        print(f"--- line {line}", flush=True)
        try:
            # The empty lines give an error message the line numbers of the page.
            exec(compile("\n" * (line - 1) + code, path, "exec"), names)
        except BaseException:
            traceback.print_exc()
            print(f"FAILED: {path}, the block at line {line}", flush=True)
            return False
        print(f"    {time.perf_counter() - start:.1f} s", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", help="Markdown files. Default: the list PAGES.")
    parser.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.here:
        return 0 if run_page(args.pages[0]) else 1

    failed = []
    pages = args.pages or [os.path.join(DOCS, "..", page) for page in PAGES]
    for page in map(os.path.abspath, pages):
        name = os.path.relpath(page, os.path.dirname(DOCS))
        print(f"=== {name}: {len(blocks(page))} blocks", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, os.path.abspath(__file__), "--here", page]
            env = {**os.environ, "MPLBACKEND": "Agg"}
            if subprocess.run(command, cwd=folder, env=env).returncode:
                failed.append(name)
    print("All pages run." if not failed else "Failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
