"""Run the Python code of Markdown and reStructuredText pages, each page in a process of its own.

    python trial_docs/run_pages.py PAGE [PAGE ...]

Blocks: ```python / ```py3 / ```py in Markdown, `.. code-block:: python` in reStructuredText.
`<!-- not run: reason -->` (Markdown) or `.. not run: reason` (rst) on the line before a block skips it.
Blocks with >>> prompts run their input lines.
"""
import os, re, subprocess, sys, tempfile, textwrap, time, traceback

MD = re.compile(r"^(?:<!-- not run: (?P<why>[^\n]*?) -->\n)?```(?:python|py3|py)[^\n]*\n(?P<code>.*?)^```[ \t]*$", re.M | re.S)
RST = re.compile(r"^(?:\.\. not run: (?P<why>[^\n]*)\n\n?)?\.\. code-block:: python\n(?:[ \t]+:[^\n]*\n)*\n(?P<code>(?:(?:[ \t]+[^\n]*)?\n)+)", re.M)


def blocks(path):
    text = open(path, encoding="utf-8").read() + "\n"
    for m in (MD if path.endswith(".md") else RST).finditer(text):
        code = textwrap.dedent(m.group("code"))
        if re.search(r"^>>> ", code, re.M):
            code = "".join(l[4:] if l.startswith((">>> ", "... ")) else "\n" for l in code.splitlines(True))
        yield text.count("\n", 0, m.start("code")) + 1, code, m.group("why")


def run_page(path):
    names, good = {"__name__": "__main__"}, True
    for line, code, why in blocks(path):
        if why:
            print(f"--- line {line}: not run, {why}", flush=True); continue
        start = time.perf_counter(); print(f"--- line {line}", flush=True)
        try:
            exec(compile("\n" * (line - 1) + code, path, "exec"), names)
        except BaseException:
            traceback.print_exc(); print(f"FAILED: {path} line {line}", flush=True); good = False
        print(f"    {time.perf_counter() - start:.1f} s", flush=True)
    return good


if __name__ == "__main__":
    if sys.argv[1] == "--here":
        sys.exit(0 if run_page(sys.argv[2]) else 1)
    failed = []
    for page in map(os.path.abspath, sys.argv[1:]):
        n = len(list(blocks(page)))
        if not n: continue
        print(f"=== {os.path.relpath(page)}: {n} blocks", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--here", page], cwd=folder,
                              env={**os.environ, "MPLBACKEND": "Agg"}).returncode:
                failed.append(os.path.relpath(page))
    print("All pages run." if not failed else "Failed: " + ", ".join(failed))
    sys.exit(bool(failed))
