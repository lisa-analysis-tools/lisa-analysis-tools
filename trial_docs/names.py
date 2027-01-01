"""Every dotted name of the family on the pages must exist. names.py FILE ..."""
import importlib, json, re, sys
NAME = re.compile(r"(?<![\w/.\-])(?:gbgpu|bbhx|gpubackendtools|lisatools)(?:\.[A-Za-z_]\w*)+")
def resolve(name):
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        try: obj = importlib.import_module(".".join(parts[:i]))
        except ImportError: continue
        for p in parts[i:]:
            if not hasattr(obj, p): return False
            obj = getattr(obj, p)
        return True
    return False
found = {}
for path in sys.argv[1:]:
    text = open(path, encoding="utf-8").read()
    if path.endswith(".ipynb"): text = "\n".join("".join(c["source"]) for c in json.loads(text)["cells"])
    for n in NAME.findall(text): found.setdefault(n, set()).add(path)
bad = [n for n in sorted(found) if not resolve(n)]
print(len(found), "names,", len(bad), "not found")
for n in bad: print("  ", n, sorted(found[n]))
