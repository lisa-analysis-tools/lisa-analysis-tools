"""Name the tests of lisatools that need nothing of the source tree but tests/.

    python select_tests.py TESTS [library]

Left out: tests that read other folders of the repository, and tests of FastEMRIWaveforms, which is
not among the packages of the family.
"""

import pathlib
import re
import sys

SOURCE = re.compile(
    r"""["'/ ]scripts["'/]|["'/]src["'/]|gf_dev|pyproject|install\.sh|["'/]docs["'/]|["'/]tools["'/]|["']CMakeLists"""
    r"""|["']README|\bREPO\b|_REPO\b|_REPO_ROOT\b|mojito_cache""")
FEW = {"test_stock_waveform_alignment.py"}     # fails without FastEMRIWaveforms, the others skip
tests = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(tests))
from run_each import tier  # noqa: E402

keep, skip = [], []
for f in sorted(tests.glob("test_*.py")):
    text = f.read_text()
    public = f.name.startswith("test_public_")
    if f.name in FEW or not public and SOURCE.search(text):
        skip.append(f.name)
    elif len(sys.argv) > 2 and not public and tier(str(f)) != sys.argv[2]:
        continue
    else:
        keep.append(str(f))
print(*keep, sep="\n")
print(f"{len(keep)} files chosen, {len(skip)} need the source tree", file=sys.stderr)
