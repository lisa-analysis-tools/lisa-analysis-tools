"""Write two small run folders that differ only in one source move's ``parallel`` mode (threads / workers).

A cut-down copy of a production run folder: one source block (``emri`` or ``mbh``) and the PSD block, two
sources, one card, few walkers, two iterations (the psd search step, then one joint iteration), fixed seed.
Running both, then resuming each (``run_full_precision.py``, ``compare_resume.py``), checks a whole
``propose`` of the real move in workers mode against the threaded one.

    python make_run_check.py <production run folder> <scratch folder> [emri|mbh]
    -> <scratch>/threads, <scratch>/workers (run folders), outputs under <scratch>/out
"""

import shutil
import sys
from pathlib import Path

import yaml

source, scratch = Path(sys.argv[1]), Path(sys.argv[2])
block = sys.argv[3] if len(sys.argv) > 3 else "emri"
if block not in ("emri", "mbh"):
    raise SystemExit(f"block must be 'emri' or 'mbh', not {block!r}")
REPEATS = 3
IDS = [0, 1]  # the catalogue sources kept
DATA_KEY = {"emri": "emri", "mbh": "mbhb"}[block]


def search_files(found: Path) -> list:
    """The point estimates of the kept sources: ``emri_<id>.npy``, or ``candidate_<rank>_<id>.npy`` for mbh."""
    if block == "emri":
        return [found / f"emri_{k}.npy" for k in IDS]
    files = [next(p for p in sorted(found.glob("candidate_*.npy")) if p.stem.split("_")[-1] == str(k)) for k in IDS]
    return files


for mode in ("threads", "workers"):
    run = scratch / mode
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(source, run)
    g = yaml.safe_load((run / "global.yaml").read_text())
    g["run"].update(
        name=f"check_{mode}",
        output_dir=str(scratch / "out") + "/",
        num_iterations=2,
        submission_dir=None,
        defer_posteriors=[],
    )
    g["sampler"].update(nwalkers=6, ntemps=2)
    g["compute"].update(gpus=[0], flow_gpu=None)
    g["data"].update(source_types=["noise", DATA_KEY], source_ids={DATA_KEY: IDS})
    (run / "global.yaml").write_text(yaml.safe_dump(g, sort_keys=False))
    for path in sorted((run / "blocks").glob("*.yaml")):
        b = yaml.safe_load(path.read_text())
        if path.stem not in (block, "psd"):
            b["enabled"] = False
        if path.stem == "psd":  # short: the psd move only has to be the same in both runs
            b["num_prop_repeats"] = 10
            for stage in b["stages"].values():
                stage["attributes"] = {"num_repeats": 10}
        if path.stem == block:
            # the point estimates of the sources kept, in a folder of their own (one file per source,
            # read in sorted order)
            (scratch / f"search_{block}").mkdir(exist_ok=True)
            for k, file in enumerate(search_files(Path(b["search"]["search_path"]))):
                shutil.copy(file, scratch / f"search_{block}" / f"source_{k}.npy")
            b["search"]["search_path"] = str(scratch / f"search_{block}") + "/"
            if not isinstance(b["search"].get("spread"), list):
                # e.g. ``info_matrix``: the plain scatter is enough here and keeps the check to the move
                b["search"]["spread"] = list(b["search"].pop("fallback_spread"))
                b.pop("info_matrix", None)  # its settings are only allowed with that spread
            b["pe_move"]["kwargs"].pop("run_threaded", None)
            b["pe_move"]["kwargs"]["parallel"] = mode
            b["num_prop_repeats"] = REPEATS
            b["flow"] = None
            b["adaptive_repeats"] = None
            for name, stage in b["stages"].items():  # the recipe's stages stay; two iterations only reach the first
                stage.pop("flow_weight", None)
                stage["attributes"] = {}
                stage["num_prop_repeats"] = REPEATS if name == "burn-in" else None
        path.write_text(yaml.safe_dump(b, sort_keys=False))
    print("wrote", run)
