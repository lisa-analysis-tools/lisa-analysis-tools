"""Write small run folders that differ only in one source move's ``parallel`` mode (threads / workers).

A cut-down copy of a production run folder: one source block (``emri`` or ``mbh``) and the PSD block, a few
sources, few walkers, two iterations (the psd search step, then one joint iteration), fixed seed. Running
them, then resuming each (``run_full_precision.py``, ``compare_resume.py``), checks a whole ``propose`` of the
real move in workers mode against the threaded one.

    python make_run_check.py <production run folder> <scratch folder> [emri|mbh] [options]
    -> <scratch>/<mode><tag> (run folders, one per mode), outputs under <scratch>/out

Defaults: one card, 6 walkers and 2 temperatures, 2 sources, 3 repeats per leaf. For a timing comparison at
the production load per card (6 walkers per card, 12 temperatures): ``--cards 3 --ntemps 12``.
The process that runs a folder must see exactly ``--cards`` cards (``CUDA_VISIBLE_DEVICES``).
"""

import argparse
import shutil
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("source", type=Path, help="the production run folder")
parser.add_argument("scratch", type=Path)
parser.add_argument("block", nargs="?", default="emri", choices=("emri", "mbh"))
parser.add_argument("--cards", type=int, default=1, help="cards of the run (gpus 0..cards-1 of the visible ones)")
parser.add_argument("--walkers-per-card", type=int, default=6)
parser.add_argument("--ntemps", type=int, default=2)
parser.add_argument("--sources", type=int, default=2, help="the first catalogue sources kept (one leaf each)")
parser.add_argument("--repeats", type=int, default=3, help="proposal repeats per leaf")
parser.add_argument("--modes", nargs="+", default=["threads", "workers"], choices=("threads", "workers"))
parser.add_argument("--fft-batch-size", type=int, default=None, help="mbh only: the waveform's fft_batch_size")
parser.add_argument("--tag", default="", help="appended to the folder and run names, e.g. _fft12")
opts = parser.parse_args()

source, scratch, block = opts.source, opts.scratch, opts.block
IDS = list(range(opts.sources))  # the catalogue sources kept
DATA_KEY = {"emri": "emri", "mbh": "mbhb"}[block]


def search_files(found: Path) -> list:
    """The point estimates of the kept sources: ``emri_<id>.npy``, or ``candidate_<rank>_<id>.npy`` for mbh."""
    if block == "emri":
        return [found / f"emri_{k}.npy" for k in IDS]
    files = [next(p for p in sorted(found.glob("candidate_*.npy")) if p.stem.split("_")[-1] == str(k)) for k in IDS]
    return files


for mode in opts.modes:
    run = scratch / f"{mode}{opts.tag}"
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(source, run)
    g = yaml.safe_load((run / "global.yaml").read_text())
    g["run"].update(
        name=f"check_{mode}{opts.tag}",
        output_dir=str(scratch / "out") + "/",
        num_iterations=2,
        submission_dir=None,
        defer_posteriors=[],
    )
    g["sampler"].update(nwalkers=opts.walkers_per_card * opts.cards, ntemps=opts.ntemps)
    g["compute"].update(gpus=list(range(opts.cards)), flow_gpu=None)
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
            if opts.fft_batch_size is not None:
                if block != "mbh":
                    raise SystemExit("--fft-batch-size is an mbh waveform setting")
                b["waveform"]["kwargs"]["fft_batch_size"] = opts.fft_batch_size
            b["num_prop_repeats"] = opts.repeats
            b["flow"] = None
            b["adaptive_repeats"] = None
            for name, stage in b["stages"].items():  # the recipe's stages stay; two iterations only reach the first
                stage.pop("flow_weight", None)
                stage["attributes"] = {}
                stage["num_prop_repeats"] = opts.repeats if name == "burn-in" else None
        path.write_text(yaml.safe_dump(b, sort_keys=False))
    print("wrote", run)
