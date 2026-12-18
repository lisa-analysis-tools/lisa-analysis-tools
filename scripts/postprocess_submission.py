"""Write the submission of a global fit run from its backend file, after the run.

A run stopped before it wrote its submission: the whole of it (folders, metadata, input data, residuals, posteriors)
goes into a new folder under ``run.submission_dir`` (or ``--submission-dir``). The branches of
``run.defer_posteriors`` are left pending, as at the end of a run.

    python scripts/postprocess_submission.py --config <run folder or run_config.yaml> \
        [--gpus 0 1] [--residual-walkers 6] [--submission-dir <parent folder>] [--ess 20000]

The deferred posteriors of a submission folder that exists (e.g. once a new GB clustering is ready); it can be
re-run, the same files are overwritten:

    python scripts/postprocess_submission.py --config <run folder or run_config.yaml> \
        --submission <submission folder> [--branches gb ...] [--gpus 0 1] [--ess 20000]

``--gpus`` are the cards to use instead of the run's ``compute.gpus``, numbered the same way (as ``nvidia-smi`` does
on a box of identical cards): no other card is visible to the process. The residuals are rebuilt from the last sample of the chain, and the card memory grows
with the walkers built (about 2 GiB each on the two-year mojito-light STFT grid): every walker by default, the
first ``--residual-walkers`` of them for a new submission that defers the GB posteriors.
"""

import argparse
import multiprocessing
import os
import sys


def _cards_from_argv(argv):
    """The cards after ``--gpus`` in ``argv``, or None (argparse has not run yet when the cards are restricted)."""
    if "--gpus" not in argv:
        return None
    cards = []
    for arg in argv[argv.index("--gpus") + 1:]:
        if not arg.isdigit():
            break
        cards.append(int(arg))
    return cards or None


def _restrict_cards() -> None:
    """``--gpus``: make only those cards visible, before anything initialises CUDA.

    No-op in multiprocessing children, which inherit the environment (spawn re-imports this module with the
    parent's argv).
    """
    if multiprocessing.parent_process() is not None:
        return
    cards = _cards_from_argv(sys.argv)
    if cards:
        wanted = ",".join(str(card) for card in cards)
        already = os.environ.get("CUDA_VISIBLE_DEVICES")
        if already not in (None, wanted):
            print(f"postprocess_submission: --gpus replaces CUDA_VISIBLE_DEVICES={already} with {wanted}", file=sys.stderr)
        os.environ["CUDA_VISIBLE_DEVICES"] = wanted


_restrict_cards()

# importing run_global sets the CUDA device from --config before cupy is imported
import run_global  # noqa: E402,F401

# gap between the rebuilt and the stored log-likelihood above which the rebuilt residuals are suspect. Absolute: a
# source left in the residuals moves it by about half its squared SNR, whatever the size of the whole; round-off
# left 1e-6 on a log-likelihood of 1.7e9 (two walkers of the all-sources smoke run, 6700 GBs each).
LIKELIHOOD_GAP_TOLERANCE = 1.0


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-c", "--config", required=True, help="The run folder (global.yaml + blocks/) or its resolved run_config.yaml.")
    parser.add_argument("-s", "--submission", default=None, help="An existing submission folder, to write its deferred posteriors (default: a new submission is written).")
    parser.add_argument("-b", "--branches", nargs="+", default=None, help="With --submission: branches to post-process (default: the run's defer_posteriors).")
    parser.add_argument("--submission-dir", default=None, help="New submission: its parent folder (default: the run's submission_dir).")
    parser.add_argument("--residual-walkers", type=int, default=None, help="New submission: how many walkers the residuals file holds, the first ones (default: the run's residual_walkers, else all).")
    parser.add_argument("--gpus", type=int, nargs="+", default=None, help="Cards to use instead of the run's compute.gpus, numbered the same way.")
    parser.add_argument("--ess", type=int, default=20_000, help="Number of independent samples to keep (the run uses 20000).")
    return parser


def config_overrides(args) -> dict:
    """What the post-processing changes in the run's config: its cards, and where a new submission goes."""
    overrides = {}
    if args.gpus:
        # only these cards are visible (_restrict_cards), so CUDA numbers them from 0; no flow is trained here
        overrides["compute"] = {"gpus": list(range(len(args.gpus))), "flow_gpu": None}
    if args.submission_dir:
        overrides["run"] = {"submission_dir": os.path.abspath(args.submission_dir)}
    return overrides


def log_likelihood_gap(acs, state):
    """Per walker built, the log-likelihood of the rebuilt containers minus the one the run stored for that sample."""
    import numpy as np

    rebuilt = acs.likelihood(complex=False)
    rebuilt = np.asarray(rebuilt.get() if hasattr(rebuilt, "get") else rebuilt)
    return rebuilt - np.asarray(state.log_like)[0, : len(rebuilt)]


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    new = args.submission is None
    if new and args.branches:
        parser.error("--branches needs --submission: a new submission defers the run's defer_posteriors.")
    if not new and (args.submission_dir or args.residual_walkers):
        parser.error("--submission-dir and --residual-walkers are for a new submission: not with --submission.")
    if args.residual_walkers is not None and args.residual_walkers < 1:
        parser.error("--residual-walkers must be at least 1.")
    if args.gpus and os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(str(card) for card in args.gpus):
        # the cards are restricted when the script starts, from the command line
        parser.error("--gpus was not applied: give the cards as `--gpus 0 1` on the command line.")

    import numpy as np

    from lisatools.globalfit import hdfbackend, postprocessing
    from lisatools.globalfit import run as globalfit_run
    from lisatools.globalfit.stock.l2d import build_recipe, io, load_settings

    cfg = io.load_run(args.config, overrides=config_overrides(args))
    deferred = list(cfg.run.defer_posteriors)
    if new:
        if cfg.run.submission_dir is None:
            raise SystemExit("No parent folder for the submission: set run.submission_dir or pass --submission-dir.")
    else:
        branches = args.branches or deferred
        if not branches:
            raise SystemExit("No branches to post-process: pass --branches or set run.defer_posteriors.")

        submission = os.path.abspath(args.submission)
        run_metadata = postprocessing.RunMetadata.from_submission(os.path.join(submission, "global_metadata.json"))
        # write next to the given folder, even if it was moved since the run
        run_metadata.submission_parent_folder = os.path.dirname(submission)
        expected = f"{run_metadata.run_type}_{run_metadata.global_fit_codename}_{run_metadata.run_id}_{run_metadata.submission_timestamp}"
        if os.path.basename(submission) != expected:
            raise SystemExit(f"{submission} does not match its global_metadata.json (expected a folder named {expected}).")

    # the walkers to build. The GB clustering picks the best of all of them: only a submission that writes no GB
    # posterior can do with the ones its residuals file holds.
    nwalkers = cfg.sampler.nwalkers
    residual_walkers = build_walkers = None
    if new:
        residual_walkers = args.residual_walkers or cfg.run.residual_walkers
        if residual_walkers is not None:
            residual_walkers = min(residual_walkers, nwalkers)
            if "gb" in deferred:
                build_walkers = residual_walkers
    ncards = len(cfg.compute.gpus or [])
    if (build_walkers or nwalkers) < ncards:
        raise SystemExit(f"{build_walkers or nwalkers} walkers to build on {ncards} cards: use fewer cards (--gpus).")

    curr = load_settings.build_curr_info(cfg)
    engine_info = curr.engine_info
    if not new:
        unknown = set(branches) - set(engine_info.branch_names)
        if unknown:
            raise SystemExit(f"Unknown branches {sorted(unknown)}; the run has {engine_info.branch_names}.")

    # read-only: the file of a stopped run is all there is of it
    state = hdfbackend.GFHDFBackend(
        curr.general_info.main_file_path,
        sub_backend=engine_info.branch_backends,
        sub_state_bases=engine_info.branch_states,
        read_only=True,
    ).get_last_sample()
    # the end-of-run analysis containers: the saved residuals, and what the GB clustering works on
    acs = globalfit_run.build_acs(curr, state, rebuild_residuals=True, nwalkers=build_walkers)
    # build_acs leaves the GBs in the residuals (no signal_gen): a run subtracts them when it prepares its GB moves
    build_recipe.subtract_gb_branches(cfg, curr, acs, state)

    gap = log_likelihood_gap(acs, state)
    scale = float(np.abs(np.asarray(state.log_like)[0, : len(gap)]).max())
    print(f"Rebuilt minus stored log-likelihood over {len(gap)} walkers: largest {np.abs(gap).max():.3e} (of {scale:.3e}).")
    if np.abs(gap).max() > LIKELIHOOD_GAP_TOLERANCE:
        print("WARNING: the rebuilt residuals do not reproduce the run's likelihood: a source may be missing from them.")

    if new:
        writer = postprocessing.SubmissionWriter(curr=curr, ess=args.ess, thin=False, residual_walkers=residual_walkers)
        writer.write_submission(acs, defer=deferred)
        pending = f" (posteriors of {deferred} pending: re-run with --submission {writer.submission_folder})" if deferred else ""
        print(f"Submission written to {writer.submission_folder}{pending}")
    else:
        writer = postprocessing.SubmissionWriter(curr=curr, ess=args.ess, run_metadata=run_metadata)
        writer.write_posteriors(acs, branches=branches)
        print(f"Posteriors of {branches} written to {writer.submission_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
