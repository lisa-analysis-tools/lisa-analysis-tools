"""What the long runs change against the launchers of scripts/flagship."""

#: Decided on 31 December 2026, for all runs.
#: (``EMRI_EPS`` = 1e-5 was here too. It is the default of lisatools now.)
CHOICES = {
    # estimation: the grid of the whole Galaxy, used in 4.5 % of the birth proposals, is left out;
    # its fit takes hours and 17 GB of every GPU. All these births come from the grid on the residual.
    "GB_PE_RJ_FSTAT_RESIDUAL_SPLIT": "1",
}


def settings_for(run: str, gpu_memory: int, walkers: int, gpus: int) -> dict:
    """What was decided, and what several walkers on one GPU need."""
    if gpu_memory < 75:
        raise SystemExit(f"{gpu_memory} GB on a GPU are not enough: the models alone take 17 GB, the runs 50 to 70 GB")
    here = walkers // gpus
    out = dict(CHOICES)
    if here > 1:
        # swaps between the walkers of one GPU: they never happened with one walker on each
        out.update(MBH_PERMUTE_EVERY="0", EMRI_PERMUTE_EVERY="0", SOBBH_PERMUTE_EVERY="0")
        if run != "3mo":
            out["GB_INMODEL_SETUP_BATCH"] = "1024"  # smaller batches, 4 GB less
    if here > 2:
        # with 3 or more walkers on a GPU (10 for the foreground) the noise would get another proposal
        out.update(PSD_INNER_MOVE_KIND="eigen", GALFOR_INNER_MOVE_KIND="eigen")
    if here > 8:
        out["MBH_BATCH_MAX_SIZE"] = "4"             # smaller batches, 2 to 4 GB less
    if walkers > 4 and run != "3mo":
        # the warm start is fitted to about 200 samples, as with 50 rows of 4 walkers
        out["GB_WARM_SELF_LAST_K"] = str(-(-200 // walkers))
    return out
