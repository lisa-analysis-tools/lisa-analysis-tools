"""EMRI-specific multi-GPU MCMC move (per-source waveform generation).

EMRI waveforms (``few.GenerateEMRIWaveform``) take **scalar floats** and use numpy internally, so they cannot
be driven by the batched default of :class:`MultiGPUResidualAddRemoveMove` (one generator call per split, with
a cupy array per parameter). :class:`EMRISpecialMove` swaps the function that turns one split's rows into the
likelihood kernel's arguments (``templates_for_split``) for :func:`single_source_templates`: within a split the
sources are generated one at a time and stacked. The threads and the workers run that same function, the splits
still overlap across GPUs, and ``batch_size_per_gpu`` bounds how many templates a card holds at once.

Everything else -- the proposal loop, residual add/remove, per-GPU waveform replicas, ``(d|d)`` setup -- is
inherited from :class:`MultiGPUResidualAddRemoveMove`.
"""

from __future__ import annotations

import numpy as np

from .addremovemove import MultiGPUResidualAddRemoveMove


def single_source_templates(generator, like_method: str, like_kwargs: dict, coords_split: np.ndarray) -> tuple:
    """Generate ``coords_split``'s sources one at a time and stack them for the batched likelihood kernel.

    The EMRI twin of :func:`~lisatools.globalfit.moves.addremovemove.batched_templates`, with its
    signature. Each source is produced from **scalar numpy floats** by ``generator.<like_method>`` (the
    generator's single-source path), which returns
    ``(signal (1, nch, ...), start_freqs (1,)[, start_times (1,)])``.

    Returns:
        ``(template_vals, start_freqs)`` for FD, or ``(template_vals, start_freqs, start_times)`` for
        STFT/WDM, with ``template_vals`` of shape ``(n_sources_in_split, nchannels, ...)``.
    """
    like, xp = getattr(generator, like_method), generator.xp
    signals, start_freqs, start_times = [], [], []
    for row in coords_split:
        out = like(*row, **like_kwargs)
        signals.append(out[0])
        start_freqs.append(out[1])
        if len(out) > 2:
            start_times.append(out[2])

    template_vals = xp.concatenate(signals, axis=0)
    start_freqs = xp.concatenate(start_freqs)
    if start_times:
        return template_vals, start_freqs, xp.concatenate(start_times)
    return template_vals, start_freqs


class EMRISpecialMove(MultiGPUResidualAddRemoveMove):
    """Multi-GPU add/remove move for per-source (scalar-float) EMRI waveforms.

    Same constructor and behaviour as :class:`MultiGPUResidualAddRemoveMove`, with per-source templates
    (:func:`single_source_templates`) and split halves balanced across the GPUs (:meth:`get_split_inds`).
    """

    SUPPORTS_WORKERS = True
    templates_for_split = staticmethod(single_source_templates)
    #: A chunk is a few sources (``batch_size_per_gpu``): emptying the pool after every chunk would force fresh,
    #: driver-serialising allocations each time. The pools are emptied around each leaf's residual update.
    EMPTY_POOL_PER_CHUNK = False

    def get_split_inds(self) -> np.ndarray:
        """Half-split the ensemble with per-GPU-balanced membership.

        The walker -> AC-entry map is contiguous per split
        (``AnalysisContainerArray.gpu_splits`` uses ``np.split``), so eryn's
        default full-row shuffle makes each half's per-GPU share
        hypergeometric: the number of sequential ``batch_size_per_gpu`` chunks
        per likelihood call is set by the *largest* split share, and the tail
        chunks drive one GPU while the others idle. Shuffling within each
        split's contiguous block instead keeps every half exactly balanced
        across GPUs (same idea as ``TDMBHSpecialMove.get_split_inds``, but
        indexed by split position so non-contiguous device ids work too).
        """
        all_inds = np.tile(np.arange(self.nwalkers), (self.ntemps, 1))
        inds = all_inds % self.nsplits
        if self.randomize_split:
            if self.acs.gpus is None:
                for row in inds:
                    np.random.shuffle(row)
            else:
                num_splits = len(self.acs.gpus)
                num_per_split = self.nwalkers // num_splits
                for row in inds:
                    for k in range(num_splits):
                        np.random.shuffle(
                            row[k * num_per_split:(k + 1) * num_per_split]
                        )
        return inds
