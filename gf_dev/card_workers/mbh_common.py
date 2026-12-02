"""The run's MBH generator and stored MBH coordinates, for the single-card worker checks.

Built from plain values, like ``spike_common.py`` for the EMRI generator, so a spawned process can build its
own copy. The coordinates are read from the backend of a cut-down check run (``make_run_check.py ... mbh``):
real seeded walkers in the sampling basis, turned into waveform arguments by the prior's own transform.
"""

import os

import numpy as np

import spike_common as sc

HERE = os.path.dirname(os.path.abspath(__file__))
OBSERVATION_TIME = 62324050.5  # the run's upper limit of the coalescence-time prior (does not enter the transform)
#: as ``TDMBHSpecialMove`` passes them: ``synchronize = not run_async`` at the likelihood, nothing at the residuals
LIKE_KWARGS, RESIDUAL_KWARGS = {"synchronize": False}, {}


def make_generator():
    """The run's MBH generator (mojito_run_2/blocks/mbh.yaml), on the current card."""
    from lisatools.detector import L1Orbits
    from lisatools.domains import TDSettings
    from lisatools.globalfit.preprocessing import find_file
    from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform

    orbits = L1Orbits(
        find_file(os.path.join(sc.PATH, "data", "MBHB", "L1"), "MBHB", 0),
        force_backend="cuda12x",
        frame="icrs",
        armlength=2493162305.42235,
    )
    orbits.configure(linear_interp_setup=True, dt=500.0)
    grid = TDSettings(N=sc.N, dt=sc.DT, t0=sc.T0, force_backend="cuda12x")
    return PhenomTHMTDIWaveform(
        waveform_kwargs=dict(
            atol=1e-4, rtol=1e-4, coarse_grain=False, higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True
        ),
        Tobs=5259692,
        start_freq=5e-5,
        use_reference_time=True,
        waveform_t0=sc.REF,
        data_td_settings=grid,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / sc.DT,
        orbits=orbits,
        order=20,
        tukey_alpha=0.11574074074074074,
        stft_dt=sc.STFT_DT,
        freq_min=sc.FMIN,
        freq_max=sc.FMAX,
        fft_batch_size=8,
        buffer_time=15000,
        force_backend="cuda12x",
        run_async=True,
    )


def save_rows(backend: str) -> str:
    """Keep the MBH coordinates of a check run's backend next to this file (``mbh_coords.npy``)."""
    import h5py

    with h5py.File(backend, "r") as f:
        coords = np.asarray(f["global_fit/chain/mbh"])  # (iterations, 1, temperatures, walkers, leaves, 11)
    path = os.path.join(HERE, "mbh_coords.npy")
    np.save(path, coords)
    return path


def load_rows(num: int):
    """``num`` distinct stored walkers as waveform arguments, shape ``(num, 11)``."""
    from lisatools.globalfit.stock.l2d.blocks.utility import prior_class

    prior = prior_class("mojitolight.MBHBPrior").prior_factory(observation_time=OBSERVATION_TIME)
    coords = np.load(os.path.join(HERE, "mbh_coords.npy"))
    rows = np.unique(coords.reshape(-1, coords.shape[-1]), axis=0)
    if len(rows) < num:
        raise ValueError(f"only {len(rows)} distinct stored rows, {num} asked")
    return prior.get_transforms().both_transforms(rows[:num])
