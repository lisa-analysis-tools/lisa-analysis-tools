"""The run's EMRI generator, data layout and stored EMRI coordinates, for the single-card worker checks.

Started as the step 0 spike of tasks/todo_card_workers.md: pieces shared by the main process and the worker.

Everything here is built from plain values, so a spawned process can build its own copy on its card.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = "/data/asantini/globalfit/MOJITO_DATA/mojito_light_2p5s/"
REF, T0, N, DT = 97729089.327664, 98449939.827664, 12320640, 5.0
STFT_DT, FMIN, FMAX = 86400.0, 1e-4, 0.09999
NCH, NT, NF_ACTIVE = 3, 713, 8631
RUNTIME = dict(mode_selection_threshold=1e-4)


def make_generator():
    """The run's EMRI generator (mojito_run_2/blocks/emri.yaml), on the current card."""
    from lisatools.detector import L1Orbits
    from lisatools.domains import TDSettings
    from lisatools.globalfit.preprocessing import find_file
    from lisatools.sources.emri.waveform import EMRITDIWaveform

    orbits = L1Orbits(find_file(os.path.join(PATH, "data", "EMRI", "L1"), "EMRI", 0), force_backend="cuda12x",
                      frame="icrs", armlength=2493162305.42235)
    orbits.configure(linear_interp_setup=True, dt=500.0)
    grid = TDSettings(N=N, dt=DT, t0=T0, force_backend="cuda12x")
    return EMRITDIWaveform(
        waveform_kwargs=dict(amplitude_kwargs={}, inspiral_kwargs=dict(DENSE_STEPPING=0, buffer_length=100, err=1.0e-08),
                             sum_kwargs=dict(pad_output=True)),
        tdi_generation="2nd generation", tdi_channels="XYZ", order=25, buffer_time=15000, fft_batch_size=1,
        run_async=True, waveform_t0=REF, data_td_settings=grid, sampling_frequency=1.0 / DT, orbits=orbits,
        tukey_alpha=0.11574074074074074, stft_dt=STFT_DT, freq_min=FMIN, freq_max=FMAX, force_backend="cuda12x")


def make_settings():
    from lisatools.domains import STFTSettings

    s = STFTSettings(t0=T0, dt=STFT_DT, df=1.0 / STFT_DT, NT=NT, NF=int(STFT_DT / DT) // 2 + 1, min_freq=FMIN,
                     max_freq=FMAX, sample_cadence=DT, force_backend="cuda12x")
    assert s.NF_active == NF_ACTIVE, s.NF_active
    return s


class _StubOrbits:
    args, kwargs = (), {}


class _StubSensMat:
    def __init__(self, orbits=None):
        self.orbits = orbits if orbits is not None else _StubOrbits()
        self.kwargs = {"orbits": self.orbits}


class _StubAC:
    sens_mat = _StubSensMat()


class OneCardHost:
    """What ``STFTComputationGroup`` reads from an ``AnalysisContainerArray``, for one card, from plain arrays."""

    external_noise_rows = False

    def __init__(self, settings, data, invC, num, device=0):
        self.settings, self.nchannels, self.gpus = settings, NCH, [device]
        self.gpu_splits = [np.arange(num)]
        self.linear_data_arr, self.linear_psd_arr = [data.ravel()], [invC.ravel()]
        self.acs = np.asarray([_StubAC() for _ in range(num)], dtype=object)


class MainSide(OneCardHost):
    """The attributes ``CardSnapshot`` reads from a container, for one card of the main process."""

    num_splits, domain_group_kwargs = 1, {}

    def cpp_split(self, i):
        return self.group


def make_group(data, invC, d_d, device=0):
    """The per-card likelihood workspace over ``data`` and ``invC``, with the data terms ``d_d`` given."""
    import cupy as cp
    from lisatools.domaincomputation import STFTComputationGroup

    group = STFTComputationGroup(OneCardHost(make_settings(), data, invC, data.shape[0], device), split_index=0,
                                 tdi_type="XYZ", force_backend="cuda12x")
    group.d_d = cp.asarray(d_d)
    return group


def likelihoods(gen, group, rows, data_index, run_async=True):
    """Waveform, likelihood and host copy for ``rows`` (one source each), as the EMRI move does per card."""
    import cupy as cp

    signals, start_freqs, start_times = [], [], []
    for row in rows:
        out = gen(*[float(x) for x in row], **RUNTIME)
        signals.append(out[0]); start_freqs.append(out[1]); start_times.append(out[2])
    index = cp.asarray(data_index, dtype=cp.int32)
    ll = group.compute_signal_likelihood(index, index, cp.concatenate(signals, axis=0), cp.concatenate(start_freqs),
                                         cp.concatenate(start_times), run_async=run_async)
    return cp.asnumpy(ll)


def load_rows():
    from lisatools.globalfit.stock.l2d.blocks.utility import prior_class

    prior = prior_class("mojitolight.EMRIPrior").prior_factory()
    coords = np.load(os.path.join(HERE, "emri_coords.npy"))[0]  # (walkers, 8 leaves, 12): stored run coordinates
    return prior.get_transforms().both_transforms(coords[:, 0])  # leaf 0 of every walker


def drop_few_last_error():
    """Forget the exception FEW's integrator keeps from its last failed step (``Integrate.last_error``).

    Its traceback holds every frame of the call that raised it, so the callers' local arrays (here the
    templates and the likelihood workspace) stay alive until another step fails. Returns how many were cleared.
    """
    import gc

    from few.trajectory.integrate import Integrate

    n = 0
    for obj in gc.get_objects():
        if isinstance(obj, Integrate) and getattr(obj, "last_error", None) is not None:
            obj.last_error = None
            n += 1
    return n
