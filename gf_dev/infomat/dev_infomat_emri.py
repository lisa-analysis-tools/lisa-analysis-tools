import ctypes, os
# Turn off transparent huge pages for this process and its children: no stalls compacting memory on this fragmented node
assert ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) == 0   # 41 = PR_SET_THP_DISABLE
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"                            # numpy: don't ask for huge pages for big arrays
# Only this card is visible to cupy and JAX (must be set before either is imported); it is then device 0
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import numpy as np
import matplotlib.pyplot as plt
import h5py
import sys, os

import logging
logger = logging.getLogger()
#setup logger for this notebook
logging.basicConfig(level=logging.INFO)

backend = "cuda12x"
import cupy as cp
gpus = [0]
cp.cuda.runtime.setDevice(gpus[0])
# Restrict JAX to only see the target GPU — must be set before JAX backend init
import jax

jax.config.update("jax_cuda_visible_devices", ",".join(str(gpu) for gpu in gpus))

from lisatools.detector import L1Orbits
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.domains import FDSignal, STFTSettings, TDSignal, FDSettings, TDSettings
from lisatools.utils.constants import YRSID_SI
from lisatools.utils.utility import tukey, asnumpy
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.diagnostic import covariance, info_matrix, estimate_eps
from lisatools.globalfit.preprocessing import L1ProcessingStep

from ereborpriors.stock.mojitolight import EMRIPrior
from eryn.backends import HDFBackend
import cantuccio
#waveforms 
from lisatools.sources.emri.waveform import EMRITDIWaveform

TOBS = 2 * YRSID_SI
DT = 5.0
FMIN = 1e-4
FMAX = 1e-1
BIG_DT = 1 * 24 * 3600.0

MOJITO_REFERENCE_TIME = 97729089.327664

TUKEY_ALPHA = 1 / FMIN / BIG_DT

MODULATION = dict(R_d=1.99506849, z_d=0.16776102, f_b=0.64907336, r_b=1.71475300)
SOURCE_INDEX = 7

SAMPLES_PATH = "/data/asantini/globalfit/erebor_org_setup/mojito_runs/test_emri_psd_runtime_act_ensemble_parameter_estimation_main.h5"

def get_loader():
    sources = [
        "emri",
        ]

    source_ids = {
        "emri": [SOURCE_INDEX],  # np.arange(0, 20).tolist(),
    }


    processor_init_kwargs = dict(
            L1_folder="/data/asantini/globalfit/MOJITO_DATA/mojito_light_2p5s",
            source_types=sources,
            source_ids=source_ids,
            verbose=True,
            do_plots=False,
            orbits_class=L1Orbits,
            store_individual_timeseries=False,
            orbits_kwargs=dict(force_backend="cpu", frame="icrs"),  # icrs
        )

    downsample_kwargs = {
        "target_fs": 1 / DT,  # Hz — target sampling rate (None = no downsampling).
        "window": (
            "kaiser",
            31.0,
        ),  # Kaiser window beta parameter (higher = more aggressive anti-aliasing)
    }

    highpass_kwargs = {
        "cutoff": 1e-5,  # Hz — highpass cutoff frequency
        "order": 2,  # Butterworth filter order
        "zero_phase": True,
    }

    lowpass_kwargs = {
        "cutoff": 0.8 * downsample_kwargs["target_fs"],  # Hz — lowpass cutoff frequency
        "order": 2,  # Butterworth filter order
        "zero_phase": True,
    }

    trim_kwargs = {
        "duration": 200 * 3600,  # seconds — duration to trim from each end
        "is_percent": False,  # If True, 'duration' is interpreted as a percentage of the total signal length
        "trimming_type": "from_each_end",  # "from_each_end" or "from_start"
    }

    preprocess_kwargs = dict(
        highpass_kwargs=highpass_kwargs,
        lowpass_kwargs=lowpass_kwargs,
        trim_kwargs=trim_kwargs,
        downsample_kwargs=downsample_kwargs,
        Tobs=TOBS,
    )

    loader = L1ProcessingStep(**processor_init_kwargs)
    loader.process(**preprocess_kwargs)

    return loader

def get_orbits_settings(loader):
    orbits = loader.orbits
    if backend != "cpu":
        orbits_kwargs = orbits.kwargs.copy()
        orbits_kwargs["force_backend"] = backend
        gpu_orbits = orbits.__class__(*orbits.args, **orbits_kwargs)

    td_signal = loader.td_signal
    data_td_settings = td_signal.settings

    tf_settings_factory = STFTSettings.make_factory(BIG_DT, FMIN, FMAX)
    tf_settings = tf_settings_factory(data_td_settings.t_arr, data_td_settings.dt, force_backend=backend)

    logger.info("Orbits and settings initialized.")

    return orbits, gpu_orbits, data_td_settings, tf_settings

def get_waveform_generator(orbits, data_td_settings):
    # emri waveform kwargs
    hms = [21, 33, 44]

    tlowfit = True  # use a fit to set the starting time of the root finder used in t(f)
    tol = 1e-4  # root finding tolerance

    wave_kwargs = dict(
        sum_kwargs={"pad_output": True},
        inspiral_kwargs={"DENSE_STEPPING": 0, "buffer_length": 100, "err": 1e-8},
        amplitude_kwargs={}
    )

    response_kwargs = dict(
        sampling_frequency=1.0 / DT,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        orbits=orbits,
        order=25,
    )

    waveform_init_kwargs = dict(
        waveform_kwargs=wave_kwargs,
        waveform_t0=MOJITO_REFERENCE_TIME,
        data_td_settings=data_td_settings,
        buffer_time=15_000,
        stft_dt=BIG_DT,
        freq_min=FMIN,
        freq_max=FMAX,
        tukey_alpha=TUKEY_ALPHA,
        force_backend=backend,
        fft_batch_size=2,
        **response_kwargs,
    )

    wave_gen = EMRITDIWaveform(**waveform_init_kwargs)

    logger.info("Waveform generator initialized.")

    return wave_gen

def get_sensitivity_backend(orbits, tf_settings):
    sensitivity_backend = XYZSensitivityBackend(
        orbits=orbits,
        settings=tf_settings,

        force_backend=backend,
    )

    logger.info("Sensitivity backend initialized.")

    return sensitivity_backend

if __name__ == "__main__":
    loader = get_loader()
    orbits, gpu_orbits, data_td_settings, tf_settings = get_orbits_settings(loader)
    wave_gen = get_waveform_generator(gpu_orbits, data_td_settings)
    sensitivity_backend = get_sensitivity_backend(gpu_orbits, tf_settings)
    sensitivity_backend.set_sensitivity_matrix()

    transform_container_initial = EMRIPrior.prior_factory().get_transforms()
    prior_final = EMRIPrior.prior_factory(sample_final_quantities=False)
    transform_container_final = prior_final.get_transforms()

    inner_product_kwargs = dict(psd=sensitivity_backend)

    # load previous samples
    eryn_backend = HDFBackend(SAMPLES_PATH, name="global_fit")
    
    chain = eryn_backend.get_chain(discard=100, temp_index=0)["emri"]
    logl = eryn_backend.get_log_like(discard=100, temp_index=0).flatten()

    samples_source = chain[..., 0, :].reshape(-1, chain.shape[-1])
    samples_physical = transform_container_initial.both_transforms(samples_source)

    try:
        samples_backwards = np.load("./samples_emri_backwards.npy")
        logger.info("Loaded samples from ./samples_emri_backwards.npy")
    except FileNotFoundError:
        logger.info("Transforming samples backwards...")
        samples_backwards = transform_container_final.both_inverse_transforms(samples_physical)
        np.save("./samples_emri_backwards.npy", samples_backwards)
        logger.info("Samples transformed and saved to ./samples_emri_backwards.npy")

    from few.utils.geodesic import get_fundamental_frequencies

    logger.info("Samples loaded and transformed.")
    max_logl_idx = np.argmax(logl)
    sample_for_info = np.median(samples_backwards, axis=0)  #samples_source[max_logl_idx]

    fig, axs = cantuccio.cornerplot(samples_backwards, savepath="./samples_emri_corner.png")

    logger.info("Corner plot of samples saved to ./samples_emri_corner.png")
    
    from functools import partial
    info_mat_kwargs = dict(
        eps=estimate_eps,
        # the Domain-returning method (``mbhb_wave_gen(...)`` gives the raw likelihood arrays)
        waveform_model=wave_gen.get_signals_for_residuals,
        params=sample_for_info,
        parameter_transforms=transform_container_final,
        basis_settings=tf_settings,  # each template is placed on the data grid before differencing
        inner_product_kwargs=inner_product_kwargs,
        )

    info_mat = info_matrix(**info_mat_kwargs)
    info_cov = covariance(info_mat=info_mat, precision=True)


    fig = cantuccio.overlay_covariance(fig=fig, covariance=info_cov, means=sample_for_info)
    plt.savefig("./samples_emri_corner_with_covariance.png", dpi=300)

    breakpoint()