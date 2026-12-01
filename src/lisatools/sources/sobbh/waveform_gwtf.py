"""

Waveform/likelihood/inner-product generator using the gwtf package (https://github.com/cchapmanbird/gwtf).

The waveform used here is TaylorT3, same as what is used in waveform.py.
The fresnel approximation models the time-frequency waveform of each segment under a box-car or a Tukey window:
on an overlapping STFT grid, the grid's own Tukey alpha = 1 segment window.
Using a leading order time-frequency local response function.

"""
try:
    import cupy as cp # type: ignore
except (ImportError, ModuleNotFoundError):
    cp = None   # type: ignore
import numpy as np
from pygwtf.models import TaylorT3Spin
from pygwtf.generator import AnalyticTimeFrequencyWaveform

from ...utils.constants import C_SI
from ...utils.utility import asnumpy
from ..utils import sobhb_coalescence_phase
from ...detector import Orbits
from ...domains import STFTSettings, STFTSignal

# XYZ -> AET, orthonormal (so AET -> XYZ is the transpose). Rows are A, E, T.
M_AET = np.array([[-1, 0, 1] / np.sqrt(2),
                  [1, -2, 1] / np.sqrt(6),
                  [1, 1, 1] / np.sqrt(3)])

# Same bands as SC_Search's DEFAULT_PSD_CLIP_BANDS (TDI transfer-function nulls).
DEFAULT_PSD_DROP_BANDS = [(0.029, 0.031), (0.059, 0.061), (0.089, 0.091)]



class GWTF_generator:

    def __init__(self,
                 settings: STFTSettings,
                 orbits: Orbits,
                 T_obs: float,
                 fresnel_kernel_width = 10,
                 use_GPU = True,
                 psd_drop_bands = DEFAULT_PSD_DROP_BANDS,
                 tukey_alpha = None,
                 phase_at_coalescence: bool = False):
        """
        Assumptions:
        - Data and noise are lisatools XYZ STFT arrays on the active band. Map the data with to_gwtf_layout_from_xyz
          and the XYZ inverse covariance with invC_aet_from_invC before calling compute_inner_products.
        - Inner products use the full AET inverse covariance (off-diagonal channel terms kept), not a diagonal PSD.
        - The TDI transfer-function nulls are removed with psd_drop_bands (invC set to zero there).
        - tukey_alpha: None -> box-car Fresnel kernel. Otherwise the Tukey-windowed Fresnel kernel with this taper
          fraction, which should match the per-segment STFT window of the data (window_taper_duration / dT).
        - Overlapping grid (settings.overlap >= 3): the segments start settings.dt apart and are cut by the grid's
          segment window (settings.segment_window, Tukey alpha = 1), so the Tukey kernel with alpha = 1 is used over
          the window's span: settings.seg_duration for the periodic window, one sample less for the symmetric one,
          which is zero on the last sample. The inner products carry settings.differential_component, so that
          their sum over the segments counts the data once. Needs a pygwtf with config 'dT_hop'.

        Frequency grid: the gwtf grid is the lisatools active band, STFT bins settings.ind_min..settings.ind_max
        (nF = settings.NF_active), with gwtf bin 0 centred on settings.f_arr[0] (config 'fmin').

        Parameters:
            settings: STFTSettings object, which contains the STFT grid and windowing information.
            orbits: Orbits object, which contains the spacecraft positions and light travel times.
            T_obs: Observation time in seconds.
            fresnel_kernel_width: Width of the Fresnel kernel in number of frequency bins (default 10).
            use_GPU: Whether to use GPU (cupy) or CPU (numpy)
            psd_drop_bands: List of (f_lo, f_hi) tuples [Hz] where the inverse covariance is set to zero (zero information).
            tukey_alpha: Tukey window alpha parameter for the Fresnel kernel. 
                If None, a box-car kernel is used. Otherwise, the Tukey windowed Fresnel kernel is used.
                On an overlapping grid the kernel is the grid's Tukey alpha = 1 window: None or 1.
            phase_at_coalescence: meaning of parameter column 7. False (default): phi_0, the orbital phase at the
                data start settings.t0 (where the GW frequency is f0), converted internally to the coalescence
                phase pygwtf takes. True: phi_coal, the coalescence phase, passed through. Same convention as
                SOBBHTaylorT3TDIWaveform(phase_at_coalescence=...).
        """

        overlapping = settings.overlap != 1
        if overlapping and tukey_alpha is not None and float(tukey_alpha) != 1.0:
            raise ValueError(
                f"An overlapping STFT grid (overlap = {settings.overlap}) is cut by its own Tukey alpha = 1 "
                f"segment window: tukey_alpha must be None or 1, got {tukey_alpha}."
            )

        # Constructor arguments, used by MultiGPUResidualAddRemoveMove to build one replica per GPU
        # (it rebuilds the generator as GWTF_generator(**self.kwargs) with "orbits" swapped for that device's orbits).

        self.psd_drop_bands = psd_drop_bands
        self.tukey_alpha = tukey_alpha
        self.use_tukey = overlapping or tukey_alpha is not None
        self.phase_at_coalescence = bool(phase_at_coalescence)

        self.kwargs = dict(settings=settings,
                           orbits=orbits,
                           T_obs=T_obs,
                           fresnel_kernel_width=fresnel_kernel_width,
                           use_GPU=use_GPU,
                           psd_drop_bands=self.psd_drop_bands,
                           tukey_alpha=self.tukey_alpha,
                           phase_at_coalescence=self.phase_at_coalescence)


        self.settings = settings

        self.dF = settings.df # Frequency bin width
        self.dT_hop = settings.dt # Time between the starts of consecutive segments
        # Time the window of a segment spans: the segment itself, but for the symmetric window of an overlapping
        # grid, sin^2(pi n / (N - 1)) over the N samples of a segment, which spans N - 1 sample spacings.
        if overlapping and settings.sym_window:
            self.dT = (settings._symmetric_window_samples() - 1) * settings.sample_cadence
        else:
            self.dT = settings.seg_duration

        self.nT = settings.NT # Number of time segments
        # The gwtf grid is the lisatools active band, STFT bins settings.ind_min..settings.ind_max ('fmin' = settings.f_arr[0] below).
        self.nF = settings.NF_active # Number of gwtf frequency bins (must match the data/invC width)

        # gwtf t=0 is the start of the first segment, i.e. settings.t0 (= t_init + 850.5 + pad_trim)
        self.t_starts = settings.t0 + np.arange(self.nT) * self.dT_hop # (nT,) segment starts for GWTF
        self.f_grid = settings.f_arr # (nF,) central frequency grid for GWTF

        self.T_obs = T_obs # Observation time in seconds.

        # midpoints of the segment windows, used for the spacecraft positions and LTTs.
        t_midpoints = orbits.xp.asarray(self.t_starts + self.dT/2) # (nT,) on the orbits backend

        # Compute orbital quantities for response from the orbits object.
        # NOTE: Spacecraft positions are computed in equitorial frame, so the response function needs (ra,dec) instead of (lon,lat) for the sky location.
        spacecraft_positions = orbits.xp.stack([orbits.get_pos(t_midpoints, sc) for sc in (1, 2, 3)], axis=1) # (nT, 3 (spacecrafts), 3 (x,y,z)) for GWTF

        # 12, 23, 31 only needed for gwtf for now
        spacecraft_LTTs = orbits.xp.stack([orbits.get_light_travel_times(t_midpoints, link) for link in (12, 23, 31)], axis=1) * C_SI # (nT, 3), seconds -> metres, as gwtf expects

        # Setup config that waveform generator needs
        config = {'nT':self.nT,
                  'nF':self.nF,
                  'dT':self.dT,
                  'dF':self.dF,
                  'fmin': float(settings.f_arr[0]),        # centre of active bin 0 = ind_min*dF
                  'kernel_width':fresnel_kernel_width}
        if overlapping:
            config['dT_hop'] = self.dT_hop
            config['alpha'] = 1.0
        elif self.use_tukey:
            config['alpha'] = float(tukey_alpha)

        if use_GPU:
            backend = 'gpu'
            self.xp = cp
        else:
            backend = 'cpu'
            self.xp = np
        self.config = config
        self.backend = backend

        self.spacecraft_positions = self.xp.asarray(spacecraft_positions)
        self.spacecraft_LTTs = self.xp.asarray(spacecraft_LTTs)

        # gwtf generator that computes the per-segment <d|h> and <h|h> inner products (global-fit mode, full invC).
        self.inner_product_statistics_object = AnalyticTimeFrequencyWaveform(model_class=TaylorT3Spin,
                                                                config=config,
                                                                tdi_type=2,
                                                                backend=backend,
                                                                spacecraft_orbits=self.spacecraft_positions,
                                                                spacecraft_ltts=self.spacecraft_LTTs,
                                                                block_vectorised_gpu = use_GPU, # Block vectorised mode (GPU only), better for small batches -> global fit
                                                                gf_mode = True, # Use the GF mode, allowing for one data and invC array per walker.
                                                                use_tukey = self.use_tukey,
                                                                full_invC = True, # Full inverse covariance kernels (required: invC is only passed at call time).
                                                                )

        if overlapping and self.nT > 1:
            # ! a pygwtf without config 'dT_hop' ignores it and would space the segments by their duration
            hop = float(asnumpy(self.inner_product_statistics_object.t_tranche[1]))
            if hop != self.dT_hop:
                raise NotImplementedError(
                    f"The installed pygwtf does not support overlapping segments (config 'dT_hop'): its segments "
                    f"start {hop} s apart instead of {self.dT_hop} s. GWTF_generator needs it for overlap = "
                    f"{settings.overlap}."
                )

        # Waveform-only generator (non-gf_mode), built lazily in compute_time_frequency_waveform.
        # Only used for the residuals at the last step.
        self.waveform_gen_object = None

    def to_gwtf_layout(self, arr):
        """
        Map a lisatools STFT array onto the gwtf grid (used for the data, via to_gwtf_layout_from_xyz).

        - Reshape from ([#nWalkers,] #nChannels, #nT, #NF_active) to ([#nWalkers,] #nT, #nF, #nChannels)

        Parameters:
            arr: ([#nWalkers,] #nChannels, #nT, #NF_active) array on the active band settings.ind_min..settings.ind_max.
                 The walker axis is optional.
        Returns:
            ([#nWalkers,] #nT, #nF, #nChannels) view on the gwtf grid (the same active band, nF = NF_active).
        """
        out = self.xp.asarray(arr)          # ([nW,] 3, nT, NF_active)

        # (#nChannels, #nT, #nF) -> (#nT, #nF, #nChannels)
        if out.ndim == 3:
            return out.transpose(1, 2, 0)
        # (#nWalkers, #nChannels, #nT, #nF) -> (#nWalkers, #nT, #nF, #nChannels)
        return out.transpose(0, 2, 3, 1)

    def to_gwtf_layout_from_xyz(self, data_xyz):
        """
        Map lisatools XYZ STFT data (e.g. the global-fit residuals) onto the gwtf grid in AET.

        Parameters:
            data_xyz: ([#nWalkers,] 3 XYZ, #nT, #NF_active) complex array.
        Returns:
            ([#nWalkers,] #nT, #nF, 3 AET) contiguous complex array on self.xp.
        """
        data_xyz = self.xp.asarray(data_xyz)
        M = self.xp.asarray(M_AET)
        data_aet = self.xp.einsum("ci,...itf->...ctf", M, data_xyz) # ([nW,] 3 AET, nT, NF_active)
        return self.xp.ascontiguousarray(self.to_gwtf_layout(data_aet))

    def invC_aet_from_invC(self, invC):
        """
        Full AET inverse covariance on the gwtf grid from the lisatools XYZ inverse covariance.

        M_AET is orthonormal, so C_AET = M C_XYZ M^T and invC_AET = M invC_XYZ M^T: a rotation per
        (segment, bin), no matrix inversion. The full complex 3x3 matrix is kept, including the
        off-diagonal AET terms, so the gwtf inner products equal lisatools' XYZ inner products.

        The inner-product factor, 4 times settings.differential_component, is folded in here, once, so
        compute_inner_products passes the result to gwtf with invC_prefolded=True (no per-call multiply or copy).
        It is 4*dF on a contiguous grid and 4*dF / settings.window_power on an overlapping one, where the sum over
        segments would otherwise count the data window_power times. Bins with f <= 0 and the psd_drop_bands are set
        to zero (zero information).

        Parameters:
            invC: ([#nWalkers,] 3, 3, #nT, #NF_active) XYZ inverse covariance.
        Returns:
            ([#nWalkers,] #nT, #nF, 3 AET, 3 AET) contiguous array on self.xp, same dtype as invC, times
            4 * settings.differential_component.
        """
        invC = self.xp.asarray(invC)
        batched = invC.ndim == 5
        if not batched:
            invC = invC[None]

        M = self.xp.asarray(M_AET)

        out = self.xp.empty((invC.shape[0],) + invC.shape[-2:] + (3, 3), dtype=invC.dtype)  # (nW, nT, NF_active, 3, 3)

        # invC_AET = M · invC_XYZ · M^T, one walker at a time so the einsum temporary is one walker's size.
        for w in range(invC.shape[0]):
            out[w] = self.xp.einsum("ci,ijkl,dj->klcd", M, invC[w], M)   # rotate, keep the full complex matrix

        # Fold in the inner-product factor once (4*dF on a contiguous grid); gwtf is called with invC_prefolded=True
        out *= 4*float(self.settings.differential_component)

        f = self.xp.asarray(self.settings.f_arr)
        drop = f <= 0 # Drop the DC bin (f=0) and any negative frequencies (shouldn't be present, but just in case).
        for f_lo, f_hi in (self.psd_drop_bands or []):
            drop |= (f >= f_lo) & (f <= f_hi)
        out[:, :, drop] = 0.0                                             # zero information (also overwrites any inf/NaN at f <= 0)

        return out if batched else out[0]

    def _to_gwtf_parameters(self, params):
        """
        Convert the lisatools parameters to the gwtf (TaylorT3Spin) parameters.

        Note this is in the waveform basis not the sampling basis. This is simply converting the variables internally.

        params: (#nSources, 11) array of parameters (the SOBBHTaylorT3TDIWaveform basis), where the columns are:
        0: m1 (Msun), 1: m2 (Msun), 2: s1, 3: s2 (aligned spins), 4: dist (Gpc), 5: inc (rad),
        6: f0 (Hz, GW frequency at the data start settings.t0, i.e. gwtf t=0),
        7: the orbital phase (rad, mojito / SOBBHTaylorT3TDIWaveform strain convention):
           phi_0, the phase at the data start (where the GW frequency is f0), if not self.phase_at_coalescence;
           phi_coal, the coalescence phase (Phi(x) = phi_coal - P(x)), if self.phase_at_coalescence,
        8: psi (rad), 9: ra, 10: dec (rad, in the frame of the orbits)

        Returns Mc, eta, cosinc, dist_pc, f0, s1, s2, phi_coal, psi, ra, dec (distance in pc). phi_0 is converted
        to phi_coal = phi_0 + P(x0) (sobhb_coalescence_phase, on the host); phi_coal is passed through. pygwtf
        uses the mojito polarisation convention, so gwtf(phi_coal) == TD(phi_coal) with no phase offset.
        """
        m1, m2, s1, s2, dist, inc, f0, phase, psi, ra, dec = params.T

        Mc = (m1 * m2)**(3/5) / (m1 + m2)**(1/5)
        eta = (m1 * m2) / (m1 + m2)**2
        cosinc = self.xp.cos(inc)
        dist_pc = dist * 1.0e9 # Convert distance from Gpc to pc

        if self.phase_at_coalescence:
            phi_coal = phase
        else:
            # sobhb_coalescence_phase is numpy-only: evaluate on the host, return on this generator's backend
            phi_coal = self.xp.asarray(np.atleast_1d(sobhb_coalescence_phase(
                *(asnumpy(a) for a in (m1, m2, s1, s2, f0, phase))
            )))

        return Mc, eta, cosinc, dist_pc, f0, s1, s2, phi_coal, psi, ra, dec

    def _split_parameters(self, params):
        """
        Split the lisatools parameters into the gwtf waveform and response parameter arrays.

        params: (#nSources, 11) array of parameters, see _to_gwtf_parameters.

        Returns the gwtf waveform parameters (M, eta, cosinc, D (pc), f0, s1, s2, phi_coal) and
        response parameters (cosinc, psi, ra, dec).
        """
        params = self.xp.asarray(params)

        Mc, eta, cosinc, dist_pc, f0, s1, s2, phi_coal, psi, ra, dec = self._to_gwtf_parameters(params)

        M = Mc * (eta)**(-3/5)

        wf_params = self.xp.column_stack((M, eta, cosinc, dist_pc, f0, s1, s2, phi_coal))
        resp_params = self.xp.column_stack((cosinc, psi, ra, dec))

        return wf_params, resp_params

    def compute_time_frequency_waveform(self, params, channel_basis="AET"):
        """
        Compute the time-frequency waveform for each source.

        params: (#nSources, 11) array of parameters, see _to_gwtf_parameters.

        channel_basis: "AET" (gwtf's native output) or "XYZ" (the basis of the lisatools data/residuals).

        Returns: stft_waveform_filled (list)
        1. Each element of the list corresponds to a source.
        2. Each element is a STFTSignal object, which contains the time-frequency waveform
        """
        wf_params, resp_params = self._split_parameters(params)

        # gf_mode only supports the inner-product kernels, so waveforms come from a separate
        # non-gf_mode generator on the same grid/orbits. Built on first use, no data/invC needed.
        if self.waveform_gen_object is None:
            self.waveform_gen_object = AnalyticTimeFrequencyWaveform(model_class=TaylorT3Spin,
                                                                    config=self.config,
                                                                    tdi_type=2,
                                                                    backend=self.backend,
                                                                    spacecraft_orbits=self.spacecraft_positions,
                                                                    spacecraft_ltts=self.spacecraft_LTTs,
                                                                    use_tukey=self.use_tukey,
                                                                    )

        waveform_array = self.waveform_gen_object(parameters=wf_params,
                                                  parameters_response=resp_params,
                                                  out=None,
                                                  compute_statistic=False)

        # gwtf layout -> lisatools layout: (nSources, nTimes, nF, nChannels) -> (nSources, nChannels, nTimes, nF)
        arr = waveform_array.transpose(0, 3, 1, 2)
        if channel_basis == "XYZ":
            # M_AET is orthonormal, so AET -> XYZ is its transpose (inverse of a orthonormal matrix is its transpose).
            arr = self.xp.einsum("ci,sctf->sitf", self.xp.asarray(M_AET), arr)
        elif channel_basis != "AET":
            raise ValueError(f"channel_basis must be 'AET' or 'XYZ', got {channel_basis!r}.")
        # move to whichever backend the settings use (np.asarray refuses cupy input, so go through asnumpy)
        arr = self.settings.xp.asarray(arr) if self.settings.backend.uses_cupy else asnumpy(arr)

        # Create a list of STFTSignal objects, one for each source.
        stft_waveform_filled = [STFTSignal(arr[source_num], self.settings) for source_num in range(arr.shape[0])]
        
        return stft_waveform_filled

    def get_signals_for_residuals(self, *params):
        """
        Waveform for residual add/remove in the global fit (the move's waveform_gen_method).
        params: the 11 parameters in _to_gwtf_parameters order, as separate arguments. Either scalars
                (one source) or equal-length 1-D arrays (a batch,
                the move's get_waveforms_here path).

        Returns a single STFTSignal for scalar input, else a list of STFTSignal, one per source.
        Signals are in XYZ (the basis of the lisatools residuals) on the settings backend.
        """
        if len(params) != 11:
            raise ValueError(f"Expected 11 parameters, got {len(params)}.")

        # Check if its batched or single 
        single = all(np.ndim(p) == 0 for p in params)

        # Rewire into the (#nSources, 11) array of parameters, where the columns are:
        # 0: m1, 1: m2, 2: s1, 3: s2, 4: dist (Gpc), 5: inc, 6: f0, 7: phi_coal, 8: psi, 9: ra, 10: dec
        params_arr = self.xp.stack([self.xp.atleast_1d(self.xp.asarray(p, dtype=self.xp.float64)) for p in params], axis=1) # (nSources, 11)

        # Compute the time-frequency waveform in XYZ (the basis of the lisatools residuals) on the settings backend.
        signals = self.compute_time_frequency_waveform(params_arr, channel_basis="XYZ")

        return signals[0] if single else signals

    def compute_inner_products_per_segment(self, params, data_indices, data, noise):
        """
        Per time-segment inner products.

        params: (#nSources, 11) array of parameters, see _to_gwtf_parameters.

        data_indices: (#nSources,) array of indices corresponding to walker for the data and invC arrays for each source.

        data: (#nWalkers, #nT, #nF, 3 AET) on the gwtf grid (to_gwtf_layout_from_xyz).

        noise: (#nWalkers, #nT, #nF, 3, 3) AET inverse covariance with the inner-product factor folded in
            (invC_aet_from_invC).

        Returns d_h, h_h each of shape (#nSources, #nT).
        """
        wf_params, resp_params = self._split_parameters(params)

        # NOTE:  nWalkers <= nSources, as we have nTemps. Where nWalkers x nTemps = nSources.

        # Contains the inner product statistics for each source, shape (nSources, nT, 2) -> (d_h, h_h) per segment.
        statistic_array = self.inner_product_statistics_object(parameters=wf_params,#(#nSources)
                                        channels=self.xp.asarray(data), #(#nWalkers, #nT, #nF, #nChannels)
                                        invC=self.xp.asarray(noise),#(#nWalkers, #nT, #nF, #nChannels, #nChannels)
                                        parameters_response=resp_params,
                                        out = None,
                                        compute_statistic=True,
                                        data_indices = data_indices,
                                        invC_prefolded = True) # (nSources)

        return statistic_array[:,:,0], statistic_array[:,:,1]


    def compute_inner_products(self, params, data_indices, data, noise):
        """
        Compute inner products <d|h> and <h|h> for each source, summed over time segments.

        Args:
            params: (#nSources, 11) array of parameters, see _to_gwtf_parameters.
            data_indices: (#nSources,) array of indices corresponding to walker for the data and invC arrays for each source.
            data: (#nWalkers, #nT, #nF, 3 AET) on the gwtf grid (to_gwtf_layout_from_xyz).
            noise: (#nWalkers, #nT, #nF, 3, 3) AET inverse covariance with the inner-product factor folded in
                (invC_aet_from_invC).

        Returns d_h_per_source, h_h_per_source each of shape (#nSources,).


        """
        data_indices = self.xp.asarray(data_indices)

        d_h, h_h = self.compute_inner_products_per_segment(params, data_indices, data, noise)

        d_h_per_source = self.xp.sum(d_h, axis=1)
        h_h_per_source = self.xp.sum(h_h, axis=1)
        # log_likelihoods = -0.5 * (h_h_per_source.real - 2*d_h_per_source.real)

        return d_h_per_source, h_h_per_source
