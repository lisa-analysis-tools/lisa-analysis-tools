#ifndef __LAT_DFFR_ANALYTIC_FISHER_HH__
#define __LAT_DFFR_ANALYTIC_FISHER_HH__

// lat_dffr_analytic_fisher.hh -- the analytic Fisher matrix of the DFFR response, for any source model of
// lat_dffr_kernels.hh. Every derivative of the template comes from one formula per pixel,
//     dX_c = sum_s O [d(P W0_cs) K_s + d(P W1_cs) M1_s + P W0_cs dK_s + P W1_cs dM1_s],
//     dK_s = 2 pi i M1_s df_s + i pi M2_s da_s,   dM1_s = 2 pi i M2_s df_s + i pi M3_s da_s,
// with P the reference phasor, W0 and W1 the kernel and moment weights, O the origin phasor, f_s and a_s the
// effective frequency and chirp rate of reception state s, and K = M0, M1, M2 and M3 the windowed moments of the
// midpoint series (dffr_windowed_moments). The bin-independent derivatives d(P W), df_s and da_s come from the build
// of lat_dffr_kernels.hh in dual numbers (lat_dffr_dual.hh), one variant per derivative direction with one tangent,
// so they are exact up to the rounding of the tables themselves, and the source model needs no derivative of its own.
// The amplitude and the phase of the source model are not built: their derivatives are h / A and s i h exactly.
// * The M3 term reaches 4.5e-8 of F_fdot,fdot on six days of six-hour segments (6e-10 on one year of one-day
// * segments), where the stencil checks the matrix to 1e-8; with it the derivatives are exact up to the moments.
// * Two kernels per chunk of sources. The table kernel builds the tables of every pass (Rows segments) of every source
// * into device memory, one block per source and pass, in dual build steps of BuildRows segments; the pixel kernel,
// * one block per source, reads the tables of each pass into shared memory and evaluates its pixels. Apart, the build
// * runs at full parallelism and the pixels do not share their registers with it.
// * Terms: the largest x of a source's reception states over all its passes picks 4, 6 or 8 terms of the midpoint
// * series for all its pixels (lat_midpoint_series_terms), each at the rounding of the moments there. The pixel kernel
// * is compiled once per term count and launched three times per chunk, each launch taking the sources of its count:
// * one series per kernel needs far fewer registers than the three in one.
// * Support: each row's own band, 2 n_side_bins + 1 bins about its carrier, within the noise row.
// * The output is that of dffr_information_matrix: F_ij = 4 df Re sum conj(dh_i) invC dh_j, exactly symmetric; a step
// * of zero or less freezes a parameter (zero row and column), and a positive step only marks it active.
// ! The moments hold to 3e-6 up to x = pi |alpha| (T/2)^2 = LAT_MIDPOINT_SERIES_LIMIT, and the launcher raises above
// ! it. One-day segments reach the limit at a chirp rate of 2.0e-10 Hz/s, two-day segments at 5.1e-11 Hz/s. The GB
// ! prior stays below it on one-day segments (x = 1.17 at its lower fdot bound at 30 mHz), not on longer ones.
// ! A source with amplitude zero has no h / A: its amplitude row and column come out NaN.
// ! XYZ channels only, as the tile.
//
// * The source model names, besides the contract of lat_dffr_kernels.hh:
// *   amplitude_param    static constexpr int, the parameter that scales the template (h proportional to it), or -1
// *   phase_param        static constexpr int, the parameter of the phase, h proportional to exp(i phase_sign p), or -1
// *   phase_sign         static constexpr double, +1 or -1
// * Both must be in reception_invariant_params.

#include "lat_dffr_chebyshev_nodes.hh"  // the direct response (lat_dffr_kernels.hh) and the time nodes

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// * Segments per pass, and per dual build step: steps of 4 segments keep more threads of a block busy than steps of 2.
#ifdef __CUDACC__
#define DFFR_ANALYTIC_ROWS_PER_PASS 16
#define DFFR_ANALYTIC_ROWS_PER_PASS_DOUBLE 32
#define DFFR_ANALYTIC_BUILD_ROWS 4
#else
#define DFFR_ANALYTIC_ROWS_PER_PASS 1
#define DFFR_ANALYTIC_ROWS_PER_PASS_DOUBLE 1
#define DFFR_ANALYTIC_BUILD_ROWS 1
#endif
// * Derivative directions of a launch: 8 serve the global fit's 8 parameters, STFT_FISHER_NDERIV_MAX all of a GB.
#define DFFR_ANALYTIC_TANGENTS 8
// * The last bytes of the caller's table buffer hold the guard of a launch (the largest series phase beyond the
// * limit), so the launcher allocates no device memory; 16 bytes keep the alignment of the tables.
#define DFFR_ANALYTIC_GUARD_BYTES 16

// * How a derivative direction is formed.
#define DFFR_ANALYTIC_BUILT 0      // by a variant of the dual build
#define DFFR_ANALYTIC_AMPLITUDE 1  // h / A
#define DFFR_ANALYTIC_PHASE 2      // phase_sign i h

CUDA_CALLABLE_MEMBER constexpr size_t dffr_analytic_align(size_t bytes) {
  return (bytes + 15) & ~static_cast<size_t>(15);
}

// ===========================================================================
// Layout of a launch
// ===========================================================================

// Which derivatives are active, how each direction is formed, and where its tables lie; built on the host and passed
// by value. Directions run over the active derivatives in the order of inds; variants over the built directions.
struct DFFRAnalyticLayout {
  int num_derivs;
  int num_active;                                // derivative directions: the derivatives with a positive step
  int tangent_of[STFT_FISHER_NDERIV_MAX];        // direction of derivative d, -1 when frozen
  int active_param[STFT_FISHER_NDERIV_MAX];      // parameter of direction a
  int kind[STFT_FISHER_NDERIV_MAX];              // DFFR_ANALYTIC_BUILT, _AMPLITUDE or _PHASE, per direction
  int num_built;                                 // directions with a variant of the dual build
  int built_of[STFT_FISHER_NDERIV_MAX];          // variant of direction a, -1 when it is not built
  int built_direction[STFT_FISHER_NDERIV_MAX];   // direction of variant b
  int num_moving;                                // built directions that move a reception state
  int moving_of[STFT_FISHER_NDERIV_MAX];         // their slot among those, per direction; -1 for the others
  int num_computing;                             // variants that build their reception side
  int computing_variant[STFT_FISHER_NDERIV_MAX]; // those variants
  int reception_source[STFT_FISHER_NDERIV_MAX];  // per variant: -1 if it builds it, else the variant it copies
  int amplitude_param;                           // SourceT::amplitude_param
  double phase_sign;                             // SourceT::phase_sign
};

// The layout from host copies of inds and the steps. Host only.
// ! Raises std::invalid_argument for a count or a parameter index out of range.
template <class SourceT>
inline DFFRAnalyticLayout dffr_analytic_layout(const int *inds, const double *param_eps, int nparams,
                                               int num_derivs) {
  static_assert(SourceT::amplitude_param < 0 ||
                    ((SourceT::reception_invariant_params >> (SourceT::amplitude_param < 0 ? 0 : SourceT::amplitude_param)) & 1u),
                "the amplitude parameter must move no reception state");
  static_assert(SourceT::phase_param < 0 ||
                    ((SourceT::reception_invariant_params >> (SourceT::phase_param < 0 ? 0 : SourceT::phase_param)) & 1u),
                "the phase parameter must move no reception state");
  if (num_derivs < 1 || num_derivs > STFT_FISHER_NDERIV_MAX)
    throw std::invalid_argument("dffr_analytic_information_matrix: num_derivs must lie in [1, " +
                                std::to_string(STFT_FISHER_NDERIV_MAX) + "], got " + std::to_string(num_derivs) +
                                ".");
  if (nparams < 1 || nparams > N_PARAMS_MAX)
    throw std::invalid_argument("dffr_analytic_information_matrix: nparams must lie in [1, " +
                                std::to_string(N_PARAMS_MAX) + "], got " + std::to_string(nparams) + ".");
  DFFRAnalyticLayout layout;
  layout.num_derivs = num_derivs;
  layout.num_active = 0;
  layout.num_built = 0;
  layout.num_moving = 0;
  layout.amplitude_param = SourceT::amplitude_param;
  layout.phase_sign = SourceT::phase_sign;
  for (int derivative = 0; derivative < num_derivs; derivative += 1) {
    const int param = inds[derivative];
    if (param < 0 || param >= nparams)
      throw std::invalid_argument("dffr_analytic_information_matrix: inds must lie in [0, " +
                                  std::to_string(nparams) + "), got " + std::to_string(param) + ".");
    layout.tangent_of[derivative] = -1;
    if (!(param_eps[param] > 0.0)) continue;
    const int direction = layout.num_active;
    layout.num_active += 1;
    layout.tangent_of[derivative] = direction;
    layout.active_param[direction] = param;
    layout.built_of[direction] = -1;
    layout.moving_of[direction] = -1;
    if (param == SourceT::amplitude_param) {
      layout.kind[direction] = DFFR_ANALYTIC_AMPLITUDE;
    } else if (param == SourceT::phase_param) {
      layout.kind[direction] = DFFR_ANALYTIC_PHASE;
    } else {
      layout.kind[direction] = DFFR_ANALYTIC_BUILT;
      layout.built_of[direction] = layout.num_built;
      layout.built_direction[layout.num_built] = direction;
      layout.num_built += 1;
      if (((SourceT::reception_invariant_params >> param) & 1u) == 0u) {
        layout.moving_of[direction] = layout.num_moving;
        layout.num_moving += 1;
      }
    }
  }
  // * The variants of moving directions build the reception side, or the first variant when none moves; the others
  // * copy the values of the first of them (dffr_build_rows_split).
  layout.num_computing = 0;
  for (int variant = 0; variant < layout.num_built; variant += 1)
    if (layout.moving_of[layout.built_direction[variant]] >= 0) {
      layout.computing_variant[layout.num_computing] = variant;
      layout.num_computing += 1;
    }
  if (layout.num_computing == 0) {
    layout.computing_variant[0] = 0;
    layout.num_computing = 1;
  }
  for (int variant = 0; variant < STFT_FISHER_NDERIV_MAX; variant += 1) layout.reception_source[variant] = -1;
  const int variants_here = (layout.num_built > 0) ? layout.num_built : 1;
  for (int variant = 0; variant < variants_here; variant += 1) {
    bool computing = false;
    for (int place = 0; place < layout.num_computing; place += 1)
      computing = computing || (layout.computing_variant[place] == variant);
    if (!computing) layout.reception_source[variant] = layout.computing_variant[0];
  }
  return layout;
}

// The layout from inds and the steps as the launchers receive them: device arrays on the GPU, read back, host arrays
// on the CPU. Host only.
template <class SourceT>
inline DFFRAnalyticLayout dffr_analytic_layout_of(const int *inds, const double *param_eps, int nparams,
                                                  int num_derivs) {
#ifdef __CUDACC__
  // ? Checked before the copies, which take their lengths from these counts.
  if (num_derivs < 1 || num_derivs > STFT_FISHER_NDERIV_MAX || nparams < 1 || nparams > N_PARAMS_MAX)
    throw std::invalid_argument("dffr_analytic_information_matrix: num_derivs " + std::to_string(num_derivs) +
                                " or nparams " + std::to_string(nparams) + " out of range.");
  std::vector<int> inds_host(num_derivs);
  std::vector<double> eps_host(nparams);
  gpuErrchk(cudaMemcpy(inds_host.data(), inds, num_derivs * sizeof(int), cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(eps_host.data(), param_eps, nparams * sizeof(double), cudaMemcpyDeviceToHost));
  return dffr_analytic_layout<SourceT>(inds_host.data(), eps_host.data(), nparams, num_derivs);
#else
  return dffr_analytic_layout<SourceT>(inds, param_eps, nparams, num_derivs);
#endif
}

// ===========================================================================
// The tables of a pass
// ===========================================================================

// What the pixels of a pass of `rows` segments read, in a compact layout whose sizes follow the layout of the launch:
// the coefficients P W of the 18 weights (entry 6 c + 2 s + k, k = 0 for the kernel and 1 for the moment, the layout
// of DFFRSegmentTable::tdi_weights) and their derivatives along the built directions, the effective frequencies and
// chirp rates of the 3 reception states and their derivatives along the moving directions, the largest x of the
// pass and the band starts. The same layout serves the device buffer and the shared memory of the pixel kernel.
struct DFFRAnalyticTableView {
  cmplx *coefficient;                   // [row * 18 + entry]
  cmplx *coefficient_tangent;           // [(variant * rows + row) * 18 + entry]
  double *effective_frequency;          // [row * 3 + spacecraft]
  double *chirp_rate;
  double *effective_frequency_tangent;  // [(moving slot * rows + row) * 3 + spacecraft]
  double *chirp_rate_tangent;
  double *pass_phase;                   // largest x = pi |alpha| (T/2)^2 of the pass's reception states
  int *start_freq_ind;                  // [row]
};

CUDA_CALLABLE_MEMBER inline size_t dffr_analytic_pass_bytes(int rows, int num_built, int num_moving) {
  const size_t coefficients = (size_t)(1 + num_built) * rows * DFFR_TDI_WEIGHTS * sizeof(cmplx);
  const size_t states = ((size_t)(2 + 2 * num_moving) * rows * DFFR_NUM_SPACECRAFT + 1) * sizeof(double);
  return dffr_analytic_align(coefficients) + dffr_analytic_align(states) + dffr_analytic_align(rows * sizeof(int));
}

CUDA_CALLABLE_MEMBER inline DFFRAnalyticTableView dffr_analytic_table_view(unsigned char *base, int rows,
                                                                           int num_built, int num_moving) {
  const size_t row_weights = (size_t)rows * DFFR_TDI_WEIGHTS;
  const size_t row_states = (size_t)rows * DFFR_NUM_SPACECRAFT;
  DFFRAnalyticTableView view;
  view.coefficient = reinterpret_cast<cmplx *>(base);
  view.coefficient_tangent = view.coefficient + row_weights;
  unsigned char *states = base + dffr_analytic_align((1 + num_built) * row_weights * sizeof(cmplx));
  view.effective_frequency = reinterpret_cast<double *>(states);
  view.chirp_rate = view.effective_frequency + row_states;
  view.effective_frequency_tangent = view.chirp_rate + row_states;
  view.chirp_rate_tangent = view.effective_frequency_tangent + num_moving * row_states;
  view.pass_phase = view.chirp_rate_tangent + num_moving * row_states;
  view.start_freq_ind = reinterpret_cast<int *>(
      states + dffr_analytic_align(((2 + 2 * num_moving) * row_states + 1) * sizeof(double)));
  return view;
}

// ===========================================================================
// The dual build
// ===========================================================================

// The fields of a dual build of BuildRows rows of one variant, under the names of DFFRSegmentTable.
template <int BuildRows>
struct DFFRAnalyticDualRows {
  DFFRDualComplex<1> reference_phasor[BuildRows * DFFR_NUM_SPACECRAFT];
  DFFRDualComplex<1> emission_phasor[BuildRows * DFFR_NUM_LINKS];
  DFFRDualComplex<1> link_amplitude[BuildRows * DFFR_NUM_LINKS];
  DFFRDualComplex<1> envelope_slope[BuildRows * DFFR_NUM_LINKS];
  DFFRDualComplex<1> tdi_weights[BuildRows * DFFR_TDI_WEIGHTS];
  DFFRDual<1> effective_frequency[BuildRows * DFFR_NUM_SPACECRAFT];
  DFFRDual<1> chirp_rate[BuildRows * DFFR_NUM_SPACECRAFT];
  DFFRDual<1> emission_frequency[BuildRows * DFFR_NUM_LINKS];
  int start_freq_ind[BuildRows];
};

// The dual rows of the variants of a build as its storage (the storage contracts of dffr_build_rows and
// dffr_build_rows_split of lat_dffr_kernels.hh): one variant per built derivative direction, each with one tangent.
template <class SourceT, int BuildRows>
struct DFFRAnalyticDualStorage {
  using Real = DFFRDual<1>;
  using Complex = DFFRDualComplex<1>;
  using Jet = DFFRTDIChainExpansionOf<Complex>;
  using Constants = typename SourceT::template ConstantsOf<Real>;
  DFFRAnalyticDualRows<BuildRows> *rows;  // one per variant
  const Constants *constants;             // one per variant
  int variants_here;
  const DFFRAnalyticLayout *layout;       // the computing variants and the sources of the copies
  Jet *jets;                              // [(variant * BuildRows + row) * DFFR_NUM_LINKS + link]
  Complex *rotations;                     // the same

  static constexpr bool single_variant = false;
  CUDA_DEVICE int num_variants() const { return variants_here; }
  CUDA_DEVICE const Constants &source(int variant) const { return constants[variant]; }
  CUDA_DEVICE bool writes_states(int) const { return true; }
  CUDA_DEVICE void store_reception(int variant, int slot, const DFFRReceptionScalars<Real> &state) const {
    rows[variant].effective_frequency[slot] = state.effective_frequency;
    rows[variant].chirp_rate[slot] = state.chirp_rate;
  }
  CUDA_DEVICE Real effective_frequency(int variant, int slot) const { return rows[variant].effective_frequency[slot]; }
  CUDA_DEVICE Real chirp_rate(int variant, int slot) const { return rows[variant].chirp_rate[slot]; }
  CUDA_DEVICE Complex &reference_phasor(int variant, int slot) const { return rows[variant].reference_phasor[slot]; }
  CUDA_DEVICE Complex &emission_phasor(int variant, int slot) const { return rows[variant].emission_phasor[slot]; }
  CUDA_DEVICE Real &emission_frequency(int variant, int slot) const {
    return rows[variant].emission_frequency[slot];
  }
  CUDA_DEVICE Complex &link_amplitude(int variant, int slot) const { return rows[variant].link_amplitude[slot]; }
  CUDA_DEVICE Complex &envelope_slope(int variant, int slot) const { return rows[variant].envelope_slope[slot]; }
  CUDA_DEVICE int &start_freq_ind(int variant, int row) const { return rows[variant].start_freq_ind[row]; }
  CUDA_DEVICE Complex *tdi_weights(int variant, int row) const {
    return rows[variant].tdi_weights + row * DFFR_TDI_WEIGHTS;
  }

  CUDA_DEVICE int num_computing() const { return layout->num_computing; }
  CUDA_DEVICE int computing_variant(int place) const { return layout->computing_variant[place]; }
  CUDA_DEVICE int reception_source(int variant) const { return layout->reception_source[variant]; }
  CUDA_DEVICE void copy_reception_values(int variant, int source, int slot) const {
    rows[variant].reference_phasor[slot] = Complex(dffr_value(rows[source].reference_phasor[slot]));
    rows[variant].effective_frequency[slot] = Real(dffr_value(rows[source].effective_frequency[slot]));
    rows[variant].chirp_rate[slot] = Real(dffr_value(rows[source].chirp_rate[slot]));
  }
  CUDA_DEVICE void copy_emission_values(int variant, int source, int slot) const {
    rows[variant].emission_phasor[slot] = Complex(dffr_value(rows[source].emission_phasor[slot]));
    rows[variant].emission_frequency[slot] = Real(dffr_value(rows[source].emission_frequency[slot]));
  }
  CUDA_DEVICE void copy_band_start(int variant, int source, int row) const {
    rows[variant].start_freq_ind[row] = rows[source].start_freq_ind[row];
  }
  CUDA_DEVICE Jet &link_jet(int variant, int row, int link_index) const {
    return jets[(variant * BuildRows + row) * DFFR_NUM_LINKS + link_index];
  }
  CUDA_DEVICE Complex &link_rotation(int variant, int row, int link_index) const {
    return rotations[(variant * BuildRows + row) * DFFR_NUM_LINKS + link_index];
  }
};

// The larger of *target and a value that is not negative, in shared or device memory, for every thread at once: the
// largest x of a pass, which sets the terms of its series, and the largest x beyond the limit, for the host to raise.
CUDA_DEVICE inline void dffr_analytic_atomic_max(double *target, double value) {
#ifdef __CUDA_ARCH__
  // * A value that is not negative orders by its bits as an unsigned integer does.
  atomicMax(reinterpret_cast<unsigned long long *>(target), static_cast<unsigned long long>(__double_as_longlong(value)));
#else
  if (value > *target) *target = value;
#endif
}

// Fill the tables of rows_here rows from row_base, a pass of Rows rows: dual builds of BuildRows rows each
// (dffr_build_rows_split: the directions that move no reception state copy its values), then per row the
// coefficients P W and the reception scalars with their derivatives. Variant b's tangent is the table's derivative b;
// variant 0 writes the values, which every variant rebuilds alike. Every thread enters; the caller's next barrier
// publishes the tables.
// * Without built directions one variant without tangent still builds the values.
template <class SourceT, int Rows, int BuildRows>
CUDA_DEVICE inline void dffr_analytic_build(const DFFRAnalyticTableView &tables, DFFRAnalyticDualRows<BuildRows> *dual_rows,
                                            const typename SourceT::template ConstantsOf<DFFRDual<1>> *constants,
                                            DFFRTDIChainExpansionOf<DFFRDualComplex<1>> *jets,
                                            DFFRDualComplex<1> *rotations,
                                            const DFFRTileInputs<SourceT> &inputs, const DFFRAnalyticLayout &layout,
                                            int row_base, int rows_here, double *guard_out) {
  const int num_built = layout.num_built;
  const int variants_here = (num_built > 0) ? num_built : 1;
  const DFFRAnalyticDualStorage<SourceT, BuildRows> storage{dual_rows, constants, variants_here, &layout, jets,
                                                            rotations};
  // ? The first barrier of the steps publishes the reset, before any thread adds to it.
  if (THREAD_START_X == 0) *tables.pass_phase = 0.0;
  for (int step_base = 0; step_base < rows_here; step_base += BuildRows) {
    const int step_rows = (rows_here - step_base < BuildRows) ? (rows_here - step_base) : BuildRows;
    // ? The barrier keeps this step from overwriting the dual rows that the last conversion reads, and publishes the
    // ? source constants before the first step.
    CUDA_SYNC_THREADS;
    dffr_build_rows_split<SourceT>(storage, inputs.settings, inputs.kinematics, row_base + step_base, step_rows);
    CUDA_SYNC_THREADS;

    // --- coefficients P W, one weight of one row of one variant per item ---------------------------------------
    const int weight_items = step_rows * DFFR_TDI_WEIGHTS;
    for (int item = THREAD_START_X; item < variants_here * weight_items; item += BLOCK_INCR_X) {
      const int variant = item / weight_items;
      const int variant_item = item - variant * weight_items;
      const int row = variant_item / DFFR_TDI_WEIGHTS;
      const int entry = variant_item - row * DFFR_TDI_WEIGHTS;
      const int spacecraft_index = (entry % 6) / 2;
      const DFFRDualComplex<1> coefficient =
          dffr_mul(dual_rows[variant].reference_phasor[row * DFFR_NUM_SPACECRAFT + spacecraft_index],
                   dual_rows[variant].tdi_weights[row * DFFR_TDI_WEIGHTS + entry]);
      const int table_row = step_base + row;
      if (variant == 0) tables.coefficient[table_row * DFFR_TDI_WEIGHTS + entry] = coefficient.value;
      if (variant < num_built)
        tables.coefficient_tangent[(variant * Rows + table_row) * DFFR_TDI_WEIGHTS + entry] = coefficient.tangent[0];
    }

    // --- reception scalars, band starts and the phases, one state of one row of one variant per item -----------
    const int state_items = step_rows * DFFR_NUM_SPACECRAFT;
    for (int item = THREAD_START_X; item < variants_here * state_items; item += BLOCK_INCR_X) {
      const int variant = item / state_items;
      const int variant_item = item - variant * state_items;
      const int row = variant_item / DFFR_NUM_SPACECRAFT;
      const int spacecraft_index = variant_item - row * DFFR_NUM_SPACECRAFT;
      const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
      const int table_slot = (step_base + row) * DFFR_NUM_SPACECRAFT + spacecraft_index;
      const DFFRDual<1> &effective_frequency = dual_rows[variant].effective_frequency[slot];
      const DFFRDual<1> &chirp_rate = dual_rows[variant].chirp_rate[slot];
      const int moving = (variant < num_built) ? layout.moving_of[layout.built_direction[variant]] : -1;
      if (moving >= 0) {
        tables.effective_frequency_tangent[moving * Rows * DFFR_NUM_SPACECRAFT + table_slot] =
            effective_frequency.tangent[0];
        tables.chirp_rate_tangent[moving * Rows * DFFR_NUM_SPACECRAFT + table_slot] = chirp_rate.tangent[0];
      }
      if (variant != 0) continue;
      tables.effective_frequency[table_slot] = effective_frequency.value;
      tables.chirp_rate[table_slot] = chirp_rate.value;
      const double phase = dffr_midpoint_series_phase(inputs.settings, chirp_rate.value);
      dffr_analytic_atomic_max(tables.pass_phase, phase);
      if (phase > LAT_MIDPOINT_SERIES_LIMIT) dffr_analytic_atomic_max(guard_out, phase);
      if (spacecraft_index == 0) tables.start_freq_ind[step_base + row] = dual_rows[0].start_freq_ind[row];
    }
  }
}

// ===========================================================================
// The pixel
// ===========================================================================

// The windowed moments M0 to M3 of one reception state at one pixel, evaluated directly: the midpoint series with
// Terms terms at the state of the pixel's own row.
template <bool SymmetricWindow, int Terms>
struct DFFRAnalyticDirectMoments {
  const DFFRAnalyticTableView *tables;
  const DFFRSettings *settings;
  int row;
  double frequency;

  CUDA_DEVICE void operator()(int spacecraft_index, cmplx (&moments)[DFFR_NUM_WINDOWED_MOMENTS]) const {
    const int slot = row * DFFR_NUM_SPACECRAFT + spacecraft_index;
    dffr_windowed_moments<SymmetricWindow, Terms>(*settings, tables->chirp_rate[slot],
                                                  tables->effective_frequency[slot], frequency, moments);
  }
};

// The derivatives dh[a][c] of the three channels at one pixel of row `row`, per active direction a, from the moments
// M0 to M3 that moments_of gives per reception state. freq_j_here counts from the grid's f_min. inverse_amplitude is
// 1 / A of the source, for its amplitude direction.
template <int Rows, int Tangents, class MomentsT>
CUDA_DEVICE inline void dffr_analytic_derivatives(const DFFRAnalyticTableView &tables, const DFFRSettings &settings,
                                                  const DFFRAnalyticLayout &layout, double inverse_amplitude, int row,
                                                  int freq_j_here, const MomentsT &moments_of,
                                                  cmplx (&dh)[Tangents][DFFR_NUM_CHANNELS]) {
  const double bin_sign = (freq_j_here & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;
  cmplx template_value[DFFR_NUM_CHANNELS];  // h, for the amplitude and phase directions
#pragma unroll
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) template_value[channel] = cmplx(0.0, 0.0);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
#pragma unroll
    for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) dh[direction][channel] = cmplx(0.0, 0.0);

  // ! Not unrolled, as in dffr_evaluate_pixel: each iteration inlines the moments of a reception state.
  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
    cmplx moments[DFFR_NUM_WINDOWED_MOMENTS];
    moments_of(spacecraft_index, moments);
    // * The origin phasor folds into the moments, as into the overall phasor of the tile.
    const cmplx kernel = dffr_mul(origin_phasor, moments[0]);
    const cmplx moment = dffr_mul(origin_phasor, moments[1]);
    const cmplx second_moment = dffr_mul(origin_phasor, moments[2]);
    const cmplx third_moment = dffr_mul(origin_phasor, moments[3]);

    const cmplx *coefficients = tables.coefficient + row * DFFR_TDI_WEIGHTS + 2 * spacecraft_index;
#pragma unroll
    for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
      template_value[channel] = template_value[channel] + dffr_mul(coefficients[6 * channel], kernel) +
                                dffr_mul(coefficients[6 * channel + 1], moment);
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) {
      if (direction >= layout.num_active) break;
      const int variant = layout.built_of[direction];
      if (variant < 0) continue;
      const cmplx *coefficient_tangents =
          tables.coefficient_tangent + (variant * Rows + row) * DFFR_TDI_WEIGHTS + 2 * spacecraft_index;
#pragma unroll
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        dh[direction][channel] = dh[direction][channel] + dffr_mul(coefficient_tangents[6 * channel], kernel) +
                                 dffr_mul(coefficient_tangents[6 * channel + 1], moment);
      const int moving = layout.moving_of[direction];
      if (moving < 0) continue;
      const int moving_slot = (moving * Rows + row) * DFFR_NUM_SPACECRAFT + spacecraft_index;
      const double frequency_phase = DFFR_TWO_PI * tables.effective_frequency_tangent[moving_slot];
      const double chirp_phase = M_PI * tables.chirp_rate_tangent[moving_slot];
      // * dK = 2 pi i M1 df + i pi M2 da and dM1 = 2 pi i M2 df + i pi M3 da, with the origin phasor already
      // * folded in.
      const cmplx kernel_change = lat_fresnel_times_imaginary(frequency_phase, moment) +
                                  lat_fresnel_times_imaginary(chirp_phase, second_moment);
      const cmplx moment_change = lat_fresnel_times_imaginary(frequency_phase, second_moment) +
                                  lat_fresnel_times_imaginary(chirp_phase, third_moment);
#pragma unroll
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        dh[direction][channel] = dh[direction][channel] + dffr_mul(coefficients[6 * channel], kernel_change) +
                                 dffr_mul(coefficients[6 * channel + 1], moment_change);
    }
  }

  // * The directions without a variant: h / A, and phase_sign i h.
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) {
    if (direction >= layout.num_active) break;
    if (layout.kind[direction] == DFFR_ANALYTIC_AMPLITUDE) {
#pragma unroll
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        dh[direction][channel] = inverse_amplitude * template_value[channel];
    } else if (layout.kind[direction] == DFFR_ANALYTIC_PHASE) {
#pragma unroll
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
        dh[direction][channel] = lat_fresnel_times_imaginary(layout.phase_sign, template_value[channel]);
    }
  }
}

// ===========================================================================
// Time nodes
// ===========================================================================
// * With time nodes (DFFRTimeNodes, lat_dffr_chebyshev_nodes.hh) the moments M0 to M3 of a pixel come from the node
// * segments of its panel: the pixel kernel evaluates them at the first pass of each panel, at every bin of the
// * panel's node band and every node segment, into shared memory, and interpolates them to each segment with the
// * barycentric weights of the layout. P W, its derivatives and df, da stay those of the segment. The node states are the
// * f_s and a_s that the table kernel wrote for the node segments, so the node stage builds nothing, and at a node the
// * interpolated M0 to M2 equal the direct ones bit for bit, M3 to single precision. A panel whose node band exceeds
// * its capacity, or whose estimate exceeds the tolerance, and every pixel outside the node band take the direct
// * moments. The estimate is the rule of get_ll's tile: the leading Chebyshev coefficient of K and M1 combined into
// * the channels with each node segment's P W, over the largest channel value at the nodes.
// * The node sums of a panel fit next to the tables of a pass of DFFR_ANALYTIC_ROWS_PER_PASS segments: M0 to M2 in
// * double precision, M3 in single, since M3 enters only through i pi M3 da. With all sums in double the arena would
// * hold only one block per SM; single-precision M3 sums fit two and move an entry by at most 5.6e-14 of
// * sqrt(F_ii F_jj), where single-precision sums for all moments would cost up to 7.8e-7 per entry.
// ! The rule weighs the template's own weights at the node segments, not the weights of the derivatives between nodes:
// ! where a derivative of a moment weight P W1 spikes in one segment (the linear envelope's term, which can change
// ! steeply with the sky angles), it multiplies M1's interpolation error. This reaches a few 1e-6 per entry in rare
// ! sources; the direct path takes the same spike with the exact M1.
// ! Panels must hold whole passes, and more than DFFR_ANALYTIC_TANGENTS directions take the direct moments.

// The decision of a panel and its node band.
struct DFFRAnalyticNodeHeader {
  int node_start;   // first bin of the node band, counted from the grid's f_min
  int node_width;   // bins of the node band
  int uses_nodes;   // 1 when the pixels inside the node band take the time nodes
  int padding;
  double estimate;  // the estimate of the rule; -1 when the band was too wide to form it
};

// The panel state in shared memory: the header, the partial maxima of the estimate's block reduction and the nodes of
// the panel.
struct DFFRAnalyticNodePanel {
  DFFRAnalyticNodeHeader header;
  double reduction[2 * DFFR_TIME_NODES_WARPS];
  LatChebyshevPanel nodes;
};

// The time nodes of a launch, passed by value; unused when `enabled` is false.
struct DFFRAnalyticNodeInputs {
  DFFRTimeNodes nodes;
  bool enabled;
  int capacity;  // bins of a node band that a panel reserves
};

// Moments with node sums in double precision; the last moment, M3, has its own sums in single precision.
#define DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS (DFFR_NUM_WINDOWED_MOMENTS - 1)

// A node sum of M3 in single precision.
struct DFFRAnalyticSingleSum {
  float real;
  float imag;
};

// Node sum M_n (n < DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS) of node j and reception state s at bin b of the node band.
CUDA_CALLABLE_MEMBER inline size_t dffr_analytic_node_index(int moment, int node, int spacecraft_index, int band_bin,
                                                             int num_nodes, int capacity) {
  return ((size_t)(moment * num_nodes + node) * DFFR_NUM_SPACECRAFT + spacecraft_index) * capacity + band_bin;
}

// Node sum M3 of node j and reception state s at bin b of the node band, in the single-precision sums.
CUDA_CALLABLE_MEMBER inline size_t dffr_analytic_third_moment_index(int node, int spacecraft_index, int band_bin,
                                                                     int capacity) {
  return ((size_t)node * DFFR_NUM_SPACECRAFT + spacecraft_index) * capacity + band_bin;
}

// Values of the double-precision node sums of a panel (M0 to M2).
CUDA_CALLABLE_MEMBER inline size_t dffr_analytic_node_sums_count(int num_nodes, int capacity) {
  return (size_t)DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS * num_nodes * DFFR_NUM_SPACECRAFT * capacity;
}

// Values of the single-precision node sums of a panel (M3).
CUDA_CALLABLE_MEMBER inline size_t dffr_analytic_third_moment_count(int num_nodes, int capacity) {
  return (size_t)num_nodes * DFFR_NUM_SPACECRAFT * capacity;
}

// The tables of pass `pass` of source bin_i of a chunk.
CUDA_CALLABLE_MEMBER inline unsigned char *dffr_analytic_pass_address(const unsigned char *tables, int bin_i, int pass,
                                                                     int num_passes, size_t pass_bytes) {
  return const_cast<unsigned char *>(tables) + ((size_t)bin_i * num_passes + pass) * pass_bytes;
}

// The tables of the pass that holds segment `row`.
template <int Rows>
CUDA_DEVICE inline DFFRAnalyticTableView dffr_analytic_row_view(const unsigned char *tables,
                                                                const DFFRAnalyticLayout &layout, int bin_i, int row,
                                                                int num_passes, size_t pass_bytes) {
  return dffr_analytic_table_view(dffr_analytic_pass_address(tables, bin_i, row / Rows, num_passes, pass_bytes), Rows,
                                  layout.num_built, layout.num_moving);
}

// The node sums K (M0) and M1 of a panel, for the panel rule (dffr_time_nodes_panel_rule).
struct DFFRAnalyticRuleSums {
  const cmplx *sums;
  int num_nodes;
  int capacity;

  CUDA_DEVICE cmplx kernel(int node, int spacecraft_index, int band_bin) const {
    return sums[dffr_analytic_node_index(0, node, spacecraft_index, band_bin, num_nodes, capacity)];
  }
  CUDA_DEVICE cmplx moment(int node, int spacecraft_index, int band_bin) const {
    return sums[dffr_analytic_node_index(1, node, spacecraft_index, band_bin, num_nodes, capacity)];
  }
};

// The coefficients P W of the node segments of a panel, from the tables of their passes, for the panel rule.
template <int Rows>
struct DFFRAnalyticRuleWeights {
  const unsigned char *tables;
  const DFFRAnalyticLayout *layout;
  const int *node_rows;
  int bin_i;
  int num_passes;
  size_t pass_bytes;

  // ? The tables hold P W, so the spacecraft of the entry needs no separate reference phasor.
  CUDA_DEVICE cmplx operator()(int node, int, int entry) const {
    const int row = node_rows[node];
    return dffr_analytic_row_view<Rows>(tables, *layout, bin_i, row, num_passes, pass_bytes)
        .coefficient[(row % Rows) * DFFR_TDI_WEIGHTS + entry];
  }
};

// The node stage of panel `panel` of source bin_i: the panel's nodes, its node band, the moments M0 to M3 of every
// node state at every bin of the band, and the decision whether its pixels take them, into `sums` (M0 to M2),
// `third_moments` (M3) and `state`. Every thread of the block must enter; it ends with a barrier that publishes all
// of them.
template <bool SymmetricWindow, int Rows, int Terms>
CUDA_DEVICE inline void dffr_analytic_node_stage(cmplx *sums, DFFRAnalyticSingleSum *third_moments,
                                                 DFFRAnalyticNodePanel &state,
                                                 const unsigned char *tables, const DFFRAnalyticLayout &layout,
                                                 const DFFRSettings &settings,
                                                 const DFFRAnalyticNodeInputs &node_inputs, int bin_i,
                                                 int num_passes, size_t pass_bytes, int panel) {
  const DFFRTimeNodes &nodes = node_inputs.nodes;
  const int num_nodes = nodes.num_nodes;
  const int capacity = node_inputs.capacity;
  lat_chebyshev_form_panel(nodes, panel, THREAD_START_X, BLOCK_INCR_X, state.nodes);
  CUDA_SYNC_THREADS;
  const int *node_rows = state.nodes.points;

  // --- the node band: the union of the bands of the node segments, widened by the guard ---------------------------
  int lowest = 0, highest = 0;
  for (int node = 0; node < num_nodes; node += 1) {
    const int row = node_rows[node];
    const int start = dffr_analytic_row_view<Rows>(tables, layout, bin_i, row, num_passes, pass_bytes)
                          .start_freq_ind[row % Rows];
    lowest = (node == 0 || start < lowest) ? start : lowest;
    highest = (node == 0 || start > highest) ? start : highest;
  }
  const int node_start = lowest - nodes.guard_bins;
  const int node_width = (highest - lowest) + 2 * settings.num_side_bins + 1 + 2 * nodes.guard_bins;
  if (node_width > capacity) {
    // ? Every thread reads the same tables, so all of them leave here.
    if (THREAD_START_X == 0) state.header = DFFRAnalyticNodeHeader{node_start, node_width, 0, 0, -1.0};
    CUDA_SYNC_THREADS;
    return;
  }

  // --- the moments of every node state at every bin of the node band, as the direct pixel forms them --------------
  const int items = num_nodes * DFFR_NUM_SPACECRAFT * node_width;
  for (int item = THREAD_START_X; item < items; item += BLOCK_INCR_X) {
    const int slot = item / node_width;
    const int band_bin = item - slot * node_width;
    const int node = slot / DFFR_NUM_SPACECRAFT;
    const int spacecraft_index = slot - node * DFFR_NUM_SPACECRAFT;
    const int row = node_rows[node];
    const DFFRAnalyticTableView view = dffr_analytic_row_view<Rows>(tables, layout, bin_i, row, num_passes,
                                                                    pass_bytes);
    const int state_slot = (row % Rows) * DFFR_NUM_SPACECRAFT + spacecraft_index;
    const int freq_j_here = node_start + band_bin;
    const double frequency = settings.f_min + freq_j_here * settings.df;
    cmplx moments[DFFR_NUM_WINDOWED_MOMENTS];
    dffr_windowed_moments<SymmetricWindow, Terms>(settings, view.chirp_rate[state_slot],
                                                  view.effective_frequency[state_slot], frequency, moments);
    for (int moment = 0; moment < DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS; moment += 1)
      sums[dffr_analytic_node_index(moment, node, spacecraft_index, band_bin, num_nodes, capacity)] =
          moments[moment];
    const cmplx third_moment = moments[DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS];
    third_moments[dffr_analytic_third_moment_index(node, spacecraft_index, band_bin, capacity)] =
        DFFRAnalyticSingleSum{(float)third_moment.real(), (float)third_moment.imag()};
  }
  CUDA_SYNC_THREADS;

  // --- the decision: the panel rule of the time-node tile on K and M1 ---------------------------------------------
  double estimate;
  const bool uses_nodes = dffr_time_nodes_panel_rule(
      DFFRAnalyticRuleSums{sums, num_nodes, capacity},
      DFFRAnalyticRuleWeights<Rows>{tables, &layout, node_rows, bin_i, num_passes, pass_bytes}, nodes,
      state.nodes.divided, node_width, state.reduction, &estimate);
  if (THREAD_START_X == 0)
    state.header = DFFRAnalyticNodeHeader{node_start, node_width, uses_nodes ? 1 : 0, 0, estimate};
  CUDA_SYNC_THREADS;
}

// The moments M0 to M3 of one reception state at one pixel from the node sums of its panel: the barycentric weights
// of the pixel's row (pass_weights[node * Rows + row]) on the sums at its band bin, summed in double precision.
template <int Rows>
struct DFFRAnalyticNodeMoments {
  const cmplx *sums;
  const DFFRAnalyticSingleSum *third_moments;
  const double *pass_weights;
  int num_nodes;
  int capacity;
  int row;
  int band_bin;

  CUDA_DEVICE void operator()(int spacecraft_index, cmplx (&moments)[DFFR_NUM_WINDOWED_MOMENTS]) const {
    for (int moment = 0; moment < DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS; moment += 1) {
      cmplx total(0.0, 0.0);
      for (int node = 0; node < num_nodes; node += 1)
        total = total + pass_weights[node * Rows + row] *
                            sums[dffr_analytic_node_index(moment, node, spacecraft_index, band_bin, num_nodes,
                                                          capacity)];
      moments[moment] = total;
    }
    cmplx third_total(0.0, 0.0);
    for (int node = 0; node < num_nodes; node += 1) {
      const DFFRAnalyticSingleSum stored =
          third_moments[dffr_analytic_third_moment_index(node, spacecraft_index, band_bin, capacity)];
      third_total = third_total + pass_weights[node * Rows + row] * cmplx((double)stored.real, (double)stored.imag);
    }
    moments[DFFR_ANALYTIC_DOUBLE_NODE_MOMENTS] = third_total;
  }
};

// ===========================================================================
// The kernels and their launcher
// ===========================================================================

// Dynamic shared memory of the table kernel: the source constants, the dual rows of every variant, and the delay jets
// and rotations of every link of the split build.
template <class SourceT, int BuildRows, int Tangents>
struct DFFRAnalyticBuildArena {
  using Constants = typename SourceT::template ConstantsOf<DFFRDual<1>>;
  using Jet = DFFRTDIChainExpansionOf<DFFRDualComplex<1>>;
  static constexpr size_t dual_rows_offset = dffr_analytic_align(Tangents * sizeof(Constants));
  static constexpr size_t jets_offset =
      dual_rows_offset + dffr_analytic_align(Tangents * sizeof(DFFRAnalyticDualRows<BuildRows>));
  static constexpr size_t rotations_offset =
      jets_offset + dffr_analytic_align((size_t)Tangents * BuildRows * DFFR_NUM_LINKS * sizeof(Jet));
  static constexpr size_t bytes =
      rotations_offset + dffr_analytic_align((size_t)Tangents * BuildRows * DFFR_NUM_LINKS * sizeof(DFFRDualComplex<1>));
};

// The tables of every pass of a chunk of sources, written to the pass addresses of `tables`. One block per source and
// pass on the GPU.
template <class SourceT, int Rows, int BuildRows, int Tangents>
CUDA_KERNEL void dffr_analytic_table_kernel(unsigned char *tables, DFFRTileInputs<SourceT> inputs,
                                            const double *params_all, DFFRAnalyticLayout layout, int num_bin,
                                            int nparams, size_t pass_bytes, int num_passes, double *guard_out,
                                            unsigned char *host_arena) {
  using Arena = DFFRAnalyticBuildArena<SourceT, BuildRows, Tangents>;
  using Real = DFFRDual<1>;
  using Constants = typename Arena::Constants;
  CUDA_SHARED double params[N_PARAMS_MAX];
  unsigned char *arena = stft_tile_arena(host_arena);
  Constants *constants = reinterpret_cast<Constants *>(arena);
  DFFRAnalyticDualRows<BuildRows> *dual_rows =
      reinterpret_cast<DFFRAnalyticDualRows<BuildRows> *>(arena + Arena::dual_rows_offset);
  typename Arena::Jet *jets = reinterpret_cast<typename Arena::Jet *>(arena + Arena::jets_offset);
  DFFRDualComplex<1> *rotations = reinterpret_cast<DFFRDualComplex<1> *>(arena + Arena::rotations_offset);
  const int num_times = inputs.settings.num_time_segments;
  const int variants_here = (layout.num_built > 0) ? layout.num_built : 1;

  for (int block = BLOCK_START_X; block < num_bin * num_passes; block += GRID_INCR_X) {
    const int bin_i = block / num_passes;
    const int pass = block - bin_i * num_passes;
    CUDA_SYNC_THREADS;
    for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
      params[index] = params_all[(size_t)bin_i * nparams + index];
    CUDA_SYNC_THREADS;
    // * One thread per variant seeds its parameter and loads its dual source; the build's first barrier publishes it.
    for (int variant = THREAD_START_X; variant < variants_here; variant += BLOCK_INCR_X) {
      Real seeded[N_PARAMS_MAX];
      for (int index = 0; index < nparams; index += 1) seeded[index] = Real(params[index]);
      if (variant < layout.num_built) seeded[layout.active_param[layout.built_direction[variant]]].tangent[0] = 1.0;
      SourceT::load(&constants[variant], inputs.model, seeded);
    }
    const DFFRAnalyticTableView view =
        dffr_analytic_table_view(dffr_analytic_pass_address(tables, bin_i, pass, num_passes, pass_bytes), Rows,
                                 layout.num_built, layout.num_moving);
    const int row_base = pass * Rows;
    const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
    dffr_analytic_build<SourceT, Rows, BuildRows>(view, dual_rows, constants, jets, rotations, inputs, layout,
                                                  row_base, rows_here, guard_out);
  }
}

// Terms of the midpoint series for every pixel of source bin_i of a chunk: those of its largest x over all its passes,
// from the tables in the buffer.
CUDA_DEVICE inline int dffr_analytic_source_terms(const unsigned char *tables, const DFFRAnalyticLayout &layout,
                                                  int bin_i, int rows, size_t pass_bytes, int num_passes) {
  double largest = 0.0;
  for (int pass = 0; pass < num_passes; pass += 1) {
    const double phase = *dffr_analytic_table_view(dffr_analytic_pass_address(tables, bin_i, pass, num_passes,
                                                                              pass_bytes),
                                                   rows, layout.num_built, layout.num_moving)
                              .pass_phase;
    largest = (phase > largest) ? phase : largest;
  }
  return lat_midpoint_series_terms(largest);
}

// Dynamic shared memory of the pixel kernel: the settings that the pixels read, the tables of one pass and, with time
// nodes, the weights of the pass, the panel state and the node sums of the current panel (M0 to M2 in double, M3 in
// single precision). After a source's last pass the final reduction stages its sums where the tables were.
// * Weights and sums take the layout's node count, not the largest one: that keeps a block small enough for two blocks
// * per SM.
struct DFFRAnalyticPixelArena {
  size_t tables;
  size_t weights;
  size_t panel;
  size_t sums;
  size_t third_moments;
  size_t total;

  CUDA_CALLABLE_MEMBER DFFRAnalyticPixelArena(size_t pass_bytes, int rows, int tangents, bool time_nodes,
                                              int num_nodes, int capacity) {
    size_t offset = dffr_analytic_align(sizeof(DFFRSettings));
    tables = offset;
    const size_t staging = (size_t)NUM_THREADS_HERE * tangents * sizeof(double);
    offset += dffr_analytic_align((pass_bytes > staging) ? pass_bytes : staging);
    weights = panel = sums = third_moments = offset;
    if (time_nodes) {
      weights = offset;
      offset += dffr_analytic_align((size_t)num_nodes * rows * sizeof(double));
      panel = offset;
      offset += dffr_analytic_align(sizeof(DFFRAnalyticNodePanel));
      sums = offset;
      offset += dffr_analytic_align(dffr_analytic_node_sums_count(num_nodes, capacity) * sizeof(cmplx));
      third_moments = offset;
      offset += dffr_analytic_align(dffr_analytic_third_moment_count(num_nodes, capacity) *
                                    sizeof(DFFRAnalyticSingleSum));
    }
    total = offset;
  }
};

// One block per source of a chunk; the sources of another term count than Terms are left to the launches of theirs.
// TimeNodes takes the moments from the node sums where the panel and the pixel allow. Writes
// info_out[(bin * num_derivs + i) * num_derivs + j].
template <class SourceT, int Rows, int Tangents, bool SymmetricWindow, int Terms, bool TimeNodes>
CUDA_KERNEL void dffr_analytic_pixel_kernel(double *info_out, const unsigned char *tables, DFFRSettings settings_in,
                                            STFTDomain *stft, const double *params_all, const int *noise_index_all,
                                            DFFRAnalyticLayout layout, int num_bin, int nparams,
                                            const int *start_freq_inds, size_t pass_bytes, int num_passes,
                                            DFFRAnalyticNodeInputs node_inputs, unsigned char *host_arena) {
  using Map = StftBandBinMap<Rows>;
  CUDA_SHARED double params[N_PARAMS_MAX];
  CUDA_SHARED typename Map::Shared bands;
  // * The reduced upper triangle over the directions, for thread 0 to write out.
  CUDA_SHARED double fisher_reduced[STFT_FISHER_NDERIV_MAX * STFT_FISHER_NDERIV_MAX];
#ifdef __CUDACC__
  const int thread_index = threadIdx.x;
#endif

  const DFFRAnalyticPixelArena arena_layout(pass_bytes, Rows, Tangents, TimeNodes, node_inputs.nodes.num_nodes,
                                            node_inputs.capacity);
  unsigned char *arena = stft_tile_arena(host_arena);
  DFFRSettings *shared_settings = reinterpret_cast<DFFRSettings *>(arena);
  unsigned char *pass_tables = arena + arena_layout.tables;
  double *pass_weights = reinterpret_cast<double *>(arena + arena_layout.weights);
  DFFRAnalyticNodePanel *panel_state = reinterpret_cast<DFFRAnalyticNodePanel *>(arena + arena_layout.panel);
  cmplx *node_sums = reinterpret_cast<cmplx *>(arena + arena_layout.sums);
  DFFRAnalyticSingleSum *third_moment_sums =
      reinterpret_cast<DFFRAnalyticSingleSum *>(arena + arena_layout.third_moments);
  const DFFRAnalyticTableView view = dffr_analytic_table_view(pass_tables, Rows, layout.num_built, layout.num_moving);
  const DFFRSettings &settings = *shared_settings;
  const DFFRFisherBands<Rows> band_context{&bands};

  const int num_active = layout.num_active;
  const int num_times = settings_in.num_time_segments;
  const int num_nodes = node_inputs.nodes.num_nodes;
  // The Fisher matrix contracts with the inverse CSD only, so its bins are those of the noise row.
  const int num_freqs_noise = stft->num_freqs_noise;
  const double df = stft->df;
  const double f_min = stft->f_min;

  // * The pixels read the settings from shared memory, as the tile does, to keep one pointer.
  if (THREAD_START_X == 0) *shared_settings = settings_in;

  for (int bin_i = BLOCK_START_X; bin_i < num_bin; bin_i += GRID_INCR_X) {
    // ? Every thread reads the same tables, so the whole block skips a source or none does, before any barrier.
    if (dffr_analytic_source_terms(tables, layout, bin_i, Rows, pass_bytes, num_passes) != Terms) continue;
    const int noise_index = noise_index_all[bin_i];
    // The window start belongs to the invC row this source is contracted against; a full-grid noise row starts at
    // bin 0.
    const int start_j = (start_freq_inds == nullptr || stft->noise_full_grid) ? 0 : start_freq_inds[noise_index];
    CUDA_SYNC_THREADS;
    for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
      params[index] = params_all[(size_t)bin_i * nparams + index];
    CUDA_SYNC_THREADS;
    // ! A = 0 gives an infinite inverse, and the amplitude row and column come out NaN.
    const double inverse_amplitude = (layout.amplitude_param >= 0) ? 1.0 / params[layout.amplitude_param] : 0.0;

    // * This thread's share of every entry, upper triangle over the directions only.
    double fisher_sums[Tangents][Tangents];
#pragma unroll
    for (int row_direction = 0; row_direction < Tangents; row_direction += 1)
#pragma unroll
      for (int column_direction = 0; column_direction < Tangents; column_direction += 1)
        fisher_sums[row_direction][column_direction] = 0.0;

    int panel = -1;          // panel of the latest pass
    int next_panel_row = 0;  // first segment of the panel after it
    for (int pass = 0; pass < num_passes; pass += 1) {
      const int row_base = pass * Rows;
      const int rows_here = (num_times - row_base < Rows) ? (num_times - row_base) : Rows;
      // * The tables of the pass, from the buffer; the last pass's finish_pass keeps every reader behind.
      const unsigned char *source_tables = dffr_analytic_pass_address(tables, bin_i, pass, num_passes, pass_bytes);
#ifdef __CUDACC__
      const double2 *source_words = reinterpret_cast<const double2 *>(source_tables);
      double2 *destination_words = reinterpret_cast<double2 *>(pass_tables);
      for (size_t word = THREAD_START_X; word < pass_bytes / sizeof(double2); word += BLOCK_INCR_X)
        destination_words[word] = source_words[word];
#else
      std::memcpy(pass_tables, source_tables, pass_bytes);
#endif
      CUDA_SYNC_THREADS;

      if constexpr (TimeNodes) {
        // ? Passes arrive in increasing order and panels hold whole passes, so a pass starts a panel exactly when it
        // ? reaches the next panel's first segment.
        if (row_base >= next_panel_row) {
          panel += 1;
          next_panel_row = lat_chebyshev_panel_start(node_inputs.nodes, panel + 1);
          dffr_analytic_node_stage<SymmetricWindow, Rows, Terms>(node_sums, third_moment_sums, *panel_state, tables,
                                                                 layout, settings, node_inputs, bin_i, num_passes,
                                                                 pass_bytes, panel);
        }
        lat_chebyshev_barycentric(panel_state->nodes, num_nodes, row_base, rows_here, pass_weights, Rows,
                                  THREAD_START_X, BLOCK_INCR_X);
        CUDA_SYNC_THREADS;
      }

      // * A row's band is its own: 2 n_side_bins + 1 bins about its carrier.
      Map map(band_context, rows_here);
      for (int row = map.first_row(); row < rows_here; row += map.row_stride())
        map.set_band(row, view.start_freq_ind[row], view.start_freq_ind[row] + 2 * settings.num_side_bins);
      map.finish_bands();

      for (int pixel = map.first_pixel(); pixel < map.end_pixel(); pixel += map.pixel_stride()) {
        int row, freq_j_here;
        if (!map.locate(pixel, &row, &freq_j_here)) continue;
        const int time_i = row_base + row;
        const int freq_j_local = freq_j_here - start_j;
        if ((freq_j_local < 0) || (freq_j_local > num_freqs_noise - 1)) continue;
        const double freq_here = f_min + freq_j_here * df;

        cmplx dh[Tangents][DFFR_NUM_CHANNELS];  // derivative templates, per direction and channel
        const DFFRAnalyticDirectMoments<SymmetricWindow, Terms> direct{&view, &settings, row, freq_here};
        if constexpr (TimeNodes) {
          const int band_bin = freq_j_here - panel_state->header.node_start;
          if (panel_state->header.uses_nodes && band_bin >= 0 && band_bin < panel_state->header.node_width) {
            const DFFRAnalyticNodeMoments<Rows> interpolated{node_sums, third_moment_sums, pass_weights, num_nodes,
                                                             node_inputs.capacity, row, band_bin};
            dffr_analytic_derivatives<Rows, Tangents>(view, settings, layout, inverse_amplitude, row, freq_j_here,
                                                      interpolated, dh);
          } else {
            dffr_analytic_derivatives<Rows, Tangents>(view, settings, layout, inverse_amplitude, row, freq_j_here,
                                                      direct, dh);
          }
        } else {
          dffr_analytic_derivatives<Rows, Tangents>(view, settings, layout, inverse_amplitude, row, freq_j_here,
                                                    direct, dh);
        }

        // * The contraction of dffr_information_matrix on the cross-channel inverse CSD.
        cmplx invc[DFFR_NUM_CHANNELS][DFFR_NUM_CHANNELS];  // inverse CSD of the pixel
        for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
          for (int other_channel = 0; other_channel < DFFR_NUM_CHANNELS; other_channel += 1)
            invc[channel][other_channel] =
                stft->get_invC_cross_value(time_i, freq_j_local, channel, other_channel, noise_index);
#pragma unroll
        for (int row_direction = 0; row_direction < Tangents; row_direction += 1) {
          if (row_direction >= num_active) break;
          cmplx invc_dh[DFFR_NUM_CHANNELS];  // invC dh of this direction
#pragma unroll
          for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
            invc_dh[channel] = dffr_mul(invc[channel][0], dh[row_direction][0]) +
                               dffr_mul(invc[channel][1], dh[row_direction][1]) +
                               dffr_mul(invc[channel][2], dh[row_direction][2]);
          // Re(conj(x) y) = x.re y.re + x.im y.im, on the upper triangle: column direction b <= a.
#pragma unroll
          for (int column_direction = 0; column_direction < Tangents; column_direction += 1) {
            if (column_direction > row_direction) break;
            double sum = 0.0;
#pragma unroll
            for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1)
              sum += dh[column_direction][channel].real() * invc_dh[channel].real() +
                     dh[column_direction][channel].imag() * invc_dh[channel].imag();
            fisher_sums[column_direction][row_direction] += sum;
          }
        }
      }
      map.finish_pass();
    }
    CUDA_SYNC_THREADS;

    // --- reduction over the threads, one row of the upper triangle at a time ------------------------------------
#ifdef __CUDACC__
    double *reduction_staging = reinterpret_cast<double *>(pass_tables);
#endif
    for (int row_direction = 0; row_direction < num_active; row_direction += 1) {
      const int width = num_active - row_direction;
#ifdef __CUDACC__
      for (int offset = 0; offset < width; offset += 1)
        reduction_staging[thread_index * width + offset] = fisher_sums[row_direction][row_direction + offset];
      stft_block_reduce_vec(reduction_staging, width);
      if (thread_index == 0)
        for (int offset = 0; offset < width; offset += 1)
          fisher_reduced[row_direction * STFT_FISHER_NDERIV_MAX + row_direction + offset] = reduction_staging[offset];
      CUDA_SYNC_THREADS;
#else
      for (int offset = 0; offset < width; offset += 1)
        fisher_reduced[row_direction * STFT_FISHER_NDERIV_MAX + row_direction + offset] =
            fisher_sums[row_direction][row_direction + offset];
#endif
    }

    // * Thread 0 maps the directions back to the derivatives; frozen ones get zero rows and columns.
    if (THREAD_START_X == 0) {
      const double scale = 4.0 * stft->diff_comp;
      const int num_derivs = layout.num_derivs;
      double *info_source_out = &info_out[(size_t)bin_i * num_derivs * num_derivs];
      for (int row_derivative = 0; row_derivative < num_derivs; row_derivative += 1)
        for (int column_derivative = 0; column_derivative < num_derivs; column_derivative += 1) {
          const int row_direction = layout.tangent_of[row_derivative];
          const int column_direction = layout.tangent_of[column_derivative];
          double value = 0.0;
          if (row_direction >= 0 && column_direction >= 0) {
            const int low = (row_direction < column_direction) ? row_direction : column_direction;
            const int high = (row_direction < column_direction) ? column_direction : row_direction;
            value = scale * fisher_reduced[low * STFT_FISHER_NDERIV_MAX + high];
          }
          info_source_out[row_derivative * num_derivs + column_derivative] = value;
        }
    }
  }
}

// Bytes of the tables of one source for a layout. Host only.
template <int Rows>
inline size_t dffr_analytic_source_bytes(const DFFRAnalyticLayout &layout, int num_times) {
  const int num_passes = (num_times + Rows - 1) / Rows;
  return (size_t)num_passes * dffr_analytic_pass_bytes(Rows, layout.num_built, layout.num_moving);
}

// The time nodes of a launch (dffr_time_nodes of its grid), checked; none or more than DFFR_ANALYTIC_TANGENTS
// directions leave them off. Host only.
// ! Raises std::invalid_argument for time nodes of another grid, a pass other than DFFR_ANALYTIC_ROWS_PER_PASS rows,
// ! or panels that do not hold whole passes.
template <int Rows>
inline DFFRAnalyticNodeInputs dffr_analytic_node_inputs(const DFFRTimeNodes *nodes, const DFFRSettings &settings,
                                                        const DFFRAnalyticLayout &layout) {
  DFFRAnalyticNodeInputs inputs{};
  inputs.enabled = false;
  if (nodes == nullptr || layout.num_active > DFFR_ANALYTIC_TANGENTS) return inputs;
  // * The node sums of a panel fit in shared memory next to the tables of a pass of 16 rows, not of 32.
  if (Rows != DFFR_ANALYTIC_ROWS_PER_PASS)
    throw std::invalid_argument("dffr_analytic_information_matrix: time nodes take " +
                                std::to_string(DFFR_ANALYTIC_ROWS_PER_PASS) + " rows per pass, not " +
                                std::to_string(Rows) + ".");
  if (nodes->num_points != settings.num_time_segments)
    throw std::invalid_argument("dffr_analytic_information_matrix: the time nodes cover " +
                                std::to_string(nodes->num_points) + " segments, the grid " +
                                std::to_string(settings.num_time_segments) + ".");
  if (nodes->num_panels > 1 && nodes->panel_length % Rows != 0)
    throw std::invalid_argument("dffr_analytic_information_matrix: panels of " +
                                std::to_string(nodes->panel_length) + " segments do not hold whole passes of " +
                                std::to_string(Rows) + ".");
  inputs.nodes = *nodes;
  inputs.enabled = true;
  inputs.capacity = dffr_time_nodes_band_capacity(settings.num_side_bins, nodes->guard_bins);
  return inputs;
}

// Launch of one count of derivative directions, with or without time nodes: per chunk of the sources whose tables
// fit, the table kernel and the pixel kernels. Host only.
template <class SourceT, int Rows, int BuildRows, int Tangents, bool TimeNodes>
inline void dffr_analytic_launch(double *info_out, const DFFRTileInputs<SourceT> &inputs, STFTDomain *stft_launch,
                                 const double *params_all, const int *noise_index_all,
                                 const DFFRAnalyticLayout &layout, int num_bin, int nparams,
                                 const int *start_freq_inds, const DFFRAnalyticNodeInputs &node_inputs,
                                 unsigned char *tables, size_t table_bytes) {
  const int num_times = inputs.settings.num_time_segments;
  const int num_passes = (num_times + Rows - 1) / Rows;
  const size_t pass_bytes = dffr_analytic_pass_bytes(Rows, layout.num_built, layout.num_moving);
  const size_t source_bytes = dffr_analytic_source_bytes<Rows>(layout, num_times);
  if (tables == nullptr || table_bytes < source_bytes + DFFR_ANALYTIC_GUARD_BYTES)
    throw std::invalid_argument("dffr_analytic_information_matrix: the tables hold " + std::to_string(table_bytes) +
                                " bytes, one source needs " + std::to_string(source_bytes) + " plus " +
                                std::to_string(DFFR_ANALYTIC_GUARD_BYTES) + " bytes of guard.");
  const size_t sources_that_fit = (table_bytes - DFFR_ANALYTIC_GUARD_BYTES) / source_bytes;
  const int chunk = (int)((sources_that_fit < (size_t)num_bin) ? sources_that_fit : (size_t)num_bin);
  const size_t build_bytes = DFFRAnalyticBuildArena<SourceT, BuildRows, Tangents>::bytes;
  const size_t pixel_bytes =
      DFFRAnalyticPixelArena(pass_bytes, Rows, Tangents, TimeNodes, node_inputs.nodes.num_nodes, node_inputs.capacity)
          .total;
  const size_t info_stride = (size_t)layout.num_derivs * layout.num_derivs;
  double guard = 0.0;
  // ? The guard takes the last aligned double of the buffer (the atomic needs 8-byte alignment), clear of the chunk's
  // ? tables, which end DFFR_ANALYTIC_GUARD_BYTES before the end of the buffer.
  const size_t guard_offset = (table_bytes - sizeof(double)) & ~(sizeof(double) - 1);
  double *guard_location = reinterpret_cast<double *>(tables + guard_offset);
#ifdef __CUDACC__
  gpuErrchk(cudaMemset(guard_location, 0, sizeof(double)));
  stft_prepare_dynamic_shared(dffr_analytic_table_kernel<SourceT, Rows, BuildRows, Tangents>, build_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      // * One pixel kernel per term count; each takes the sources of its count and skips the others.
      auto pixel_launch = [&](auto terms_constant, int first, int count) {
        constexpr int terms = decltype(terms_constant)::value;
        auto kernel = dffr_analytic_pixel_kernel<SourceT, Rows, Tangents, symmetric_window, terms, TimeNodes>;
        stft_prepare_dynamic_shared(kernel, pixel_bytes);
        kernel<<<(unsigned)count, NUM_THREADS_HERE, pixel_bytes>>>(
            info_out + (size_t)first * info_stride, tables, inputs.settings, stft_launch,
            params_all + (size_t)first * nparams, noise_index_all + first, layout, count, nparams, start_freq_inds,
            pass_bytes, num_passes, node_inputs, nullptr);
        gpuErrchk(cudaGetLastError());
      };
      for (int first = 0; first < num_bin; first += chunk) {
        const int count = (num_bin - first < chunk) ? num_bin - first : chunk;
        dffr_analytic_table_kernel<SourceT, Rows, BuildRows, Tangents>
            <<<(unsigned)(count * num_passes), NUM_THREADS_HERE, build_bytes>>>(
                tables, inputs, params_all + (size_t)first * nparams, layout, count, nparams, pass_bytes, num_passes,
                guard_location, nullptr);
        gpuErrchk(cudaGetLastError());
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_FEW_TERMS>{}, first, count);
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_MID_TERMS>{}, first, count);
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_TERMS>{}, first, count);
      });
  gpuErrchk(cudaMemcpy(&guard, guard_location, sizeof(double), cudaMemcpyDeviceToHost));
#else
  *guard_location = 0.0;
  std::vector<unsigned char> build_arena(build_bytes);
  std::vector<unsigned char> pixel_arena(pixel_bytes);
  DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
      auto pixel_launch = [&](auto terms_constant, int first, int count) {
        constexpr int terms = decltype(terms_constant)::value;
        dffr_analytic_pixel_kernel<SourceT, Rows, Tangents, symmetric_window, terms, TimeNodes>(
            info_out + (size_t)first * info_stride, tables, inputs.settings, stft_launch,
            params_all + (size_t)first * nparams, noise_index_all + first, layout, count, nparams, start_freq_inds,
            pass_bytes, num_passes, node_inputs, pixel_arena.data());
      };
      for (int first = 0; first < num_bin; first += chunk) {
        const int count = (num_bin - first < chunk) ? num_bin - first : chunk;
        dffr_analytic_table_kernel<SourceT, Rows, BuildRows, Tangents>(
            tables, inputs, params_all + (size_t)first * nparams, layout, count, nparams, pass_bytes, num_passes,
            guard_location, build_arena.data());
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_FEW_TERMS>{}, first, count);
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_MID_TERMS>{}, first, count);
        pixel_launch(std::integral_constant<int, LAT_MIDPOINT_SERIES_TERMS>{}, first, count);
      });
  guard = *guard_location;
#endif
  if (guard > LAT_MIDPOINT_SERIES_LIMIT) {
    // * The chirp rate of the limit on this grid: x is linear in |alpha|.
    char rate_limit[32];
    std::snprintf(rate_limit, sizeof(rate_limit), "%.2e",
                  LAT_MIDPOINT_SERIES_LIMIT / dffr_midpoint_series_phase(inputs.settings, 1.0));
    throw std::invalid_argument(
        "dffr_analytic_information_matrix: a reception state reaches x = pi |alpha| (T/2)^2 = " +
        std::to_string(guard) + ", beyond the " + std::to_string(LAT_MIDPOINT_SERIES_LIMIT) +
        " up to which the midpoint series of the moments holds (a chirp rate of " + rate_limit +
        " Hz/s on this grid). The finite-difference estimator has no such limit.");
  }
}

// The analytic Fisher matrices (num_bin, num_derivs, num_derivs) of a batch, with the arguments of
// dffr_information_matrix except the stencil's; param_eps only marks parameters active (> 0) or frozen. `tables`
// (table_bytes bytes, device memory on the GPU, 16-byte aligned) holds the tables of a chunk of sources plus
// DFFR_ANALYTIC_GUARD_BYTES; the chunk is the most sources that fit (dffr_analytic_source_table_bytes per source).
// `nodes` (on the device of the launch, or nullptr) takes the moments from its time nodes.
// ! Raises std::invalid_argument for inds outside [0, nparams), tables smaller than one source's plus the guard, a
// ! reception state beyond the midpoint series, or a layout that dffr_analytic_node_inputs refuses, and
// ! std::runtime_error when the device cannot hold the launch.
template <class SourceT, int Rows>
inline void dffr_analytic_information_matrix(double *info_out, const DFFRTileInputs<SourceT> &inputs,
                                             STFTDomain *stft_launch, const double *params_all,
                                             const int *noise_index_all, const int *inds, const double *param_eps,
                                             int num_bin, int nparams, int num_derivs, const int *start_freq_inds,
                                             unsigned char *tables, size_t table_bytes,
                                             const DFFRTimeNodes *nodes = nullptr) {
  const DFFRAnalyticLayout layout = dffr_analytic_layout_of<SourceT>(inds, param_eps, nparams, num_derivs);
  const DFFRAnalyticNodeInputs node_inputs = dffr_analytic_node_inputs<Rows>(nodes, inputs.settings, layout);
  if (num_bin < 1) return;
  if (layout.num_active > DFFR_ANALYTIC_TANGENTS)
    dffr_analytic_launch<SourceT, Rows, DFFR_ANALYTIC_BUILD_ROWS, STFT_FISHER_NDERIV_MAX, false>(
        info_out, inputs, stft_launch, params_all, noise_index_all, layout, num_bin, nparams, start_freq_inds,
        node_inputs, tables, table_bytes);
  else if (node_inputs.enabled) {
    // ? Rows is DFFR_ANALYTIC_ROWS_PER_PASS here (dffr_analytic_node_inputs raises otherwise); the other instantiation
    // ? compiles no node kernels.
    if constexpr (Rows == DFFR_ANALYTIC_ROWS_PER_PASS)
      dffr_analytic_launch<SourceT, Rows, DFFR_ANALYTIC_BUILD_ROWS, DFFR_ANALYTIC_TANGENTS, true>(
          info_out, inputs, stft_launch, params_all, noise_index_all, layout, num_bin, nparams, start_freq_inds,
          node_inputs, tables, table_bytes);
  } else
    dffr_analytic_launch<SourceT, Rows, DFFR_ANALYTIC_BUILD_ROWS, DFFR_ANALYTIC_TANGENTS, false>(
        info_out, inputs, stft_launch, params_all, noise_index_all, layout, num_bin, nparams, start_freq_inds,
        node_inputs, tables, table_bytes);
}

// Bytes of the tables of one source for dffr_analytic_information_matrix with the same arguments; the time nodes add
// none, and the buffer needs DFFR_ANALYTIC_GUARD_BYTES more in all. Host only.
template <class SourceT, int Rows>
inline size_t dffr_analytic_source_table_bytes(const DFFRTileInputs<SourceT> &inputs, const int *inds,
                                               const double *param_eps, int nparams, int num_derivs) {
  const DFFRAnalyticLayout layout = dffr_analytic_layout_of<SourceT>(inds, param_eps, nparams, num_derivs);
  return dffr_analytic_source_bytes<Rows>(layout, inputs.settings.num_time_segments);
}

#endif  // __LAT_DFFR_ANALYTIC_FISHER_HH__
