#ifndef __LAT_DFFR_CHEBYSHEV_NODES_HH__
#define __LAT_DFFR_CHEBYSHEV_NODES_HH__

// lat_dffr_chebyshev_nodes.hh -- Chebyshev nodes of the DFFR response. The first part is the node layout of an axis of
// uniform points: panels of consecutive points, the Chebyshev points of the second kind of each panel moved to the
// nearest point, and the barycentric and leading-coefficient weights on them. A launch carries only the numbers of
// the layout and the kernels form the rest, so the layout serves time nodes now and frequency nodes later.
// The second part is the DFFR response with time nodes: a tile for get_ll and fill_global of lat_stft_kernels.hh that
// interpolates the windowed chirp transforms in time, the node kernel, the F-statistic of two templates, and a
// diagnostic of the panel decisions of a batch. A source package instantiates them with its source model, as it does
// the direct tile of lat_dffr_kernels.hh.
//
// * The direct pixel of segment k is value_c = sum_A [w_cA (P_A O K_A) + v_cA (P_A O M_A)], with the windowed sums
// * K_A and M_A of reception state A, its reference phasor P_A, the origin phasor O of the bin and eighteen weights.
// * K_A and M_A depend on time only through the carrier and the chirp of the state. The tile evaluates them at the
// * node segments of a panel, once per panel, and interpolates them to every segment of the panel with the weights
// * of the layout; P_A, O and the eighteen weights stay those of the segment. The node sums are stored before the
// * phasors and the pixel multiplies in the order of dffr_evaluate_pixel, so at a node, with the same anchor bin, the
// * pixel equals the direct pixel bit for bit.
// * The node states come from one dffr_build_rows over the node segments of the panel, so they are the states of the
// * direct table. The node sums are anchored on the first bin of the node band, the union of the bands of the node
// * segments widened by guard_bins.
// * Fallback, in the same launch: a pixel outside the node band of its panel, and every pixel of a panel whose node
// * band exceeds the reserved capacity or whose estimate exceeds the tolerance, takes dffr_evaluate_pixel from the
// * segment table of the pass, which the tile always builds.
// * The estimate is the leading Chebyshev coefficient of K and M combined into the channels with the weights of each
// * node segment, over the largest channel value at the nodes: the interpolation error relative to the template's
// * peak, TDI cancellation included.
// * The decision depends on the parameters of the source alone, so a source gets the same value in any batch.
// ! Each panel but the last holds whole passes (DFFR_TIME_NODES_PANEL_ROWS); dffr_time_nodes builds them so.

#include "lat_dffr_kernels.hh"  // the direct response: table, row build, windowed sums, pixel

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// ===========================================================================
// Chebyshev nodes of an axis of uniform points
// ===========================================================================

// * Most nodes per panel: the node stage of the time nodes builds the states of its nodes in the rows of one pass.
#define LAT_CHEBYSHEV_MAX_NODES 16

// The node layout of an axis of num_points uniform points (time segments, frequency bins): num_panels panels of
// panel_length points each but the last, which takes the rest, and num_nodes nodes per panel. Passed by value.
struct LatChebyshevNodes {
  int num_points;
  int num_nodes;     // the degree of the interpolant plus one
  int panel_length;  // points of every panel but the last
  int num_panels;
};

// The first point of panel `panel`; num_points for panel == num_panels.
CUDA_CALLABLE_MEMBER inline int lat_chebyshev_panel_start(const LatChebyshevNodes &nodes, int panel) {
  return (panel >= nodes.num_panels) ? nodes.num_points : panel * nodes.panel_length;
}

// Offset of node `node`, in increasing order, from the start of a panel of `length` points: the Chebyshev point of
// the second kind (length - 1) (1 - cos(pi node / degree)) / 2 rounded to the nearest point, ties to the even one.
// Every point is a node of a panel that holds as many points as nodes.
// * Ties fall on the middle node of an even degree; the window keeps the CPU and the GPU, whose cosines may differ in
// * the last bit, on the same point.
CUDA_CALLABLE_MEMBER inline int lat_chebyshev_node_offset(int length, int num_nodes, int node) {
  if (num_nodes >= length) return node;
  const double half_span = 0.5 * (length - 1);
  const double point = half_span - half_span * cos(M_PI * node / (num_nodes - 1));
  const double lower = floor(point);
  const int below = static_cast<int>(lower);
  if (point - lower > 0.5 + 1.0e-9) return below + 1;
  if (point - lower < 0.5 - 1.0e-9) return below;
  return below + (below & 1);
}

// An offset of a panel of `length` points scaled to [-1, 1], the ends of the panel to -1 and 1: the products of the
// weights then stay of order one.
CUDA_CALLABLE_MEMBER inline double lat_chebyshev_scaled(int offset, int length) {
  const double half_span = 0.5 * (length - 1);
  return (offset - half_span) * (1.0 / half_span);
}

// The factor from the divided-difference weights to those of the coefficient of T_N, N = num_nodes - 1: the leading
// coefficient of T_N is 2^(N - 1).
CUDA_CALLABLE_MEMBER inline double lat_chebyshev_leading_factor(int num_nodes) { return ldexp(1.0, 2 - num_nodes); }

// The nodes of one panel as the kernels hold them in shared memory: the panel's first point and length, its node
// points and their divided-difference weights 1 / prod_{i != j} (s_j - s_i) on the scaled offsets s
// (lat_chebyshev_scaled), from which the barycentric and the leading-coefficient weights follow.
struct LatChebyshevPanel {
  int start;
  int length;
  int points[LAT_CHEBYSHEV_MAX_NODES];      // node points of the axis, increasing
  double divided[LAT_CHEBYSHEV_MAX_NODES];  // divided-difference weight of each node
};

// The nodes of panel `panel` into `panel_nodes`: the node points first, then the weights from them. The threads below
// num_nodes write (thread first_thread of every thread_stride). Every thread of the block must enter; the caller
// publishes the panel with a barrier.
CUDA_CALLABLE_MEMBER inline void lat_chebyshev_form_panel(const LatChebyshevNodes &nodes, int panel, int first_thread,
                                                          int thread_stride, LatChebyshevPanel &panel_nodes) {
  const int start = lat_chebyshev_panel_start(nodes, panel);
  const int length = lat_chebyshev_panel_start(nodes, panel + 1) - start;
  for (int node = first_thread; node < nodes.num_nodes; node += thread_stride)
    panel_nodes.points[node] = start + lat_chebyshev_node_offset(length, nodes.num_nodes, node);
  if (first_thread == 0) {
    panel_nodes.start = start;
    panel_nodes.length = length;
  }
#ifdef __CUDA_ARCH__
  __syncthreads();
#endif
  for (int node = first_thread; node < nodes.num_nodes; node += thread_stride) {
    const double scaled = lat_chebyshev_scaled(panel_nodes.points[node] - start, length);
    double product = 1.0;
    for (int other = 0; other < nodes.num_nodes; other += 1)
      if (other != node) product *= scaled - lat_chebyshev_scaled(panel_nodes.points[other] - start, length);
    panel_nodes.divided[node] = 1.0 / product;
  }
}

// The weights of the second barycentric formula of `count` consecutive points from first_point of one panel on its
// nodes, into weights[node * stride + index], index = point - first_point: unit weights where a point is a node. The
// threads share the work (thread first_thread of every thread_stride): first one term per point and node, then one
// division per point. Every thread of the block must enter; the caller publishes the weights with a barrier.
CUDA_CALLABLE_MEMBER inline void lat_chebyshev_barycentric(const LatChebyshevPanel &panel_nodes, int num_nodes,
                                                           int first_point, int count, double *weights, int stride,
                                                           int first_thread, int thread_stride) {
  const double half_span = 0.5 * (panel_nodes.length - 1);
  const double inverse_half_span = 1.0 / half_span;
  // * w_j / (x - s_j) on the scaled offsets (those of lat_chebyshev_scaled), or the indicator of the node a point is.
  for (int item = first_thread; item < count * num_nodes; item += thread_stride) {
    const int index = item / num_nodes;
    const int node = item - index * num_nodes;
    const int point = first_point + index;
    int at_node = -1;
    for (int other = 0; other < num_nodes; other += 1)
      at_node = (panel_nodes.points[other] == point) ? other : at_node;
    double term = (node == at_node) ? 1.0 : 0.0;
    if (at_node < 0) {
      const double scaled_point = (point - panel_nodes.start - half_span) * inverse_half_span;
      const double scaled_node = (panel_nodes.points[node] - panel_nodes.start - half_span) * inverse_half_span;
      term = panel_nodes.divided[node] / (scaled_point - scaled_node);
    }
    weights[node * stride + index] = term;
  }
#ifdef __CUDA_ARCH__
  __syncthreads();
#endif
  // * Every point's terms over their sum; the indicator of a node sums to one and keeps its bits.
  for (int index = first_thread; index < count; index += thread_stride) {
    double total = 0.0;
    for (int node = 0; node < num_nodes; node += 1) total += weights[node * stride + index];
    const double inverse_total = 1.0 / total;
    for (int node = 0; node < num_nodes; node += 1) weights[node * stride + index] *= inverse_total;
  }
}

// The layout of an axis of num_points points: panels of whole units of `unit` points, at most max_panel_points long,
// of one length but the last, which takes the rest and joins the panel before it when it holds fewer points than
// nodes. Host only.
// ! Raises std::invalid_argument for a degree outside [1, LAT_CHEBYSHEV_MAX_NODES - 1], panels shorter than one unit
// ! or than the nodes, or a degree that puts two nodes on one point.
inline LatChebyshevNodes lat_chebyshev_nodes(int num_points, int degree, int max_panel_points, int unit) {
  if (degree < 1 || degree > LAT_CHEBYSHEV_MAX_NODES - 1)
    throw std::invalid_argument("chebyshev nodes: the degree must be from 1 to " +
                                std::to_string(LAT_CHEBYSHEV_MAX_NODES - 1) + ", got " + std::to_string(degree) + ".");
  const int num_nodes = degree + 1;
  if (num_points < num_nodes)
    throw std::invalid_argument("chebyshev nodes: an axis of " + std::to_string(num_points) + " points cannot hold " +
                                std::to_string(num_nodes) + " nodes.");
  const int units = max_panel_points / unit;
  if (units < 1)
    throw std::invalid_argument("chebyshev nodes: panels of at most " + std::to_string(max_panel_points) +
                                " points hold no unit of " + std::to_string(unit) + ".");
  int num_panels = (num_points + units * unit - 1) / (units * unit);
  const int panel_length = unit * ((num_points + unit * num_panels - 1) / (unit * num_panels));
  const int needed = (num_points + panel_length - 1) / panel_length;
  num_panels = (needed < num_panels) ? needed : num_panels;
  if (num_panels > 1 && num_points - (num_panels - 1) * panel_length < num_nodes) num_panels -= 1;
  const LatChebyshevNodes nodes{num_points, num_nodes, panel_length, num_panels};
  // * Every panel but the last has the first panel's length, so these two cover every panel.
  for (const int panel : {0, num_panels - 1}) {
    const int length = lat_chebyshev_panel_start(nodes, panel + 1) - lat_chebyshev_panel_start(nodes, panel);
    if (length < num_nodes)
      throw std::invalid_argument("chebyshev nodes: a panel of " + std::to_string(length) + " points cannot hold " +
                                  std::to_string(num_nodes) + " nodes.");
    for (int node = 1; node < num_nodes; node += 1)
      if (lat_chebyshev_node_offset(length, num_nodes, node) <= lat_chebyshev_node_offset(length, num_nodes, node - 1))
        throw std::invalid_argument("chebyshev nodes: degree " + std::to_string(degree) +
                                    " puts two nodes on one point of a panel of " + std::to_string(length) +
                                    " points; take a lower degree or longer panels.");
  }
  return nodes;
}

// ===========================================================================
// Time nodes of the DFFR response
// ===========================================================================

// * Segments per pass of the time-node tile on the GPU. Every panel but the last holds whole passes on both backends,
// * so that the CPU evaluates the panels of the GPU.
#define DFFR_TIME_NODES_PANEL_ROWS 16

// The time nodes of a launch: the node layout of the segments, the guard bins of a panel's node band and the tolerance
// of its estimate. Passed by value.
struct DFFRTimeNodes : LatChebyshevNodes {
  int guard_bins;    // bins added on each side of the union of the bands of a panel's node segments
  double tolerance;  // largest leading Chebyshev coefficient of a panel, relative to its largest node value
};

// The time nodes of a grid of num_time_segments segments of segment_duration seconds: the degree of the interpolant,
// the longest panel in days (rounded down to whole passes), the tolerance of the panel estimate and the guard bins of
// the node band. Host only.
// ! Raises std::invalid_argument as lat_chebyshev_nodes, for panels shorter than one pass, a negative guard or a
// ! tolerance that is not positive.
inline DFFRTimeNodes dffr_time_nodes(int num_time_segments, double segment_duration, int degree,
                                     double max_panel_days, double tolerance, int guard_bins) {
  if (guard_bins < 0 || !(tolerance > 0.0))
    throw std::invalid_argument("dffr time nodes: guard_bins must be non-negative and tolerance positive.");
  // ? The small offset keeps a panel of exactly k passes from rounding down to k - 1.
  const double passes =
      std::floor(max_panel_days * 86400.0 / segment_duration / DFFR_TIME_NODES_PANEL_ROWS + 1.0e-9);
  if (!(passes >= 1.0))
    throw std::invalid_argument("dffr time nodes: panels of " + std::to_string(max_panel_days) +
                                " days are shorter than one pass of " + std::to_string(DFFR_TIME_NODES_PANEL_ROWS) +
                                " segments of " + std::to_string(segment_duration) + " s.");
  // ? No panel is longer than the grid, which also keeps the count of points within an int.
  const int grid_passes = num_time_segments / DFFR_TIME_NODES_PANEL_ROWS + 1;
  const int panel_passes = (passes < grid_passes) ? static_cast<int>(passes) : grid_passes;
  DFFRTimeNodes nodes;
  static_cast<LatChebyshevNodes &>(nodes) = lat_chebyshev_nodes(
      num_time_segments, degree, panel_passes * DFFR_TIME_NODES_PANEL_ROWS, DFFR_TIME_NODES_PANEL_ROWS);
  nodes.guard_bins = guard_bins;
  nodes.tolerance = tolerance;
  return nodes;
}

// * Rows per pass of the time-node tile: the panel granularity on the GPU, one row on the CPU.
#ifdef __CUDACC__
#define DFFR_TIME_NODES_ROWS_PER_PASS DFFR_TIME_NODES_PANEL_ROWS
#else
#define DFFR_TIME_NODES_ROWS_PER_PASS 1
#endif

// * Bins of carrier excursion over a panel that the node band capacity allows beyond the guard; a panel whose node
// * band is wider takes the direct response.
#define DFFR_TIME_NODES_EXCURSION_BINS 2

#define DFFR_TIME_NODES_WARPS ((NUM_THREADS_HERE + 31) / 32)

// ===========================================================================
// The states of the node segments
// ===========================================================================

// The segment of row `row` of the node build of a panel: its node segment.
struct DFFRNodeSegments {
  const int *node_rows;  // node segments of the panel
  CUDA_DEVICE int operator()(int, int row) const { return node_rows[row]; }
};

// ===========================================================================
// Launch inputs, the panel state and the arena
// ===========================================================================

// Bins of the node band that a template reserves: the band of a segment, the guards and the carrier excursion.
CUDA_CALLABLE_MEMBER inline int dffr_time_nodes_band_capacity(int num_side_bins, int guard_bins) {
  return 2 * num_side_bins + 1 + 2 * guard_bins + DFFR_TIME_NODES_EXCURSION_BINS;
}

// Complex values of the node sums of one panel: K, then M, [(node * 3 + spacecraft) * band_capacity + bin].
CUDA_CALLABLE_MEMBER inline size_t dffr_time_nodes_sums_per_panel(int num_nodes, int band_capacity) {
  return static_cast<size_t>(2) * num_nodes * DFFR_NUM_SPACECRAFT * band_capacity;
}

// The node kernel's output, per source and panel of a chunk ([source * num_panels + panel]): what the node stage
// decided and, when node_sums is set, its node sums (dffr_time_nodes_sums_per_panel values each). The diagnostic
// leaves node_sums unset; a panel off the nodes stores no sums.
struct DFFRTimeNodePanelOutput {
  int *node_start;
  int *node_width;
  int *uses_nodes;
  double *estimate;
  cmplx *node_sums;
};

// Launch inputs of the time-node tile, passed by value to the kernels.
template <class SourceT>
struct DFFRTimeNodeTileInputs {
  DFFRTileInputs<SourceT> dffr;    // settings, kinematics table and source model of the direct tile
  DFFRTimeNodes nodes;             // the layout
  int band_capacity;               // bins of the node band that a template reserves
  DFFRTimeNodePanelOutput panels;  // the node kernel's output of the current chunk, which the tile reads
};

// Launch inputs from those of the direct tile and the time nodes of its grid (dffr_time_nodes). Host only.
// ! Raises std::invalid_argument for time nodes of another grid.
template <class SourceT>
inline DFFRTimeNodeTileInputs<SourceT> dffr_time_node_tile_inputs(const DFFRTileInputs<SourceT> &dffr,
                                                                  const DFFRTimeNodes &nodes) {
  if (nodes.num_points != dffr.settings.num_time_segments)
    throw std::invalid_argument("dffr time nodes: the layout covers " + std::to_string(nodes.num_points) +
                                " segments, the grid " + std::to_string(dffr.settings.num_time_segments) + ".");
  DFFRTimeNodeTileInputs<SourceT> inputs;
  inputs.dffr = dffr;
  inputs.nodes = nodes;
  inputs.band_capacity = dffr_time_nodes_band_capacity(dffr.settings.num_side_bins, nodes.guard_bins);
  inputs.panels = DFFRTimeNodePanelOutput{nullptr, nullptr, nullptr, nullptr, nullptr};
  return inputs;
}

// The panel whose node sums the arena holds: written by thread 0 at the end of the node stage, read by every pixel,
// with the nodes of the panel.
struct DFFRTimeNodePanel {
  int node_start;   // first bin of the node band, counted from the grid's f_min
  int node_width;   // bins of the node band
  int uses_nodes;   // 1 when the pixels inside the node band take the time nodes
  int padding;
  double estimate;  // largest leading Chebyshev coefficient of the channels over their largest value at the nodes;
                    // -1 when the band was too wide to form it
  double reduction[2 * DFFR_TIME_NODES_WARPS];  // partial maxima of the warps
  LatChebyshevPanel nodes;
};

// Byte offsets in the arena (dynamic shared memory) of one template: the head of the direct tile, then, on 16-byte
// boundaries, the node table of the CPU, the node sums K and M [(node * 3 + spacecraft) * band_capacity + bin], the
// weights of the pass [node * Rows + row] and the panel state.
template <class SourceT, int Rows>
struct DFFRTimeNodeArena {
  struct Head {
    typename SourceT::Constants source;
    DFFRSettings settings;
    DFFRSegmentTable<Rows> table;
  };
  // * On the GPU a pass holds as many rows as a panel holds nodes at most, so the node states use the segment table
  // * of the pass as scratch before the pass builds it; the CPU, whose pass holds one row, gives them a table.
  static constexpr bool own_node_table = (Rows != LAT_CHEBYSHEV_MAX_NODES);
  using NodeTable = DFFRSegmentTable<LAT_CHEBYSHEV_MAX_NODES>;

  size_t node_table;
  size_t kernel_sums;
  size_t moment_sums;
  size_t weights;
  size_t panel;
  size_t total;

  CUDA_CALLABLE_MEMBER static size_t align(size_t bytes) { return (bytes + 15) & ~static_cast<size_t>(15); }

  CUDA_CALLABLE_MEMBER DFFRTimeNodeArena(int num_nodes, int band_capacity) {
    size_t offset = align(sizeof(Head));
    node_table = offset;
    if (own_node_table) offset = align(offset + sizeof(NodeTable));
    const size_t sums = static_cast<size_t>(num_nodes) * DFFR_NUM_SPACECRAFT * band_capacity * sizeof(cmplx);
    kernel_sums = offset;
    offset = align(offset + sums);
    moment_sums = offset;
    offset = align(offset + sums);
    weights = offset;
    offset = align(offset + static_cast<size_t>(num_nodes) * Rows * sizeof(double));
    panel = offset;
    total = align(offset + sizeof(DFFRTimeNodePanel));
  }
};

// ===========================================================================
// Block helpers
// ===========================================================================

// * False for NaN and infinities, which compare unequal after the subtraction.
CUDA_DEVICE inline bool dffr_time_nodes_finite(double value) { return (value - value) == 0.0; }

// True on every thread when the predicate holds on every thread of the block. Every thread must enter.
CUDA_DEVICE inline bool dffr_time_nodes_block_all(bool predicate) {
#ifdef __CUDACC__
  return __syncthreads_and(predicate ? 1 : 0) != 0;
#else
  return predicate;
#endif
}

// The largest of each of Count values over the block, on every thread; partial holds Count values per warp.
// ! Every thread of the block must enter. NaN does not propagate: the caller checks finiteness apart.
template <int Count>
CUDA_DEVICE inline void dffr_time_nodes_block_max(double *values, double *partial) {
#ifdef __CUDACC__
  for (int offset = 16; offset > 0; offset >>= 1)
    for (int index = 0; index < Count; index += 1)
      values[index] = fmax(values[index], __shfl_xor_sync(0xffffffffu, values[index], offset));
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0)
    for (int index = 0; index < Count; index += 1) partial[Count * warp + index] = values[index];
  __syncthreads();
  for (int index = 0; index < Count; index += 1) {
    values[index] = partial[index];
    for (int other = 1; other < DFFR_TIME_NODES_WARPS; other += 1)
      values[index] = fmax(values[index], partial[Count * other + index]);
  }
  __syncthreads();
#else
  (void)values;
  (void)partial;
#endif
}

// ===========================================================================
// The panel rule
// ===========================================================================

// Whether the pixels of a panel take its node sums: the leading Chebyshev coefficient of every channel at every bin
// of the node band, against the largest channel value at a node. `sums.kernel(node, spacecraft, band_bin)` and
// `sums.moment(...)` give the node sums K and M; `weights(node, spacecraft, entry)` gives TDI weight `entry` of the
// node segment times the reference phasor of the spacecraft. `divided` holds the divided differences of the panel's
// nodes and `reduction` two values per warp. Returns the decision and writes the ratio to estimate_out, the same on
// every thread.
// * The coefficients of K and M are combined with the weights and reference phasors of each node segment, so the
// * estimate keeps the cancellation of the TDI combination and compares with the template's own scale. For
// * coefficients that decay with the degree, the last one bounds the interpolation error.
// ! The bends of the orbit tables between the nodes are not part of the estimate.
// ! Every thread of the block must enter.
template <class SumsT, class WeightsT>
CUDA_DEVICE inline bool dffr_time_nodes_panel_rule(const SumsT &sums, const WeightsT &weights,
                                                   const DFFRTimeNodes &nodes, const double *divided,
                                                   int node_width, double *reduction, double *estimate_out) {
  const int num_nodes = nodes.num_nodes;
  const double leading_factor = lat_chebyshev_leading_factor(num_nodes);
  double maxima[2] = {0.0, 0.0};  // |coefficient of a channel|, |channel at a node|
  bool finite = true;
  // ? One item per channel and band bin: three times the threads of one item per bin.
  const int estimate_items = DFFR_NUM_CHANNELS * node_width;
  for (int item = THREAD_START_X; item < estimate_items; item += BLOCK_INCR_X) {
    const int channel = item / node_width;
    const int band_bin = item - channel * node_width;
    cmplx kernel_coefficient[DFFR_NUM_SPACECRAFT], moment_coefficient[DFFR_NUM_SPACECRAFT];
    for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
      kernel_coefficient[spacecraft_index] = cmplx(0.0, 0.0);
      moment_coefficient[spacecraft_index] = cmplx(0.0, 0.0);
      for (int node = 0; node < num_nodes; node += 1) {
        const cmplx kernel = sums.kernel(node, spacecraft_index, band_bin);
        const cmplx moment = sums.moment(node, spacecraft_index, band_bin);
        const double leading = divided[node] * leading_factor;
        kernel_coefficient[spacecraft_index] = kernel_coefficient[spacecraft_index] + leading * kernel;
        moment_coefficient[spacecraft_index] = moment_coefficient[spacecraft_index] + leading * moment;
        finite = finite && dffr_time_nodes_finite(kernel.real()) && dffr_time_nodes_finite(kernel.imag()) &&
                 dffr_time_nodes_finite(moment.real()) && dffr_time_nodes_finite(moment.imag());
      }
    }
    for (int node = 0; node < num_nodes; node += 1) {
      cmplx coefficient(0.0, 0.0), value(0.0, 0.0);
      for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
        // ? The origin phasor of the bin has modulus one and is common to every term, so it is left out.
        const int entry = 6 * channel + 2 * spacecraft_index;
        const cmplx kernel_weight = weights(node, spacecraft_index, entry);
        const cmplx moment_weight = weights(node, spacecraft_index, entry + 1);
        coefficient = coefficient + dffr_mul(kernel_weight, kernel_coefficient[spacecraft_index]) +
                      dffr_mul(moment_weight, moment_coefficient[spacecraft_index]);
        value = value + dffr_mul(kernel_weight, sums.kernel(node, spacecraft_index, band_bin)) +
                dffr_mul(moment_weight, sums.moment(node, spacecraft_index, band_bin));
      }
      maxima[0] = fmax(maxima[0], std::sqrt(coefficient.real() * coefficient.real() +
                                            coefficient.imag() * coefficient.imag()));
      maxima[1] = fmax(maxima[1], std::sqrt(value.real() * value.real() + value.imag() * value.imag()));
    }
  }
  finite = dffr_time_nodes_block_all(finite);
  dffr_time_nodes_block_max<2>(maxima, reduction);
  *estimate_out = maxima[0] / maxima[1];
  return finite && maxima[0] <= nodes.tolerance * maxima[1];
}

// The node sums K and M of the time-node tile, [(node * 3 + spacecraft) * band_capacity + bin], for the panel rule.
struct DFFRTimeNodeTileSums {
  const cmplx *kernel_sums;
  const cmplx *moment_sums;
  int band_capacity;

  CUDA_DEVICE size_t index(int node, int spacecraft_index, int band_bin) const {
    return static_cast<size_t>(node * DFFR_NUM_SPACECRAFT + spacecraft_index) * band_capacity + band_bin;
  }
  CUDA_DEVICE cmplx kernel(int node, int spacecraft_index, int band_bin) const {
    return kernel_sums[index(node, spacecraft_index, band_bin)];
  }
  CUDA_DEVICE cmplx moment(int node, int spacecraft_index, int band_bin) const {
    return moment_sums[index(node, spacecraft_index, band_bin)];
  }
};

// The weights of the node segments of the time-node tile for the panel rule: row `node` of the node table.
template <int NodeRows>
struct DFFRTimeNodeTileWeights {
  const DFFRSegmentTable<NodeRows> *node_table;

  CUDA_DEVICE cmplx operator()(int node, int spacecraft_index, int entry) const {
    return dffr_mul(node_table->tdi_weights[node * DFFR_TDI_WEIGHTS + entry],
                    node_table->reference_phasor[node * DFFR_NUM_SPACECRAFT + spacecraft_index]);
  }
};

// ===========================================================================
// The node stage of a panel
// ===========================================================================

// States of the node segments of a panel, its node band, the node sums K and M at every bin of the node band, and the
// decision whether its pixels take them. Every thread of the block must enter, with the panel's nodes in state.nodes
// published (lat_chebyshev_form_panel); the caller separates it from earlier readers of the node table and the sums by
// a barrier, and publishes the panel state with one after it.
template <bool SymmetricWindow, class SourceT, int NodeRows>
CUDA_DEVICE inline void dffr_time_nodes_build_panel(DFFRSegmentTable<NodeRows> &node_table, cmplx *kernel_sums,
                                                    cmplx *moment_sums, DFFRTimeNodePanel &state,
                                                    const DFFRSettings &settings,
                                                    const KinematicsTable &kinematics,
                                                    const typename SourceT::Constants &source,
                                                    const DFFRTimeNodes &nodes, int band_capacity) {
  const int num_nodes = nodes.num_nodes;

  // --- the states of every node segment, row `node` of the node table, in one build ---------------------------
  const DFFRTableStorage<SourceT, NodeRows> storage{node_table, source};
  dffr_build_rows<SourceT>(storage, settings, kinematics, 0, num_nodes, DFFRNodeSegments{state.nodes.points});
  CUDA_SYNC_THREADS;

  // --- the node band: the union of the bands of the node segments, widened by the guard ------------------------
  int lowest = node_table.start_freq_ind[0];
  int highest = lowest;
  for (int node = 1; node < num_nodes; node += 1) {
    const int start = node_table.start_freq_ind[node];
    lowest = (start < lowest) ? start : lowest;
    highest = (start > highest) ? start : highest;
  }
  const int node_start = lowest - nodes.guard_bins;
  const int node_width = (highest - lowest) + 2 * settings.num_side_bins + 1 + 2 * nodes.guard_bins;
  if (node_width > band_capacity) {
    // ? Every thread reads the same table, so all of them leave here.
    if (THREAD_START_X == 0) {
      state.node_start = node_start;
      state.node_width = node_width;
      state.uses_nodes = 0;
      state.estimate = -1.0;
    }
    return;
  }

  // --- endpoint anchors of every node state on the first bin of the node band ----------------------------------
  for (int slot = THREAD_START_X; slot < num_nodes * DFFR_NUM_SPACECRAFT; slot += BLOCK_INCR_X)
    dffr_store_anchors<SymmetricWindow>(node_table, settings, slot, node_start,
                                        node_table.effective_frequency[slot], node_table.chirp_rate[slot]);
  CUDA_SYNC_THREADS;

  // --- the windowed sums of every node state at every bin of the node band --------------------------------------
  const int sum_items = num_nodes * DFFR_NUM_SPACECRAFT * node_width;
  for (int item = THREAD_START_X; item < sum_items; item += BLOCK_INCR_X) {
    const int slot = item / node_width;
    const int band_bin = item - slot * node_width;
    const double frequency = settings.f_min + static_cast<double>(node_start + band_bin) * settings.df;
    const DFFRBandBinPhasors band_bin_phasors = dffr_make_band_bin_phasors<SymmetricWindow>(settings, band_bin);
    cmplx total, total_moment;
    dffr_reception_sums<SymmetricWindow>(node_table, node_table, settings, slot, frequency, band_bin_phasors,
                                         &total, &total_moment);
    const size_t index = static_cast<size_t>(slot) * band_capacity + band_bin;
    kernel_sums[index] = total;
    moment_sums[index] = total_moment;
  }
  CUDA_SYNC_THREADS;

  // --- the decision: the panel rule on the node sums and the weights of the node segments ----------------------
  double estimate;
  const bool uses_nodes = dffr_time_nodes_panel_rule(
      DFFRTimeNodeTileSums{kernel_sums, moment_sums, band_capacity}, DFFRTimeNodeTileWeights<NodeRows>{&node_table},
      nodes, state.nodes.divided, node_width, state.reduction, &estimate);
  if (THREAD_START_X == 0) {
    state.node_start = node_start;
    state.node_width = node_width;
    state.estimate = estimate;
    state.uses_nodes = uses_nodes ? 1 : 0;
  }
}

// ===========================================================================
// One pixel from the node sums
// ===========================================================================

// The windowed sums K and M of one reception state at one pixel of row `row`, interpolated from the node sums of its
// panel with the weights of the row. band_bin counts from the node-band start.
template <int Rows>
CUDA_DEVICE inline void dffr_time_nodes_sums(const cmplx *kernel_sums, const cmplx *moment_sums,
                                             const double *pass_weights, int num_nodes, int band_capacity, int row,
                                             int spacecraft_index, int band_bin, cmplx *total_out,
                                             cmplx *moment_out) {
  cmplx total(0.0, 0.0), total_moment(0.0, 0.0);
  for (int node = 0; node < num_nodes; node += 1) {
    const double weight = pass_weights[node * Rows + row];
    const size_t index =
        static_cast<size_t>(node * DFFR_NUM_SPACECRAFT + spacecraft_index) * band_capacity + band_bin;
    total = total + weight * kernel_sums[index];
    total_moment = total_moment + weight * moment_sums[index];
  }
  *total_out = total;
  *moment_out = total_moment;
}

// The three channels of one pixel of row `row` from the node sums of its panel, the weights of the row and the
// reference phasors and eighteen weights of the segment table, in the order of dffr_evaluate_pixel. band_bin counts
// from the node-band start, bin_index from the grid's f_min.
template <int Rows>
CUDA_DEVICE inline void dffr_time_nodes_pixel(const DFFRSegmentTable<Rows> &table, const DFFRSettings &settings,
                                              const cmplx *kernel_sums, const cmplx *moment_sums,
                                              const double *pass_weights, int num_nodes, int band_capacity,
                                              int row, int band_bin, int bin_index, cmplx *channels) {
  const double bin_sign = (bin_index & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;
  const cmplx *weights = table.tdi_weights + row * DFFR_TDI_WEIGHTS;
#pragma unroll
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) channels[channel] = cmplx(0.0, 0.0);

  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
    cmplx total, total_moment;
    dffr_time_nodes_sums<Rows>(kernel_sums, moment_sums, pass_weights, num_nodes, band_capacity, row,
                               spacecraft_index, band_bin, &total, &total_moment);
    const cmplx overall = dffr_mul(table.reference_phasor[row * DFFR_NUM_SPACECRAFT + spacecraft_index],
                                   origin_phasor);
    dffr_add_reception_state(weights, spacecraft_index, dffr_mul(overall, total), dffr_mul(overall, total_moment),
                             channels);
  }
}

// ===========================================================================
// A panel from the node kernel's output
// ===========================================================================

// The decision and, for a panel on the nodes, the node sums of one panel of source `source` of the chunk, from the
// node kernel's output into the arena: the values of the node stage, copied. Every thread of the block must enter;
// the caller publishes the copy with a barrier.
CUDA_DEVICE inline void dffr_time_nodes_load_panel(const DFFRTimeNodePanelOutput &stored, int num_panels, int source,
                                                   int panel, int num_nodes, int band_capacity, cmplx *kernel_sums,
                                                   cmplx *moment_sums, DFFRTimeNodePanel &state) {
  const size_t work = static_cast<size_t>(source) * num_panels + panel;
  const int uses_nodes = stored.uses_nodes[work];
  if (uses_nodes) {
    const size_t sums = dffr_time_nodes_sums_per_panel(num_nodes, band_capacity) / 2;
    const cmplx *panel_sums = stored.node_sums + work * 2 * sums;
    for (size_t index = THREAD_START_X; index < sums; index += BLOCK_INCR_X) {
      kernel_sums[index] = panel_sums[index];
      moment_sums[index] = panel_sums[sums + index];
    }
  }
  if (THREAD_START_X == 0) {
    state.node_start = stored.node_start[work];
    state.node_width = stored.node_width[work];
    state.uses_nodes = uses_nodes;
    state.estimate = stored.estimate[work];
  }
}

// ===========================================================================
// The pixel map of the time-node tile
// ===========================================================================

// Pixels of a pass in one of two orders, chosen per pass by the tile. A pass of a panel on the nodes goes row first:
// consecutive threads take consecutive bins of one segment, so that the reads of the data and the inverse covariance,
// frequency-fastest in memory, coalesce; its pixels evaluate no Fresnel function. A pass of a panel off the nodes goes
// band bin first, as StftBandBinMap, so that a warp keeps one Fresnel branch. The interface is that of the map.
template <int Rows>
struct DFFRTimeNodeMap {
  struct Shared {
    int band_lo[Rows];     // first active bin of each row's band
    int band_width[Rows];  // its number of bins
    int row_first;         // order of the pass, written by the tile's build
  };

  Shared *bands;
  int rows_here;
  int widest;     // widest band of the pass, after finish_bands
  bool row_first;

  // * The build that precedes the map ends with a barrier, which publishes the order of the pass.
  template <class ContextT>
  CUDA_DEVICE DFFRTimeNodeMap(const ContextT &context, int rows_here_in)
      : bands(context.band_shared()), rows_here(rows_here_in), widest(0), row_first(bands->row_first != 0) {}

  CUDA_DEVICE int first_row() const { return THREAD_START_X; }
  CUDA_DEVICE int row_stride() const { return BLOCK_INCR_X; }

  CUDA_DEVICE void set_band(int row_in_pass, int lo, int hi) {
    bands->band_lo[row_in_pass] = lo;
    bands->band_width[row_in_pass] = hi - lo + 1;
  }

  CUDA_DEVICE void finish_bands() {
    CUDA_SYNC_THREADS;
    int width = 0;
    for (int row = 0; row < rows_here; row += 1)
      width = (bands->band_width[row] > width) ? bands->band_width[row] : width;
    widest = width;
  }

  // A pixel is row * widest + band_bin row first, band_bin * rows_here + row band bin first.
  CUDA_DEVICE int first_pixel() const { return THREAD_START_X; }
  CUDA_DEVICE int end_pixel() const { return rows_here * widest; }
  CUDA_DEVICE int pixel_stride() const { return BLOCK_INCR_X; }

  CUDA_DEVICE bool locate(int pixel, int *row_out, int *freq_j_out) const {
    int row, band_bin;
    if (row_first) {
      row = pixel / widest;
      band_bin = pixel - row * widest;
    } else {
      band_bin = pixel / rows_here;
      row = pixel - band_bin * rows_here;
    }
    if (band_bin >= bands->band_width[row]) return false;
    *row_out = row;
    *freq_j_out = bands->band_lo[row] + band_bin;
    return true;
  }

  CUDA_DEVICE void finish_pass() const { CUDA_SYNC_THREADS; }
};

// ===========================================================================
// The time-node tile of the STFT consumers
// ===========================================================================
// * The tile of lat_stft_kernels.hh's contract, with the map above. Its dynamic shared memory depends on
// * the layout, so the launchers below size it (table_bytes(inputs)) and launch get_ll and fill_global with it.
// * Single-template consumers only: get_ll and fill_global.

// * Blocks per SM that the register bound of the time-node kernels asks for: at most 168 registers give a block of
// * 128 threads three per SM where the tile's 176 to 180 give two.
#define DFFR_TIME_NODES_MIN_BLOCKS 3
#ifdef __CUDACC__
#define DFFR_TIME_NODES_KERNEL_BOUNDS __launch_bounds__(NUM_THREADS_HERE, DFFR_TIME_NODES_MIN_BLOCKS)
#else
#define DFFR_TIME_NODES_KERNEL_BOUNDS
#endif

template <class SourceT, int Rows, bool SymmetricWindow>
struct DFFRTimeNodeTile {
  static_assert(SourceT::num_components == 1,
                "the DFFR tile evaluates component 0 only; see the source-model contract");
  using Map = DFFRTimeNodeMap<Rows>;
  using Source = SourceT;
  static constexpr bool symmetric_window = SymmetricWindow;
  // * The register bound of stft_get_ll_bounded_kernel and stft_fill_global_bounded_kernel with this tile.
  static constexpr int min_blocks_per_sm = DFFR_TIME_NODES_MIN_BLOCKS;
  using Inputs = DFFRTimeNodeTileInputs<SourceT>;
  using Arena = DFFRTimeNodeArena<SourceT, Rows>;
  using Head = typename Arena::Head;
  using NodeTable = typename Arena::NodeTable;

  struct BlockShared {
    typename Map::Shared bands;
    typename SourceT::Model model;
  };

  CUDA_CALLABLE_MEMBER static size_t table_bytes(const Inputs &inputs) {
    return Arena(inputs.nodes.num_nodes, inputs.band_capacity).total;
  }

  struct Context {
    BlockShared *shared;
    Arena layout;
    int num_nodes;
    int band_capacity;

    // * Thread 0 publishes the source model; every consumer synchronises after the context.
    CUDA_DEVICE Context(const Inputs &inputs, STFTDomain *stft, BlockShared &shared_in)
        : shared(&shared_in),
          layout(inputs.nodes.num_nodes, inputs.band_capacity),
          num_nodes(inputs.nodes.num_nodes),
          band_capacity(inputs.band_capacity) {
      (void)stft;
      if (THREAD_START_X == 0) shared->model = inputs.dffr.model;
    }

    CUDA_DEVICE int rows_per_pass() const { return Rows; }
    CUDA_DEVICE typename Map::Shared *band_shared() const { return &shared->bands; }
  };

  struct Template {
    Head *head;
    NodeTable *node_table;
    cmplx *kernel_sums;
    cmplx *moment_sums;
    double *pass_weights;
    DFFRTimeNodePanel *panel_state;
    int num_nodes;
    int band_capacity;
    int panel;           // panel of the latest pass, -1 before the first
    int next_panel_row;  // first segment of the panel after it
    int source;          // the source's index in the chunk, which indexes the node kernel's output

    CUDA_DEVICE Template(Context &context, unsigned char *table)
        : head(reinterpret_cast<Head *>(table)),
          kernel_sums(reinterpret_cast<cmplx *>(table + context.layout.kernel_sums)),
          moment_sums(reinterpret_cast<cmplx *>(table + context.layout.moment_sums)),
          pass_weights(reinterpret_cast<double *>(table + context.layout.weights)),
          panel_state(reinterpret_cast<DFFRTimeNodePanel *>(table + context.layout.panel)),
          num_nodes(context.num_nodes),
          band_capacity(context.band_capacity),
          panel(-1),
          next_panel_row(0),
          source(0) {
      if constexpr (Arena::own_node_table)
        node_table = reinterpret_cast<NodeTable *>(table + context.layout.node_table);
      else
        node_table = &head->table;
    }

    // * One thread fills the constants; build() starts with the barrier that publishes them.
    CUDA_DEVICE void load(Context &context, double *params, int bin_i) {
      source = bin_i;
      if (THREAD_START_X == 0) SourceT::load(&head->source, context.shared->model, params);
    }

    CUDA_DEVICE void build(Context &context, const Inputs &inputs, int row_base, int rows_here) {
      CUDA_SYNC_THREADS;
      if (THREAD_START_X == 0) head->settings = inputs.dffr.settings;
      // ? Passes arrive in increasing order and every panel but the last holds whole passes, so a pass starts a
      // ? panel exactly when it reaches the next panel's first segment. Each thread follows the panels in its copy.
      // * The node kernel has run the node stage of every panel; the pass copies the panel's part of its output.
      if (row_base >= next_panel_row) {
        panel += 1;
        next_panel_row = lat_chebyshev_panel_start(inputs.nodes, panel + 1);
        dffr_time_nodes_load_panel(inputs.panels, inputs.nodes.num_panels, source, panel, num_nodes, band_capacity,
                                   kernel_sums, moment_sums, *panel_state);
        lat_chebyshev_form_panel(inputs.nodes, panel, THREAD_START_X, BLOCK_INCR_X, panel_state->nodes);
        CUDA_SYNC_THREADS;
      }
      dffr_build_segment_table<SymmetricWindow, SourceT, Rows>(head->table, inputs.dffr.settings,
                                                              inputs.dffr.kinematics, head->source, row_base,
                                                              rows_here);
      lat_chebyshev_barycentric(panel_state->nodes, num_nodes, row_base, rows_here, pass_weights, Rows, THREAD_START_X,
                                BLOCK_INCR_X);
      // * The pixels of a panel on the nodes go row first, those of a panel off them band bin first.
      if (THREAD_START_X == 0) context.band_shared()->row_first = panel_state->uses_nodes;
      CUDA_SYNC_THREADS;
    }

    CUDA_DEVICE int carrier_bin(int row) const {
      return head->table.start_freq_ind[row] + head->settings.num_side_bins;
    }

    // * Doubled as the direct tile doubles its pixel: the consumers halve every value.
    CUDA_DEVICE STFT_TILE_PIXEL_INLINE void values(int row, int freq_j_here, double freq_here, cmplx *out) const {
      const int band_bin = freq_j_here - panel_state->node_start;
      if (panel_state->uses_nodes && band_bin >= 0 && band_bin < panel_state->node_width)
        dffr_time_nodes_pixel<Rows>(head->table, head->settings, kernel_sums, moment_sums, pass_weights, num_nodes,
                                    band_capacity, row, band_bin, freq_j_here, out);
      else
        dffr_evaluate_pixel<SymmetricWindow>(head->table, head->settings, row,
                                             freq_j_here - head->table.start_freq_ind[row], freq_j_here,
                                             freq_here, out);
      for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) out[channel] = 2.0 * out[channel];
    }
  };
};

// ===========================================================================
// The node kernel
// ===========================================================================
// * The node stage of every panel of a chunk of sources, one block per source and panel (work = source * num_panels
// * + panel): the stage runs at the kernel's own occupancy and no pass waits on its barriers. Its output feeds the
// * get_ll and fill_global kernels of the chunk; with output.node_sums unset it is the diagnostic of the panels.

template <class TileT>
CUDA_KERNEL void dffr_time_nodes_node_kernel(DFFRTimeNodePanelOutput output, typename TileT::Inputs inputs,
                                             const double *params_all, int num_bin, int nparams,
                                             bool fstat_template, unsigned char *host_arena) {
  CUDA_SHARED double params[N_PARAMS_MAX];
  CUDA_SHARED typename TileT::BlockShared tile_shared;
  typename TileT::Context context(inputs, nullptr, tile_shared);
  CUDA_SYNC_THREADS;
  unsigned char *arena = stft_tile_arena(host_arena);
  const int num_panels = inputs.nodes.num_panels;
  const size_t sums = dffr_time_nodes_sums_per_panel(inputs.nodes.num_nodes, inputs.band_capacity) / 2;

  for (int work = BLOCK_START_X; work < num_bin * num_panels; work += GRID_INCR_X) {
    const int source = work / num_panels;
    const int panel = work - source * num_panels;
    for (int index = THREAD_START_X; index < nparams; index += BLOCK_INCR_X)
      params[index] = params_all[static_cast<size_t>(source) * nparams + index];
    CUDA_SYNC_THREADS;
    // ? The F-statistic's T+ has the reception states, and so the node sums, of the source; its slots set the
    // ? weights of the estimate, so the panel decision is that of T+. Thread 0 writes them and loads the source.
    if (fstat_template && THREAD_START_X == 0) {
      params[DFFR_FSTAT_SLOT_AMPLITUDE] = 2.0;
      params[DFFR_FSTAT_SLOT_PHASE] = 0.0;
      params[DFFR_FSTAT_SLOT_INCLINATION] = M_PI / 2.0;
      params[DFFR_FSTAT_SLOT_POLARIZATION] = 0.0;
    }
    typename TileT::Template tpl(context, arena);
    tpl.load(context, params, source);
    lat_chebyshev_form_panel(inputs.nodes, panel, THREAD_START_X, BLOCK_INCR_X, tpl.panel_state->nodes);
    CUDA_SYNC_THREADS;
    dffr_time_nodes_build_panel<TileT::symmetric_window, typename TileT::Source, LAT_CHEBYSHEV_MAX_NODES>(
        *tpl.node_table, tpl.kernel_sums, tpl.moment_sums, *tpl.panel_state, inputs.dffr.settings,
        inputs.dffr.kinematics, tpl.head->source, inputs.nodes, inputs.band_capacity);
    CUDA_SYNC_THREADS;
    // ? Every thread reads the same decision; a panel off the nodes stores no sums, which no pixel reads.
    if (output.node_sums != nullptr && tpl.panel_state->uses_nodes) {
      cmplx *stored = output.node_sums + static_cast<size_t>(work) * 2 * sums;
      for (size_t index = THREAD_START_X; index < sums; index += BLOCK_INCR_X) {
        stored[index] = tpl.kernel_sums[index];
        stored[sums + index] = tpl.moment_sums[index];
      }
    }
    if (THREAD_START_X == 0) {
      output.node_start[work] = tpl.panel_state->node_start;
      output.node_width[work] = tpl.panel_state->node_width;
      output.uses_nodes[work] = tpl.panel_state->uses_nodes;
      output.estimate[work] = tpl.panel_state->estimate;
    }
    CUDA_SYNC_THREADS;
  }
}

// Host launcher of the node kernel on num_bin sources from params_all; fstat_template takes the F-statistic's T+.
template <class TileT>
inline void dffr_time_nodes_node_launch(const DFFRTimeNodePanelOutput &output, const typename TileT::Inputs &inputs,
                                        const double *params_all, int num_bin, int nparams,
                                        bool fstat_template = false) {
  const size_t shared_bytes = TileT::table_bytes(inputs);
#ifdef __CUDACC__
  stft_prepare_dynamic_shared(dffr_time_nodes_node_kernel<TileT>, shared_bytes);
  dim3 grid(static_cast<unsigned>(num_bin) * static_cast<unsigned>(inputs.nodes.num_panels), 1u, 1u);
  dffr_time_nodes_node_kernel<TileT><<<grid, NUM_THREADS_HERE, shared_bytes>>>(output, inputs, params_all, num_bin,
                                                                              nparams, fstat_template, nullptr);
  gpuErrchk(cudaGetLastError());
#else
  std::vector<unsigned char> host_arena(shared_bytes);
  dffr_time_nodes_node_kernel<TileT>(output, inputs, params_all, num_bin, nparams, fstat_template,
                                     host_arena.data());
#endif
}

// ===========================================================================
// Launchers of get_ll and fill_global with the time-node tile
// ===========================================================================
// * Per chunk of at most `chunk` sources: the node kernel into scratch, then the kernel of the consumer above with
// * the dynamic shared memory of the layout. scratch holds the node kernel's output of one chunk; the chunk bounds it.

template <class TileT>
inline void dffr_time_nodes_get_ll_launch(cmplx *d_h_out, cmplx *h_h_out, typename TileT::Inputs inputs,
                                          STFTDomain *stft, double *params_all, int *data_index_all,
                                          int *noise_index_all, int num_bin, int nparams, int n_side_bins,
                                          int *start_freq_inds, const DFFRTimeNodePanelOutput &scratch, int chunk) {
  inputs.panels = scratch;
  const size_t shared_bytes = TileT::table_bytes(inputs);
#ifdef __CUDACC__
  stft_prepare_dynamic_shared(stft_get_ll_bounded_kernel<TileT>, shared_bytes);
#else
  std::vector<unsigned char> host_arena(shared_bytes);
#endif
  for (int first = 0; first < num_bin; first += chunk) {
    const int count = (num_bin - first < chunk) ? num_bin - first : chunk;
    double *params = params_all + static_cast<size_t>(first) * nparams;
    dffr_time_nodes_node_launch<TileT>(scratch, inputs, params, count, nparams);
#ifdef __CUDACC__
    stft_get_ll_bounded_kernel<TileT><<<static_cast<unsigned>(count), NUM_THREADS_HERE, shared_bytes>>>(
        d_h_out + first, h_h_out + first, inputs, stft, params, data_index_all + first, noise_index_all + first,
        count, nparams, n_side_bins, start_freq_inds, nullptr);
    gpuErrchk(cudaGetLastError());
#else
    stft_get_ll_kernel<TileT>(d_h_out + first, h_h_out + first, inputs, stft, params,
                                         data_index_all + first, noise_index_all + first, count, nparams,
                                         n_side_bins, start_freq_inds, host_arena.data());
#endif
  }
}

template <class TileT>
inline void dffr_time_nodes_fill_global_launch(cmplx *template_fill, typename TileT::Inputs inputs,
                                               STFTDomain *stft, double *params_all, int *data_index_all,
                                               double *factors_all, int num_bin, int nparams, int n_side_bins,
                                               bool active_band, int *start_freq_inds,
                                               const DFFRTimeNodePanelOutput &scratch, int chunk) {
  inputs.panels = scratch;
  const size_t shared_bytes = TileT::table_bytes(inputs);
#ifdef __CUDACC__
  stft_prepare_dynamic_shared(stft_fill_global_bounded_kernel<TileT>, shared_bytes);
#else
  std::vector<unsigned char> host_arena(shared_bytes);
#endif
  for (int first = 0; first < num_bin; first += chunk) {
    const int count = (num_bin - first < chunk) ? num_bin - first : chunk;
    double *params = params_all + static_cast<size_t>(first) * nparams;
    dffr_time_nodes_node_launch<TileT>(scratch, inputs, params, count, nparams);
#ifdef __CUDACC__
    stft_fill_global_bounded_kernel<TileT><<<static_cast<unsigned>(count), NUM_THREADS_HERE, shared_bytes>>>(
        template_fill, inputs, stft, params, data_index_all + first, factors_all + first, count, nparams,
        n_side_bins, active_band, start_freq_inds, nullptr);
    gpuErrchk(cudaGetLastError());
#else
    stft_fill_global_kernel<TileT>(template_fill, inputs, stft, params, data_index_all + first,
                                              factors_all + first, count, nparams, n_side_bins, active_band,
                                              start_freq_inds, host_arena.data());
#endif
  }
}

// ===========================================================================
// The F-statistic of two templates with time nodes
// ===========================================================================
// * dffr_get_fstat_kernel of lat_dffr_kernels.hh with the windowed sums of a panel on the nodes interpolated. T+ and
// * Tx share their reception states, so the node kernel forms one set of node sums per panel, with the slots of
// * T+ (fstat_template); a pixel interpolates them once and applies the reference phasors and weights of both
// * templates in the order of dffr_fstat_pixel_values, so at a node it equals the direct pixel bit for bit. Pixels
// * outside the node band and panels off the nodes take dffr_fstat_pixel_values.

// The channels of T+ and Tx at one pixel of row `row` from the node sums of its panel. band_bin counts from the
// node-band start, bin_index from the grid's f_min.
template <int Rows>
CUDA_DEVICE inline void dffr_time_nodes_fstat_pixel(const DFFRFisherAmplitude<Rows> *amplitudes,
                                                    const DFFRSettings &settings, const cmplx *kernel_sums,
                                                    const cmplx *moment_sums, const double *pass_weights,
                                                    int num_nodes, int band_capacity, int row, int band_bin,
                                                    int bin_index, cmplx *plus_values, cmplx *cross_values) {
  const double bin_sign = (bin_index & 1) ? -1.0 : 1.0;
  const cmplx origin_phasor = bin_sign * settings.origin_phasor_base;
  for (int channel = 0; channel < DFFR_NUM_CHANNELS; channel += 1) {
    plus_values[channel] = cmplx(0.0, 0.0);
    cross_values[channel] = cmplx(0.0, 0.0);
  }
  for (int spacecraft_index = 0; spacecraft_index < DFFR_NUM_SPACECRAFT; spacecraft_index += 1) {
    cmplx total, total_moment;
    dffr_time_nodes_sums<Rows>(kernel_sums, moment_sums, pass_weights, num_nodes, band_capacity, row,
                               spacecraft_index, band_bin, &total, &total_moment);
    dffr_fstat_add_state<Rows>(amplitudes, origin_phasor, row, spacecraft_index, total, total_moment, plus_values,
                               cross_values);
  }
}

// Byte offsets of the time-node regions of the F-statistic's arena, behind the tables of its two variants: the node
// sums K and M, the weights of the pass and the panel state. Host only, since the tables' size is.
// * The block reduction of the five products reuses the arena from the node sums on, so total covers it too.
struct DFFRTimeNodeFstatOffsets {
  size_t kernel_sums;
  size_t moment_sums;
  size_t weights;
  size_t panel;
  size_t total;
};

template <class SourceT, int Rows>
inline DFFRTimeNodeFstatOffsets dffr_time_nodes_fstat_offsets(const DFFRFisherLayout &layout, int num_nodes,
                                                              int band_capacity) {
  const auto align = [](size_t bytes) { return (bytes + 15) & ~static_cast<size_t>(15); };
  const size_t sums = static_cast<size_t>(num_nodes) * DFFR_NUM_SPACECRAFT * band_capacity * sizeof(cmplx);
  DFFRTimeNodeFstatOffsets offsets;
  offsets.kernel_sums = align(dffr_information_bytes<SourceT, Rows>(layout));
  offsets.moment_sums = align(offsets.kernel_sums + sums);
  offsets.weights = align(offsets.moment_sums + sums);
  offsets.panel = align(offsets.weights + static_cast<size_t>(num_nodes) * Rows * sizeof(double));
  offsets.total = align(offsets.panel + sizeof(DFFRTimeNodePanel));
  const size_t reduction_end = offsets.kernel_sums + DFFR_FSTAT_NUM_PRODUCTS * NUM_THREADS_HERE * sizeof(cmplx);
  offsets.total = (offsets.total > reduction_end) ? offsets.total : reduction_end;
  return offsets;
}

// The pixels of the F-statistic (dffr_fstat_blocks of lat_dffr_kernels.hh) from the panels of the node kernel's
// output in inputs->panels: inside the node band of a panel on the nodes a pixel interpolates the node sums, elsewhere
// it is evaluated directly. One per thread.
template <class SourceT, int Rows, bool SymmetricWindow>
struct DFFRTimeNodeFstatPixels {
  using Map = DFFRTimeNodeMap<Rows>;
  // ? The block's sums reuse the memory of the node sums, which the pixels read until the last pass of a row.
  static constexpr bool register_sums = true;

  const DFFRTimeNodeTileInputs<SourceT> *inputs;
  cmplx *kernel_sums;
  cmplx *moment_sums;
  double *pass_weights;
  DFFRTimeNodePanel *panel_state;
  int source;          // the row's index in the chunk, which indexes the node kernel's output
  int panel;           // panel of the latest pass, -1 before the first
  int next_panel_row;  // first segment of the panel after it

  CUDA_DEVICE void start_row(int bin_i) {
    source = bin_i;
    panel = -1;
    next_panel_row = 0;
  }

  // ? Every panel but the last holds whole passes, as for the tile. The table build that follows ends with a barrier,
  // ? which publishes the panel, the weights and the order of the pass.
  CUDA_DEVICE void start_pass(typename Map::Shared &bands, int row_base, int rows_here) {
    const int num_nodes = inputs->nodes.num_nodes;
    if (row_base >= next_panel_row) {
      panel += 1;
      next_panel_row = lat_chebyshev_panel_start(inputs->nodes, panel + 1);
      dffr_time_nodes_load_panel(inputs->panels, inputs->nodes.num_panels, source, panel, num_nodes,
                                 inputs->band_capacity, kernel_sums, moment_sums, *panel_state);
      lat_chebyshev_form_panel(inputs->nodes, panel, THREAD_START_X, BLOCK_INCR_X, panel_state->nodes);
      CUDA_SYNC_THREADS;
    }
    lat_chebyshev_barycentric(panel_state->nodes, num_nodes, row_base, rows_here, pass_weights, Rows, THREAD_START_X,
                              BLOCK_INCR_X);
    if (THREAD_START_X == 0) bands.row_first = panel_state->uses_nodes;
  }

  CUDA_DEVICE void values(const DFFRFisherReception<Rows> &states, const DFFRFisherAnchors<Rows> &anchors,
                          const DFFRFisherAmplitude<Rows> *amplitudes, const DFFRSettings &settings, int row,
                          int freq_j_here, double freq_here, cmplx *plus_values, cmplx *cross_values) const {
    const int band_bin = freq_j_here - panel_state->node_start;
    if (panel_state->uses_nodes && band_bin >= 0 && band_bin < panel_state->node_width)
      dffr_time_nodes_fstat_pixel<Rows>(amplitudes, settings, kernel_sums, moment_sums, pass_weights,
                                        inputs->nodes.num_nodes, inputs->band_capacity, row, band_bin, freq_j_here,
                                        plus_values, cross_values);
    else
      dffr_fstat_pixel_values<SymmetricWindow, Rows>(states, anchors, amplitudes, settings, row, freq_j_here,
                                                     freq_here, plus_values, cross_values);
  }
};

// One block per row of a chunk, as dffr_get_fstat_kernel, with the pixels of DFFRTimeNodeFstatPixels. Rows is a
// multiple of the panel rows, and every inner panel bound a multiple of Rows, so that no pass spans two panels.
template <class SourceT, int Rows, bool SymmetricWindow>
CUDA_KERNEL void DFFR_TIME_NODES_KERNEL_BOUNDS dffr_time_nodes_fstat_kernel(
    double *projections_out, double *overlaps_out, double *two_f_out, DFFRTimeNodeTileInputs<SourceT> inputs,
    STFTDomain *stft, const double *params_all, const int *data_index_all, const int *noise_index_all,
    DFFRFisherLayout layout, DFFRTimeNodeFstatOffsets offsets, int num_bin, int nparams,
    const int *start_freq_inds, unsigned char *host_arena) {
  static_assert(Rows % DFFR_TIME_NODES_ROWS_PER_PASS == 0, "a pass holds whole passes of the panels");
  using Pixels = DFFRTimeNodeFstatPixels<SourceT, Rows, SymmetricWindow>;
  CUDA_SHARED double params[N_PARAMS_MAX];
  CUDA_SHARED typename Pixels::Map::Shared bands;
  unsigned char *arena = stft_tile_arena(host_arena);
  cmplx *kernel_sums = reinterpret_cast<cmplx *>(arena + offsets.kernel_sums);
  Pixels pixels{&inputs,
                kernel_sums,
                reinterpret_cast<cmplx *>(arena + offsets.moment_sums),
                reinterpret_cast<double *>(arena + offsets.weights),
                reinterpret_cast<DFFRTimeNodePanel *>(arena + offsets.panel),
                0,
                -1,
                0};
  // ? After the last pass of a row no pixel reads the node sums, and the next row loads them anew, so the block's
  // ? sums take their memory (dffr_time_nodes_fstat_offsets sizes the arena for both).
  dffr_fstat_blocks<SourceT, Rows, SymmetricWindow>(projections_out, overlaps_out, two_f_out, inputs.dffr, stft,
                                                    params_all, data_index_all, noise_index_all, layout, num_bin,
                                                    nparams, start_freq_inds, arena, params, bands, kernel_sums,
                                                    pixels);
}

// Host launcher of the time-node F-statistic: per chunk of at most `chunk` rows, the node kernel with the slots of
// T+ into scratch, then the kernel above with Rows rows per pass.
// ! Rows above the panel rows needs every inner panel bound on a multiple of Rows (dffr_time_nodes_fstat_long_passes).
template <class SourceT, int Rows, bool SymmetricWindow>
inline void dffr_time_nodes_fstat_launch(double *projections_out, double *overlaps_out, double *two_f_out,
                                         DFFRTimeNodeTileInputs<SourceT> inputs, STFTDomain *stft,
                                         double *params_all, int *data_index_all, int *noise_index_all,
                                         int num_bin, int nparams, int *start_freq_inds,
                                         const DFFRTimeNodePanelOutput &scratch, int chunk) {
  using TileT = DFFRTimeNodeTile<SourceT, DFFR_TIME_NODES_ROWS_PER_PASS, SymmetricWindow>;
  inputs.panels = scratch;
  const DFFRFisherLayout layout = dffr_fstat_layout();
  const DFFRTimeNodeFstatOffsets offsets =
      dffr_time_nodes_fstat_offsets<SourceT, Rows>(layout, inputs.nodes.num_nodes, inputs.band_capacity);
#ifdef __CUDACC__
  stft_prepare_dynamic_shared(dffr_time_nodes_fstat_kernel<SourceT, Rows, SymmetricWindow>, offsets.total);
#else
  std::vector<unsigned char> host_arena(offsets.total);
#endif
  for (int first = 0; first < num_bin; first += chunk) {
    const int count = (num_bin - first < chunk) ? num_bin - first : chunk;
    double *params = params_all + static_cast<size_t>(first) * nparams;
    dffr_time_nodes_node_launch<TileT>(scratch, inputs, params, count, nparams, true);
#ifdef __CUDACC__
    dffr_time_nodes_fstat_kernel<SourceT, Rows, SymmetricWindow>
        <<<static_cast<unsigned>(count), NUM_THREADS_HERE, offsets.total>>>(
            projections_out + static_cast<size_t>(first) * DFFR_FSTAT_NUM_PROJECTIONS,
            overlaps_out + static_cast<size_t>(first) * DFFR_FSTAT_NUM_OVERLAPS, two_f_out + first, inputs, stft,
            params, data_index_all + first, noise_index_all + first, layout, offsets, count, nparams,
            start_freq_inds, nullptr);
    gpuErrchk(cudaGetLastError());
#else
    dffr_time_nodes_fstat_kernel<SourceT, Rows, SymmetricWindow>(
        projections_out + static_cast<size_t>(first) * DFFR_FSTAT_NUM_PROJECTIONS,
        overlaps_out + static_cast<size_t>(first) * DFFR_FSTAT_NUM_OVERLAPS, two_f_out + first, inputs, stft, params,
        data_index_all + first, noise_index_all + first, layout, offsets, count, nparams, start_freq_inds,
        host_arena.data());
#endif
  }
}

// ===========================================================================
// Occupancy of a layout
// ===========================================================================

// Blocks of `kernel` with arena_bytes of dynamic shared memory that one SM of the current device holds: 0 when one
// block exceeds the shared memory a block may take, -1 on the CPU. Host only.
template <class KernelT>
inline int dffr_time_nodes_blocks_per_sm(KernelT kernel, size_t arena_bytes) {
#ifdef __CUDACC__
  int device = 0, block_limit = 0, blocks_per_sm = 0;
  gpuErrchk(cudaGetDevice(&device));
  gpuErrchk(cudaDeviceGetAttribute(&block_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  cudaFuncAttributes attributes;
  gpuErrchk(cudaFuncGetAttributes(&attributes, kernel));
  if (arena_bytes + attributes.sharedSizeBytes > static_cast<size_t>(block_limit)) return 0;
  // ! The limit belongs to the kernel and outlives the query: never below the 48 kB a launch gets by default, which
  // ! the launches up to that size rely on (stft_prepare_dynamic_shared raises it only above).
  constexpr size_t default_limit = 48 * 1024;
  gpuErrchk(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(arena_bytes > default_limit ? arena_bytes : default_limit)));
  gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, NUM_THREADS_HERE, arena_bytes));
  return blocks_per_sm;
#else
  (void)kernel;
  (void)arena_bytes;
  return -1;
#endif
}

// Dynamic shared memory of a template of the time-node get_ll kernel, and the blocks of that kernel that one SM of
// the current device holds (dffr_time_nodes_blocks_per_sm). Host only.
// * The node sums take 32 bytes per node, spacecraft and bin of the node band, so the degree and the side bins set
// * the shared memory and, beyond a threshold, the blocks per SM.
template <class TileT>
inline void dffr_time_nodes_occupancy(const typename TileT::Inputs &inputs, size_t *arena_bytes, int *blocks_per_sm) {
  *arena_bytes = TileT::table_bytes(inputs);
#ifdef __CUDACC__
  *blocks_per_sm = dffr_time_nodes_blocks_per_sm(stft_get_ll_bounded_kernel<TileT>, *arena_bytes);
#else
  *blocks_per_sm = dffr_time_nodes_blocks_per_sm(stft_get_ll_kernel<TileT>, *arena_bytes);
#endif
}

// Blocks per SM of the time-node F-statistic kernel with Rows rows per pass, as dffr_time_nodes_blocks_per_sm.
template <class SourceT, int Rows, bool SymmetricWindow>
inline int dffr_time_nodes_fstat_blocks(const DFFRTimeNodeTileInputs<SourceT> &inputs) {
  const DFFRTimeNodeFstatOffsets offsets =
      dffr_time_nodes_fstat_offsets<SourceT, Rows>(dffr_fstat_layout(), inputs.nodes.num_nodes, inputs.band_capacity);
  return dffr_time_nodes_blocks_per_sm(dffr_time_nodes_fstat_kernel<SourceT, Rows, SymmetricWindow>, offsets.total);
}

// True when the time-node F-statistic should run DFFR_ROWS_PER_PASS rows per pass rather than the panel rows: every
// inner panel bound lies on a multiple of DFFR_ROWS_PER_PASS, so that no pass spans two panels, and a block of the
// longer pass keeps at least the blocks per SM of the shorter. False on the CPU, where both are one row. Host only.
// * The longer pass halves the passes, and with them the per-pass cost of the table build; its tables double, which
// * costs blocks at high degree or many bins.
template <class SourceT, bool SymmetricWindow>
inline bool dffr_time_nodes_fstat_long_passes(const DFFRTimeNodeTileInputs<SourceT> &inputs) {
  if (inputs.nodes.num_panels > 1 && inputs.nodes.panel_length % DFFR_ROWS_PER_PASS != 0) return false;
  const int long_blocks = dffr_time_nodes_fstat_blocks<SourceT, DFFR_ROWS_PER_PASS, SymmetricWindow>(inputs);
  const int short_blocks =
      dffr_time_nodes_fstat_blocks<SourceT, DFFR_TIME_NODES_ROWS_PER_PASS, SymmetricWindow>(inputs);
  return long_blocks > 0 && long_blocks >= short_blocks;
}

// ===========================================================================
// Diagnostic: the panel decisions of a batch of sources
// ===========================================================================

// The node kernel without node sums on the whole batch: output[source * num_panels + panel]. It synchronises.
template <class SourceT, int Rows>
inline void dffr_time_nodes_panels(DFFRTimeNodePanelOutput output, const DFFRTimeNodeTileInputs<SourceT> &inputs,
                                   const double *params_all, int num_bin, int nparams) {
  if (num_bin < 1) return;
  output.node_sums = nullptr;
  DFFR_WINDOW_DISPATCH(inputs.dffr.settings.sampled_window,
      dffr_time_nodes_node_launch<DFFRTimeNodeTile<SourceT, Rows, symmetric_window>>(output, inputs, params_all,
                                                                                    num_bin, nparams));
#ifdef __CUDACC__
  gpuErrchk(cudaDeviceSynchronize());
#endif
}

#endif  // __LAT_DFFR_CHEBYSHEV_NODES_HH__
