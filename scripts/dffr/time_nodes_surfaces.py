"""Likelihood surfaces of the DFFR time nodes against a time-domain truth, with the Fisher matrix of the direct
response at the truth.

    python time_nodes_surfaces.py --device gpu --truth DIR --output DIR [--sources NAME ...] [--days 365]
        [--snr 100] [--n-side-bins 16] [--layouts 4x96 6x96 8x96 10x96 12x96] [--pairs-layout 8x96]
        [--grid-points 41] [--no-figures]
    python time_nodes_surfaces.py --output DIR --summarize-only

Data: X2, Y2 and Z2 of ``td_truth.py`` (lisagwresponse and pytdi on the ESA orbits that LAT ships) for the sources
of its ``sources.json``, scaled to the optimal SNR given (SNR^2 is the STFT (d|d)), transformed on one-day segments
with the window of the global fit (LAT's symmetric Tukey window, taper 1e4 s), with the XYZ noise of
``XYZSensitivityBackend``. Responses: direct DFFR, and the time nodes at every layout of ``--layouts`` (degree x
longest panel in days, coarse to fine, at most five), through ``get_ll_stft`` of one comp whose time-node setting
follows the layout. ln L = -(d - h|d - h)/2.

* Reference: the Fisher matrix of the direct response at the truth, at the same side bins; sigma_i = 1/sqrt(F_ii).
* 1-D: each of the eight parameters of the global fit over +-4 sigma in 81 points, the others at the truth, with
  the Fisher parabola -x^2/2 and a row of residuals ln L(time nodes) - ln L(direct).
* 2-D: (f0, fdot), (lam, beta), (A, iota) and (phi0, psi), direct and ``--pairs-layout``, on a square grid of +-4
  in the whitened coordinates of each pair's 2 x 2 Fisher block, where its k-sigma ellipses are circles of radius
  k, so that strongly correlated pairs are covered to their 4-sigma ellipse; with the 1, 2 and 3 sigma ellipses of
  that block (the slice through the truth).
* Metrics per response and parameter: peak offset and width in sigma (parabola within 1 sigma of the best point),
  the largest |ln L(time nodes) - ln L(direct)| within 2 sigma, ln L at the truth, and the fraction of panels that
  use their nodes at the truth.

Output per source: NAME.json, NAME.npz, NAME_1d.png, NAME_2d.png; then summary.json and report.txt over all sources
of the folder. There is no threshold; results.md records the numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from likelihood_surfaces import (  # noqa: E402
    BOUNDS,
    PARAMETER_LABELS,
    PEAK_FIT_HALF_WIDTH,
    SCAN_INDS,
    SCAN_POINTS,
    SCAN_WIDTH,
    peak_metrics,
    release_device_memory,
    scan_row,
    style_axes,
)
from stft_accuracy import (  # noqa: E402
    AXIS,
    GRID,
    INK,
    INK_SECONDARY,
    MUTED,
    SURFACE,
    TruthInjection,
    build_comp,
    inner,
    source_settings,
    window_samples,
)
from stft_fixtures import (  # noqa: E402
    PRODUCTION_WINDOW_ALPHA,
    SAMPLING_INTERVAL,
    array_module,
    run_metadata,
    to_host,
)
from td_injection import PARAMETER_NAMES  # noqa: E402

#: Pairs of the 2-D scans, as indices into PARAMETER_NAMES.
PAIRS = ((1, 2), (7, 8), (0, 5), (4, 6))
#: ln L - ln L_peak of the k-sigma ellipses of a two-parameter slice: -k^2 / 2.
CONTOUR_LEVELS = (-4.5, -2.0, -0.5)
# * The layouts are ordered coarse to fine: an ordinal ramp of the reference blue, steps 300 to 700 in steps of two
# * (step 250 sits at 2.0:1 against SURFACE). The direct response keeps the ink, the Fisher reference the muted grey.
LAYOUT_COLORS = ("#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
DIRECT_LABEL = "direct DFFR"
#: Half width in sigma of the window in which the difference of two surfaces is reported.
DIFFERENCE_WINDOW = 2.0


def log(message):
    print(f"[time-node surfaces] {time.strftime('%H:%M:%S')} {message}", flush=True)


def parse_layout(text):
    """(degree, longest panel in days) of a layout written DEGREExDAYS."""
    degree, days = text.split("x")
    return int(degree), float(days)


class SourceSurfaces:
    """Data, comp and likelihoods of one source."""

    def __init__(self, name, params_file, injection, orbits, t_ref, days, n_side_bins, snr, device):
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.domains import TDSettings, TDSignal
        from lisatools.sensitivity import XYZSensitivityBackend

        self.name, self.xp = name, array_module(device)
        series = injection.series(name, params_file, t_ref)
        settings = source_settings(params_file, injection.data_start, days, t_ref, n_side_bins, device)
        time_settings = TDSettings(injection.num_samples, SAMPLING_INTERVAL, injection.data_start, force_backend=device)
        # * The window of the global fit: LAT's symmetric Tukey window, as the data of a run are built.
        window = self.xp.asarray(
            window_samples("lat", settings.get_nperseg(SAMPLING_INTERVAL), PRODUCTION_WINDOW_ALPHA))
        sensitivity = XYZSensitivityBackend(orbits=orbits, settings=settings, tdi_generation=2, force_backend=device)
        sensitivity.set_sensitivity_matrix()
        unscaled = TDSignal(series, settings=time_settings).stft(window=window, settings=settings)
        unscaled_d_d = inner(to_host(unscaled.arr), to_host(unscaled.arr), to_host(sensitivity.invC), settings.df).real
        self.scale = snr / np.sqrt(unscaled_d_d)
        self.params = np.array(params_file, dtype=np.float64)
        self.params[0] *= self.scale
        data = TDSignal(series * self.scale, settings=time_settings).stft(window=window, settings=settings)
        del unscaled
        self.container_array = AnalysisContainerArray(
            [AnalysisContainer(data, sensitivity)],
            gpus=None if device == "cpu" else [0],
            domain_group_kwargs=dict(tdi_type="XYZ", window_alpha=PRODUCTION_WINDOW_ALPHA, use_midpoint=True,
                                     linear_envelope=True, use_sym_window=True),
        )
        self.group = self.container_array.cpp_splits[0]
        self.group.compute_d_d_term()
        self.d_d = float(to_host(self.group.d_d)[0])
        self.comp = build_comp(self.group, orbits, t_ref, days, n_side_bins, PRODUCTION_WINDOW_ALPHA, "dffr", device)
        self.band = (int(settings.ind_min), int(settings.NF_active))

    def log_likelihood(self, points, layout):
        """ln L of every row of points; ``layout`` None is the direct response."""
        self.comp.time_node_degree, self.comp.time_node_panel_days = (None, 96.0) if layout is None else layout
        self.comp.get_ll_stft(self.xp.asarray(np.atleast_2d(points)))
        d_h, h_h = to_host(self.comp.d_h_out), to_host(self.comp.h_h_out)
        return d_h.real - 0.5 * h_h.real - 0.5 * self.d_d

    def fisher(self):
        return to_host(self.comp.information_matrix(self.xp.asarray(self.params[None]), inds=list(SCAN_INDS)))[0]

    def panel_use(self, layout):
        panels = self.comp.time_node_panels(self.xp.asarray(self.params[None]), layout)
        return float(to_host(panels["uses_nodes"]).mean()), to_host(panels["estimate"])[0].tolist()


def one_dimensional(source, sigma, responses):
    """ln L along every scan for every response: offsets (8, 81), {label: (8, 81)}."""
    rows = [scan_row(source.params, sigma, row, 0.0) for row in range(len(SCAN_INDS))]
    points = np.concatenate([row[0] for row in rows])
    valid = np.stack([row[2] for row in rows])
    offsets = np.stack([row[1] for row in rows])
    surfaces = {}
    for label, layout in responses.items():
        lnl = source.log_likelihood(points, layout).reshape(len(SCAN_INDS), SCAN_POINTS)
        surfaces[label] = np.where(valid, lnl, np.nan)
    return offsets, surfaces


def pair_basis(fisher, sigma, row_a, row_b):
    """Offsets in units of sigma from whitened coordinates of a pair's 2 x 2 Fisher block: x = basis @ w.

    In w the Fisher approximation of ln L is -|w|^2 / 2, so the k-sigma ellipses are circles of radius k.
    """
    block = fisher[np.ix_([row_a, row_b], [row_a, row_b])] * np.outer(sigma[[row_a, row_b]], sigma[[row_a, row_b]])
    values, vectors = np.linalg.eigh(block)
    return vectors / np.sqrt(values)[None, :]


def two_dimensional(source, sigma, fisher, responses, grid_points):
    """ln L of every pair and response on a square grid of +-SCAN_WIDTH in the whitened coordinates of the pair:
    offsets in sigma (pairs, 2, G, G) and {label: (pairs, G, G)}."""
    whitened = np.linspace(-SCAN_WIDTH, SCAN_WIDTH, grid_points)
    first_white, second_white = np.meshgrid(whitened, whitened, indexing="ij")
    coordinates = np.zeros((len(PAIRS), 2, grid_points, grid_points))
    surfaces = {label: np.full((len(PAIRS), grid_points, grid_points), np.nan) for label in responses}
    for pair_index, (index_a, index_b) in enumerate(PAIRS):
        row_a, row_b = SCAN_INDS.index(index_a), SCAN_INDS.index(index_b)
        basis = pair_basis(fisher, sigma, row_a, row_b)
        offsets = basis @ np.stack([first_white.ravel(), second_white.ravel()])
        coordinates[pair_index] = offsets.reshape(2, grid_points, grid_points)
        first, second = offsets
        points = np.repeat(source.params[None, :], first.size, axis=0)
        points[:, index_a] += first * sigma[row_a]
        points[:, index_b] += second * sigma[row_b]
        valid = np.ones(first.size, dtype=bool)
        for index in (index_a, index_b):
            if index in BOUNDS:
                low, high = BOUNDS[index]
                valid &= (points[:, index] >= low) & (points[:, index] <= high)
                points[:, index] = np.clip(points[:, index], low, high)
        for label, layout in responses.items():
            lnl = source.log_likelihood(points, layout)
            surfaces[label][pair_index] = np.where(valid, lnl, np.nan).reshape(grid_points, grid_points)
    return coordinates, surfaces


def scan_metrics(offsets, surfaces):
    """Peak offset and width per parameter, ln L at the truth, and the largest difference to direct within 2 sigma."""
    direct = surfaces[DIRECT_LABEL]
    within = np.abs(offsets) <= DIFFERENCE_WINDOW + 1e-9
    metrics = {}
    for label, lnl in surfaces.items():
        entry = {}
        for row, index in enumerate(SCAN_INDS):
            peak = peak_metrics(offsets[row], lnl[row])
            peak["lnl_truth"] = float(lnl[row, SCAN_POINTS // 2])
            peak["max_difference_to_direct_2sigma"] = float(
                np.nanmax(np.where(within[row], np.abs(lnl[row] - direct[row]), np.nan)))
            entry[PARAMETER_NAMES[index]] = peak
        metrics[label] = entry
    return metrics


def fisher_ellipse(fisher, sigma, row_a, row_b, level):
    """The k-sigma ellipse of the 2 x 2 Fisher block in units of sigma: the circle of radius k in whitened coordinates."""
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    return level * pair_basis(fisher, sigma, row_a, row_b) @ np.stack([np.cos(angles), np.sin(angles)])


def evaluate_source(name, params_file, injection, orbits, t_ref, args):
    started = time.time()
    source = SourceSurfaces(name, params_file, injection, orbits, t_ref, args.days, args.n_side_bins, args.snr,
                            args.device)
    fisher = source.fisher()
    sigma = 1.0 / np.sqrt(np.diag(fisher))
    responses = {DIRECT_LABEL: None, **{layout: parse_layout(layout) for layout in args.layouts}}
    offsets, surfaces = one_dimensional(source, sigma, responses)
    metrics = scan_metrics(offsets, surfaces)
    pair_responses = {DIRECT_LABEL: None, args.pairs_layout: parse_layout(args.pairs_layout)}
    grid_offsets, grids = two_dimensional(source, sigma, fisher, pair_responses, args.grid_points)
    panel_use = {layout: source.panel_use(parse_layout(layout)) for layout in args.layouts}
    record = dict(
        source=name, metadata=run_metadata(args.device), snr=args.snr, n_side_bins=args.n_side_bins, days=args.days,
        params=dict(zip(PARAMETER_NAMES, map(float, source.params))), amplitude_scale=float(source.scale),
        snr_check=float(np.sqrt(source.d_d)), band=dict(first_bin=source.band[0], num_bins=source.band[1]),
        sigma=dict(zip((PARAMETER_NAMES[index] for index in SCAN_INDS), map(float, sigma))),
        layouts=args.layouts, pairs_layout=args.pairs_layout,
        panel_use={layout: value[0] for layout, value in panel_use.items()},
        panel_estimates={layout: value[1] for layout, value in panel_use.items()},
        metrics=metrics, seconds=round(time.time() - started, 1),
    )
    arrays = dict(params=source.params, sigma=sigma, fisher=fisher, offsets=offsets, grid_offsets=grid_offsets,
                  **{f"lnl_{label}": lnl for label, lnl in surfaces.items()},
                  **{f"grid_{label}": grid for label, grid in grids.items()})
    release_device_memory(source.xp)
    return record, arrays


# ---- figures ----------------------------------------------------------------------------------------------------

def plot_one_dimensional(record, arrays, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layouts = record["layouts"]
    offsets = arrays["offsets"]
    direct = arrays[f"lnl_{DIRECT_LABEL}"]
    figure, axes = plt.subplots(4, 4, figsize=(15, 11), facecolor=SURFACE,
                                gridspec_kw=dict(height_ratios=(1.0, 0.55, 1.0, 0.55)))
    reference = np.linspace(-SCAN_WIDTH, SCAN_WIDTH, 401)
    for row, index in enumerate(SCAN_INDS):
        name = PARAMETER_NAMES[index]
        surface_axis = axes[2 * (row // 4), row % 4]
        residual_axis = axes[2 * (row // 4) + 1, row % 4]
        peak = record["metrics"][DIRECT_LABEL][name]["lnl_peak"]
        surface_axis.plot(reference, -0.5 * reference * reference, color=MUTED, linewidth=1.0, linestyle=":",
                          label="Fisher parabola of direct DFFR at the truth")
        for layout, color in zip(layouts, LAYOUT_COLORS):
            lnl = arrays[f"lnl_{layout}"][row]
            surface_axis.plot(offsets[row], lnl - peak, color=color, linewidth=1.5, label=f"time nodes {layout}")
            residual_axis.plot(offsets[row], lnl - direct[row], color=color, linewidth=1.5)
        surface_axis.plot(offsets[row], direct[row] - peak, color=INK, linewidth=1.0, linestyle="--",
                          label=DIRECT_LABEL)
        residual_axis.axhline(0.0, color=AXIS, linewidth=0.8)
        surface_axis.set_ylim(-9.0, 0.6)
        surface_axis.set_title(f"{PARAMETER_LABELS[name]}: sigma {record['sigma'][name]:.3g}", fontsize=9, color=INK)
        residual_axis.set_xlabel("(theta - theta_true) / sigma", fontsize=8, color=INK_SECONDARY)
        if row % 4 == 0:
            surface_axis.set_ylabel("ln L - peak of direct", fontsize=8, color=INK_SECONDARY)
            residual_axis.set_ylabel("ln L nodes - direct", fontsize=8, color=INK_SECONDARY)
        for axis in (surface_axis, residual_axis):
            axis.set_xlim(-SCAN_WIDTH, SCAN_WIDTH)
            style_axes(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False,
                  labelcolor=INK_SECONDARY)
    params = record["params"]
    figure.suptitle(f"{record['source']}: f0 = {params['f0']:.6g} Hz, fdot = {params['fdot']:.3g} Hz/s, SNR "
                    f"{record['snr']:g}, {record['n_side_bins']} side bins, {record['days']} days", fontsize=11,
                    color=INK)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_two_dimensional(record, arrays, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    coordinates = arrays["grid_offsets"]
    sigma, fisher = arrays["sigma"], arrays["fisher"]
    layout = record["pairs_layout"]
    layout_color = LAYOUT_COLORS[min(record["layouts"].index(layout), len(LAYOUT_COLORS) - 1)] \
        if layout in record["layouts"] else LAYOUT_COLORS[2]
    figure, axes = plt.subplots(1, len(PAIRS), figsize=(16, 4.6), facecolor=SURFACE)
    for pair_index, ((index_a, index_b), axis) in enumerate(zip(PAIRS, axes)):
        row_a, row_b = SCAN_INDS.index(index_a), SCAN_INDS.index(index_b)
        for level in (1.0, 2.0, 3.0):
            ellipse = fisher_ellipse(fisher, sigma, row_a, row_b, level)
            axis.plot(ellipse[0], ellipse[1], color=MUTED, linewidth=1.0, linestyle=":")
        first, second = coordinates[pair_index]
        # * The time nodes first, the direct response dashed on top, so that their agreement stays visible.
        for label, color, style in ((layout, layout_color, "-"), (DIRECT_LABEL, INK, "--")):
            grid = arrays[f"grid_{label}"][pair_index]
            axis.contour(first, second, grid - np.nanmax(grid), levels=CONTOUR_LEVELS, colors=[color],
                         linewidths=1.2, linestyles=style)
        axis.set_xlabel(f"{PARAMETER_LABELS[PARAMETER_NAMES[index_a]]} offset / sigma", fontsize=8,
                        color=INK_SECONDARY)
        axis.set_ylabel(f"{PARAMETER_LABELS[PARAMETER_NAMES[index_b]]} offset / sigma", fontsize=8,
                        color=INK_SECONDARY)
        style_axes(axis)
    legend = [Line2D([], [], color=MUTED, linestyle=":", label="1, 2, 3 sigma of the 2 x 2 Fisher block"),
              Line2D([], [], color=INK, linestyle="--", label=f"{DIRECT_LABEL}, ln L - peak = -0.5, -2, -4.5"),
              Line2D([], [], color=layout_color, label=f"time nodes {layout}")]
    figure.legend(handles=legend, loc="lower center", ncol=3, fontsize=8, frameon=False, labelcolor=INK_SECONDARY)
    figure.suptitle(f"{record['source']}: slices through the truth, SNR {record['snr']:g}; offsets in units of "
                    "sigma = 1/sqrt(F_ii)", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


# ---- summary ----------------------------------------------------------------------------------------------------

def summary_lines(records):
    lines = []
    for record in records:
        lines.append(f"{record['source']} (SNR {record['snr']:g}, {record['n_side_bins']} side bins):")
        for label in [DIRECT_LABEL] + record["layouts"]:
            entries = record["metrics"][label].values()
            offset = max(abs(entry["peak"]) for entry in entries)
            widths = [entry["width"] for entry in entries if np.isfinite(entry["width"])]
            difference = max(entry["max_difference_to_direct_2sigma"] for entry in entries)
            truth = record["metrics"][label]["f0"]["lnl_truth"]
            use = "" if label == DIRECT_LABEL else f", panels on nodes {record['panel_use'][label]:.2f}"
            lines.append(f"  {label:>12}: largest peak offset {offset:.4f} sigma, width/sigma {min(widths):.4f} to "
                         f"{max(widths):.4f}, ln L at the truth {truth:.3e}, largest |dlnL| to direct within 2 sigma "
                         f"{difference:.2e}{use}")
    return lines


def write_summary(output):
    records = [json.loads(path.read_text()) for path in sorted(output.glob("*.json")) if path.name != "summary.json"]
    (output / "summary.json").write_text(json.dumps(records, indent=1))
    lines = summary_lines(records)
    (output / "report.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        log(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--snr", type=float, default=100.0)
    parser.add_argument("--n-side-bins", type=int, default=16)
    parser.add_argument("--layouts", nargs="*", default=["4x96", "6x96", "8x96", "10x96", "12x96"])
    parser.add_argument("--pairs-layout", default="8x96")
    parser.add_argument("--grid-points", type=int, default=41)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        write_summary(args.output)
        return
    if len(args.layouts) > len(LAYOUT_COLORS):
        parser.error(f"at most {len(LAYOUT_COLORS)} layouts")
    from lisatools.detector import ESAOrbits

    grid = json.loads((args.truth / "sources.json").read_text())
    num_samples = args.days * int(round(86400.0 / SAMPLING_INTERVAL))
    injection = TruthInjection(args.truth, grid["data_start"], num_samples, args.device)
    orbits = ESAOrbits(force_backend=args.device)
    names = args.sources or list(grid["sources"])
    for name in names:
        log(f"{name}: start")
        record, arrays = evaluate_source(name, grid["sources"][name], injection, orbits, grid["t_ref"], args)
        (args.output / f"{name}.json").write_text(json.dumps(record, indent=1))
        np.savez(args.output / f"{name}.npz", **arrays)
        if not args.no_figures:
            plot_one_dimensional(record, arrays, args.output / f"{name}_1d.png")
            plot_two_dimensional(record, arrays, args.output / f"{name}_2d.png")
        for line in summary_lines([record]):
            log(line)
    write_summary(args.output)


if __name__ == "__main__":
    main()
