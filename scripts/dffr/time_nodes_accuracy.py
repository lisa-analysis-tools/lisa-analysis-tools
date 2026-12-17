"""Accuracy of the DFFR time nodes against the direct DFFR response, per layout, orbit class and source.

    python time_nodes_accuracy.py --device gpu --output DIR [--orbits esa l1] [--mojito-l1 FILE]
        [--days 365] [--n-side-bins 16] [--layouts 8x192 10x192 8x96 10x96 12x96]
        [--frequencies 0.1 1 3 ... (mHz)] [--extra-skies K]

Sources: a frequency ladder from 0.1 to 40 mHz at two sky positions with the fdot of a detached double white dwarf
driven by gravitational waves (chirp mass 0.52 solar masses), four draws of the benchmark distribution (2 to 28 mHz,
fdot 1e-18 to 1e-15 Hz/s, isotropic) and one source at the first TDI dip, as in the exploratory study of 2026-12-06.
Grid: one-day segments from day 10 of the orbit file, the production window (symmetric Tukey, taper 1e4 s) and one
store window of CELL_WIDTH bins per source around its carrier, in a real STFTComputationGroup.

For every source and layout (degree x longest panel in days) the script writes, from fill_global_stft with and
without time nodes:

* error: the largest |time nodes - direct| over channels, segments and bins, relative to the peak of the direct
  template, the quantity of the study;
* mismatch: 1 - <a|b> / sqrt(<a|a><b|b>) of the two templates with unit weights;
* per panel: the node stage's decision, its estimate (the leading Chebyshev coefficient of the channels relative to
  their largest value at the nodes) and the largest error of the panel's segments relative to the template peak, so
  that the estimate can be read against the error it stands for.

Output: accuracy.json and a summary on stdout. There is no threshold; results.md records the numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stft_fixtures import (  # noqa: E402
    DATA_START_OFFSET,
    PRODUCTION_WINDOW_ALPHA,
    SAMPLING_INTERVAL,
    SEGMENT_DURATION,
    array_module,
    load_orbits,
    production_time_reference,
    run_metadata,
    to_host,
)

#: Bins of the store window of each source: the template band plus room for the drift of a year.
CELL_WIDTH = 64
#: Ladder frequencies [Hz] and its two sky positions (lam, beta) with their inclinations, as in the study.
LADDER_FREQUENCIES = (0.1e-3, 1.0e-3, 3.0e-3, 10.0e-3, 20.0e-3, 30.0e-3, 40.0e-3)
LADDER_SKIES = (("sky_a", 1.0, 0.3, 0.5), ("sky_b", 4.0, -1.2, 0.5 * math.pi))
# * G M / c^3 of a chirp mass of 0.52 solar masses [s].
CHIRP_MASS_TIME = 0.52 * 4.925490947641267e-6
DEFAULT_LAYOUTS = ("8x192", "10x192", "8x96", "10x96", "12x96")


def gw_driven_fdot(frequency):
    return (96.0 / 5.0) * math.pi ** (8.0 / 3.0) * CHIRP_MASS_TIME ** (5.0 / 3.0) * frequency ** (11.0 / 3.0)


def sources(frequencies=LADDER_FREQUENCIES, extra_skies=0):
    """Name and parameters (amp, f0, fdot, fddot, phi0, iota, psi, lam, beta) of every source.

    ``frequencies`` [Hz] replaces the ladder; ``extra_skies`` adds that many isotropic sky positions per frequency,
    with random inclinations, to the two fixed ones (seeded, so a run repeats).
    """
    result = {}
    sky_generator = np.random.default_rng(20261209)
    for frequency in frequencies:
        skies = list(LADDER_SKIES)
        for index in range(extra_skies):
            lam = sky_generator.uniform(0, 2 * np.pi)
            beta = float(np.arcsin(sky_generator.uniform(-1, 1)))
            inclination = float(np.arccos(sky_generator.uniform(-1, 1)))
            skies.append((f"sky_r{index}", lam, beta, inclination))
        for label, lam, beta, inclination in skies:
            result[f"{frequency * 1e3:04.1f}mHz_{label}"] = [
                1e-22, frequency, gw_driven_fdot(frequency), 0.0, 1.3, inclination, 0.7, lam, beta]
    generator = np.random.default_rng(20261206)
    for draw in range(4):
        frequency = generator.uniform(0.002, 0.028)
        fdot = 10.0 ** generator.uniform(-18, -15)
        inclination = float(np.arccos(generator.uniform(-1, 1)))
        psi, lam = generator.uniform(0, np.pi), generator.uniform(0, 2 * np.pi)
        beta = float(np.arcsin(generator.uniform(-1, 1)))
        phi0 = generator.uniform(0, 2 * np.pi)
        result[f"benchmark_draw_{draw}"] = [1e-22, frequency, fdot, 0.0, phi0, inclination, psi, lam, beta]
    result["30.4mHz_tdi_dip"] = [1e-22, 30.4e-3, 5.0e-13, 0.0, 0.4, 0.9, 0.2, 2.0, 0.6]
    return result


def parse_layout(text):
    """(degree, longest panel in days) of a layout written DEGREExDAYS."""
    degree, days = text.split("x")
    return int(degree), float(days)


def build_comp(names, params, orbits, orbits_start, kind, days, n_side_bins, device):
    """A DFFR comp on a group with one store window per source, and the window start of each source."""
    from gbgpu.gbcomps import STFTGBComputations
    from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import STFTSettings
    from lisatools.sensitivity import XYZSensitivityBackend

    xp = array_module(device)
    data_start = orbits_start + DATA_START_OFFSET
    band = STFTSettings(
        t0=data_start, dt=SEGMENT_DURATION, df=1.0 / SEGMENT_DURATION, NT=days,
        NF=int(SEGMENT_DURATION / SAMPLING_INTERVAL) // 2 + 1, min_freq=1.0e-4, max_freq=4.5e-2,
        sample_cadence=SAMPLING_INTERVAL, force_backend=device)
    cell = STFTSettings(
        *band.args, min_freq=max(band.ind_min - 0.5, 0.0) * band.df,
        max_freq=(band.ind_min + CELL_WIDTH - 0.5) * band.df, sample_cadence=SAMPLING_INTERVAL,
        force_backend=device)
    # * Each window centred on its source's carrier bin, counted in active bins of the band.
    starts = np.array([int(round(p[1] / band.df)) - band.ind_min - CELL_WIDTH // 2 for p in params], dtype=np.int32)
    starts = np.clip(starts, 0, band.NF_active - CELL_WIDTH)
    shape = (3, days, CELL_WIDTH)
    sensitivity_orbits = EqualArmlengthOrbits(force_backend=device)
    containers = []
    for _ in names:
        sensitivity = XYZSensitivityBackend(orbits=sensitivity_orbits, settings=cell, force_backend=device)
        sensitivity.sens_mat = xp.zeros((3,) + shape, dtype=np.complex128)
        inverse_covariance = np.zeros((3,) + shape, dtype=np.complex128)
        for channel in range(3):
            inverse_covariance[channel, channel] = 1.0
        sensitivity.invC = xp.asarray(inverse_covariance)
        sensitivity.channel_shape = (3, 3)
        containers.append(AnalysisContainer(cell.associated_class(xp.zeros(shape, dtype=np.complex128), cell),
                                            sensitivity))
    container_array = AnalysisContainerArray(
        containers, gpus=None if device == "cpu" else [0],
        domain_group_kwargs=dict(tdi_type="XYZ", window_alpha=PRODUCTION_WINDOW_ALPHA, use_midpoint=True,
                                 linear_envelope=True, use_sym_window=True))
    group = container_array.cpp_splits[0]
    comp = STFTGBComputations(
        stft_comps=group, T=days * SEGMENT_DURATION, t_ref=production_time_reference(kind, orbits_start),
        orbits=orbits, tdi_config="2nd generation", force_backend=device, n_side_bins=n_side_bins,
        window_alpha=PRODUCTION_WINDOW_ALPHA, use_midpoint=True, linear_envelope=True, response="dffr",
        first_order_delays=True)
    return comp, xp.asarray(starts), (container_array, group)


def set_layout(comp, layout):
    """The comp's time nodes: a (degree, days) layout, or None for the direct response."""
    comp.time_node_degree, comp.time_node_panel_days = (None, 96.0) if layout is None else layout


def templates(comp, params, starts, days, layout):
    """One template per source in its own store window; ``layout`` None is the direct response."""
    xp = comp.xp
    num = params.shape[0]
    grid = xp.zeros((num, 3, days, CELL_WIDTH), dtype=np.complex128)
    set_layout(comp, layout)
    comp.fill_global_stft(xp.asarray(params), grid, data_index=xp.arange(num, dtype=xp.int32), start_freq_inds=starts)
    return to_host(grid)


def evaluate(kind, orbits_pair, args, layouts, source_set):
    names = list(source_set)
    params = np.asarray([source_set[name] for name in names], dtype=np.float64)
    orbits, orbits_start = orbits_pair
    comp, starts, keepalive = build_comp(names, params, orbits, orbits_start, kind, args.days, args.n_side_bins,
                                         args.device)
    started = time.time()
    direct = templates(comp, params, starts, args.days, None)
    records = []
    for layout_text in layouts:
        layout = parse_layout(layout_text)
        nodes = templates(comp, params, starts, args.days, layout)
        panels = {name: to_host(value) for name, value in comp.time_node_panels(comp.xp.asarray(params)).items()}
        bounds = comp.time_node_layout(args.days, SEGMENT_DURATION)["panel_first_row"]
        for index, name in enumerate(names):
            reference, candidate = direct[index], nodes[index]
            peak = np.abs(reference).max()
            difference = np.abs(candidate - reference)
            overlap = np.vdot(reference, candidate).real
            norm = np.sqrt(np.vdot(reference, reference).real * np.vdot(candidate, candidate).real)
            panel_errors = [float(difference[:, bounds[p]:bounds[p + 1]].max() / peak) for p in range(bounds.size - 1)]
            records.append(dict(
                orbits=kind, source=name, layout=layout_text, f0=float(params[index, 1]), fdot=float(params[index, 2]),
                error=float(difference.max() / peak), mismatch=float(1.0 - overlap / norm),
                panel_bounds=bounds.tolist(), panel_errors=panel_errors,
                uses_nodes=panels["uses_nodes"][index].tolist(),
                estimate=panels["estimate"][index].tolist(),
                node_width=panels["node_width"][index].tolist()))
        print(f"[accuracy] {kind} {layout_text}: worst error "
              f"{max(r['error'] for r in records if r['layout'] == layout_text and r['orbits'] == kind):.2e}",
              flush=True)
    del keepalive
    return records, round(time.time() - started, 1)


def summary_lines(records):
    lines = [f"{'orbits':<5} {'source':<22} " + " ".join(f"{layout:>10}" for layout in sorted({r['layout'] for r in records},
                                                                                              key=records_order(records)))]
    layouts = sorted({r['layout'] for r in records}, key=records_order(records))
    for kind in sorted({r['orbits'] for r in records}):
        for source in dict.fromkeys(r['source'] for r in records if r['orbits'] == kind):
            values = {r['layout']: r for r in records if r['orbits'] == kind and r['source'] == source}
            cells = []
            for layout in layouts:
                record = values[layout]
                fallback = "*" if min(record["uses_nodes"]) == 0 else " "
                cells.append(f"{record['error']:9.1e}{fallback}")
            lines.append(f"{kind:<5} {source:<22} " + " ".join(cells))
    lines.append("* a panel of the source took the direct response")
    return lines


def records_order(records):
    order = list(dict.fromkeys(r['layout'] for r in records))
    return order.index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orbits", nargs="*", default=["esa"], choices=("esa", "l1"))
    # ? A str: L1Orbits takes the file name as a str only.
    parser.add_argument("--mojito-l1", default=None)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--n-side-bins", type=int, default=16)
    parser.add_argument("--layouts", nargs="*", default=list(DEFAULT_LAYOUTS))
    parser.add_argument("--frequencies", type=float, nargs="*", default=None, metavar="MHZ",
                        help="frequencies of the ladder [mHz] in place of the default ladder")
    parser.add_argument("--extra-skies", type=int, default=0,
                        help="isotropic sky positions per frequency in addition to the two fixed ones")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frequencies = LADDER_FREQUENCIES if args.frequencies is None else tuple(1e-3 * value for value in args.frequencies)
    source_set = sources(frequencies, args.extra_skies)
    all_records, seconds = [], {}
    for kind in args.orbits:
        orbits_pair = load_orbits(kind, args.device, args.mojito_l1)
        records, seconds[kind] = evaluate(kind, orbits_pair, args, args.layouts, source_set)
        all_records.extend(records)
    result = dict(metadata=run_metadata(args.device, args.mojito_l1), days=args.days, n_side_bins=args.n_side_bins,
                  cell_width=CELL_WIDTH, layouts=args.layouts, seconds=seconds, records=all_records)
    (args.output / "accuracy.json").write_text(json.dumps(result, indent=1))
    for line in summary_lines(all_records):
        print(line)


if __name__ == "__main__":
    main()
