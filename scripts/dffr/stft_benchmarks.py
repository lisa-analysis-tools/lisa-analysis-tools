"""Wall-time benchmarks of the eight STFT GB methods of ``gbgpu.gbcomps.STFTGBComputations``.

Times ``get_ll_stft``, ``get_swap_ll_stft``, ``get_fstat_ll_stft``, ``get_fstat_terms_stft`` (DFFR
only), ``fill_global_stft``, ``get_ll_grad_stft``, ``get_swap_ll_grad_stft`` and
``information_matrix`` against batch size on a production fixture of ``stft_fixtures.py``;
``information_matrix`` on all nine parameters, and as ``information_matrix_test_inds`` on the
eight that the GB proposal of the global fit asks for.
Each point is one warm-up call followed by ``--repeats`` timed calls; on the GPU the device is
synchronised before each clock reading. The times include the Python work of each method, which
the global fit pays as well. ``--response`` selects the response. ``--dffr-rows`` times the DFFR
swap, F-statistic and swap gradient at 16 or 32 rows per pass, and ``--dffr-fisher-rows`` the DFFR
Fisher matrix at 4 or 8, in place of the comp's constants; ``--dffr-first-order-delays 0|1``
times DFFR with the light travel times held constant across a segment or carried to first order,
in place of the fixture's setting (first order, the value of the validation).

Usage:
    python stft_benchmarks.py --device cpu --mojito-l1 FILE.h5 --output OUT.json
    python stft_benchmarks.py --device gpu --mojito-l1 FILE.h5 --num-segments 365 \\
        --batch-sizes 1 10 100 1000 10000 --output OUT.json

Results and the commands of each run are recorded in ``docs/response/dffr/results.md``.
"""

import argparse
import json
import sys
import time

import numpy as np

import stft_fixtures as fixtures
from stft_golden_outputs import swap_partners

METHODS = (
    "get_ll_stft",
    "get_swap_ll_stft",
    "get_fstat_ll_stft",
    "get_fstat_terms_stft",
    "fill_global_stft",
    "get_ll_grad_stft",
    "get_swap_ll_grad_stft",
    "information_matrix",
    "information_matrix_test_inds",
)
#: Methods the DFFR response alone provides.
DFFR_ONLY_METHODS = ("get_fstat_terms_stft",)
#: The parameters the GB proposal of the global fit samples (``test_inds`` of its transform):
#: every parameter but fddot, which is filled.
TEST_INDS = [0, 1, 2, 4, 5, 6, 7, 8]


def method_calls(fixture, batch_size):
    """One argument-free call per method on the first ``batch_size`` sources of the fixture."""
    comp = fixture.comp
    xp = comp.xp
    params = fixture.params[:batch_size]
    cells = xp.asarray(fixture.cells[:batch_size])
    starts = fixture.window_starts
    params_partner = params[swap_partners(fixture.cells[:batch_size])]
    templates = xp.zeros((fixture.num_templates,) + fixture.template_shape, dtype=xp.complex128)
    likelihood_indices = dict(data_index=cells, noise_index=cells, start_freq_inds=starts)
    return {
        "get_ll_stft": lambda: comp.get_ll_stft(params, **likelihood_indices),
        "get_swap_ll_stft": lambda: comp.get_swap_ll_stft(
            params, params_partner, **likelihood_indices
        ),
        "get_fstat_ll_stft": lambda: comp.get_fstat_ll_stft(params, **likelihood_indices),
        "get_fstat_terms_stft": lambda: comp.get_fstat_terms_stft(params, **likelihood_indices),
        "fill_global_stft": lambda: comp.fill_global_stft(
            params, templates, data_index=cells, start_freq_inds=starts
        ),
        "get_ll_grad_stft": lambda: comp.get_ll_grad_stft(params, **likelihood_indices),
        "get_swap_ll_grad_stft": lambda: comp.get_swap_ll_grad_stft(
            params, params_partner, **likelihood_indices
        ),
        "information_matrix": lambda: comp.information_matrix(
            params, noise_index=cells, start_freq_inds=starts
        ),
        "information_matrix_test_inds": lambda: comp.information_matrix(
            params, inds=TEST_INDS, noise_index=cells, start_freq_inds=starts
        ),
    }


def time_call(call, backend, repeats):
    call()
    fixtures.synchronize(backend)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        fixtures.synchronize(backend)
        times.append(time.perf_counter() - start)
    return times


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--device",
        "--backend",
        dest="backend",
        choices=["cpu", "gpu"],
        default="cpu",
        help="cpu or gpu (--backend is the older name)",
    )
    parser.add_argument("--mojito-l1", default=None, help="Mojito L1 .h5 file (l1 fixtures)")
    parser.add_argument(
        "--config", choices=list(fixtures.PRODUCTION_CONFIGS), default="l1_tdi2_envelope"
    )
    parser.add_argument("--num-segments", type=int, default=32)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--without-swap",
        action="store_true",
        help="leave out get_swap_ll_stft and get_swap_ll_grad_stft, 70 % of a CPU run",
    )
    parser.add_argument("--response", choices=fixtures.RESPONSES, default=fixtures.RESPONSES[0])
    parser.add_argument(
        "--dffr-rows",
        type=int,
        choices=(16, 32),
        default=None,
        help="rows per pass of the DFFR swap, F-statistic and swap gradient in place of the comp's "
        "constant, for an A/B of the two instantiations (--response dffr only)",
    )
    parser.add_argument(
        "--dffr-fisher-rows",
        type=int,
        choices=(4, 8),
        default=None,
        help="rows per pass of the DFFR Fisher matrix in place of the comp's constant, for an A/B "
        "of the two instantiations (--response dffr only)",
    )
    parser.add_argument(
        "--dffr-first-order-delays",
        type=int,
        choices=(0, 1),
        default=None,
        help="first_order_delays of the DFFR comp in place of the fixture's setting, for an A/B of "
        "the two (--response dffr only)",
    )
    parser.add_argument(
        "--window",
        choices=("symmetric", "periodic"),
        default="symmetric",
        help="Tukey window of the templates: the data's symmetric one, or the periodic one",
    )
    parser.add_argument(
        "--time-nodes",
        default=None,
        metavar="DEGREExDAYS",
        help="time-node layout of the DFFR comp, for example 8x96 (degree 8, panels of at most 96 days): "
        "get_ll_stft, get_fstat_terms_stft, fill_global_stft and the analytic information_matrix take the "
        "time nodes (--response dffr only)",
    )
    parser.add_argument(
        "--n-side-bins",
        type=int,
        default=None,
        help="side bins of the comp in place of the fixture's (production of the GB block: 16)",
    )
    parser.add_argument("--output", required=True, metavar="OUT_JSON")
    args = parser.parse_args(argv)
    if args.without_swap:
        args.methods = [method for method in args.methods if "swap" not in method]
    if args.response != "dffr":
        args.methods = [method for method in args.methods if method not in DFFR_ONLY_METHODS]
    for option in ("dffr_rows", "dffr_fisher_rows", "dffr_first_order_delays", "time_nodes"):
        if getattr(args, option) is not None and args.response != "dffr":
            parser.error(f"--{option.replace('_', '-')} needs --response dffr")

    fixture = fixtures.build_production_fixture(
        args.config,
        args.backend,
        mojito_l1=args.mojito_l1,
        num_segments=args.num_segments,
        num_sources=max(args.batch_sizes),
        response=args.response,
        use_sym_window=args.window == "symmetric",
    )
    # * An instance attribute shadows the class constant for this comp only.
    if args.dffr_rows is not None:
        fixture.comp._DFFR_ROWS_PER_PASS = args.dffr_rows
    if args.dffr_fisher_rows is not None:
        fixture.comp._DFFR_FISHER_ROWS_PER_PASS = args.dffr_fisher_rows
    if args.dffr_first_order_delays is not None:
        fixture.comp.first_order_delays = bool(args.dffr_first_order_delays)
    if args.n_side_bins is not None:
        fixture.comp.n_side_bins = args.n_side_bins
    if args.time_nodes is not None:
        degree, days = args.time_nodes.split("x")
        fixture.comp.time_node_degree, fixture.comp.time_node_panel_days = (
            fixture.comp._check_time_node_settings(int(degree), float(days)))
    results = []
    for batch_size in args.batch_sizes:
        calls = method_calls(fixture, batch_size)
        for method in args.methods:
            times = time_call(calls[method], args.backend, args.repeats)
            median = float(np.median(times))
            results.append(
                dict(
                    method=method,
                    batch_size=batch_size,
                    times_s=times,
                    median_s=median,
                    min_s=float(np.min(times)),
                    median_per_source_s=median / batch_size,
                )
            )
            print(
                f"[bench] {method:22s} batch {batch_size:6d}: median {median * 1e3:10.3f} ms, "
                f"min {min(times) * 1e3:10.3f} ms",
                flush=True,
            )

    record = dict(
        metadata=fixtures.run_metadata(args.backend, args.mojito_l1),
        config=args.config,
        response=args.response,
        window=args.window,
        dffr_rows=args.dffr_rows,
        dffr_fisher_rows=args.dffr_fisher_rows,
        dffr_first_order_delays=args.dffr_first_order_delays,
        time_nodes=args.time_nodes,
        n_side_bins=fixture.comp.n_side_bins,
        fixture=fixture.description,
        repeats=args.repeats,
        results=results,
    )
    with open(args.output, "w") as output:
        json.dump(record, output, indent=1)
    print(f"[bench] wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
