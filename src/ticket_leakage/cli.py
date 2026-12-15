"""Command-line entry point for the Day 08 experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_ROWS, DEFAULT_SEED, MIN_EXPERIMENT_ROWS
from .data import generate_tickets, load_dataset
from .experiment import run_experiment
from .preparation import prepare_modeling_data
from .report import save_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ticket-leakage",
        description=(
            "Audit ticket data, build a leakage-safe split and baseline, prove "
            "leakage risks and write decision artifacts."
        ),
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help=(
            "number of source tickets to generate (default: %(default)s; "
            "minimum: {})".format(MIN_EXPERIMENT_ROWS)
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="random seed for data, split and model (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="optional CSV export to use instead of the synthetic generator",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("artifacts"),
        help="directory for CSV/JSON/Markdown artifacts (default: artifacts)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress the console report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dataset is None and args.rows < MIN_EXPERIMENT_ROWS:
        parser.error(
            "--rows must be at least {} so every category can appear in every "
            "split".format(MIN_EXPERIMENT_ROWS)
        )
    if not isinstance(args.seed, int):
        parser.error("--seed must be an integer")

    if args.dataset is not None:
        frame = load_dataset(args.dataset)
        if len(frame) < MIN_EXPERIMENT_ROWS:
            parser.error(
                "the dataset must have at least {} rows".format(
                    MIN_EXPERIMENT_ROWS
                )
            )
        try:
            result = run_experiment(
                frame=frame,
                seed=args.seed,
                source_dataset=str(args.dataset),
            )
        except ValueError as error:
            parser.error(str(error))
    else:
        frame = generate_tickets(n_rows=args.rows, seed=args.seed)
        try:
            result = run_experiment(
                frame=frame,
                seed=args.seed,
                source_rows=args.rows,
            )
        except ValueError as error:
            parser.error(str(error))
    modeling_frame, _ = prepare_modeling_data(frame)
    paths = save_experiment(
        result,
        out_dir=args.outdir,
        raw_frame=frame,
        modeling_frame=modeling_frame,
    )

    if not args.quiet:
        data = result.to_dict()
        metrics = data["metrics"]
        leakage = data["leakage_assessment"]
        split = data["split"]
        selected = metrics["selected_test"]
        acceptance = data["acceptance"]
        passed = sum(
            int(acceptance[key])
            for key in (
                "target_and_metric_aligned",
                "split_strategy_justified",
                "preprocessing_fitted_only_on_training_data",
                "leakage_risks_documented",
                "baseline_reproducible",
            )
        )
        print("Day 08 - Ticket category prediction with leakage prevention")
        print(
            "Dataset: {raw} raw rows -> {modeling} modeling rows | seed {seed}".format(
                raw=len(frame),
                modeling=data["preparation"]["rows_out"],
                seed=args.seed,
            )
        )
        print(
            "Split: {strategy} | train/val/test = {train}/{val}/{test}".format(
                strategy=split["strategy"],
                train=split["sizes"]["train"],
                val=split["sizes"]["val"],
                test=split["sizes"]["test"],
            )
        )
        print(
            "Validation macro F1: dummy {dummy:.3f} | logistic {logistic:.3f} "
            "-> selected {selected}".format(
                dummy=metrics["candidates"]["most_frequent_dummy"]["validation"][
                    "macro_f1"
                ],
                logistic=metrics["candidates"]["logistic_regression"][
                    "validation"
                ]["macro_f1"],
                selected=metrics["selected_model"],
            )
        )
        print(
            "Test macro F1: {macro:.3f} | accuracy: {accuracy:.3f} | weighted F1: "
            "{weighted:.3f}".format(
                macro=selected["macro_f1"],
                accuracy=selected["accuracy"],
                weighted=selected["weighted_f1"],
            )
        )
        print(
            "Leakage check: clean {clean:.3f} vs leaky {leaky:.3f} "
            "(inflation {inflation:+.3f}) -> {verdict}".format(
                clean=leakage["clean_test_macro_f1"],
                leaky=leakage["leaky_test_macro_f1"],
                inflation=leakage["macro_f1_inflation"],
                verdict=leakage["verdict"],
            )
        )
        print(
            "Time holdout macro F1: {:.3f}".format(
                data["time_holdout"]["metrics"]["macro_f1"]
            )
        )
        print("Acceptance criteria: {}/5 passed".format(passed))
        print("Artifacts written to: {}".format(paths["metrics"].parent))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
