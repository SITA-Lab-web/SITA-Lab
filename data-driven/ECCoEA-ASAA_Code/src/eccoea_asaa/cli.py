"""Command-line entry point for ECCoEA-ASAA."""

import argparse
import json
from pathlib import Path

from .runner import ExperimentConfig, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an ECCoEA-ASAA experiment")
    parser.add_argument("--function", type=int, default=1, help="paper function number")
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--distribution", choices=("iid", "non-iid"), default="iid")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=("main", "supplementary"), default="main")
    parser.add_argument("--aggregation", choices=("median", "latest"), default="latest")
    parser.add_argument("--rotation", choices=("fixed", "legacy"), default="fixed")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--smoke", action="store_true", help="use a short validation profile")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        function=args.function,
        dimension=args.dimension,
        distribution=args.distribution,
        runs=args.runs,
        seed=args.seed,
        suite=args.suite,
        round_aggregation=args.aggregation,
        rotation_mode=args.rotation,
        output_dir=args.output,
        profile="smoke" if args.smoke else "paper",
        verbose=not args.quiet,
    )
    result = run_experiment(config)
    print(
        json.dumps(
            {
                "function": result.paper_function,
                "best_fitness": result.best_fitness,
                "elapsed_seconds": round(result.elapsed_seconds, 3),
                "result_file": str(result.result_file),
            },
            indent=2,
        )
    )
    return 0
