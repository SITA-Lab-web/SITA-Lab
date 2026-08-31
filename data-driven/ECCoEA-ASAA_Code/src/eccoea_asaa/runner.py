"""Small public interface for running ECCoEA-ASAA experiments."""

from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
import io
import random
import time

import numpy as np

from . import algorithm
from .benchmarks import configure_benchmarks


SUPPLEMENTARY_FUNCTIONS = {
    11: 1,
    12: 4,
    13: 5,
    14: 6,
    15: 8,
    16: 9,
    17: 10,
    18: 11,
    19: 12,
    20: 13,
    21: 14,
    22: 15,
    23: 16,
    24: 20,
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for one paper or smoke-profile experiment."""

    function: int = 1
    dimension: int = 10
    distribution: str = "iid"
    runs: int = 1
    seed: int = 42
    suite: str = "main"
    round_aggregation: str = "latest"
    rotation_mode: str = "fixed"
    output_dir: Path = Path("results")
    profile: str = "paper"
    verbose: bool = True


@dataclass(frozen=True)
class ExperimentResult:
    """Result summary returned by run_experiment."""

    best_fitness: tuple[float, ...]
    elapsed_seconds: float
    result_file: Path
    paper_function: int
    internal_function: int


def _validate(config: ExperimentConfig) -> int:
    if config.distribution not in {"iid", "non-iid"}:
        raise ValueError("distribution must be 'iid' or 'non-iid'")
    if config.suite not in {"main", "supplementary"}:
        raise ValueError("suite must be 'main' or 'supplementary'")
    if config.profile not in {"paper", "smoke"}:
        raise ValueError("profile must be 'paper' or 'smoke'")
    if config.runs < 1:
        raise ValueError("runs must be positive")
    if config.suite == "main":
        if not 1 <= config.function <= 10:
            raise ValueError("main-paper functions are F1-F10")
        if config.dimension not in {10, 20, 30}:
            raise ValueError("main-paper dimensions are 10, 20, and 30")
        return config.function
    if config.function not in SUPPLEMENTARY_FUNCTIONS:
        raise ValueError("supplementary functions are F11-F24")
    if config.dimension not in {10, 20, 30, 50}:
        raise ValueError("supplementary dimensions are 10, 20, 30, and 50")
    return SUPPLEMENTARY_FUNCTIONS[config.function]


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Run one configuration and return its compact result summary."""
    internal_function = _validate(config)
    output_dir = Path(config.output_dir).resolve()

    np.random.seed(config.seed)
    random.seed(config.seed)
    configure_benchmarks(rotation_mode=config.rotation_mode)

    if config.profile == "smoke":
        runtime = dict(
            initial_sample_size=20,
            edge_population_size=20,
            max_evaluations=25,
            cloud_population_size=20,
            cloud_iterations=5,
        )
    else:
        runtime = dict(
            initial_sample_size=None,
            edge_population_size=100,
            max_evaluations=None,
            cloud_population_size=100,
            cloud_iterations=100,
        )

    algorithm.configure_runtime(
        output_dir=output_dir,
        round_aggregation=config.round_aggregation,
        **runtime,
    )
    algorithm.ENSEMBLE_MODE = 1
    algorithm.MODEL_MODE = 1
    algorithm.EA_MODE = 1
    algorithm.NEW_BENCHMARK = 1 if config.suite == "supplementary" else 0

    started = time.perf_counter()
    quiet_buffer = io.StringIO()
    output_context = nullcontext() if config.verbose else redirect_stdout(quiet_buffer)
    try:
        with output_context:
            algorithm.run_internal(
                internal_function,
                mod=config.distribution,
                d=config.dimension,
                r=config.runs,
                edge_count=3,
            )
    finally:
        algorithm.close_edges()
    elapsed = time.perf_counter() - started

    distribution_code = 1 if config.distribution == "iid" else 2
    filename = (
        f"DSHPSO_F{internal_function}_D{config.dimension}_"
        f"types{distribution_code}_{distribution_code}_{distribution_code}_result.txt"
    )
    result_file = output_dir / "cloud_11" / filename
    values = tuple(float(value) for value in result_file.read_text().split())
    if len(values) != config.runs:
        raise RuntimeError(
            f"expected {config.runs} result values, found {len(values)} in {result_file}"
        )
    return ExperimentResult(
        best_fitness=values,
        elapsed_seconds=elapsed,
        result_file=result_file,
        paper_function=config.function,
        internal_function=internal_function,
    )
