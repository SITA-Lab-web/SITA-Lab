"""Minimal startup validation for the released source."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eccoea_asaa import ExperimentConfig, run_experiment  # noqa: E402


result = run_experiment(
    ExperimentConfig(
        function=1,
        dimension=10,
        distribution="iid",
        output_dir=ROOT / "results" / "smoke",
        profile="smoke",
        verbose=False,
    )
)
print(f"best_fitness={result.best_fitness[0]:.12g}")
print(f"result_file={result.result_file}")
