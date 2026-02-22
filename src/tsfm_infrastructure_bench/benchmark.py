"""Benchmark harness for running all models on all datasets."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from tsfm_infrastructure_bench.datasets import InfrastructureDataset, create_all_datasets
from tsfm_infrastructure_bench.metrics import ForecastMetrics, compute_all_metrics
from tsfm_infrastructure_bench.models import ALL_MODELS
from tsfm_infrastructure_bench.models.base import TSFMModel


@dataclass
class BenchmarkResult:
    """Result from a single model-dataset evaluation."""

    model_name: str
    dataset_name: str
    metric_type: str
    mode: str
    metrics: ForecastMetrics
    elapsed_seconds: float


@dataclass
class BenchmarkSuite:
    """Complete benchmark suite results."""

    results: list[BenchmarkResult] = field(default_factory=list)
    timestamp: str = ""
    seed: int = 42

    def to_dict(self) -> dict:
        """Serialize results to a dictionary.

        Returns:
            Dictionary representation of the benchmark suite.
        """
        return {
            "timestamp": self.timestamp,
            "seed": self.seed,
            "n_results": len(self.results),
            "results": [
                {
                    "model_name": r.model_name,
                    "dataset_name": r.dataset_name,
                    "metric_type": r.metric_type,
                    "mode": r.mode,
                    "mae": round(r.metrics.mae, 4),
                    "rmse": round(r.metrics.rmse, 4),
                    "mase": round(r.metrics.mase, 4),
                    "coverage": round(r.metrics.coverage, 4),
                    "elapsed_seconds": round(r.elapsed_seconds, 4),
                }
                for r in self.results
            ],
        }

    def save(self, path: Path) -> None:
        """Save results to a JSON file.

        Args:
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> BenchmarkSuite:
        """Load results from a JSON file.

        Args:
            path: Input file path.

        Returns:
            BenchmarkSuite instance.
        """
        with open(path) as f:
            data = json.load(f)
        suite = cls(timestamp=data["timestamp"], seed=data["seed"])
        for r in data["results"]:
            metrics = ForecastMetrics(
                mae=r["mae"],
                rmse=r["rmse"],
                mase=r["mase"],
                coverage=r["coverage"],
                dataset_name=r["dataset_name"],
                model_name=r["model_name"],
            )
            suite.results.append(
                BenchmarkResult(
                    model_name=r["model_name"],
                    dataset_name=r["dataset_name"],
                    metric_type=r["metric_type"],
                    mode=r["mode"],
                    metrics=metrics,
                    elapsed_seconds=r["elapsed_seconds"],
                )
            )
        return suite


def evaluate_model(
    model: TSFMModel,
    dataset: InfrastructureDataset,
    mode: str = "zero-shot",
    seed: int | None = None,
) -> BenchmarkResult:
    """Evaluate a single model on a single dataset.

    Args:
        model: TSFM model instance.
        dataset: Infrastructure dataset to evaluate on.
        mode: Evaluation mode ("zero-shot" or "fine-tuned").
        seed: Random seed for reproducibility.

    Returns:
        BenchmarkResult with metrics and timing.
    """
    start = time.monotonic()
    forecast = model.predict(dataset.history, dataset.horizon, seed=seed)
    elapsed = time.monotonic() - start

    metrics = compute_all_metrics(
        actual=dataset.forecast_target,
        predicted=forecast.point_forecast,
        lower=forecast.lower_bound,
        upper=forecast.upper_bound,
        history=dataset.history,
        dataset_name=dataset.name,
        model_name=model.name,
    )

    return BenchmarkResult(
        model_name=model.name,
        dataset_name=dataset.name,
        metric_type=dataset.metric_type.value,
        mode=mode,
        metrics=metrics,
        elapsed_seconds=elapsed,
    )


def run_benchmark(
    seed: int = 42,
    include_fine_tuned: bool = True,
) -> BenchmarkSuite:
    """Run the complete benchmark suite.

    Evaluates all models on all datasets in both zero-shot and optionally
    fine-tuned modes.

    Args:
        seed: Random seed for reproducibility.
        include_fine_tuned: Whether to include simulated fine-tuned evaluation.

    Returns:
        BenchmarkSuite with all results.
    """
    datasets = create_all_datasets(seed=seed, include_anomalies=True)

    suite = BenchmarkSuite(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        seed=seed,
    )

    for model_cls in ALL_MODELS:
        model_zs = model_cls(fine_tuned=False)
        for i, ds in enumerate(datasets):
            result = evaluate_model(
                model_zs, ds, mode="zero-shot", seed=seed + i
            )
            suite.results.append(result)

        if include_fine_tuned:
            model_ft = model_cls(fine_tuned=True)
            for i, ds in enumerate(datasets):
                result = evaluate_model(
                    model_ft, ds, mode="fine-tuned", seed=seed + i
                )
                suite.results.append(result)

    return suite
