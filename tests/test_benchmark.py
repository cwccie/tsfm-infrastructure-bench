"""Tests for the benchmark harness."""

from __future__ import annotations

import tempfile
from pathlib import Path

from tsfm_infrastructure_bench.benchmark import (
    BenchmarkResult,
    BenchmarkSuite,
    evaluate_model,
    run_benchmark,
)
from tsfm_infrastructure_bench.datasets import MetricType, create_dataset
from tsfm_infrastructure_bench.models.timesfm import TimesFMMock


class TestEvaluateModel:
    """Tests for single model evaluation."""

    def test_evaluate_returns_result(self) -> None:
        model = TimesFMMock()
        ds = create_dataset(MetricType.CPU, seed=42)
        result = evaluate_model(model, ds, seed=42)
        assert isinstance(result, BenchmarkResult)
        assert result.model_name == "TimesFM"
        assert result.mode == "zero-shot"
        assert result.elapsed_seconds >= 0

    def test_evaluate_metrics_finite(self) -> None:
        model = TimesFMMock()
        ds = create_dataset(MetricType.NETWORK, seed=42)
        result = evaluate_model(model, ds, seed=42)
        assert result.metrics.mae >= 0
        assert result.metrics.rmse >= 0
        assert result.metrics.coverage >= 0
        assert result.metrics.coverage <= 1.0


class TestBenchmarkSuite:
    """Tests for the benchmark suite."""

    def test_run_benchmark_zero_shot_only(self) -> None:
        suite = run_benchmark(seed=42, include_fine_tuned=False)
        assert len(suite.results) == 20  # 4 models x 5 datasets
        modes = {r.mode for r in suite.results}
        assert modes == {"zero-shot"}

    def test_run_benchmark_with_fine_tuned(self) -> None:
        suite = run_benchmark(seed=42, include_fine_tuned=True)
        assert len(suite.results) == 40  # 4 models x 5 datasets x 2 modes
        modes = {r.mode for r in suite.results}
        assert modes == {"zero-shot", "fine-tuned"}

    def test_save_and_load_roundtrip(self) -> None:
        suite = run_benchmark(seed=42, include_fine_tuned=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            suite.save(path)
            loaded = BenchmarkSuite.load(path)
            assert len(loaded.results) == len(suite.results)
            assert loaded.seed == suite.seed

    def test_to_dict(self) -> None:
        suite = run_benchmark(seed=42, include_fine_tuned=False)
        d = suite.to_dict()
        assert "results" in d
        assert d["n_results"] == len(suite.results)
        assert d["seed"] == 42
