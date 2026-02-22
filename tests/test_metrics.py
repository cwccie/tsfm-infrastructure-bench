"""Tests for forecast evaluation metrics."""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.metrics import (
    ForecastMetrics,
    compute_all_metrics,
    coverage_probability,
    mae,
    mase,
    rmse,
)


class TestMAE:
    """Tests for Mean Absolute Error."""

    def test_perfect_forecast(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        assert mae(actual, actual) == 0.0

    def test_known_value(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        predicted = np.array([2.0, 3.0, 4.0])
        assert mae(actual, predicted) == 1.0


class TestRMSE:
    """Tests for Root Mean Squared Error."""

    def test_perfect_forecast(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        assert rmse(actual, actual) == 0.0

    def test_known_value(self) -> None:
        actual = np.array([0.0, 0.0])
        predicted = np.array([3.0, 4.0])
        expected = np.sqrt((9.0 + 16.0) / 2.0)
        assert abs(rmse(actual, predicted) - expected) < 1e-10


class TestMASE:
    """Tests for Mean Absolute Scaled Error."""

    def test_naive_baseline(self) -> None:
        history = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        actual = np.array([6.0, 7.0])
        predicted = np.array([5.0, 6.0])
        result = mase(actual, predicted, history, seasonality=1)
        assert result == 1.0

    def test_better_than_naive(self) -> None:
        history = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        actual = np.array([6.0, 7.0])
        predicted = np.array([5.8, 6.8])
        result = mase(actual, predicted, history, seasonality=1)
        assert result < 1.0

    def test_constant_history_returns_inf(self) -> None:
        history = np.ones(100)
        actual = np.array([1.5, 2.0])
        predicted = np.array([1.0, 1.0])
        result = mase(actual, predicted, history, seasonality=1)
        assert result == float("inf")


class TestCoverage:
    """Tests for prediction interval coverage."""

    def test_full_coverage(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        lower = np.array([0.0, 1.0, 2.0])
        upper = np.array([2.0, 3.0, 4.0])
        assert coverage_probability(actual, lower, upper) == 1.0

    def test_no_coverage(self) -> None:
        actual = np.array([10.0, 20.0])
        lower = np.array([0.0, 0.0])
        upper = np.array([1.0, 1.0])
        assert coverage_probability(actual, lower, upper) == 0.0

    def test_partial_coverage(self) -> None:
        actual = np.array([1.0, 10.0])
        lower = np.array([0.0, 0.0])
        upper = np.array([2.0, 2.0])
        assert coverage_probability(actual, lower, upper) == 0.5


class TestComputeAll:
    """Tests for the combined metrics computation."""

    def test_returns_forecast_metrics(self) -> None:
        actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predicted = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        lower = predicted - 1.0
        upper = predicted + 1.0
        history = np.arange(100, dtype=np.float64)
        result = compute_all_metrics(
            actual, predicted, lower, upper, history,
            dataset_name="test", model_name="mock",
        )
        assert isinstance(result, ForecastMetrics)
        assert result.dataset_name == "test"
        assert result.model_name == "mock"
        assert result.mae > 0
        assert result.rmse > 0
