"""Forecast evaluation metrics for time series benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ForecastMetrics:
    """Container for computed forecast evaluation metrics."""

    mae: float
    rmse: float
    mase: float
    coverage: float
    dataset_name: str = ""
    model_name: str = ""


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Mean Absolute Error.

    Args:
        actual: Ground truth values.
        predicted: Predicted values.

    Returns:
        Mean absolute error.
    """
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Root Mean Squared Error.

    Args:
        actual: Ground truth values.
        predicted: Predicted values.

    Returns:
        Root mean squared error.
    """
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mase(
    actual: np.ndarray,
    predicted: np.ndarray,
    history: np.ndarray,
    seasonality: int = 1,
) -> float:
    """Compute Mean Absolute Scaled Error.

    Scales MAE by the in-sample naive forecast error. A MASE < 1 indicates
    the model outperforms the naive (seasonal random walk) baseline.

    Args:
        actual: Ground truth values for the forecast horizon.
        predicted: Predicted values.
        history: Historical (in-sample) values used for scaling.
        seasonality: Seasonal period for the naive forecast. Use 1 for
            non-seasonal naive (random walk).

    Returns:
        Mean absolute scaled error.
    """
    naive_errors = np.abs(history[seasonality:] - history[:-seasonality])
    naive_mae = np.mean(naive_errors)
    if naive_mae < 1e-10:
        return float("inf")
    forecast_mae = np.mean(np.abs(actual - predicted))
    return float(forecast_mae / naive_mae)


def coverage_probability(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Compute prediction interval coverage probability.

    Measures the fraction of actual values that fall within the predicted
    interval [lower, upper].

    Args:
        actual: Ground truth values.
        lower: Lower bound of prediction interval.
        upper: Upper bound of prediction interval.

    Returns:
        Coverage probability in [0, 1].
    """
    within = (actual >= lower) & (actual <= upper)
    return float(np.mean(within))


def compute_all_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    history: np.ndarray,
    seasonality: int = 1440,
    dataset_name: str = "",
    model_name: str = "",
) -> ForecastMetrics:
    """Compute all benchmark metrics for a single forecast.

    Args:
        actual: Ground truth values.
        predicted: Point forecast values.
        lower: Lower bound of prediction interval.
        upper: Upper bound of prediction interval.
        history: Historical values for MASE scaling.
        seasonality: Seasonal period (default 1440 = 1 day at 1-min resolution).
        dataset_name: Name of the dataset for labeling.
        model_name: Name of the model for labeling.

    Returns:
        ForecastMetrics with all computed values.
    """
    return ForecastMetrics(
        mae=mae(actual, predicted),
        rmse=rmse(actual, predicted),
        mase=mase(actual, predicted, history, seasonality),
        coverage=coverage_probability(actual, lower, upper),
        dataset_name=dataset_name,
        model_name=model_name,
    )
