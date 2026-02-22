"""Abstract base class for Time Series Foundation Model interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ForecastOutput:
    """Container for model forecast results."""

    point_forecast: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    model_name: str
    context_length: int
    horizon: int

    @property
    def interval_width(self) -> np.ndarray:
        """Width of the prediction interval at each timestep."""
        return self.upper_bound - self.lower_bound


class TSFMModel(ABC):
    """Abstract base class for Time Series Foundation Models.

    All model implementations must provide a name, context_length, and
    implement the predict method. Mock implementations simulate model
    behavior without requiring actual model weights.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name."""

    @property
    @abstractmethod
    def context_length(self) -> int:
        """Maximum context length in timesteps."""

    @abstractmethod
    def predict(
        self,
        history: np.ndarray,
        horizon: int,
        seed: int | None = None,
    ) -> ForecastOutput:
        """Generate a forecast from historical data.

        Args:
            history: Historical time series values.
            horizon: Number of timesteps to forecast.
            seed: Random seed for reproducibility.

        Returns:
            ForecastOutput containing point forecast and prediction intervals.
        """

    def _truncate_context(self, history: np.ndarray) -> np.ndarray:
        """Truncate history to the model's context length.

        Args:
            history: Full historical time series.

        Returns:
            Truncated history array.
        """
        if len(history) > self.context_length:
            return history[-self.context_length :]
        return history

    def _build_output(
        self,
        point_forecast: np.ndarray,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        horizon: int,
    ) -> ForecastOutput:
        """Build a ForecastOutput from arrays.

        Args:
            point_forecast: Point forecast values.
            lower_bound: Lower prediction interval bound.
            upper_bound: Upper prediction interval bound.
            horizon: Forecast horizon length.

        Returns:
            ForecastOutput instance.
        """
        return ForecastOutput(
            point_forecast=point_forecast,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            model_name=self.name,
            context_length=self.context_length,
            horizon=horizon,
        )
