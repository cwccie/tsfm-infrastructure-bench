"""Mock Moirai model implementation.

Moirai (Salesforce Research) is a universal forecaster that handles any-variate
time series. This mock simulates its well-calibrated prediction intervals and
strong multi-scale pattern capture.
"""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel


class MoiraiMock(TSFMModel):
    """Mock implementation of Salesforce Moirai.

    Simulates Moirai behavior:
    - Best-calibrated prediction intervals among all models
    - Strong multi-scale pattern capture from large context
    - Slightly higher point forecast error than TOTO
    - Robust to distribution shifts
    """

    def __init__(self, fine_tuned: bool = False) -> None:
        self._fine_tuned = fine_tuned

    @property
    def name(self) -> str:
        """Model name."""
        suffix = " (fine-tuned)" if self._fine_tuned else ""
        return f"Moirai{suffix}"

    @property
    def context_length(self) -> int:
        """Context length in timesteps (5000 for Moirai-Large)."""
        return 5000

    def predict(
        self,
        history: np.ndarray,
        horizon: int,
        seed: int | None = None,
    ) -> ForecastOutput:
        """Generate mock Moirai forecast.

        Combines multi-scale pattern detection with well-calibrated
        conformal prediction intervals.

        Args:
            history: Historical time series values.
            horizon: Number of timesteps to forecast.
            seed: Random seed for reproducibility.

        Returns:
            ForecastOutput with point forecast and prediction intervals.
        """
        rng = np.random.default_rng(seed)
        ctx = self._truncate_context(history)
        std_val = max(np.std(ctx), 1e-6)

        daily_period = min(1440, len(ctx) // 2)
        daily_template = ctx[-daily_period:] if len(ctx) >= daily_period else ctx

        # Compute weekly mean by averaging complete daily segments
        n_complete_days = len(ctx) // daily_period
        if n_complete_days >= 2:
            usable = n_complete_days * daily_period
            weekly_mean = np.mean(
                ctx[-usable:].reshape(n_complete_days, daily_period), axis=0
            )
        else:
            weekly_mean = None

        repeats = (horizon // len(daily_template)) + 2
        daily_forecast = np.tile(daily_template, repeats)[:horizon]

        if weekly_mean is not None:
            weekly_repeats = (horizon // len(weekly_mean)) + 2
            weekly_forecast = np.tile(weekly_mean, weekly_repeats)[:horizon]
            point = 0.6 * daily_forecast + 0.4 * weekly_forecast
        else:
            point = daily_forecast

        bias_factor = 0.92 if self._fine_tuned else 1.0
        noise = rng.normal(0, std_val * 0.3 * bias_factor, horizon)
        point = point + noise

        z_score = 1.645
        calibration = 1.02 if not self._fine_tuned else 0.98
        half_width = z_score * std_val * calibration * np.ones(horizon)
        t = np.arange(1, horizon + 1)
        half_width *= 1.0 + 0.1 * np.sqrt(t / horizon)

        lower = point - half_width
        upper = point + half_width

        return self._build_output(point, lower, upper, horizon)
