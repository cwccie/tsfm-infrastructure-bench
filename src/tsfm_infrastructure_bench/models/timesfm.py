"""Mock TimesFM model implementation.

TimesFM (Google Research) is a decoder-only patched time series model.
This mock simulates its characteristic behavior: reasonable point forecasts
with slightly underconfident prediction intervals on non-stationary data.
"""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel


class TimesFMMock(TSFMModel):
    """Mock implementation of Google TimesFM.

    Simulates TimesFM behavior:
    - Uses last-value extrapolation with trend detection
    - Adds Gaussian noise scaled to historical variance
    - Prediction intervals widen linearly with horizon
    - Struggles with level shifts (documented weakness)
    """

    def __init__(self, fine_tuned: bool = False) -> None:
        self._fine_tuned = fine_tuned

    @property
    def name(self) -> str:
        """Model name."""
        suffix = " (fine-tuned)" if self._fine_tuned else ""
        return f"TimesFM{suffix}"

    @property
    def context_length(self) -> int:
        """Context length in timesteps (512 patches at 1-min resolution)."""
        return 512

    def predict(
        self,
        history: np.ndarray,
        horizon: int,
        seed: int | None = None,
    ) -> ForecastOutput:
        """Generate mock TimesFM forecast.

        Uses linear extrapolation from the tail of the context window with
        noise proportional to historical standard deviation.

        Args:
            history: Historical time series values.
            horizon: Number of timesteps to forecast.
            seed: Random seed for reproducibility.

        Returns:
            ForecastOutput with point forecast and prediction intervals.
        """
        rng = np.random.default_rng(seed)
        ctx = self._truncate_context(history)

        tail = ctx[-min(64, len(ctx)) :]
        mean_val = np.mean(tail)
        std_val = max(np.std(tail), 1e-6)

        slope = 0.0
        if len(tail) > 1:
            x = np.arange(len(tail))
            slope = float(np.polyfit(x, tail, 1)[0])

        bias_factor = 0.85 if self._fine_tuned else 1.0
        t = np.arange(1, horizon + 1)
        trend = mean_val + slope * t * bias_factor
        noise = rng.normal(0, std_val * 0.4, horizon)
        point = trend + noise

        width_growth = np.sqrt(t / horizon)
        interval_scale = 1.3 if not self._fine_tuned else 1.1
        half_width = interval_scale * std_val * width_growth
        lower = point - half_width
        upper = point + half_width

        return self._build_output(point, lower, upper, horizon)
