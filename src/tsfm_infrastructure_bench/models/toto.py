"""Mock TOTO model implementation.

TOTO (Databricks) is a multi-task transformer for time series with a large
context window. This mock simulates its strong zero-shot performance from
leveraging longer context.
"""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel


class TOTOMock(TSFMModel):
    """Mock implementation of Databricks TOTO.

    Simulates TOTO behavior:
    - Best zero-shot point forecast accuracy
    - Large context window (4096) captures long-range patterns
    - Moderate prediction interval calibration
    - Strong on trend and level-shift detection
    """

    def __init__(self, fine_tuned: bool = False) -> None:
        self._fine_tuned = fine_tuned

    @property
    def name(self) -> str:
        """Model name."""
        suffix = " (fine-tuned)" if self._fine_tuned else ""
        return f"TOTO{suffix}"

    @property
    def context_length(self) -> int:
        """Context length in timesteps."""
        return 4096

    def predict(
        self,
        history: np.ndarray,
        horizon: int,
        seed: int | None = None,
    ) -> ForecastOutput:
        """Generate mock TOTO forecast.

        Combines trend detection, periodic pattern extraction, and
        level-shift awareness for strong zero-shot performance.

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

        tail_len = min(256, len(ctx))
        tail = ctx[-tail_len:]
        x = np.arange(tail_len)
        coeffs = np.polyfit(x, tail, 1)
        slope, intercept = coeffs[0], coeffs[1]

        period = min(1440, len(ctx) // 2)
        if len(ctx) >= period:
            residual = ctx[-period:] - (slope * np.arange(len(ctx) - period, len(ctx)) + intercept)
        else:
            residual = np.zeros(period)

        repeats = (horizon // len(residual)) + 2
        periodic = np.tile(residual, repeats)[:horizon]

        t_start = len(ctx)
        t = np.arange(t_start, t_start + horizon)
        trend = slope * t + intercept

        bias_factor = 0.88 if self._fine_tuned else 1.0
        noise = rng.normal(0, std_val * 0.25 * bias_factor, horizon)
        point = trend + periodic + noise

        interval_scale = 1.1 if not self._fine_tuned else 0.95
        t_norm = np.arange(1, horizon + 1) / horizon
        half_width = interval_scale * std_val * (0.8 + 0.4 * np.sqrt(t_norm))
        lower = point - half_width
        upper = point + half_width

        return self._build_output(point, lower, upper, horizon)
