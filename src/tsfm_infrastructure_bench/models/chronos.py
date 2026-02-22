"""Mock Chronos-Bolt model implementation.

Chronos-Bolt (Amazon Science) is a T5-based model that tokenizes time series
values. This mock simulates its behavior: fast inference, good on stationary
data, weaker on distribution shifts.
"""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel


class ChronosBoltMock(TSFMModel):
    """Mock implementation of Amazon Chronos-Bolt.

    Simulates Chronos-Bolt behavior:
    - Quantile-based predictions (tokenization artifacts)
    - Slightly conservative point forecasts
    - Narrower intervals than TimesFM but less coverage
    - Good performance on periodic patterns
    """

    def __init__(self, fine_tuned: bool = False) -> None:
        self._fine_tuned = fine_tuned

    @property
    def name(self) -> str:
        """Model name."""
        suffix = " (fine-tuned)" if self._fine_tuned else ""
        return f"Chronos-Bolt{suffix}"

    @property
    def context_length(self) -> int:
        """Context length in timesteps."""
        return 512

    def predict(
        self,
        history: np.ndarray,
        horizon: int,
        seed: int | None = None,
    ) -> ForecastOutput:
        """Generate mock Chronos-Bolt forecast.

        Uses periodic pattern extraction with quantile noise to simulate
        the tokenization-based approach.

        Args:
            history: Historical time series values.
            horizon: Number of timesteps to forecast.
            seed: Random seed for reproducibility.

        Returns:
            ForecastOutput with point forecast and prediction intervals.
        """
        rng = np.random.default_rng(seed)
        ctx = self._truncate_context(history)

        period = min(1440, len(ctx) // 2)
        template = ctx[-period:] if len(ctx) >= period else ctx

        repeats = (horizon // len(template)) + 2
        extended = np.tile(template, repeats)[:horizon]

        bias_correction = 0.95 if self._fine_tuned else 1.0
        std_val = max(np.std(ctx), 1e-6)
        noise = rng.normal(0, std_val * 0.35, horizon)
        point = extended * bias_correction + noise

        interval_scale = 1.0 if not self._fine_tuned else 0.85
        quantile_noise = rng.uniform(0.8, 1.2, horizon)
        half_width = interval_scale * std_val * 0.9 * quantile_noise
        lower = point - half_width
        upper = point + half_width

        return self._build_output(point, lower, upper, horizon)
