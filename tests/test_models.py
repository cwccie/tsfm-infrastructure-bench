"""Tests for mock TSFM model implementations."""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.models import ALL_MODELS
from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel
from tsfm_infrastructure_bench.models.timesfm import TimesFMMock
from tsfm_infrastructure_bench.models.toto import TOTOMock


class TestModelInterface:
    """Tests for the abstract model interface."""

    def test_all_models_registered(self) -> None:
        assert len(ALL_MODELS) == 4

    def test_all_models_are_tsfm(self) -> None:
        for model_cls in ALL_MODELS:
            model = model_cls()
            assert isinstance(model, TSFMModel)

    def test_all_models_have_names(self) -> None:
        for model_cls in ALL_MODELS:
            model = model_cls()
            assert isinstance(model.name, str)
            assert len(model.name) > 0

    def test_all_models_have_context_length(self) -> None:
        for model_cls in ALL_MODELS:
            model = model_cls()
            assert isinstance(model.context_length, int)
            assert model.context_length > 0


class TestModelPredictions:
    """Tests for model prediction outputs."""

    def _make_history(self, n: int = 2000, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        return 50.0 + 20.0 * np.sin(2 * np.pi * t / 1440) + rng.normal(0, 3, n)

    def test_forecast_output_shape(self) -> None:
        history = self._make_history()
        horizon = 100
        for model_cls in ALL_MODELS:
            model = model_cls()
            output = model.predict(history, horizon, seed=42)
            assert isinstance(output, ForecastOutput)
            assert output.point_forecast.shape == (horizon,)
            assert output.lower_bound.shape == (horizon,)
            assert output.upper_bound.shape == (horizon,)

    def test_prediction_intervals_ordered(self) -> None:
        history = self._make_history()
        for model_cls in ALL_MODELS:
            model = model_cls()
            output = model.predict(history, 100, seed=42)
            assert np.all(output.lower_bound <= output.upper_bound)

    def test_reproducibility(self) -> None:
        history = self._make_history()
        for model_cls in ALL_MODELS:
            model = model_cls()
            a = model.predict(history, 100, seed=99)
            b = model.predict(history, 100, seed=99)
            np.testing.assert_array_equal(a.point_forecast, b.point_forecast)

    def test_fine_tuned_flag(self) -> None:
        for model_cls in ALL_MODELS:
            zs = model_cls(fine_tuned=False)
            ft = model_cls(fine_tuned=True)
            assert "(fine-tuned)" not in zs.name
            assert "(fine-tuned)" in ft.name

    def test_interval_width_property(self) -> None:
        history = self._make_history()
        model = TOTOMock()
        output = model.predict(history, 50, seed=42)
        expected = output.upper_bound - output.lower_bound
        np.testing.assert_array_equal(output.interval_width, expected)

    def test_context_truncation(self) -> None:
        long_history = self._make_history(n=10000)
        model = TimesFMMock()
        output = model.predict(long_history, 100, seed=42)
        assert output.context_length == 512
        assert output.horizon == 100
