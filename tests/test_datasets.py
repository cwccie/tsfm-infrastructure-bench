"""Tests for synthetic infrastructure dataset generators."""

from __future__ import annotations

import numpy as np

from tsfm_infrastructure_bench.datasets import (
    AnomalyType,
    InfrastructureDataset,
    MetricType,
    create_all_datasets,
    create_dataset,
    generate_cpu,
    generate_error_rate,
    generate_latency,
    generate_memory,
    generate_network,
    inject_anomaly,
)


class TestGenerators:
    """Tests for individual metric generators."""

    def test_cpu_shape(self) -> None:
        series = generate_cpu(n_days=7, resolution_minutes=1, seed=42)
        assert series.shape == (7 * 1440,)

    def test_cpu_range(self) -> None:
        series = generate_cpu(n_days=7, seed=42)
        assert np.all(series >= 0.0)
        assert np.all(series <= 100.0)

    def test_cpu_reproducibility(self) -> None:
        a = generate_cpu(seed=123)
        b = generate_cpu(seed=123)
        np.testing.assert_array_equal(a, b)

    def test_memory_shape(self) -> None:
        series = generate_memory(n_days=3, seed=42)
        assert series.shape == (3 * 1440,)

    def test_memory_has_trend(self) -> None:
        series = generate_memory(n_days=7, leak_rate=0.005, noise_std=0.1, seed=42)
        first_quarter = np.mean(series[: len(series) // 4])
        last_quarter = np.mean(series[3 * len(series) // 4 :])
        assert last_quarter > first_quarter

    def test_network_non_negative(self) -> None:
        series = generate_network(n_days=7, seed=42)
        assert np.all(series >= 0.0)

    def test_latency_positive(self) -> None:
        series = generate_latency(n_days=7, seed=42)
        assert np.all(series >= 1.0)

    def test_error_rate_shape(self) -> None:
        series = generate_error_rate(n_days=2, seed=42)
        assert series.shape == (2 * 1440,)


class TestAnomalyInjection:
    """Tests for anomaly injection."""

    def _make_realistic_series(self, n: int = 5000, seed: int = 42) -> np.ndarray:
        """Create a series with non-zero standard deviation for anomaly testing."""
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        return 50.0 + 10.0 * np.sin(2 * np.pi * t / 1440) + rng.normal(0, 3.0, n)

    def test_spike_increases_max(self) -> None:
        base = self._make_realistic_series()
        original_max = np.max(base)
        modified, spec = inject_anomaly(base, AnomalyType.SPIKE, seed=42)
        assert np.max(modified) > original_max
        assert spec.anomaly_type == AnomalyType.SPIKE

    def test_level_shift_changes_tail(self) -> None:
        base = self._make_realistic_series()
        original_tail_mean = np.mean(base[-100:])
        modified, spec = inject_anomaly(base, AnomalyType.LEVEL_SHIFT, seed=42)
        new_tail_mean = np.mean(modified[-100:])
        assert new_tail_mean > original_tail_mean
        assert spec.anomaly_type == AnomalyType.LEVEL_SHIFT

    def test_drift_gradual_increase(self) -> None:
        base = self._make_realistic_series()
        modified, spec = inject_anomaly(base, AnomalyType.DRIFT, seed=42)
        assert spec.anomaly_type == AnomalyType.DRIFT
        assert spec.duration > 0

    def test_seasonal_change(self) -> None:
        base = self._make_realistic_series()
        modified, spec = inject_anomaly(base, AnomalyType.SEASONAL_CHANGE, seed=42)
        assert spec.anomaly_type == AnomalyType.SEASONAL_CHANGE
        assert not np.array_equal(base, modified)

    def test_original_not_mutated(self) -> None:
        base = self._make_realistic_series()
        original = base.copy()
        inject_anomaly(base, AnomalyType.SPIKE, seed=42)
        np.testing.assert_array_equal(base, original)


class TestDatasetCreation:
    """Tests for dataset creation."""

    def test_create_dataset_basic(self) -> None:
        ds = create_dataset(MetricType.CPU, n_days=7, horizon_hours=24, seed=42)
        assert isinstance(ds, InfrastructureDataset)
        assert ds.horizon == 1440
        assert len(ds.history) + len(ds.forecast_target) == len(ds.series)

    def test_create_dataset_with_anomalies(self) -> None:
        ds = create_dataset(
            MetricType.MEMORY,
            anomaly_types=[AnomalyType.SPIKE, AnomalyType.DRIFT],
            seed=42,
        )
        assert len(ds.anomalies) == 2

    def test_create_all_datasets(self) -> None:
        datasets = create_all_datasets(seed=42)
        assert len(datasets) == len(MetricType)
        names = [ds.metric_type for ds in datasets]
        for mt in MetricType:
            assert mt in names

    def test_dataset_timestamps(self) -> None:
        ds = create_dataset(MetricType.CPU, seed=42)
        assert len(ds.timestamps) == len(ds.series)
        assert ds.timestamps[0].year == 2026

    def test_history_length_property(self) -> None:
        ds = create_dataset(MetricType.CPU, seed=42)
        assert ds.history_length == len(ds.history)
