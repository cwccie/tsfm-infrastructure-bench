"""Synthetic infrastructure time series generators with anomaly injection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd


class MetricType(StrEnum):
    """Infrastructure metric types."""

    CPU = "cpu_utilization"
    MEMORY = "memory_usage"
    NETWORK = "network_throughput"
    LATENCY = "request_latency"
    ERROR_RATE = "error_rate"


class AnomalyType(StrEnum):
    """Anomaly injection types."""

    SPIKE = "spike"
    DRIFT = "drift"
    LEVEL_SHIFT = "level_shift"
    SEASONAL_CHANGE = "seasonal_change"


@dataclass
class AnomalySpec:
    """Specification for an injected anomaly."""

    anomaly_type: AnomalyType
    start_idx: int
    duration: int
    magnitude: float


@dataclass
class InfrastructureDataset:
    """Container for a generated infrastructure time series dataset."""

    name: str
    metric_type: MetricType
    series: np.ndarray
    timestamps: pd.DatetimeIndex
    history: np.ndarray
    forecast_target: np.ndarray
    horizon: int
    anomalies: list[AnomalySpec] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def history_length(self) -> int:
        """Length of the history (context) window."""
        return len(self.history)


def _base_daily_pattern(n_points: int, points_per_day: int = 1440) -> np.ndarray:
    """Generate a sinusoidal daily pattern."""
    t = np.arange(n_points)
    daily = np.sin(2 * np.pi * t / points_per_day)
    weekly = 0.3 * np.sin(2 * np.pi * t / (points_per_day * 7))
    return daily + weekly


def generate_cpu(
    n_days: int = 7,
    resolution_minutes: int = 1,
    base_level: float = 45.0,
    amplitude: float = 20.0,
    noise_std: float = 3.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic CPU utilization time series.

    Produces a sinusoidal daily pattern with weekly modulation and Gaussian noise.
    Values are clipped to [0, 100] percent.

    Args:
        n_days: Number of days to generate.
        resolution_minutes: Sampling interval in minutes.
        base_level: Mean CPU utilization percentage.
        amplitude: Amplitude of the daily cycle.
        noise_std: Standard deviation of Gaussian noise.
        seed: Random seed for reproducibility.

    Returns:
        Array of CPU utilization values in percent.
    """
    rng = np.random.default_rng(seed)
    points_per_day = 1440 // resolution_minutes
    n_points = n_days * points_per_day
    pattern = _base_daily_pattern(n_points, points_per_day)
    series = base_level + amplitude * pattern + rng.normal(0, noise_std, n_points)
    return np.clip(series, 0.0, 100.0)


def generate_memory(
    n_days: int = 7,
    resolution_minutes: int = 1,
    base_level: float = 60.0,
    leak_rate: float = 0.001,
    gc_period_hours: float = 6.0,
    gc_drop: float = 8.0,
    noise_std: float = 2.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic memory usage time series.

    Simulates a gradual memory leak with periodic garbage collection drops.

    Args:
        n_days: Number of days to generate.
        resolution_minutes: Sampling interval in minutes.
        base_level: Starting memory usage percentage.
        leak_rate: Linear increase per minute (simulates leak).
        gc_period_hours: Hours between garbage collection events.
        gc_drop: Magnitude of GC-induced memory drop.
        noise_std: Standard deviation of Gaussian noise.
        seed: Random seed for reproducibility.

    Returns:
        Array of memory usage values in percent.
    """
    rng = np.random.default_rng(seed)
    points_per_day = 1440 // resolution_minutes
    n_points = n_days * points_per_day
    t = np.arange(n_points)

    trend = base_level + leak_rate * t
    gc_interval = int(gc_period_hours * 60 / resolution_minutes)
    gc_signal = np.zeros(n_points)
    for i in range(gc_interval, n_points, gc_interval):
        decay_len = min(30, n_points - i)
        gc_signal[i : i + decay_len] = -gc_drop * np.exp(-np.arange(decay_len) / 10.0)

    noise = rng.normal(0, noise_std, n_points)
    series = trend + gc_signal + noise
    return np.clip(series, 0.0, 100.0)


def generate_network(
    n_days: int = 7,
    resolution_minutes: int = 1,
    base_mbps: float = 500.0,
    burst_amplitude: float = 300.0,
    noise_std: float = 40.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic network throughput time series.

    Produces bursty traffic with a diurnal pattern and exponential spikes.

    Args:
        n_days: Number of days to generate.
        resolution_minutes: Sampling interval in minutes.
        base_mbps: Baseline throughput in Mbps.
        burst_amplitude: Maximum burst amplitude.
        noise_std: Standard deviation of Gaussian noise.
        seed: Random seed for reproducibility.

    Returns:
        Array of network throughput values in Mbps.
    """
    rng = np.random.default_rng(seed)
    points_per_day = 1440 // resolution_minutes
    n_points = n_days * points_per_day
    pattern = _base_daily_pattern(n_points, points_per_day)

    diurnal = base_mbps + (burst_amplitude * 0.5) * (pattern + 1.0) / 2.0
    bursts = np.zeros(n_points)
    n_bursts = n_days * 3
    for _ in range(n_bursts):
        pos = rng.integers(0, n_points)
        width = rng.integers(5, 30)
        height = rng.exponential(burst_amplitude * 0.3)
        end = min(pos + width, n_points)
        bursts[pos:end] += height

    noise = rng.normal(0, noise_std, n_points)
    series = diurnal + bursts + noise
    return np.clip(series, 0.0, None)


def generate_latency(
    n_days: int = 7,
    resolution_minutes: int = 1,
    base_ms: float = 50.0,
    peak_ms: float = 200.0,
    noise_std: float = 10.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic request latency time series.

    Uses a log-normal base with periodic peaks and sudden degradation events.

    Args:
        n_days: Number of days to generate.
        resolution_minutes: Sampling interval in minutes.
        base_ms: Baseline latency in milliseconds.
        peak_ms: Peak latency during high-load periods.
        noise_std: Standard deviation of Gaussian noise.
        seed: Random seed for reproducibility.

    Returns:
        Array of latency values in milliseconds.
    """
    rng = np.random.default_rng(seed)
    points_per_day = 1440 // resolution_minutes
    n_points = n_days * points_per_day
    pattern = _base_daily_pattern(n_points, points_per_day)

    base = base_ms + (peak_ms - base_ms) * (pattern + 1.0) / 2.0
    lognormal_noise = rng.lognormal(0, 0.3, n_points) * noise_std
    series = base + lognormal_noise
    return np.clip(series, 1.0, None)


def generate_error_rate(
    n_days: int = 7,
    resolution_minutes: int = 1,
    base_rate: float = 0.5,
    burst_rate: float = 10.0,
    n_bursts: int = 5,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic error rate time series.

    Poisson-distributed baseline with injected burst anomalies.

    Args:
        n_days: Number of days to generate.
        resolution_minutes: Sampling interval in minutes.
        base_rate: Baseline error rate (errors per minute).
        burst_rate: Error rate during burst events.
        n_bursts: Number of burst events to inject.
        seed: Random seed for reproducibility.

    Returns:
        Array of error rate values (errors per minute).
    """
    rng = np.random.default_rng(seed)
    points_per_day = 1440 // resolution_minutes
    n_points = n_days * points_per_day

    series = rng.poisson(base_rate, n_points).astype(np.float64)
    for _ in range(n_bursts):
        pos = rng.integers(0, n_points)
        duration = rng.integers(10, 60)
        end = min(pos + duration, n_points)
        series[pos:end] = rng.poisson(burst_rate, end - pos).astype(np.float64)

    return series


GENERATORS: dict[MetricType, callable] = {
    MetricType.CPU: generate_cpu,
    MetricType.MEMORY: generate_memory,
    MetricType.NETWORK: generate_network,
    MetricType.LATENCY: generate_latency,
    MetricType.ERROR_RATE: generate_error_rate,
}


def inject_anomaly(
    series: np.ndarray,
    anomaly_type: AnomalyType,
    seed: int | None = None,
) -> tuple[np.ndarray, AnomalySpec]:
    """Inject an anomaly into a time series.

    Args:
        series: Input time series array.
        anomaly_type: Type of anomaly to inject.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (modified series, anomaly specification).
    """
    rng = np.random.default_rng(seed)
    n = len(series)
    modified = series.copy()
    std = np.std(series)

    if anomaly_type == AnomalyType.SPIKE:
        start = rng.integers(n // 4, 3 * n // 4)
        duration = rng.integers(1, 11)
        magnitude = rng.uniform(3.0, 5.0) * std
        end = min(start + duration, n)
        modified[start:end] += magnitude

    elif anomaly_type == AnomalyType.DRIFT:
        start = rng.integers(n // 4, n // 2)
        duration = rng.integers(120, 361)
        magnitude = rng.uniform(0.5, 2.0) * std
        end = min(start + duration, n)
        drift_len = end - start
        modified[start:end] += np.linspace(0, magnitude, drift_len)

    elif anomaly_type == AnomalyType.LEVEL_SHIFT:
        start = rng.integers(n // 3, 2 * n // 3)
        duration = n - start
        magnitude = rng.uniform(1.0, 3.0) * std
        modified[start:] += magnitude

    elif anomaly_type == AnomalyType.SEASONAL_CHANGE:
        start = rng.integers(n // 3, n // 2)
        duration = n - start
        magnitude = rng.uniform(0.5, 1.5)
        t = np.arange(duration)
        perturbation = magnitude * std * 0.3 * np.sin(2 * np.pi * t / 720)
        modified[start : start + duration] += perturbation

    else:
        msg = f"Unknown anomaly type: {anomaly_type}"
        raise ValueError(msg)

    spec = AnomalySpec(
        anomaly_type=anomaly_type,
        start_idx=start,
        duration=duration,
        magnitude=float(magnitude),
    )
    return modified, spec


def create_dataset(
    metric_type: MetricType,
    n_days: int = 7,
    horizon_hours: int = 24,
    resolution_minutes: int = 1,
    anomaly_types: list[AnomalyType] | None = None,
    seed: int | None = None,
) -> InfrastructureDataset:
    """Create a complete infrastructure dataset with train/test split.

    Args:
        metric_type: Type of infrastructure metric to generate.
        n_days: Total number of days of data.
        horizon_hours: Forecast horizon in hours.
        resolution_minutes: Sampling interval in minutes.
        anomaly_types: List of anomaly types to inject. None for no anomalies.
        seed: Random seed for reproducibility.

    Returns:
        InfrastructureDataset with history and forecast target arrays.
    """
    generator = GENERATORS[metric_type]
    series = generator(n_days=n_days, resolution_minutes=resolution_minutes, seed=seed)

    anomalies: list[AnomalySpec] = []
    if anomaly_types:
        for i, atype in enumerate(anomaly_types):
            aseed = seed + i + 1 if seed is not None else None
            series, spec = inject_anomaly(series, atype, seed=aseed)
            anomalies.append(spec)

    horizon = horizon_hours * (60 // resolution_minutes)
    history = series[:-horizon]
    forecast_target = series[-horizon:]

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=len(series),
        freq=f"{resolution_minutes}min",
    )

    return InfrastructureDataset(
        name=f"{metric_type.value}_{'anomaly' if anomalies else 'clean'}",
        metric_type=metric_type,
        series=series,
        timestamps=timestamps,
        history=history,
        forecast_target=forecast_target,
        horizon=horizon,
        anomalies=anomalies,
        metadata={
            "n_days": n_days,
            "horizon_hours": horizon_hours,
            "resolution_minutes": resolution_minutes,
            "seed": seed,
        },
    )


def create_all_datasets(
    seed: int = 42,
    include_anomalies: bool = True,
) -> list[InfrastructureDataset]:
    """Create the full suite of benchmark datasets.

    Generates one dataset per metric type. If include_anomalies is True, each
    dataset includes all four anomaly types.

    Args:
        seed: Base random seed for reproducibility.
        include_anomalies: Whether to inject anomalies.

    Returns:
        List of InfrastructureDataset instances.
    """
    anomaly_types = list(AnomalyType) if include_anomalies else None
    datasets = []
    for i, metric_type in enumerate(MetricType):
        ds = create_dataset(
            metric_type=metric_type,
            anomaly_types=anomaly_types,
            seed=seed + i * 100,
        )
        datasets.append(ds)
    return datasets
