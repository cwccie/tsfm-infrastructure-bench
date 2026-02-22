"""Statistical analysis and ranking of benchmark results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tsfm_infrastructure_bench.benchmark import BenchmarkSuite


@dataclass
class ModelRanking:
    """Ranking of a model across all datasets."""

    model_name: str
    mean_mae: float
    mean_rmse: float
    mean_mase: float
    mean_coverage: float
    rank_by_mase: int = 0


@dataclass
class PairwiseComparison:
    """Pairwise statistical comparison between two models."""

    model_a: str
    model_b: str
    metric: str
    mean_diff: float
    std_diff: float
    n_datasets: int
    significant: bool


def results_to_dataframe(suite: BenchmarkSuite) -> pd.DataFrame:
    """Convert benchmark results to a pandas DataFrame.

    Args:
        suite: Benchmark suite with results.

    Returns:
        DataFrame with one row per model-dataset evaluation.
    """
    records = []
    for r in suite.results:
        records.append({
            "model": r.model_name,
            "dataset": r.dataset_name,
            "metric_type": r.metric_type,
            "mode": r.mode,
            "mae": r.metrics.mae,
            "rmse": r.metrics.rmse,
            "mase": r.metrics.mase,
            "coverage": r.metrics.coverage,
            "elapsed_seconds": r.elapsed_seconds,
        })
    return pd.DataFrame(records)


def compute_rankings(
    suite: BenchmarkSuite,
    mode: str = "zero-shot",
) -> list[ModelRanking]:
    """Compute model rankings based on mean MASE across all datasets.

    Args:
        suite: Benchmark suite with results.
        mode: Evaluation mode to filter by.

    Returns:
        List of ModelRanking sorted by mean MASE (ascending).
    """
    df = results_to_dataframe(suite)
    df_mode = df[df["mode"] == mode]

    rankings = []
    for model_name, group in df_mode.groupby("model"):
        ranking = ModelRanking(
            model_name=str(model_name),
            mean_mae=float(group["mae"].mean()),
            mean_rmse=float(group["rmse"].mean()),
            mean_mase=float(group["mase"].mean()),
            mean_coverage=float(group["coverage"].mean()),
        )
        rankings.append(ranking)

    rankings.sort(key=lambda r: r.mean_mase)
    for i, r in enumerate(rankings):
        r.rank_by_mase = i + 1

    return rankings


def pairwise_comparison(
    suite: BenchmarkSuite,
    model_a: str,
    model_b: str,
    metric: str = "mase",
    mode: str = "zero-shot",
    significance_threshold: float = 0.05,
) -> PairwiseComparison:
    """Perform pairwise comparison between two models using paired differences.

    Uses a simple paired t-test approximation: if the 95% confidence interval
    of the mean difference excludes zero, the difference is considered significant.

    Args:
        suite: Benchmark suite with results.
        model_a: Name of the first model.
        model_b: Name of the second model.
        metric: Metric to compare ("mae", "rmse", "mase", "coverage").
        mode: Evaluation mode to filter by.
        significance_threshold: p-value threshold (used for CI width).

    Returns:
        PairwiseComparison with difference statistics.
    """
    df = results_to_dataframe(suite)
    df_mode = df[df["mode"] == mode]

    a_vals = df_mode[df_mode["model"] == model_a].sort_values("dataset")[metric].values
    b_vals = df_mode[df_mode["model"] == model_b].sort_values("dataset")[metric].values

    n = min(len(a_vals), len(b_vals))
    if n == 0:
        return PairwiseComparison(
            model_a=model_a,
            model_b=model_b,
            metric=metric,
            mean_diff=0.0,
            std_diff=0.0,
            n_datasets=0,
            significant=False,
        )

    diffs = a_vals[:n] - b_vals[:n]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    if n > 1 and std_diff > 0:
        se = std_diff / np.sqrt(n)
        t_crit = 2.776 if n <= 5 else 2.228 if n <= 10 else 1.96
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        significant = not (ci_low <= 0 <= ci_high)
    else:
        significant = False

    _ = significance_threshold

    return PairwiseComparison(
        model_a=model_a,
        model_b=model_b,
        metric=metric,
        mean_diff=mean_diff,
        std_diff=std_diff,
        n_datasets=n,
        significant=significant,
    )


def friedman_ranks(
    suite: BenchmarkSuite,
    metric: str = "mase",
    mode: str = "zero-shot",
) -> dict[str, float]:
    """Compute Friedman mean ranks across datasets.

    For each dataset, models are ranked by the specified metric. The mean
    rank across all datasets is then computed for each model.

    Args:
        suite: Benchmark suite with results.
        metric: Metric to rank by.
        mode: Evaluation mode to filter by.

    Returns:
        Dictionary mapping model name to mean Friedman rank.
    """
    df = results_to_dataframe(suite)
    df_mode = df[df["mode"] == mode]

    rank_accumulator: dict[str, list[float]] = {}

    for _, ds_group in df_mode.groupby("dataset"):
        sorted_group = ds_group.sort_values(metric)
        for rank, (_, row) in enumerate(sorted_group.iterrows(), 1):
            model = row["model"]
            if model not in rank_accumulator:
                rank_accumulator[model] = []
            rank_accumulator[model].append(float(rank))

    return {
        model: float(np.mean(ranks))
        for model, ranks in rank_accumulator.items()
    }


def improvement_summary(
    suite: BenchmarkSuite,
) -> pd.DataFrame:
    """Compute improvement from zero-shot to fine-tuned for each model.

    Args:
        suite: Benchmark suite with both zero-shot and fine-tuned results.

    Returns:
        DataFrame with columns: model, dataset, mase_zs, mase_ft, improvement_pct.
    """
    df = results_to_dataframe(suite)
    zs = df[df["mode"] == "zero-shot"][["model", "dataset", "mase"]].rename(
        columns={"mase": "mase_zs"}
    )
    ft = df[df["mode"] == "fine-tuned"][["model", "dataset", "mase"]].rename(
        columns={"mase": "mase_ft"}
    )

    # Strip " (fine-tuned)" suffix for joining
    ft = ft.copy()
    ft["model"] = ft["model"].str.replace(" (fine-tuned)", "", regex=False)

    merged = zs.merge(ft, on=["model", "dataset"], how="inner")
    merged["improvement_pct"] = (
        (merged["mase_zs"] - merged["mase_ft"]) / merged["mase_zs"] * 100
    )
    return merged


def format_ranking_table(rankings: list[ModelRanking]) -> str:
    """Format rankings as an ASCII table.

    Args:
        rankings: List of ModelRanking instances.

    Returns:
        Formatted string table.
    """
    header = f"{'Rank':<6}{'Model':<25}{'MASE':<10}{'MAE':<10}{'RMSE':<10}{'Coverage':<10}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rankings:
        lines.append(
            f"{r.rank_by_mase:<6}{r.model_name:<25}"
            f"{r.mean_mase:<10.4f}{r.mean_mae:<10.4f}"
            f"{r.mean_rmse:<10.4f}{r.mean_coverage:<10.4f}"
        )
    return "\n".join(lines)
