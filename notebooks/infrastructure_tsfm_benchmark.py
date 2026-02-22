# %% [markdown]
# # Infrastructure TSFM Benchmark
#
# This notebook runs the complete benchmark of Time Series Foundation Models
# on synthetic infrastructure metrics data. It evaluates TimesFM, Chronos-Bolt,
# Moirai, and TOTO on CPU, memory, network, latency, and error rate datasets.

# %% Imports
from pathlib import Path

from tsfm_infrastructure_bench.analysis import (
    compute_rankings,
    format_ranking_table,
    friedman_ranks,
    improvement_summary,
    pairwise_comparison,
    results_to_dataframe,
)
from tsfm_infrastructure_bench.benchmark import run_benchmark
from tsfm_infrastructure_bench.datasets import MetricType, create_all_datasets

# %% Generate Datasets
datasets = create_all_datasets(seed=42, include_anomalies=True)
for ds in datasets:
    n_anomalies = len(ds.anomalies)
    history_len = ds.history_length
    horizon_len = ds.horizon
    ds_name = ds.name
    # Dataset: {ds_name}, history={history_len}, horizon={horizon_len}, anomalies={n_anomalies}

# %% Run Benchmark
suite = run_benchmark(seed=42, include_fine_tuned=True)
n_results = len(suite.results)
# Total evaluations: {n_results}

# %% Zero-Shot Rankings
rankings = compute_rankings(suite, mode="zero-shot")
table = format_ranking_table(rankings)
# Rankings are stored in `rankings` list and formatted in `table` string.

# %% Friedman Mean Ranks
ranks = friedman_ranks(suite)
# Friedman ranks stored in `ranks` dict: model_name -> mean_rank

# %% Pairwise Comparisons
# Compare best (TOTO) vs worst (TimesFM) zero-shot performer
comparison = pairwise_comparison(suite, "TimesFM", "TOTO", metric="mase")
# mean_diff = comparison.mean_diff, significant = comparison.significant

# %% Fine-Tuning Improvement
improvement = improvement_summary(suite)
# Mean improvement by model:
for _model_name, group in improvement.groupby("model"):
    mean_pct = group["improvement_pct"].mean()
    # {model_name}: {mean_pct:.1f}% MASE reduction

# %% Results DataFrame
df = results_to_dataframe(suite)
# Full results in `df` DataFrame for further analysis or visualization.

# %% Per-Metric Analysis
# Break down performance by infrastructure metric type
zs_df = df[df["mode"] == "zero-shot"]
for metric_type in MetricType:
    subset = zs_df[zs_df["metric_type"] == metric_type.value]
    best_model = subset.loc[subset["mase"].idxmin(), "model"]
    best_mase = subset["mase"].min()
    # {metric_type.value}: best={best_model} (MASE={best_mase:.4f})

# %% Coverage Analysis
# Check prediction interval calibration (target: 90%)
for _model_name, group in zs_df.groupby("model"):
    mean_cov = group["coverage"].mean()
    deviation = abs(mean_cov - 0.90)
    # {model_name}: coverage={mean_cov:.3f}, deviation from 90%={deviation:.3f}

# %% Save Results
output_path = Path("benchmark_results.json")
suite.save(output_path)
# Results saved to {output_path}
