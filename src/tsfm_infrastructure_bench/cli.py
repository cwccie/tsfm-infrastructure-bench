"""Command-line interface for the TSFM infrastructure benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import click

from tsfm_infrastructure_bench.analysis import (
    compute_rankings,
    format_ranking_table,
    friedman_ranks,
    improvement_summary,
)
from tsfm_infrastructure_bench.benchmark import BenchmarkSuite, run_benchmark


@click.group()
@click.version_option(package_name="tsfm-infrastructure-bench")
def main() -> None:
    """TSFM Infrastructure Benchmark -- evaluate foundation models on infra metrics."""


@main.command()
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("benchmark_results.json"),
    help="Output path for benchmark results JSON.",
)
@click.option(
    "--seed",
    type=int,
    default=42,
    help="Random seed for reproducibility.",
)
@click.option(
    "--no-fine-tuned",
    is_flag=True,
    default=False,
    help="Skip simulated fine-tuned evaluation.",
)
def run(output: Path, seed: int, no_fine_tuned: bool) -> None:
    """Run the complete benchmark suite."""
    click.echo(f"Running TSFM infrastructure benchmark (seed={seed})...")
    suite = run_benchmark(seed=seed, include_fine_tuned=not no_fine_tuned)
    suite.save(output)
    click.echo(f"Benchmark complete: {len(suite.results)} evaluations saved to {output}")

    rankings = compute_rankings(suite, mode="zero-shot")
    click.echo("\nZero-Shot Rankings:")
    click.echo(format_ranking_table(rankings))


@main.command()
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to benchmark results JSON.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format.",
)
def report(input_path: Path, output_format: str) -> None:
    """Generate a report from benchmark results."""
    suite = BenchmarkSuite.load(input_path)

    if output_format == "json":
        _report_json(suite)
    else:
        _report_text(suite)


def _report_text(suite: BenchmarkSuite) -> None:
    """Generate a text report to stdout.

    Args:
        suite: Benchmark suite with results.
    """
    click.echo("=" * 70)
    click.echo("TSFM Infrastructure Benchmark Report")
    click.echo(f"Timestamp: {suite.timestamp}")
    click.echo(f"Seed: {suite.seed}")
    click.echo(f"Total evaluations: {len(suite.results)}")
    click.echo("=" * 70)

    click.echo("\n--- Zero-Shot Rankings ---")
    zs_rankings = compute_rankings(suite, mode="zero-shot")
    click.echo(format_ranking_table(zs_rankings))

    ft_rankings = compute_rankings(suite, mode="fine-tuned")
    if ft_rankings:
        click.echo("\n--- Fine-Tuned Rankings ---")
        click.echo(format_ranking_table(ft_rankings))

    click.echo("\n--- Friedman Mean Ranks (Zero-Shot, by MASE) ---")
    ranks = friedman_ranks(suite)
    for model, rank in sorted(ranks.items(), key=lambda x: x[1]):
        click.echo(f"  {model:<25} {rank:.2f}")

    improvement = improvement_summary(suite)
    if not improvement.empty:
        click.echo("\n--- Fine-Tuning Improvement (MASE reduction %) ---")
        for model, group in improvement.groupby("model"):
            mean_imp = group["improvement_pct"].mean()
            click.echo(f"  {model:<25} {mean_imp:+.1f}%")


def _report_json(suite: BenchmarkSuite) -> None:
    """Generate a JSON report to stdout.

    Args:
        suite: Benchmark suite with results.
    """
    zs_rankings = compute_rankings(suite, mode="zero-shot")
    ft_rankings = compute_rankings(suite, mode="fine-tuned")
    ranks = friedman_ranks(suite)

    report_data = {
        "timestamp": suite.timestamp,
        "seed": suite.seed,
        "n_evaluations": len(suite.results),
        "zero_shot_rankings": [
            {
                "rank": r.rank_by_mase,
                "model": r.model_name,
                "mean_mase": round(r.mean_mase, 4),
                "mean_mae": round(r.mean_mae, 4),
                "mean_rmse": round(r.mean_rmse, 4),
                "mean_coverage": round(r.mean_coverage, 4),
            }
            for r in zs_rankings
        ],
        "fine_tuned_rankings": [
            {
                "rank": r.rank_by_mase,
                "model": r.model_name,
                "mean_mase": round(r.mean_mase, 4),
            }
            for r in ft_rankings
        ],
        "friedman_ranks": {k: round(v, 2) for k, v in ranks.items()},
    }
    click.echo(json.dumps(report_data, indent=2))
