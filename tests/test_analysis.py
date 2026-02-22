"""Tests for statistical analysis and ranking."""

from __future__ import annotations

import pandas as pd

from tsfm_infrastructure_bench.analysis import (
    compute_rankings,
    format_ranking_table,
    friedman_ranks,
    improvement_summary,
    pairwise_comparison,
    results_to_dataframe,
)
from tsfm_infrastructure_bench.benchmark import run_benchmark


class TestAnalysis:
    """Tests for analysis functions."""

    def _get_suite(self):
        return run_benchmark(seed=42, include_fine_tuned=True)

    def test_results_to_dataframe(self) -> None:
        suite = self._get_suite()
        df = results_to_dataframe(suite)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 40
        assert "model" in df.columns
        assert "mae" in df.columns

    def test_compute_rankings(self) -> None:
        suite = self._get_suite()
        rankings = compute_rankings(suite, mode="zero-shot")
        assert len(rankings) == 4
        assert rankings[0].rank_by_mase == 1
        assert rankings[-1].rank_by_mase == 4
        mases = [r.mean_mase for r in rankings]
        assert mases == sorted(mases)

    def test_friedman_ranks(self) -> None:
        suite = self._get_suite()
        ranks = friedman_ranks(suite)
        assert len(ranks) == 4
        for rank in ranks.values():
            assert 1.0 <= rank <= 4.0

    def test_pairwise_comparison(self) -> None:
        suite = self._get_suite()
        comp = pairwise_comparison(suite, "TimesFM", "TOTO", metric="mase")
        assert comp.model_a == "TimesFM"
        assert comp.model_b == "TOTO"
        assert comp.n_datasets == 5

    def test_improvement_summary(self) -> None:
        suite = self._get_suite()
        imp = improvement_summary(suite)
        assert isinstance(imp, pd.DataFrame)
        assert "improvement_pct" in imp.columns
        assert len(imp) > 0

    def test_format_ranking_table(self) -> None:
        suite = self._get_suite()
        rankings = compute_rankings(suite, mode="zero-shot")
        table = format_ranking_table(rankings)
        assert isinstance(table, str)
        assert "Rank" in table
        assert "MASE" in table
