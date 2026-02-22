"""Tests for the CLI interface."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from click.testing import CliRunner

from tsfm_infrastructure_bench.benchmark import run_benchmark
from tsfm_infrastructure_bench.cli import main


class TestCLI:
    """Tests for the Click CLI commands."""

    def test_main_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "TSFM Infrastructure Benchmark" in result.output

    def test_run_command(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "test_results.json"
            result = runner.invoke(main, ["run", "--output", str(output), "--seed", "42"])
            assert result.exit_code == 0
            assert output.exists()
            with open(output) as f:
                data = json.load(f)
            assert data["n_results"] == 40

    def test_run_no_fine_tuned(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "test_results.json"
            result = runner.invoke(
                main, ["run", "--output", str(output), "--no-fine-tuned"]
            )
            assert result.exit_code == 0
            with open(output) as f:
                data = json.load(f)
            assert data["n_results"] == 20

    def test_report_text(self) -> None:
        runner = CliRunner()
        suite = run_benchmark(seed=42, include_fine_tuned=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            suite.save(path)
            result = runner.invoke(main, ["report", "--input", str(path)])
            assert result.exit_code == 0
            assert "Zero-Shot Rankings" in result.output

    def test_report_json(self) -> None:
        runner = CliRunner()
        suite = run_benchmark(seed=42, include_fine_tuned=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            suite.save(path)
            result = runner.invoke(
                main, ["report", "--input", str(path), "--format", "json"]
            )
            assert result.exit_code == 0
            data = json.loads(result.output)
            assert "zero_shot_rankings" in data
