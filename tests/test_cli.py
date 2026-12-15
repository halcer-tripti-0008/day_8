"""Tests for the CLI and the generated artifact bundle."""

from __future__ import annotations

import json

import pytest

from ticket_leakage.cli import main
from ticket_leakage.data import generate_tickets, save_dataset


def test_cli_runs_and_writes_artifacts(tmp_path, capsys):
    out_dir = tmp_path / "artifacts"
    exit_code = main(["--rows", "300", "--seed", "3", "--outdir", str(out_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Test macro F1" in captured.out
    assert "Acceptance criteria: 5/5 passed" in captured.out
    for name in (
        "tickets_raw.csv",
        "tickets_modeling.csv",
        "audit.json",
        "metrics.json",
        "decisions.md",
        "run_log.txt",
    ):
        assert (out_dir / name).exists(), name

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["acceptance"]["all_passed"] is True
    assert metrics["seed"] == 3


def test_cli_quiet_mode_prints_nothing(tmp_path, capsys):
    exit_code = main(
        [
            "--rows",
            "300",
            "--seed",
            "4",
            "--outdir",
            str(tmp_path / "quiet"),
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == ""
    assert (tmp_path / "quiet" / "metrics.json").exists()


def test_cli_rejects_too_few_rows(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--rows", "30", "--outdir", str(tmp_path)])
    assert error.value.code == 2


def test_cli_accepts_a_dataset_export(tmp_path):
    dataset_path = save_dataset(
        generate_tickets(n_rows=300, seed=6), tmp_path / "input.csv"
    )
    out_dir = tmp_path / "from_dataset"
    exit_code = main(
        [
            "--dataset",
            str(dataset_path),
            "--seed",
            "6",
            "--outdir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["n_rows"] == 300 + max(2, 300 // 40)


def test_cli_rejects_a_short_dataset(tmp_path):
    path = save_dataset(
        generate_tickets(n_rows=60, seed=7).head(30), tmp_path / "short.csv"
    )
    with pytest.raises(SystemExit) as error:
        main(["--dataset", str(path), "--outdir", str(tmp_path / "out")])
    assert error.value.code == 2


def test_cli_raises_for_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(
            [
                "--dataset",
                str(tmp_path / "missing.csv"),
                "--outdir",
                str(tmp_path / "out"),
            ]
        )
