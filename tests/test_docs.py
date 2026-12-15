"""Documentation deliverables are part of the Day 08 submission."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = PROJECT_ROOT / "docs"


def read(path: Path) -> str:
    assert path.exists(), "missing document: {}".format(path)
    text = path.read_text(encoding="utf-8")
    assert text.strip(), "empty document: {}".format(path)
    return text


def test_readme_covers_setup_and_acceptance():
    readme = read(PROJECT_ROOT / "README.md")
    for phrase in (
        "python -m pytest",
        "python scripts/run_experiment.py",
        "macro F1",
        "Leakage",
        "Acceptance criteria",
        "Docker",
        "Assumptions and limitations",
    ):
        assert phrase in readme, phrase


def test_problem_specification_document():
    text = read(DOCS / "problem_specification.md")
    assert "# Task A" in text
    assert "Prediction contract" in text
    assert "Why macro F1" in text
    assert "Feature policy" in text
    assert "Alignment checklist" in text
    assert "assigned_team" in text


def test_leakage_risks_document():
    text = read(DOCS / "leakage_risks.md")
    assert "Target leakage" in text
    assert "Audit findings" in text
    assert "Detection strategy" in text
    assert "Quantified leakage demonstration" in text
    assert "Residual risks" in text
    assert "0.205" in text


def test_design_decisions_document():
    text = read(DOCS / "design_decisions.md")
    assert "Decision log" in text
    assert "Baseline selection" in text
    assert "Split and reproducibility" in text
    assert "43288abd4bc839fa" in text


def test_viva_answers_cover_all_four_questions():
    text = read(DOCS / "viva_answers.md")
    for heading in (
        "What is target leakage?",
        "When would you use a time-based split?",
        "Why keep a final test set untouched?",
        "Why can accuracy be misleading on imbalanced classes?",
    ):
        assert heading in text
    assert "test_evaluated_once" in text or "scored exactly once" in text


def test_daily_report_has_required_sections():
    text = read(DOCS / "daily_report.md")
    for heading in (
        "Topics learned",
        "What I can explain without notes",
        "Implementation completed",
        "Tests/experiment results",
        "One bug or challenge and its root cause",
        "One design decision and why",
        "Blocker and what I tried",
        "Tomorrow's plan",
    ):
        assert heading in text
    assert "174" in text


def test_requirements_list_the_stack():
    text = read(PROJECT_ROOT / "requirements.txt")
    for package in ("numpy", "pandas", "scikit-learn", "pytest"):
        assert package in text
