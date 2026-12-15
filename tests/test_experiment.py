"""Integration tests: the complete workflow and its recorded evidence."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ticket_leakage.config import CATEGORY_LABELS, TARGET_COLUMN
from ticket_leakage.data import generate_tickets
from ticket_leakage.experiment import build_candidate_pipeline, run_experiment
from ticket_leakage.preparation import prepare_modeling_data
from ticket_leakage.report import (
    render_decisions_markdown,
    render_run_log,
    save_experiment,
)

ACCEPTANCE_KEYS = {
    "target_and_metric_aligned",
    "split_strategy_justified",
    "preprocessing_fitted_only_on_training_data",
    "leakage_risks_documented",
    "baseline_reproducible",
    "all_passed",
}

EXPECTED_LEAKAGE = {
    "ticket_id",
    "assigned_team",
    "status",
    "resolution_time_hours",
    "resolution_note",
    "closed_at",
}


def test_all_acceptance_criteria_pass(experiment_result):
    acceptance = experiment_result.acceptance()
    assert set(acceptance) == ACCEPTANCE_KEYS
    for key in ACCEPTANCE_KEYS:
        assert acceptance[key] is True, key


def test_problem_specification_is_recorded(experiment_result):
    spec = experiment_result.to_dict()["problem_specification"]
    assert spec["target"] == TARGET_COLUMN
    assert spec["primary_metric"] == "macro_f1"
    assert "prediction_time" in spec
    assert spec["allowed_features"]


def test_split_summary_is_integrity_checked(experiment_result):
    split = experiment_result.split_summary
    assert split["overlap_free"] is True
    assert split["cross_split_duplicate_signatures"] == 0
    assert all(split["sizes"][name] > 0 for name in ("train", "val", "test"))
    assert split["justification"]
    assert split["index_fingerprint"]


def test_validation_selects_the_stronger_candidate(experiment_result):
    selection = experiment_result.validation_selection
    assert selection["selected_model"] == "logistic_regression"
    assert selection["test_untouched_during_selection"] is True
    assert (
        selection["candidates"]["logistic_regression"]["macro_f1"]
        > selection["candidates"]["most_frequent_dummy"]["macro_f1"]
    )


def test_clean_model_beats_dummy_on_test(experiment_result):
    metrics = experiment_result.model_metrics
    selected = metrics["selected_test"]
    dummy = metrics["candidates"]["most_frequent_dummy"]["test"]
    assert selected["macro_f1"] > dummy["macro_f1"]
    assert selected["macro_f1"] > 0.6
    assert selected["accuracy"] > dummy["accuracy"]


def test_selected_test_score_uses_the_untouched_test_split(experiment_result):
    selected = experiment_result.model_metrics["selected_test"]
    assert selected["n_samples"] == experiment_result.split_summary["sizes"]["test"]


def test_leakage_is_confirmed_by_the_diagnostic(experiment_result):
    leakage = experiment_result.leakage_assessment
    assert leakage["verdict"] == "confirmed"
    assert leakage["macro_f1_inflation"] >= 0.08
    assert leakage["leaky_test_macro_f1"] > leakage["clean_test_macro_f1"]
    assert leakage["leaky_test_macro_f1"] > 0.85
    assert leakage["diagnostic_only"] is True


def test_audit_flags_all_leakage_columns(experiment_result):
    flagged = {
        finding["column"]
        for finding in experiment_result.audit.to_dict()["leakage_findings"]
    }
    assert EXPECTED_LEAKAGE.issubset(flagged)


def test_preprocessing_evidence_is_stored(experiment_result):
    evidence = experiment_result.preprocessing_evidence
    assert evidence["numeric_statistics_match_train"] is True
    assert evidence["scaler_means_match_imputed_train"] is True
    assert evidence["categories_from_train_only"] is True
    assert evidence["test_rows_seen_during_fit"] == 0
    assert evidence["text_vocabulary_size"] > 0


def test_time_holdout_is_reported(experiment_result):
    time_holdout = experiment_result.time_holdout
    assert time_holdout["strategy"].startswith("time_ordered")
    assert time_holdout["train_rows"] > time_holdout["test_rows"] > 0
    assert 0.0 <= time_holdout["metrics"]["macro_f1"] <= 1.0
    assert time_holdout["class_share_drift_max"] > 0.0
    assert time_holdout["note"]


def test_result_is_strict_json_serializable(experiment_result):
    payload = experiment_result.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert "macro_f1" in encoded
    assert "acceptance" in payload
    assert payload["metrics"]["primary_metric"] == "macro_f1"


def test_same_seed_reproduces_the_same_fingerprint(experiment_frame, experiment_result):
    again = run_experiment(frame=experiment_frame, seed=5)
    assert again.fingerprint == experiment_result.fingerprint
    assert (
        again.split_summary["index_fingerprint"]
        == experiment_result.split_summary["index_fingerprint"]
    )
    assert again.model_metrics["selected_test"] == experiment_result.model_metrics[
        "selected_test"
    ]


def test_different_seed_changes_the_fingerprint(experiment_frame, experiment_result):
    other = run_experiment(frame=experiment_frame, seed=6)
    assert other.fingerprint != experiment_result.fingerprint


def test_run_does_not_mutate_the_input_frame(experiment_frame):
    fresh = generate_tickets(n_rows=500, seed=5)
    pd.testing.assert_frame_equal(experiment_frame, fresh)


def test_report_contains_every_required_section(experiment_result):
    markdown = render_decisions_markdown(experiment_result)
    for heading in (
        "## 1. Problem specification",
        "## 2. Target and metric alignment",
        "## 3. Data audit",
        "## 4. Split strategy and justification",
        "## 5. Preprocessing fitted only on training data",
        "## 6. Baselines and results",
        "## 7. Leakage risks",
        "## 8. Time-based robustness check",
        "## 9. Assumptions and limitations",
        "## 10. Reproduction",
        "## 11. Acceptance criteria",
    ):
        assert heading in markdown
    assert markdown.count("- [x]") == 5
    assert experiment_result.fingerprint in markdown
    assert "macro_f1" in markdown
    assert "confirmed" in markdown


def test_run_log_summarizes_the_run(experiment_result):
    log = render_run_log(experiment_result)
    assert "Test macro F1" in log
    assert "Leakage diagnostic" in log
    assert "Acceptance: 5/5 passed" in log
    assert experiment_result.fingerprint in log


def test_artifacts_are_written(experiment_result, experiment_frame, tmp_path):
    modeling, _report = prepare_modeling_data(experiment_frame)
    paths = save_experiment(
        experiment_result,
        out_dir=tmp_path / "artifacts",
        raw_frame=experiment_frame,
        modeling_frame=modeling,
    )
    for name, path in paths.items():
        assert path.exists(), name
        assert path.stat().st_size > 0, name

    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert metrics["acceptance"]["all_passed"] is True
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    assert audit["n_rows"] == len(experiment_frame)
    decisions = paths["decisions"].read_text(encoding="utf-8")
    assert decisions.startswith("# Day 08 Decision Record")
    run_log = paths["run_log"].read_text(encoding="utf-8")
    assert "selected model" in run_log.lower()

    raw_lines = paths["raw_dataset"].read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == len(experiment_frame) + 1
    modeling_lines = paths["modeling_dataset"].read_text(encoding="utf-8").splitlines()
    assert len(modeling_lines) == len(modeling) + 1


def test_too_few_rows_are_rejected():
    frame = generate_tickets(n_rows=60, seed=1).head(30)
    with pytest.raises(ValueError):
        run_experiment(frame=frame, seed=1)


def test_frame_below_workflow_minimum_is_rejected():
    frame = generate_tickets(n_rows=300, seed=1).head(299)
    with pytest.raises(ValueError, match="At least 300 rows"):
        run_experiment(frame=frame, seed=1)


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_workflow_is_stable_at_the_minimum_size(seed):
    result = run_experiment(
        frame=generate_tickets(n_rows=300, seed=seed), seed=seed
    )
    acceptance = result.acceptance()
    assert acceptance["all_passed"] is True
    assert result.split_summary["cross_split_duplicate_signatures"] == 0
    assert result.model_metrics["selected_model"] == "logistic_regression"
    assert result.leakage_assessment["macro_f1_inflation"] > 0.0


def test_candidate_builder_rejects_unknown_models():
    with pytest.raises(ValueError, match="Unknown candidate model"):
        build_candidate_pipeline("mystery_model", random_state=1)


def test_candidate_builder_covers_the_dummy():
    pipeline = build_candidate_pipeline("most_frequent_dummy", random_state=1)
    from ticket_leakage.pipeline import MODEL_STEP

    assert pipeline.named_steps[MODEL_STEP].strategy == "most_frequent"


def test_all_missing_labels_are_rejected():
    frame = generate_tickets(n_rows=80, seed=1)
    frame[TARGET_COLUMN] = None
    with pytest.raises(ValueError):
        run_experiment(frame=frame, seed=1)


def test_result_contains_class_proportions(experiment_result):
    data = experiment_result.to_dict()
    proportions = data["audit"]["class_proportions"]
    assert set(proportions) == set(CATEGORY_LABELS)
    assert sum(proportions.values()) == pytest.approx(1.0, abs=1e-4)
