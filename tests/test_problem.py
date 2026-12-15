"""Tests for Task A: the validated problem specification."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ticket_leakage.config import (
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
)
from ticket_leakage.problem import (
    ProblemSpecificationError,
    dataset_class_labels,
    default_problem_specification,
    feature_policy,
)


def test_default_specification_is_valid():
    spec = default_problem_specification()
    assert spec.violations() == []
    spec.assert_valid()


def test_target_and_metric_align_with_problem():
    spec = default_problem_specification()
    assert spec.target == TARGET_COLUMN
    assert spec.primary_metric == "macro_f1"
    assert "macro" in spec.metric_rationale.lower()
    assert "imbalanced" in spec.metric_rationale.lower()
    assert spec.numeric_features
    assert spec.categorical_features
    assert spec.text_features


def test_prediction_time_is_before_outcome():
    spec = default_problem_specification()
    text = (spec.prediction_time + " " + spec.unit_of_prediction).lower()
    assert "creation" in text
    assert "before" in text
    assert "resolution" in text


def test_excluded_features_cover_all_leakage_columns():
    spec = default_problem_specification()
    assert set(LEAKAGE_COLUMNS) <= set(spec.excluded_features)
    assert set(spec.allowed_features()).isdisjoint(spec.excluded_features)


def test_accuracy_only_is_rejected():
    spec = replace(default_problem_specification(), primary_metric="accuracy")
    problems = spec.violations()
    assert any("accuracy alone" in problem for problem in problems)
    with pytest.raises(ProblemSpecificationError):
        spec.assert_valid()


def test_leakage_feature_in_allowed_features_is_rejected():
    spec = default_problem_specification()
    bad = replace(
        spec, numeric_features=spec.numeric_features + ("resolution_time_hours",)
    )
    problems = bad.violations()
    assert any("leakage columns used as features" in problem for problem in problems)


def test_target_cannot_be_a_feature():
    spec = default_problem_specification()
    bad = replace(spec, categorical_features=spec.categorical_features + (TARGET_COLUMN,))
    problems = bad.violations()
    assert any("target must never" in problem for problem in problems)


def test_prediction_time_must_be_stated():
    bad = replace(default_problem_specification(), prediction_time="")
    assert any("prediction_time" in problem for problem in bad.violations())


def test_unit_of_prediction_must_be_stated():
    bad = replace(default_problem_specification(), unit_of_prediction="one row")
    assert any("unit_of_prediction" in problem for problem in bad.violations())


def test_success_metric_must_be_quantified():
    bad = replace(
        default_problem_specification(),
        success_metric="improve the support experience",
    )
    assert any("measurable threshold" in problem for problem in bad.violations())


def test_unsupported_primary_metric_is_rejected():
    bad = replace(default_problem_specification(), primary_metric="roc_auc")
    assert any("primary_metric must be one of" in problem for problem in bad.violations())


def test_unsupported_secondary_metric_is_rejected():
    bad = replace(
        default_problem_specification(),
        secondary_metrics=("magic_score",),
    )
    assert any("unsupported secondary metrics" in problem for problem in bad.violations())


def test_secondary_metric_cannot_repeat_primary():
    bad = replace(
        default_problem_specification(),
        secondary_metrics=("macro_f1",),
    )
    assert any("repeat the primary" in problem for problem in bad.violations())


def test_specification_serializes_to_json():
    payload = default_problem_specification().to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert "macro_f1" in encoded
    assert payload["target"] == TARGET_COLUMN
    assert len(payload["allowed_features"]) == 8


def test_feature_policy_documents_leakage():
    policy = feature_policy()
    assert "assigned_team" in policy["leakage_columns"]
    assert policy["leakage_columns"]["resolution_time_hours"]["kind"] == "post_outcome"
    assert set(policy["legitimate_features"]).isdisjoint(
        policy["leakage_columns"]
    )


def test_dataset_labels_are_five():
    assert len(dataset_class_labels()) == 5
