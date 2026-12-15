"""Tests for metrics and the accuracy-is-misleading argument."""

from __future__ import annotations

import json

import pytest

from ticket_leakage.config import CATEGORY_LABELS
from ticket_leakage.evaluate import (
    accuracy_is_misleading,
    classification_metrics,
    evaluate_pipeline,
    majority_baseline_accuracy,
    recommend_primary_metric,
)
from ticket_leakage.pipeline import build_dummy_pipeline, feature_frame, target_vector


def test_perfect_predictions_score_one():
    labels = list(CATEGORY_LABELS)
    metrics = classification_metrics(labels, labels)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["n_samples"] == 5
    assert metrics["confusion_matrix"] == [
        [1 if i == j else 0 for j in range(5)] for i in range(5)
    ]


def test_metrics_include_all_categories():
    labels = list(CATEGORY_LABELS) + ["billing", "other"]
    predictions = labels[:]
    metrics = classification_metrics(labels, predictions)
    assert set(metrics["per_class"]) == set(CATEGORY_LABELS)
    assert metrics["labels"] == list(CATEGORY_LABELS)
    supports = sum(
        detail["support"] for detail in metrics["per_class"].values()
    )
    assert supports == len(labels)


def test_confusion_matrix_rows_sum_to_support():
    labels = ["billing", "billing", "technical", "account", "other"]
    predictions = ["billing", "technical", "technical", "account", "billing"]
    metrics = classification_metrics(labels, predictions)
    matrix = metrics["confusion_matrix"]
    row_sums = [sum(row) for row in matrix]
    supports = [
        metrics["per_class"][label]["support"] for label in CATEGORY_LABELS
    ]
    assert row_sums == supports
    assert sum(row_sums) == len(labels)


def test_imbalanced_dummy_accuracy_is_misleading():
    y_true = ["billing"] * 90 + ["technical"] * 10
    y_pred = ["billing"] * 100
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["macro_f1"] < 0.55
    assert metrics["majority_baseline_accuracy"] == pytest.approx(0.9)
    assert metrics["per_class"]["technical"]["f1"] == 0.0


def test_majority_baseline_accuracy():
    assert majority_baseline_accuracy(["a", "a", "b", "c"]) == pytest.approx(0.5)
    assert majority_baseline_accuracy(["a", "a", "a"]) == pytest.approx(1.0)
    assert majority_baseline_accuracy([]) == 0.0


def test_single_class_predictions_are_handled():
    metrics = classification_metrics(["billing", "billing"], ["billing", "billing"])
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] < 1.0


def test_recommend_primary_metric_for_binary_imbalance():
    assert recommend_primary_metric({"a": 0.7, "b": 0.3}) == "macro_f1"
    assert accuracy_is_misleading({"a": 0.7, "b": 0.3}) is True


def test_recommend_primary_metric_for_imbalance():
    assert recommend_primary_metric({"a": 0.8, "b": 0.1, "c": 0.1}) == "macro_f1"
    assert recommend_primary_metric({"a": 0.45, "b": 0.2, "c": 0.2, "d": 0.15}) == "macro_f1"


def test_recommend_primary_metric_for_balance():
    assert recommend_primary_metric({"a": 0.5, "b": 0.5}) == "accuracy"
    assert recommend_primary_metric({"a": 0.34, "b": 0.33, "c": 0.33}) == "accuracy"


def test_accuracy_is_misleading_thresholds():
    assert accuracy_is_misleading({"a": 0.9, "b": 0.1}) is True
    assert accuracy_is_misleading({"a": 0.5, "b": 0.5}) is False
    assert accuracy_is_misleading({"a": 0.4, "b": 0.3, "c": 0.3}) is True


def test_recommend_metric_rejects_empty_input():
    with pytest.raises(ValueError):
        recommend_primary_metric({})
    assert accuracy_is_misleading({}) is False


def test_zero_division_is_handled():
    metrics = classification_metrics(
        ["billing", "technical"], ["billing", "billing"]
    )
    assert metrics["per_class"]["technical"]["precision"] == 0.0
    assert metrics["per_class"]["technical"]["recall"] == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        classification_metrics(["a", "b"], ["a"])
    with pytest.raises(ValueError):
        classification_metrics([], [])


def test_pipeline_evaluation(prepared_tickets, split):
    train = prepared_tickets.iloc[split.train]
    test = prepared_tickets.iloc[split.test]
    pipeline = build_dummy_pipeline(random_state=1)
    pipeline.fit(feature_frame(train), target_vector(train))
    metrics = evaluate_pipeline(pipeline, feature_frame(test), target_vector(test))
    assert metrics["n_samples"] == len(test)
    assert set(metrics["per_class"]) == set(CATEGORY_LABELS)


def test_metrics_are_json_serializable():
    metrics = classification_metrics(
        ["billing", "technical", "account"], ["billing", "account", "account"]
    )
    json.dumps(metrics, allow_nan=False)
