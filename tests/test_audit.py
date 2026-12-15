"""Tests for Task B: audit findings and leakage detection."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ticket_leakage.audit import audit_dataset, detect_leakage
from ticket_leakage.config import (
    CATEGORY_LABELS,
    ID_COLUMN,
    LEGITIMATE_FEATURES,
    TARGET_COLUMN,
)

EXPECTED_LEAKAGE = {
    "ticket_id",
    "assigned_team",
    "status",
    "resolution_time_hours",
    "resolution_note",
    "closed_at",
}


def test_audit_counts_match_raw_frame(raw_tickets):
    report = audit_dataset(raw_tickets)
    labeled = raw_tickets[TARGET_COLUMN].dropna()
    assert report.n_rows == len(raw_tickets)
    assert report.n_columns == raw_tickets.shape[1]
    assert report.missing_labels == int(raw_tickets[TARGET_COLUMN].isna().sum())
    assert sum(report.class_counts.values()) == len(labeled)
    assert list(report.class_counts) == list(CATEGORY_LABELS)
    assert sum(report.class_proportions.values()) == pytest.approx(1.0, abs=1e-5)


def test_audit_duplicate_counts(raw_tickets):
    report = audit_dataset(raw_tickets)
    assert report.duplicate_rows == int(raw_tickets.duplicated().sum())
    assert report.duplicate_ticket_ids == int(
        raw_tickets[ID_COLUMN].duplicated(keep=False).sum()
    )
    assert report.duplicate_rows > 0
    assert report.duplicate_ticket_ids > 0


def test_audit_missing_value_counts(raw_tickets):
    report = audit_dataset(raw_tickets)
    for column in ("priority", "customer_tier", "customer_tenure_days"):
        assert report.missing_values[column] == int(raw_tickets[column].isna().sum())


def test_audit_flags_every_planted_leakage_column(raw_tickets):
    report = audit_dataset(raw_tickets)
    assert EXPECTED_LEAKAGE.issubset(set(report.flagged_columns()))


def test_leakage_kinds_are_classified(raw_tickets):
    report = audit_dataset(raw_tickets)
    kinds = {finding.column: finding.kind for finding in report.leakage_findings}
    assert kinds["ticket_id"] == "identifier"
    assert kinds["assigned_team"] == "post_outcome"
    assert kinds["status"] == "post_outcome"
    assert kinds["resolution_time_hours"] == "post_outcome"
    assert kinds["resolution_note"] == "post_outcome_text"
    assert kinds["closed_at"] == "post_outcome"


def test_audit_never_flags_legitimate_features(raw_tickets):
    report = audit_dataset(raw_tickets)
    assert set(LEGITIMATE_FEATURES).isdisjoint(report.flagged_columns())


def test_audit_warnings_cover_the_required_risks(raw_tickets):
    report = audit_dataset(raw_tickets)
    joined = " ".join(report.warnings).lower()
    assert "missing" in joined
    assert "duplicate" in joined
    assert "leakage" in joined
    assert "imbalance" in joined or "imbalanced" in joined


def test_audit_report_is_json_serializable(raw_tickets):
    report = audit_dataset(raw_tickets)
    encoded = json.dumps(report.to_dict(), allow_nan=False)
    assert "leakage_findings" in encoded
    assert "class_counts" in encoded


def test_audit_rejects_frame_without_target():
    frame = pd.DataFrame({"subject": ["a", "b"]})
    with pytest.raises(ValueError):
        audit_dataset(frame)


def test_audit_summary_is_readable(raw_tickets):
    summary = audit_dataset(raw_tickets).summary()
    assert "Rows:" in summary
    assert "Class counts:" in summary
    assert "Leakage candidates:" in summary
    assert "assigned_team" in summary


def test_auto_detects_categorical_target_proxy():
    labels = ["billing", "technical"] * 60
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: labels,
            "internal_route": [
                "billing_queue" if label == "billing" else "tech_queue"
                for label in labels
            ],
            "channel": ["email", "chat"] * 60,
        }
    )
    report = audit_dataset(frame)
    flagged = {finding.column for finding in report.leakage_findings}
    assert "internal_route" in flagged
    assert "channel" not in flagged


def test_auto_detects_numeric_target_proxy():
    rng = np.random.default_rng(3)
    labels = ["billing", "technical"] * 50
    hidden = [
        5.0 + rng.normal(0, 0.01) if label == "billing" else 40.0 + rng.normal(0, 0.01)
        for label in labels
    ]
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: labels,
            "hidden_priority_score": hidden,
            "region": ["north", "south"] * 50,
        }
    )
    report = audit_dataset(frame)
    findings = {finding.column: finding for finding in report.leakage_findings}
    assert "hidden_priority_score" in findings
    assert findings["hidden_priority_score"].kind == "target_proxy"
    assert findings["hidden_priority_score"].evidence["eta_squared"] > 0.9


def test_auto_detects_near_unique_identifier():
    labels = ["billing", "technical"] * 50
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: labels,
            "external_reference": ["REF-{:04d}".format(i) for i in range(100)],
        }
    )
    report = audit_dataset(frame)
    kinds = {finding.column: finding.kind for finding in report.leakage_findings}
    assert kinds.get("external_reference") == "identifier"


def test_clean_frame_produces_no_risk_warnings():
    labels = [CATEGORY_LABELS[index % 3] for index in range(90)]
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: labels,
            "channel": ["email", "chat", "phone"] * 30,
            "subject": ["ticket {} subject".format(i) for i in range(90)],
            "description": ["ticket {} description".format(i) for i in range(90)],
        }
    )
    report = audit_dataset(frame)
    assert report.leakage_findings == ()
    assert report.warnings == ()


def test_detect_leakage_handles_empty_frame():
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: pd.Series([], dtype=object),
            "assigned_team": pd.Series([], dtype=object),
        }
    )
    report = audit_dataset(frame)
    assert report.n_rows == 0
    assert report.missing_labels == 0
    assert "assigned_team" in report.flagged_columns()


def test_audit_dates_are_recorded(raw_tickets):
    report = audit_dataset(raw_tickets)
    assert report.date_min is not None
    assert report.date_max is not None
    assert report.date_min < report.date_max


def test_audit_detection_function_returns_findings(raw_tickets):
    labeled = raw_tickets.loc[raw_tickets[TARGET_COLUMN].notna()]
    findings = detect_leakage(raw_tickets, labeled)
    assert findings
    assert all(finding.reason for finding in findings)
