"""Tests for label/duplicate preparation before splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticket_leakage.config import TARGET_COLUMN
from ticket_leakage.preparation import prepare_modeling_data


def test_missing_labels_are_dropped_before_deduplication():
    frame = pd.DataFrame(
        {
            "ticket_id": ["T-1", "T-2", "T-3", "T-4", "T-5"],
            "subject": ["same", "same", "different", "missing", "same"],
            "description": ["same", "same", "different", "missing", "same"],
            "created_at": pd.to_datetime(["2025-01-01"] * 5),
            "channel": ["email"] * 5,
            "priority": ["low"] * 5,
            "customer_tier": ["free"] * 5,
            "region": ["north"] * 5,
            "customer_tenure_days": [10.0] * 5,
            "prior_ticket_count": [1.0] * 5,
            TARGET_COLUMN: ["billing", np.nan, "technical", np.nan, "billing"],
        }
    )
    modeling, report = prepare_modeling_data(frame)
    assert report.rows_in == 5
    assert report.rows_missing_label == 2
    assert report.rows_duplicate == 1
    assert report.rows_out == 2
    assert list(modeling[TARGET_COLUMN]) == ["billing", "technical"]
    assert modeling.index.tolist() == [0, 1]


def test_prepare_rejects_missing_target_column():
    frame = pd.DataFrame({"subject": ["a", "b"]})
    with pytest.raises(ValueError):
        prepare_modeling_data(frame)


def test_prepare_rejects_frame_without_signature_columns():
    frame = pd.DataFrame({TARGET_COLUMN: ["billing", "technical"]})
    with pytest.raises(ValueError):
        prepare_modeling_data(frame)


def test_prepare_report_serializes():
    frame = pd.DataFrame(
        {
            "subject": ["a", "b"],
            "description": ["a", "b"],
            TARGET_COLUMN: ["billing", None],
        }
    )
    _modeling, report = prepare_modeling_data(frame)
    payload = report.to_dict()
    assert payload["rows_out"] == 1
    assert payload["missing_label_share"] == 0.5
    assert payload["duplicate_share"] == 0.0
