"""Tests for the deterministic synthetic ticket export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticket_leakage.config import (
    CATEGORY_LABELS,
    ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from ticket_leakage.data import generate_tickets, load_dataset, save_dataset

EXPECTED_COLUMNS = [
    ID_COLUMN,
    TIME_COLUMN,
    "subject",
    "description",
    "channel",
    "priority",
    "customer_tier",
    "region",
    "customer_tenure_days",
    "prior_ticket_count",
    TARGET_COLUMN,
    "assigned_team",
    "status",
    "resolution_time_hours",
    "resolution_note",
    "closed_at",
]


def test_generated_shape_has_planted_duplicates():
    frame = generate_tickets(n_rows=600, seed=7)
    expected_duplicates = max(2, 600 // 40)
    assert len(frame) == 600 + expected_duplicates
    assert list(frame.columns) == EXPECTED_COLUMNS


def test_generation_is_deterministic():
    first = generate_tickets(n_rows=140, seed=11)
    second = generate_tickets(n_rows=140, seed=11)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_data():
    first = generate_tickets(n_rows=140, seed=11)
    second = generate_tickets(n_rows=140, seed=12)
    assert not first.equals(second)


def test_categories_are_expected_labels(raw_tickets):
    observed = set(raw_tickets[TARGET_COLUMN].dropna())
    assert observed <= set(CATEGORY_LABELS)
    assert observed == set(CATEGORY_LABELS)


def test_target_contains_missing_labels(raw_tickets):
    missing = int(raw_tickets[TARGET_COLUMN].isna().sum())
    assert missing == max(2, 600 // 35)


def test_planted_duplicate_records(raw_tickets):
    assert int(raw_tickets.duplicated().sum()) > 0
    assert int(raw_tickets[ID_COLUMN].duplicated(keep=False).sum()) > 0


def test_operational_columns_have_missing_values(raw_tickets):
    for column in (
        "priority",
        "customer_tier",
        "customer_tenure_days",
        "prior_ticket_count",
    ):
        assert raw_tickets[column].isna().any(), column


def test_leakage_columns_are_present(raw_tickets):
    for column in (
        "assigned_team",
        "status",
        "resolution_time_hours",
        "resolution_note",
        "closed_at",
    ):
        assert column in raw_tickets.columns


def test_closed_at_never_precedes_created_at(raw_tickets):
    closed = raw_tickets["closed_at"].notna()
    assert closed.any()
    assert (
        raw_tickets.loc[closed, "closed_at"]
        >= raw_tickets.loc[closed, TIME_COLUMN]
    ).all()


def test_resolution_hours_only_missing_for_open_tickets(raw_tickets):
    open_rows = raw_tickets["status"] == "open"
    assert open_rows.any()
    assert raw_tickets.loc[open_rows, "resolution_time_hours"].isna().all()
    assert raw_tickets.loc[~open_rows, "resolution_time_hours"].notna().all()


def test_text_fields_are_non_empty(raw_tickets):
    assert (raw_tickets["subject"].astype(str).str.len() > 0).all()
    assert (raw_tickets["description"].astype(str).str.len() > 0).all()
    assert raw_tickets["description"].astype(str).str.len().min() > 10


def test_created_at_is_datetime(raw_tickets):
    assert pd.api.types.is_datetime64_any_dtype(raw_tickets[TIME_COLUMN])
    assert pd.api.types.is_datetime64_any_dtype(raw_tickets["closed_at"])


def test_save_and_load_roundtrip(tmp_path):
    frame = generate_tickets(n_rows=120, seed=3)
    path = save_dataset(frame, tmp_path / "tickets.csv")
    loaded = load_dataset(path)

    assert len(loaded) == len(frame)
    assert list(loaded.columns) == list(frame.columns)
    assert int(loaded[TARGET_COLUMN].isna().sum()) == int(
        frame[TARGET_COLUMN].isna().sum()
    )
    assert pd.api.types.is_datetime64_any_dtype(loaded[TIME_COLUMN])
    pd.testing.assert_series_equal(
        loaded[TARGET_COLUMN],
        frame[TARGET_COLUMN],
        check_dtype=False,
        check_names=False,
    )


def test_generate_rejects_small_requests():
    with pytest.raises(ValueError):
        generate_tickets(n_rows=59, seed=1)


def test_generate_rejects_non_integer_seed():
    with pytest.raises(ValueError):
        generate_tickets(n_rows=100, seed="abc")  # type: ignore[arg-type]


def test_load_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_rejects_dataset_without_target(tmp_path):
    path = tmp_path / "no_target.csv"
    pd.DataFrame({"subject": ["a"], "description": ["b"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError):
        load_dataset(path)


def test_resolution_time_is_numeric(raw_tickets):
    assert pd.api.types.is_numeric_dtype(raw_tickets["resolution_time_hours"])
    values = raw_tickets["resolution_time_hours"].dropna()
    assert (values > 0).all()
    assert np.isfinite(values).all()
