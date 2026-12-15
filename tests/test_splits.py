"""Tests for Task C: split integrity, reproducibility and duplicate safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticket_leakage.config import (
    CATEGORY_LABELS,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from ticket_leakage.splits import (
    SplitIndices,
    assert_disjoint,
    assert_no_cross_split_duplicates,
    content_signature,
    find_cross_split_duplicates,
    stratified_split,
    summarize_split,
    time_based_split,
)


def test_split_covers_every_row_exactly_once(prepared_tickets, split):
    joined = np.concatenate([split.train, split.val, split.test])
    assert len(joined) == len(prepared_tickets)
    assert sorted(joined.tolist()) == list(range(len(prepared_tickets)))
    assert_disjoint([split.train, split.val, split.test])


def test_split_sizes_are_requested_fractions(prepared_tickets, split):
    sizes = split.sizes()
    assert sum(sizes.values()) == len(prepared_tickets)
    assert abs(sizes["test"] / len(prepared_tickets) - 0.2) < 0.02
    assert abs(sizes["val"] / len(prepared_tickets) - 0.2) < 0.02


def test_stratification_keeps_all_categories(prepared_tickets, split):
    for name in ("train", "val", "test"):
        subset = prepared_tickets.iloc[getattr(split, name)]
        assert set(subset[TARGET_COLUMN]) == set(CATEGORY_LABELS)


def test_stratification_keeps_class_proportions(prepared_tickets, split):
    overall = prepared_tickets[TARGET_COLUMN].value_counts(normalize=True)
    for name in ("train", "val", "test"):
        subset = prepared_tickets.iloc[getattr(split, name)]
        shares = subset[TARGET_COLUMN].value_counts(normalize=True)
        for label in CATEGORY_LABELS:
            assert abs(float(shares[label]) - float(overall[label])) < 0.05


def test_split_is_reproducible(prepared_tickets):
    first = stratified_split(prepared_tickets, seed=99)
    second = stratified_split(prepared_tickets, seed=99)
    for name in ("train", "val", "test"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert first.index_fingerprint() == second.index_fingerprint()


def test_different_seed_changes_split(prepared_tickets):
    first = stratified_split(prepared_tickets, seed=99)
    second = stratified_split(prepared_tickets, seed=100)
    assert not np.array_equal(first.train, second.train)
    assert first.index_fingerprint() != second.index_fingerprint()


def test_invalid_fractions_are_rejected(prepared_tickets):
    with pytest.raises(ValueError):
        stratified_split(prepared_tickets, val_size=0.6, test_size=0.5)
    with pytest.raises(ValueError):
        stratified_split(prepared_tickets, val_size=-0.1, test_size=0.2)
    with pytest.raises(ValueError):
        stratified_split(prepared_tickets, val_size=0.0, test_size=0.2)


def test_missing_labels_are_rejected():
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: ["billing", "technical", None, "billing", "other"],
        }
    )
    with pytest.raises(ValueError):
        stratified_split(frame, seed=1)


def test_small_classes_are_rejected():
    frame = pd.DataFrame(
        {
            TARGET_COLUMN: ["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 2,
        }
    )
    with pytest.raises(ValueError):
        stratified_split(frame, seed=1)


def test_time_split_is_chronological(prepared_tickets):
    split = time_based_split(prepared_tickets, val_size=0.2, test_size=0.2, seed=5)
    train_times = prepared_tickets.iloc[split.train][TIME_COLUMN]
    val_times = prepared_tickets.iloc[split.val][TIME_COLUMN]
    test_times = prepared_tickets.iloc[split.test][TIME_COLUMN]
    assert train_times.max() <= val_times.min()
    assert val_times.max() <= test_times.min()


def test_time_split_sizes_and_coverage(prepared_tickets):
    split = time_based_split(prepared_tickets, val_size=0.2, test_size=0.2)
    sizes = split.sizes()
    assert sizes["train"] > sizes["val"] > 0
    assert sizes["test"] > 0
    assert sum(sizes.values()) == len(prepared_tickets)
    assert abs(sizes["test"] / len(prepared_tickets) - 0.2) < 0.02
    assert_disjoint([split.train, split.val, split.test])


def test_time_split_allows_pure_holdout(prepared_tickets):
    split = time_based_split(prepared_tickets, val_size=0.0, test_size=0.3)
    assert len(split.val) == 0
    assert len(split.test) > 0
    assert len(split.train) + len(split.test) == len(prepared_tickets)
    train_times = prepared_tickets.iloc[split.train][TIME_COLUMN]
    test_times = prepared_tickets.iloc[split.test][TIME_COLUMN]
    assert train_times.max() <= test_times.min()


def test_time_split_requires_datetime_column():
    frame = pd.DataFrame({TIME_COLUMN: ["2025-01-01", "2025-01-02"], "x": [1, 2]})
    with pytest.raises(ValueError):
        time_based_split(frame)


def test_summarize_split_reports_integrity(prepared_tickets, split):
    summary = summarize_split(
        prepared_tickets, split, justification="test justification"
    )
    assert summary["sizes"] == split.sizes()
    assert summary["overlap_free"] is True
    assert summary["cross_split_duplicate_signatures"] == 0
    assert summary["justification"] == "test justification"
    assert summary["index_fingerprint"] == split.index_fingerprint()
    for name in ("train", "val", "test"):
        assert sum(summary["class_counts"][name].values()) == summary["sizes"][name]
        assert set(summary["class_counts"][name]) == set(CATEGORY_LABELS)


def test_summarize_split_fingerprint_is_stable(prepared_tickets, split):
    first = summarize_split(prepared_tickets, split)
    second = summarize_split(prepared_tickets, split)
    assert first == second


def test_no_cross_split_duplicates_in_prepared_data(prepared_tickets, split):
    assert find_cross_split_duplicates(prepared_tickets, split) == {}
    assert_no_cross_split_duplicates(prepared_tickets, split)


def test_cross_split_duplicate_detection_and_guard():
    frame = pd.DataFrame(
        {
            "subject": ["gamma", "beta", "gamma", "delta"],
            "description": ["three", "two", "three", "four"],
            TIME_COLUMN: pd.to_datetime(
                [
                    "2025-01-03",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                ]
            ),
            "channel": ["email"] * 4,
            "priority": ["low"] * 4,
            "customer_tier": ["free"] * 4,
            "region": ["north"] * 4,
            "customer_tenure_days": [10.0] * 4,
            "prior_ticket_count": [1.0] * 4,
            TARGET_COLUMN: ["billing", "technical", "billing", "billing"],
        }
    )
    split = SplitIndices(
        train=np.array([0, 1]),
        val=np.array([], dtype=int),
        test=np.array([2, 3]),
        n_samples=4,
        strategy="manual",
        seed=1,
    )
    duplicates = find_cross_split_duplicates(frame, split)
    assert len(duplicates) == 1
    assert sorted(duplicates.values())[0] == ["test", "train"]
    with pytest.raises(ValueError):
        assert_no_cross_split_duplicates(frame, split)


def test_duplicate_signature_ignores_ticket_id():
    frame = pd.DataFrame(
        {
            "ticket_id": ["T-1", "T-2"],
            "subject": ["same", "same"],
            "description": ["same", "same"],
            TIME_COLUMN: pd.to_datetime(["2025-01-01", "2025-01-01"]),
        }
    )
    signatures = content_signature(frame)
    assert signatures.iloc[0] == signatures.iloc[1]


def test_assert_disjoint_detects_overlap():
    assert_disjoint([np.array([0, 1]), np.array([2])])
    with pytest.raises(ValueError):
        assert_disjoint([np.array([0, 1]), np.array([1, 2])])


def test_split_rejects_out_of_bounds_indices():
    with pytest.raises(ValueError):
        SplitIndices(
            train=np.array([0]),
            val=np.array([]),
            test=np.array([5]),
            n_samples=3,
            strategy="manual",
            seed=1,
        )


def test_split_rejects_overlapping_indices():
    with pytest.raises(ValueError):
        SplitIndices(
            train=np.array([0, 1]),
            val=np.array([1]),
            test=np.array([2]),
            n_samples=3,
            strategy="manual",
            seed=1,
        )


def test_split_rejects_uncovered_indices():
    with pytest.raises(ValueError):
        SplitIndices(
            train=np.array([0]),
            val=np.array([]),
            test=np.array([]),
            n_samples=3,
            strategy="manual",
            seed=1,
        )


def test_split_normalizes_integral_float_indices():
    split = SplitIndices(
        train=np.array([0.0, 1.0]),
        val=np.array([], dtype=float),
        test=np.array([2.0]),
        n_samples=3,
        strategy="manual",
        seed=1,
    )
    assert split.train.dtype.kind in "iu"
    assert split.val.dtype.kind in "iu"
    assert split.test.dtype.kind in "iu"
    assert split.sizes() == {"train": 2, "val": 0, "test": 1}


def test_split_rejects_fractional_indices():
    with pytest.raises(ValueError):
        SplitIndices(
            train=np.array([0.5]),
            val=np.array([]),
            test=np.array([1.0, 2.0]),
            n_samples=3,
            strategy="manual",
            seed=1,
        )
