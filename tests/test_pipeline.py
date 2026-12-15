"""Tests for Task C: the leakage guard and train-only preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticket_leakage.config import (
    CATEGORY_LABELS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from ticket_leakage.pipeline import (
    CAT_ENCODER_STEP,
    CAT_STEP,
    LeakageError,
    NUM_IMPUTER_STEP,
    NUM_SCALER_STEP,
    NUM_STEP,
    PREPROCESS_STEP,
    TEXT_STEP,
    TEXT_TFIDF_STEP,
    FeatureSet,
    TextCombiner,
    assert_no_leakage,
    build_baseline_pipeline,
    build_dummy_pipeline,
    build_leakage_demo_pipeline,
    build_pipeline,
    clean_feature_set,
    feature_frame,
    leaky_feature_set,
    make_logistic_estimator,
    preprocessor_fit_evidence,
    target_vector,
)


@pytest.mark.parametrize(
    "column",
    [
        "ticket_id",
        "assigned_team",
        "status",
        "resolution_time_hours",
        "resolution_note",
        "closed_at",
    ],
)
def test_guard_blocks_every_registered_leakage_column(column):
    with pytest.raises(LeakageError):
        assert_no_leakage(FeatureSet(numeric=(column,)))


def test_guard_blocks_the_target():
    with pytest.raises(LeakageError):
        assert_no_leakage(FeatureSet(categorical=(TARGET_COLUMN,)))


def test_guard_blocks_the_timestamp_reserved_for_splitting():
    with pytest.raises(LeakageError):
        assert_no_leakage(FeatureSet(numeric=("created_at",)))


def test_guard_allows_the_clean_feature_set():
    assert_no_leakage(clean_feature_set())


def test_guard_reports_why_the_column_leaks():
    with pytest.raises(LeakageError) as error:
        assert_no_leakage(FeatureSet(categorical=("assigned_team",)))
    message = str(error.value)
    assert "assigned_team" in message
    assert "post_outcome" in message
    assert "triage" in message


def test_build_pipeline_enforces_the_guard():
    with pytest.raises(LeakageError):
        build_pipeline(
            make_logistic_estimator(1),
            FeatureSet(categorical=("assigned_team",)),
        )


def test_feature_set_rejects_cross_group_duplicates():
    with pytest.raises(ValueError):
        FeatureSet(
            numeric=("customer_tenure_days",),
            categorical=("customer_tenure_days",),
        )


def test_feature_frame_selects_only_allowed_columns(prepared_tickets):
    features = feature_frame(prepared_tickets)
    expected = clean_feature_set().all_features()
    assert list(features.columns) == list(expected)
    assert TARGET_COLUMN not in features.columns
    assert "assigned_team" not in features.columns
    assert "ticket_id" not in features.columns


def test_feature_frame_rejects_missing_columns(prepared_tickets):
    frame = prepared_tickets.drop(columns=["description"])
    with pytest.raises(ValueError):
        feature_frame(frame)


def test_target_vector_returns_labels(prepared_tickets):
    values = target_vector(prepared_tickets)
    assert len(values) == len(prepared_tickets)
    assert set(values) <= set(CATEGORY_LABELS)


def test_pipeline_fits_and_predicts(prepared_tickets, split, clean_pipeline):
    test_frame = prepared_tickets.iloc[split.test]
    predictions = clean_pipeline.predict(feature_frame(test_frame))
    assert len(predictions) == len(test_frame)
    assert set(predictions) <= set(CATEGORY_LABELS)


def test_preprocessing_is_fitted_only_on_train(prepared_tickets, split, clean_pipeline):
    train = prepared_tickets.iloc[split.train]
    evidence = preprocessor_fit_evidence(clean_pipeline, train)
    assert evidence["train_rows"] == len(train)
    assert evidence["test_rows_seen_during_fit"] == 0
    assert evidence["numeric_statistics_match_train"] is True
    assert evidence["scaler_means_match_imputed_train"] is True
    assert evidence["categories_from_train_only"] is True
    assert evidence["text_vocabulary_size"] > 0


def test_imputer_statistics_equal_train_medians(prepared_tickets, split, clean_pipeline):
    train = prepared_tickets.iloc[split.train]
    evidence = preprocessor_fit_evidence(clean_pipeline, train)
    for column in NUMERIC_FEATURES:
        assert evidence["numeric_imputer_statistics"][column] == pytest.approx(
            evidence["expected_train_medians"][column]
        )
        expected = float(np.nanmedian(train[column].to_numpy(dtype=float)))
        assert evidence["numeric_imputer_statistics"][column] == pytest.approx(
            expected
        )


def test_encoder_categories_equal_train_categories(
    prepared_tickets, split, clean_pipeline
):
    train = prepared_tickets.iloc[split.train]
    evidence = preprocessor_fit_evidence(clean_pipeline, train)
    for column in CATEGORICAL_FEATURES:
        expected = sorted(train[column].dropna().astype(str).unique().tolist())
        assert evidence["train_categories"][column] == expected
        assert evidence["categorical_categories"][column] == expected


def test_imputer_ignores_test_outliers():
    """A test-only extreme value must not influence imputation or scaling."""
    train = pd.DataFrame(
        {
            "customer_tenure_days": [10.0, 20.0, 30.0, np.nan],
            "prior_ticket_count": [1.0, 2.0, 1.0, 2.0],
            "channel": ["email", "chat", "email", "chat"],
            "priority": ["low", "high", "low", "high"],
            "customer_tier": ["free", "pro", "free", "pro"],
            "region": ["north", "south", "north", "south"],
            "subject": ["charged twice", "app crash", "refund missing", "login bug"],
            "description": [
                "billing issue",
                "technical problem",
                "billing issue",
                "technical problem",
            ],
            TARGET_COLUMN: ["billing", "technical", "billing", "technical"],
        }
    )
    test = train.copy()
    test["customer_tenure_days"] = [1000.0, 2000.0, 3000.0, 4000.0]
    test["prior_ticket_count"] = [100.0, 200.0, 300.0, 400.0]

    pipeline = build_baseline_pipeline(random_state=1, tfidf_min_df=1)
    pipeline.fit(feature_frame(train), target_vector(train))
    preprocessor = pipeline.named_steps[PREPROCESS_STEP]
    imputer = preprocessor.named_transformers_[NUM_STEP].named_steps[
        NUM_IMPUTER_STEP
    ]
    scaler = preprocessor.named_transformers_[NUM_STEP].named_steps[
        NUM_SCALER_STEP
    ]

    assert imputer.statistics_[0] == pytest.approx(20.0)
    assert imputer.statistics_[1] == pytest.approx(1.5)
    assert scaler.mean_[0] == pytest.approx((10.0 + 20.0 + 30.0 + 20.0) / 4.0)

    full_median = float(
        np.nanmedian(
            pd.concat([train["customer_tenure_days"], test["customer_tenure_days"]]).to_numpy(
                dtype=float
            )
        )
    )
    assert imputer.statistics_[0] != pytest.approx(full_median)
    pipeline.predict(feature_frame(test))


def test_unseen_category_is_ignored_at_transform(prepared_tickets, split, clean_pipeline):
    test_frame = prepared_tickets.iloc[split.test].copy()
    test_frame["channel"] = "skyphone"

    preprocessor = clean_pipeline.named_steps[PREPROCESS_STEP]
    encoder = preprocessor.named_transformers_[CAT_STEP].named_steps[
        CAT_ENCODER_STEP
    ]
    before = [list(categories) for categories in encoder.categories_]
    predictions = clean_pipeline.predict(feature_frame(test_frame))
    after = [list(categories) for categories in encoder.categories_]

    assert len(predictions) == len(test_frame)
    assert before == after
    for column_categories in encoder.categories_:
        assert "skyphone" not in [str(value) for value in column_categories]


def test_all_missing_row_can_be_scored(prepared_tickets, split, clean_pipeline):
    test_frame = prepared_tickets.iloc[split.test].head(2).copy()
    for column in (
        "customer_tenure_days",
        "prior_ticket_count",
        "priority",
        "customer_tier",
    ):
        test_frame[column] = np.nan
    predictions = clean_pipeline.predict(feature_frame(test_frame))
    assert len(predictions) == 2


def test_observing_test_data_does_not_change_fitted_state(
    prepared_tickets, split, clean_pipeline
):
    preprocessor = clean_pipeline.named_steps[PREPROCESS_STEP]
    imputer = preprocessor.named_transformers_[NUM_STEP].named_steps[
        NUM_IMPUTER_STEP
    ]
    encoder = preprocessor.named_transformers_[CAT_STEP].named_steps[
        CAT_ENCODER_STEP
    ]
    vectorizer = preprocessor.named_transformers_[TEXT_STEP].named_steps[
        TEXT_TFIDF_STEP
    ]
    stats_before = np.array(imputer.statistics_, copy=True)
    categories_before = [list(values) for values in encoder.categories_]
    vocabulary_before = dict(vectorizer.vocabulary_)

    test_frame = prepared_tickets.iloc[split.test]
    clean_pipeline.predict(feature_frame(test_frame))
    clean_pipeline.predict(feature_frame(test_frame))

    assert np.array_equal(imputer.statistics_, stats_before)
    assert categories_before == [list(values) for values in encoder.categories_]
    assert vocabulary_before == vectorizer.vocabulary_


def test_text_vocabulary_is_learned_from_train_only():
    train = pd.DataFrame(
        {
            "customer_tenure_days": [10.0, 20.0, 30.0, 40.0],
            "prior_ticket_count": [1.0, 2.0, 1.0, 2.0],
            "channel": ["email", "chat", "email", "chat"],
            "priority": ["low", "high", "low", "high"],
            "customer_tier": ["free", "pro", "free", "pro"],
            "region": ["north", "south", "north", "south"],
            "subject": ["charged twice", "app crash", "refund missing", "login bug"],
            "description": [
                "billing issue",
                "technical problem",
                "billing issue",
                "technical problem",
            ],
            TARGET_COLUMN: ["billing", "technical", "billing", "technical"],
        }
    )
    test = train.copy()
    test["subject"] = "zzzunseen token"
    test["description"] = "zzzunseen token"

    pipeline = build_baseline_pipeline(random_state=1, tfidf_min_df=1)
    pipeline.fit(feature_frame(train), target_vector(train))
    vectorizer = (
        pipeline.named_steps[PREPROCESS_STEP]
        .named_transformers_[TEXT_STEP]
        .named_steps[TEXT_TFIDF_STEP]
    )
    assert "zzzunseen" not in vectorizer.vocabulary_
    predictions = pipeline.predict(feature_frame(test))
    assert len(predictions) == len(test)
    assert "zzzunseen" not in vectorizer.vocabulary_


def test_dummy_pipeline_predicts_the_majority_class(prepared_tickets, split):
    train = prepared_tickets.iloc[split.train]
    pipeline = build_dummy_pipeline(random_state=1)
    pipeline.fit(feature_frame(train), target_vector(train))
    predictions = pipeline.predict(
        feature_frame(prepared_tickets.iloc[split.test])
    )
    assert len(set(predictions)) == 1
    assert predictions[0] == train[TARGET_COLUMN].mode().iloc[0]


def test_evidence_detects_statistics_from_another_frame(
    prepared_tickets,
):
    frame = prepared_tickets.head(80).copy()
    pipeline = build_baseline_pipeline(random_state=3, tfidf_min_df=1)
    pipeline.fit(feature_frame(frame), target_vector(frame))

    shifted = frame.copy()
    shifted["customer_tenure_days"] = shifted["customer_tenure_days"] + 1000.0
    evidence = preprocessor_fit_evidence(pipeline, shifted)
    assert evidence["numeric_statistics_match_train"] is False


def test_leaky_demo_pipeline_is_explicitly_opt_in():
    features = leaky_feature_set()
    with pytest.raises(LeakageError):
        build_pipeline(make_logistic_estimator(1), features)
    pipeline = build_leakage_demo_pipeline(random_state=1)
    assert pipeline is not None
    for column in ("assigned_team", "status", "resolution_time_hours", "resolution_note"):
        assert column in features.all_features()


def test_text_combiner_supports_ndarray_input():
    combiner = TextCombiner(separator=" | ")
    matrix = np.array([["alpha", None], ["beta", "gamma"]], dtype=object)
    combined = combiner.fit_transform(matrix)
    assert list(combined) == ["alpha | ", "beta | gamma"]
    assert combiner.n_features_in_ == 2


def test_text_combiner_rejects_invalid_shapes():
    with pytest.raises(ValueError):
        TextCombiner().fit_transform(np.array(["alpha", "beta"]))
    with pytest.raises(ValueError):
        TextCombiner().fit_transform(np.empty((2, 0), dtype=object))
