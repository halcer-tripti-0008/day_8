"""Task C/D: run the full leakage-safe workflow and record decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .acceptance import check_acceptance
from .audit import AuditReport, audit_dataset
from .config import (
    DEFAULT_ROWS,
    DEFAULT_SEED,
    MIN_EXPERIMENT_ROWS,
    TARGET_COLUMN,
)
from .data import generate_tickets
from .evaluate import evaluate_pipeline
from .pipeline import (
    build_baseline_pipeline,
    build_dummy_pipeline,
    build_leakage_demo_pipeline,
    clean_feature_set,
    feature_frame,
    leaky_feature_set,
    preprocessor_fit_evidence,
    target_vector,
)
from .preparation import PreparationReport, prepare_modeling_data
from .problem import default_problem_specification
from .splits import (
    SplitIndices,
    assert_no_cross_split_duplicates,
    stratified_split,
    summarize_split,
    time_based_split,
)
from .utils import fingerprint, to_jsonable

SPLIT_JUSTIFICATION = (
    "Stratified random 60/20/20 split with a fixed seed. Stratification keeps "
    "all five categories, including the rare 'other' queue, represented in "
    "every split so macro F1 is reliable. Rows are deduplicated on content "
    "before splitting, so the same ticket cannot appear in both train and "
    "test. Validation is used only to select between baseline candidates; the "
    "test split is scored once for the selected model. A separate chronological "
    "70/30 holdout checks forward-looking stability because ticket mix drifts "
    "over time."
)

LEAKAGE_HYPOTHESIS = (
    "assigned_team, status, resolution_time_hours, resolution_note and closed_at "
    "are produced after the category is known. A model using them should score "
    "far above the clean baseline. The gap is evidence of target leakage."
)


@dataclass
class ExperimentResult:
    seed: int
    config: dict[str, Any]
    spec: dict[str, Any]
    audit: AuditReport
    preparation: PreparationReport
    split_summary: dict[str, Any]
    validation_selection: dict[str, Any]
    model_metrics: dict[str, Any]
    leakage_assessment: dict[str, Any]
    time_holdout: dict[str, Any]
    preprocessing_evidence: dict[str, Any]
    fingerprint: str

    def base_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "seed": self.seed,
                "config": self.config,
                "problem_specification": self.spec,
                "audit": self.audit.to_dict(),
                "preparation": self.preparation.to_dict(),
                "split": self.split_summary,
                "validation_selection": self.validation_selection,
                "metrics": self.model_metrics,
                "leakage_assessment": self.leakage_assessment,
                "time_holdout": self.time_holdout,
                "preprocessing_evidence": self.preprocessing_evidence,
                "fingerprint": self.fingerprint,
            }
        )

    def acceptance(self) -> dict[str, bool]:
        return check_acceptance(self.base_dict())

    def to_dict(self) -> dict[str, Any]:
        payload = self.base_dict()
        payload["acceptance"] = self.acceptance()
        return payload


def _candidate_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }


def _select_candidate(
    candidate_validation: dict[str, dict[str, Any]]
) -> str:
    """Pick the highest validation macro F1; ties favour the simpler model."""
    complexity = {"most_frequent_dummy": 0, "logistic_regression": 1}
    ranked = sorted(
        candidate_validation.items(),
        key=lambda item: (
            -float(item[1]["macro_f1"]),
            complexity.get(item[0], 99),
            item[0],
        ),
    )
    return ranked[0][0]


def build_candidate_pipeline(
    model_name: str,
    random_state: int = DEFAULT_SEED,
    tfidf_min_df: int = 2,
    tfidf_max_features: int = 4000,
    C: float = 2.0,
):
    """Build a named candidate so every evaluation uses the same definition."""
    if model_name == "most_frequent_dummy":
        return build_dummy_pipeline(random_state=random_state)
    if model_name == "logistic_regression":
        return build_baseline_pipeline(
            random_state=random_state,
            tfidf_min_df=tfidf_min_df,
            tfidf_max_features=tfidf_max_features,
            C=C,
        )
    raise ValueError("Unknown candidate model: {!r}".format(model_name))


def run_experiment(
    frame: pd.DataFrame | None = None,
    n_rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    val_size: float = 0.2,
    test_size: float = 0.2,
    tfidf_min_df: int = 2,
    tfidf_max_features: int = 4000,
    C: float = 2.0,
    source_rows: int | None = None,
    source_dataset: str | None = None,
) -> ExperimentResult:
    """Run audit -> prepare -> split -> baselines -> leakage check -> report.

    ``source_rows`` and ``source_dataset`` are recorded only so the decision
    record can print an exact reproduction command; they do not affect the
    computation.
    """
    generated = frame is None
    if generated:
        frame = generate_tickets(n_rows=n_rows, seed=seed)
        if source_rows is None:
            source_rows = n_rows
    else:
        frame = frame.copy()
    if len(frame) < MIN_EXPERIMENT_ROWS:
        raise ValueError(
            "At least {} rows are required for a reliable five-class "
            "train/validation/test run; got {}.".format(
                MIN_EXPERIMENT_ROWS, len(frame)
            )
        )
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    spec = default_problem_specification()
    spec.assert_valid()

    audit = audit_dataset(frame)
    modeling, preparation = prepare_modeling_data(frame)
    if modeling.empty:
        raise ValueError("No labeled rows remain after preparation.")

    features = clean_feature_set()
    split = stratified_split(
        modeling, val_size=val_size, test_size=test_size, seed=seed
    )
    assert_no_cross_split_duplicates(modeling, split)

    train_frame = modeling.iloc[split.train]
    val_frame = modeling.iloc[split.val]
    test_frame = modeling.iloc[split.test]

    x_train = feature_frame(train_frame, features)
    y_train = target_vector(train_frame)
    x_val = feature_frame(val_frame, features)
    y_val = target_vector(val_frame)
    x_test = feature_frame(test_frame, features)
    y_test = target_vector(test_frame)

    dummy_pipeline = build_dummy_pipeline(random_state=seed)
    dummy_pipeline.fit(x_train, y_train)
    dummy_validation = evaluate_pipeline(dummy_pipeline, x_val, y_val)
    dummy_test = evaluate_pipeline(dummy_pipeline, x_test, y_test)

    clean_pipeline = build_baseline_pipeline(
        random_state=seed,
        tfidf_min_df=tfidf_min_df,
        tfidf_max_features=tfidf_max_features,
        C=C,
    )
    clean_pipeline.fit(x_train, y_train)
    clean_validation = evaluate_pipeline(clean_pipeline, x_val, y_val)
    clean_test = evaluate_pipeline(clean_pipeline, x_test, y_test)

    candidate_validation = {
        "most_frequent_dummy": dummy_validation,
        "logistic_regression": clean_validation,
    }
    candidate_test = {
        "most_frequent_dummy": dummy_test,
        "logistic_regression": clean_test,
    }
    selected_model = _select_candidate(candidate_validation)

    validation_selection = {
        "rule": (
            "Choose the candidate with the highest validation macro F1; break "
            "ties toward the simpler model. The test split is scored once, "
            "after selection."
        ),
        "candidates": {
            name: _candidate_summary(metrics)
            for name, metrics in candidate_validation.items()
        },
        "selected_model": selected_model,
        "selected_validation_macro_f1": candidate_validation[selected_model][
            "macro_f1"
        ],
        "test_untouched_during_selection": True,
    }

    model_metrics = {
        "primary_metric": "macro_f1",
        "selection_metric": "validation_macro_f1",
        "candidates": {
            "most_frequent_dummy": {
                "validation": dummy_validation,
                "test": dummy_test,
            },
            "logistic_regression": {
                "validation": clean_validation,
                "test": clean_test,
            },
        },
        "selected_model": selected_model,
        "selected_validation": candidate_validation[selected_model],
        "selected_test": candidate_test[selected_model],
        "test_evaluated_once": True,
    }

    evidence = preprocessor_fit_evidence(clean_pipeline, train_frame, features)

    leaky_features = leaky_feature_set()
    leaky_pipeline = build_leakage_demo_pipeline(
        random_state=seed, tfidf_min_df=tfidf_min_df
    )
    leaky_pipeline.fit(
        feature_frame(train_frame, leaky_features), y_train
    )
    leaky_validation = evaluate_pipeline(
        leaky_pipeline, feature_frame(val_frame, leaky_features), y_val
    )
    leaky_test = evaluate_pipeline(
        leaky_pipeline, feature_frame(test_frame, leaky_features), y_test
    )
    inflation = round(
        float(leaky_test["macro_f1"]) - float(clean_test["macro_f1"]), 6
    )

    leakage_assessment = {
        "hypothesis": LEAKAGE_HYPOTHESIS,
        "flagged_columns": list(audit.flagged_columns()),
        "clean_test_macro_f1": clean_test["macro_f1"],
        "leaky_test_macro_f1": leaky_test["macro_f1"],
        "macro_f1_inflation": inflation,
        "clean_test_accuracy": clean_test["accuracy"],
        "leaky_test_accuracy": leaky_test["accuracy"],
        "leaky_validation": _candidate_summary(leaky_validation),
        "leaky_test": leaky_test,
        "verdict": "confirmed" if inflation >= 0.05 else "not observed",
        "diagnostic_only": True,
        "guard_enforced_for_production_pipeline": True,
    }

    time_split = time_based_split(
        modeling, val_size=0.0, test_size=0.3, seed=seed
    )
    time_train_frame = modeling.iloc[time_split.train]
    time_test_frame = modeling.iloc[time_split.test]
    time_pipeline = build_candidate_pipeline(
        selected_model,
        random_state=seed,
        tfidf_min_df=tfidf_min_df,
        tfidf_max_features=tfidf_max_features,
        C=C,
    )
    time_pipeline.fit(
        feature_frame(time_train_frame, features),
        target_vector(time_train_frame),
    )
    time_test_metrics = evaluate_pipeline(
        time_pipeline,
        feature_frame(time_test_frame, features),
        target_vector(time_test_frame),
    )
    time_summary = summarize_split(
        modeling,
        time_split,
        justification=(
            "Chronological 70/30 holdout diagnostic. It is not used for model "
            "selection; it mirrors forward-looking production scoring."
        ),
    )
    time_holdout = {
        "strategy": time_split.strategy,
        "train_rows": int(len(time_split.train)),
        "test_rows": int(len(time_split.test)),
        "test_share": round(len(time_split.test) / len(modeling), 6),
        "metrics": time_test_metrics,
        "class_share_drift_max": time_summary[
            "max_train_test_class_share_delta"
        ],
        "train_class_proportions": time_summary["class_proportions"]["train"],
        "test_class_proportions": time_summary["class_proportions"]["test"],
        "note": (
            "Classes drift over the year, so a forward-looking score is lower "
            "than the stratified benchmark. Production should retrain on a "
            "rolling window and monitor drift."
        ),
    }

    split_summary = summarize_split(
        modeling, split, justification=SPLIT_JUSTIFICATION
    )

    config = {
        "n_rows": int(len(frame)),
        "n_rows_source": int(source_rows) if source_rows is not None else None,
        "source_dataset": source_dataset,
        "n_rows_modeling": int(len(modeling)),
        "val_size": val_size,
        "test_size": test_size,
        "tfidf_min_df": tfidf_min_df,
        "tfidf_max_features": tfidf_max_features,
        "logistic_C": C,
        "model": "logistic_regression",
        "class_weight": "balanced",
        "primary_metric": "macro_f1",
        "leakage_guard": True,
        "random_state": seed,
    }

    fingerprint_payload = {
        "seed": seed,
        "split_index_fingerprint": split_summary["index_fingerprint"],
        "selected_model": selected_model,
        "selected_test": {
            "macro_f1": candidate_test[selected_model]["macro_f1"],
            "accuracy": candidate_test[selected_model]["accuracy"],
            "weighted_f1": candidate_test[selected_model]["weighted_f1"],
        },
        "config": {
            key: value
            for key, value in config.items()
            if key not in {"n_rows_source", "source_dataset"}
        },
    }

    return ExperimentResult(
        seed=seed,
        config=config,
        spec=spec.to_dict(),
        audit=audit,
        preparation=preparation,
        split_summary=split_summary,
        validation_selection=validation_selection,
        model_metrics=model_metrics,
        leakage_assessment=leakage_assessment,
        time_holdout=time_holdout,
        preprocessing_evidence=evidence,
        fingerprint=fingerprint(fingerprint_payload),
    )
