"""Task A: a validated problem specification.

The specification is data, not prose, so tests and the report can check that
target, metric, prediction time and feature policy stay aligned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .config import (
    CATEGORY_LABELS,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    LEGITIMATE_FEATURES,
    NUMERIC_FEATURES,
    SECONDARY_METRICS,
    SUPPORTED_METRICS,
    TARGET_COLUMN,
    TEXT_FEATURES,
)
from .utils import to_jsonable


class ProblemSpecificationError(ValueError):
    """Raised when a problem specification violates an alignment rule."""


@dataclass(frozen=True)
class ProblemSpecification:
    title: str
    target: str
    unit_of_prediction: str
    prediction_time: str
    business_objective: str
    success_metric: str
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    metric_rationale: str
    numeric_features: tuple[str, ...] = field(default_factory=tuple)
    categorical_features: tuple[str, ...] = field(default_factory=tuple)
    text_features: tuple[str, ...] = field(default_factory=tuple)
    excluded_features: tuple[str, ...] = field(default_factory=tuple)
    assumptions: tuple[str, ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def allowed_features(self) -> tuple[str, ...]:
        return (
            tuple(self.numeric_features)
            + tuple(self.categorical_features)
            + tuple(self.text_features)
        )

    def violations(self) -> list[str]:
        """Return every broken alignment rule (empty means valid)."""
        problems: list[str] = []
        allowed = set(self.allowed_features())

        if not self.title.strip():
            problems.append("title must not be empty")
        if self.target != TARGET_COLUMN:
            problems.append(
                "target must be '{}', got '{}'".format(TARGET_COLUMN, self.target)
            )
        if self.target in allowed:
            problems.append("the target must never be included as a feature")
        if len(self.unit_of_prediction.strip()) < 10:
            problems.append("unit_of_prediction must describe one prediction unit")
        if len(self.prediction_time.strip()) < 10:
            problems.append("prediction_time must state when the prediction happens")
        if len(self.business_objective.strip()) < 20:
            problems.append("business_objective must describe the business goal")
        if self.primary_metric not in SUPPORTED_METRICS:
            problems.append(
                "primary_metric must be one of {}, got '{}'".format(
                    SUPPORTED_METRICS, self.primary_metric
                )
            )
        if self.primary_metric == "accuracy":
            problems.append(
                "accuracy alone is misleading for this imbalanced multi-class "
                "target; use macro_f1 as the primary metric"
            )
        if not self.metric_rationale.strip():
            problems.append("metric_rationale must explain why the metric fits")
        if not re.search(r"\d", self.success_metric):
            problems.append(
                "success_metric must contain a measurable threshold (a digit)"
            )

        overlap = sorted(allowed & set(self.excluded_features))
        if overlap:
            problems.append(
                "features listed both as allowed and excluded: {}".format(
                    ", ".join(overlap)
                )
            )
        leakage_overlap = sorted(allowed & set(LEAKAGE_COLUMNS))
        if leakage_overlap:
            problems.append(
                "leakage columns used as features: {}".format(
                    ", ".join(leakage_overlap)
                )
            )
        if set(self.numeric_features) & set(self.categorical_features):
            problems.append("numeric and categorical feature groups overlap")
        if set(self.numeric_features) & set(self.text_features):
            problems.append("numeric and text feature groups overlap")
        if set(self.categorical_features) & set(self.text_features):
            problems.append("categorical and text feature groups overlap")
        if set(self.secondary_metrics) & {self.primary_metric}:
            problems.append("secondary_metrics must not repeat the primary metric")
        unknown = set(self.secondary_metrics) - set(SECONDARY_METRICS)
        if unknown:
            problems.append(
                "unsupported secondary metrics: {}".format(", ".join(sorted(unknown)))
            )
        if not set(self.numeric_features) <= set(NUMERIC_FEATURES):
            problems.append("numeric_features contains unexpected columns")
        if not set(self.categorical_features) <= set(CATEGORICAL_FEATURES):
            problems.append("categorical_features contains unexpected columns")
        if not set(self.text_features) <= set(TEXT_FEATURES):
            problems.append("text_features contains unexpected columns")
        return problems

    def assert_valid(self) -> None:
        problems = self.violations()
        if problems:
            raise ProblemSpecificationError(
                "Problem specification is invalid:\n- "
                + "\n- ".join(problems)
            )

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "title": self.title,
                "target": self.target,
                "unit_of_prediction": self.unit_of_prediction,
                "prediction_time": self.prediction_time,
                "business_objective": self.business_objective,
                "success_metric": self.success_metric,
                "primary_metric": self.primary_metric,
                "secondary_metrics": list(self.secondary_metrics),
                "metric_rationale": self.metric_rationale,
                "allowed_features": list(self.allowed_features()),
                "numeric_features": list(self.numeric_features),
                "categorical_features": list(self.categorical_features),
                "text_features": list(self.text_features),
                "excluded_features": list(self.excluded_features),
                "assumptions": list(self.assumptions),
                "limitations": list(self.limitations),
            }
        )


def default_problem_specification() -> ProblemSpecification:
    """The specification used by the experiment and documented in docs/."""
    excluded = (
        "ticket_id",
        "assigned_team",
        "status",
        "resolution_time_hours",
        "resolution_note",
        "closed_at",
    )
    return ProblemSpecification(
        title="Ticket category prediction for queue routing",
        target=TARGET_COLUMN,
        unit_of_prediction="One historical support ticket at the moment it is created.",
        prediction_time=(
            "Immediately at ticket creation, before triage, queue assignment, "
            "agent handling or resolution."
        ),
        business_objective=(
            "Route every new ticket to the correct resolution queue on arrival so "
            "manual triage time and first-response latency go down."
        ),
        success_metric=(
            "Macro F1 >= 0.75 on the untouched test set, with every category F1 "
            ">= 0.55 and at least 0.80 accuracy."
        ),
        primary_metric="macro_f1",
        secondary_metrics=("weighted_f1", "balanced_accuracy", "per_class_f1"),
        metric_rationale=(
            "The target is imbalanced (the largest category is close to half of "
            "all tickets) and every category matters operationally, including the "
            "rare 'other' queue. Macro F1 weights all categories equally, while "
            "accuracy would be dominated by the majority class and would reward a "
            "model that always predicts 'billing'."
        ),
        numeric_features=tuple(NUMERIC_FEATURES),
        categorical_features=tuple(CATEGORICAL_FEATURES),
        text_features=tuple(TEXT_FEATURES),
        excluded_features=excluded,
        assumptions=(
            "The recorded category is the correct operational label for the ticket.",
            "All allowed fields are captured before or at ticket creation.",
            "Duplicate content signatures describe the same underlying ticket.",
            "The historical snapshot is representative of the next scoring window.",
        ),
        limitations=(
            "Synthetic ticket text is simpler than real customer language.",
            "No customer or agent history beyond the ticket row is available.",
            "Labels recorded by agents may contain noise.",
            "Only five categories exist in this dataset.",
            "The baseline is a linear model with default regularisation.",
        ),
    )


def dataset_class_labels() -> tuple[str, ...]:
    return CATEGORY_LABELS


def feature_policy() -> dict[str, Any]:
    """A compact description of the feature policy, used by docs and tests."""
    from .config import LEAKAGE_REGISTRY

    return to_jsonable(
        {
            "legitimate_features": list(LEGITIMATE_FEATURES),
            "excluded_features": list(
                default_problem_specification().excluded_features
            ),
            "leakage_columns": {
                column: {"kind": kind, "reason": reason}
                for column, (kind, reason) in LEAKAGE_REGISTRY.items()
            },
        }
    )
