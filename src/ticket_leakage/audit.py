"""Task B: audit class balance, missing labels, duplicates and leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CATEGORY_LABELS,
    ID_COLUMN,
    LEAKAGE_REGISTRY,
    LEGITIMATE_FEATURES,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from .utils import to_jsonable

AUTO_PROXY_ACCURACY_MARGIN = 0.20
AUTO_PROXY_ETA_SQUARED = 0.60
IDENTIFIER_UNIQUE_RATIO = 0.95
MIN_PROXY_COVERAGE = 0.50
MIN_GROUP_ROWS = 20


@dataclass(frozen=True)
class LeakageFinding:
    column: str
    kind: str
    reason: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "column": self.column,
                "kind": self.kind,
                "reason": self.reason,
                "evidence": self.evidence,
            }
        )


@dataclass(frozen=True)
class AuditReport:
    n_rows: int
    n_columns: int
    class_counts: dict[str, int]
    class_proportions: dict[str, float]
    missing_labels: int
    duplicate_rows: int
    duplicate_ticket_ids: int
    missing_values: dict[str, int]
    date_min: str | None
    date_max: str | None
    leakage_findings: tuple[LeakageFinding, ...]
    warnings: tuple[str, ...]

    def flagged_columns(self) -> tuple[str, ...]:
        return tuple(finding.column for finding in self.leakage_findings)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "n_rows": self.n_rows,
                "n_columns": self.n_columns,
                "class_counts": self.class_counts,
                "class_proportions": self.class_proportions,
                "missing_labels": self.missing_labels,
                "duplicate_rows": self.duplicate_rows,
                "duplicate_ticket_ids": self.duplicate_ticket_ids,
                "missing_values": self.missing_values,
                "date_min": self.date_min,
                "date_max": self.date_max,
                "leakage_findings": [
                    finding.to_dict() for finding in self.leakage_findings
                ],
                "warnings": list(self.warnings),
                "allowed_features": list(LEGITIMATE_FEATURES),
            }
        )

    def summary(self) -> str:
        labeled = self.n_rows - self.missing_labels
        lines = [
            "Rows: {} across {} columns".format(self.n_rows, self.n_columns),
            "Labeled rows: {} | missing labels: {}".format(
                labeled, self.missing_labels
            ),
            "Class counts: {}".format(
                ", ".join(
                    "{}={}".format(label, self.class_counts.get(label, 0))
                    for label in CATEGORY_LABELS
                )
            ),
            "Duplicate rows: {} | rows with duplicate ticket ids: {}".format(
                self.duplicate_rows, self.duplicate_ticket_ids
            ),
            "Leakage candidates: {}".format(
                ", ".join(self.flagged_columns()) or "none"
            ),
        ]
        for warning in self.warnings:
            lines.append("Warning: {}".format(warning))
        return "\n".join(lines)


def _majority_share(values: pd.Series) -> float:
    if len(values) == 0:
        return 0.0
    return float(values.value_counts(normalize=True).iloc[0])


def _majority_accuracy(
    labeled: pd.DataFrame, column: str, target: str
) -> tuple[float, float, int]:
    """How often the most common target within each value is correct."""
    subset = labeled[[column, target]].dropna()
    if subset.empty:
        return 0.0, 0.0, 0
    counts = subset.groupby([column, target], observed=True).size()
    correct = float(counts.groupby(level=0).max().sum())
    accuracy = correct / len(subset)
    coverage = len(subset) / len(labeled) if len(labeled) else 0.0
    return accuracy, coverage, int(subset[column].nunique())


def _eta_squared(labeled: pd.DataFrame, column: str, target: str) -> float:
    """Between-group variance share: how much a numeric column encodes target."""
    subset = labeled[[column, target]].copy()
    subset[column] = pd.to_numeric(subset[column], errors="coerce")
    subset = subset.dropna()
    if subset.empty:
        return 0.0
    values = subset[column].to_numpy(dtype=float)
    grand_mean = float(values.mean())
    total_ss = float(((values - grand_mean) ** 2).sum())
    if total_ss <= 0:
        return 0.0
    grouped = subset.groupby(target, observed=True)[column]
    between_ss = float(
        (grouped.count() * (grouped.mean() - grand_mean) ** 2).sum()
    )
    return float(np.clip(between_ss / total_ss, 0.0, 1.0))


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    )


def _evidence(
    frame: pd.DataFrame,
    labeled: pd.DataFrame,
    column: str,
    target: str,
    kind: str,
) -> dict[str, Any]:
    series = frame[column]
    if pd.api.types.is_datetime64_any_dtype(series):
        ratio = float(series.nunique(dropna=True)) / max(len(frame), 1)
        return {"unique_ratio": round(ratio, 4), "datetime": True}

    if kind in {"identifier", "post_outcome_text"}:
        ratio = float(series.nunique(dropna=True)) / max(len(frame), 1)
        evidence: dict[str, Any] = {"unique_ratio": round(ratio, 4)}
        if kind == "post_outcome_text" and series.notna().any():
            sample = str(series.dropna().iloc[0])
            evidence["example"] = sample[:80]
        return evidence

    if _is_numeric(series):
        return {
            "eta_squared": round(_eta_squared(labeled, column, target), 4),
            "numeric": True,
        }

    accuracy, coverage, n_unique = _majority_accuracy(labeled, column, target)
    return {
        "majority_accuracy": round(accuracy, 4),
        "majority_baseline": round(_majority_share(labeled[target]), 4),
        "coverage": round(coverage, 4),
        "n_unique_values": n_unique,
    }


def detect_leakage(
    frame: pd.DataFrame,
    labeled: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> list[LeakageFinding]:
    """Combine an explicit registry with automatic proxy detection.

    The registry encodes domain knowledge. The automatic pass is a safety net
    for columns a domain expert did not list: any unlisted column that predicts
    the target almost perfectly (or is a near-unique identifier) is surfaced.
    """
    findings: list[LeakageFinding] = []
    baseline = _majority_share(labeled[target]) if len(labeled) else 0.0
    allowed = set(LEGITIMATE_FEATURES)

    for column in frame.columns:
        if column in LEAKAGE_REGISTRY:
            kind, reason = LEAKAGE_REGISTRY[column]
            findings.append(
                LeakageFinding(
                    column=column,
                    kind=kind,
                    reason=reason,
                    evidence=_evidence(frame, labeled, column, target, kind),
                )
            )

    for column in frame.columns:
        if (
            column in LEAKAGE_REGISTRY
            or column == target
            or column in allowed
            or column == TIME_COLUMN
        ):
            continue
        series = frame[column]

        if _is_numeric(series):
            eta = _eta_squared(labeled, column, target)
            if eta >= AUTO_PROXY_ETA_SQUARED:
                findings.append(
                    LeakageFinding(
                        column=column,
                        kind="target_proxy",
                        reason=(
                            "Numeric column explains most of the target variance; "
                            "a single-column proxy is too good to be available "
                            "before the label."
                        ),
                        evidence={"eta_squared": round(eta, 4)},
                    )
                )
            continue

        accuracy, coverage, n_unique = _majority_accuracy(
            labeled, column, target
        )
        if len(labeled) >= MIN_GROUP_ROWS:
            unique_ratio = (
                float(labeled[column].nunique(dropna=True)) / len(labeled)
            )
            if unique_ratio >= IDENTIFIER_UNIQUE_RATIO:
                findings.append(
                    LeakageFinding(
                        column=column,
                        kind="identifier",
                        reason=(
                            "Near-unique column. High-cardinality identifiers "
                            "cannot generalise and can memorise individual rows."
                        ),
                        evidence={"unique_ratio": round(unique_ratio, 4)},
                    )
                )
                continue

        if (
            n_unique >= 2
            and coverage >= MIN_PROXY_COVERAGE
            and accuracy - baseline >= AUTO_PROXY_ACCURACY_MARGIN
        ):
            findings.append(
                LeakageFinding(
                    column=column,
                    kind="target_proxy",
                    reason=(
                        "A single categorical column predicts the target far "
                        "above the majority baseline, which suggests the value "
                        "is derived from the label."
                    ),
                    evidence={
                        "majority_accuracy": round(accuracy, 4),
                        "majority_baseline": round(baseline, 4),
                        "n_unique_values": n_unique,
                    },
                )
            )
    return findings


def audit_dataset(
    frame: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> AuditReport:
    """Run the full data audit and return a serializable report."""
    if target not in frame.columns:
        raise ValueError("Target column '{}' is missing.".format(target))

    labeled = frame.loc[frame[target].notna()]
    value_counts = labeled[target].value_counts()
    class_counts = {
        label: int(value_counts.get(label, 0)) for label in CATEGORY_LABELS
    }
    total_labeled = int(sum(class_counts.values()))
    class_proportions = {
        label: (round(count / total_labeled, 6) if total_labeled else 0.0)
        for label, count in class_counts.items()
    }
    missing_labels = int(frame[target].isna().sum())

    duplicate_rows = int(frame.duplicated().sum())
    duplicate_ticket_ids = (
        int(frame[ID_COLUMN].duplicated(keep=False).sum())
        if ID_COLUMN in frame.columns
        else 0
    )

    missing_values = {
        column: int(frame[column].isna().sum())
        for column in frame.columns
        if frame[column].isna().any()
    }

    date_min: str | None = None
    date_max: str | None = None
    if TIME_COLUMN in frame.columns and frame[TIME_COLUMN].notna().any():
        date_min = pd.Timestamp(frame[TIME_COLUMN].min()).isoformat()
        date_max = pd.Timestamp(frame[TIME_COLUMN].max()).isoformat()

    findings = detect_leakage(frame, labeled, target=target)

    warnings: list[str] = []
    if missing_labels:
        warnings.append(
            "{} rows have a missing target label and must be excluded before "
            "supervised training.".format(missing_labels)
        )
    if duplicate_rows:
        warnings.append(
            "{} duplicate rows detected. Deduplicate before splitting to "
            "prevent duplicate leakage across train and test.".format(
                duplicate_rows
            )
        )
    if findings:
        warnings.append(
            "Leakage candidates detected: {}. Never use them as features.".format(
                ", ".join(finding.column for finding in findings)
            )
        )
    largest_share = max(class_proportions.values()) if class_proportions else 0.0
    if largest_share >= 0.35:
        warnings.append(
            "Class imbalance: the largest category has {:.1%} of labeled rows. "
            "Report macro F1; accuracy alone is misleading.".format(
                largest_share
            )
        )
    for column, count in missing_values.items():
        share = count / max(len(frame), 1)
        if share > 0.25:
            warnings.append(
                "Column '{}' is missing {:.1%} of values; imputation may be "
                "unreliable.".format(column, share)
            )

    return AuditReport(
        n_rows=int(len(frame)),
        n_columns=int(len(frame.columns)),
        class_counts=class_counts,
        class_proportions=class_proportions,
        missing_labels=missing_labels,
        duplicate_rows=duplicate_rows,
        duplicate_ticket_ids=duplicate_ticket_ids,
        missing_values=missing_values,
        date_min=date_min,
        date_max=date_max,
        leakage_findings=tuple(findings),
        warnings=tuple(warnings),
    )
