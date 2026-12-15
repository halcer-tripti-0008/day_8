"""Map the Day 08 acceptance criteria onto machine-checkable evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

EXPECTED_LEAKAGE_COLUMNS = {
    "ticket_id",
    "assigned_team",
    "status",
    "resolution_time_hours",
    "resolution_note",
    "closed_at",
}


def check_acceptance(result: Mapping[str, Any]) -> dict[str, bool]:
    """Return one boolean per acceptance criterion plus an overall flag."""
    spec = result.get("problem_specification") or {}
    audit = result.get("audit") or {}
    split = result.get("split") or {}
    evidence = result.get("preprocessing_evidence") or {}
    leakage = result.get("leakage_assessment") or {}
    selection = result.get("validation_selection") or {}
    metrics = result.get("metrics") or {}
    fingerprint_value = str(result.get("fingerprint") or "")

    flagged = {
        finding.get("column")
        for finding in audit.get("leakage_findings", [])
        if isinstance(finding, Mapping)
    }
    sizes = split.get("sizes") or {}
    warnings = [str(warning).lower() for warning in audit.get("warnings", [])]

    selected_test = metrics.get("selected_test") or {}

    checks = {
        "target_and_metric_aligned": (
            spec.get("target") == "category"
            and spec.get("primary_metric") == "macro_f1"
            and any("imbalanc" in warning for warning in warnings)
        ),
        "split_strategy_justified": (
            bool(str(split.get("justification") or "").strip())
            and split.get("overlap_free") is True
            and split.get("cross_split_duplicate_signatures") == 0
            and all(int(sizes.get(name, 0)) > 0 for name in ("train", "val", "test"))
        ),
        "preprocessing_fitted_only_on_training_data": (
            evidence.get("numeric_statistics_match_train") is True
            and evidence.get("scaler_means_match_imputed_train") is True
            and evidence.get("categories_from_train_only") is True
            and evidence.get("test_rows_seen_during_fit") == 0
        ),
        "leakage_risks_documented": (
            EXPECTED_LEAKAGE_COLUMNS.issubset(flagged)
            and leakage.get("verdict") in {"confirmed", "not observed"}
            and bool(audit.get("warnings"))
        ),
        "baseline_reproducible": (
            isinstance(result.get("seed"), int)
            and len(fingerprint_value) >= 8
            and selection.get("selected_model")
            in {"most_frequent_dummy", "logistic_regression"}
            and "macro_f1" in selected_test
        ),
    }
    checks["all_passed"] = all(checks.values())
    return checks
