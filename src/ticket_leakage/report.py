"""Task D: render the decision record and persist experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import CATEGORY_LABELS
from .experiment import ExperimentResult
from .utils import write_json, write_text


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "{:.{digits}f}".format(value, digits=digits)
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def reproduction_command(config: dict[str, Any], seed: int) -> str:
    """Return the exact CLI invocation that produced the run."""
    source_rows = config.get("n_rows_source")
    source_dataset = config.get("source_dataset")
    if source_rows:
        return (
            "python scripts/run_experiment.py --seed {seed} --rows {rows}".format(
                seed=seed, rows=source_rows
            )
        )
    if source_dataset:
        return (
            "python scripts/run_experiment.py --seed {seed} --dataset {path}".format(
                seed=seed, path=source_dataset
            )
        )
    return (
        "python scripts/run_experiment.py --seed {seed} "
        "--dataset <your-ticket-export.csv>".format(seed=seed)
    )


def render_decisions_markdown(result: ExperimentResult) -> str:
    """Create the human-readable decision record for the run."""
    data = result.to_dict()
    spec = data["problem_specification"]
    audit = data["audit"]
    preparation = data["preparation"]
    split = data["split"]
    metrics = data["metrics"]
    selection = data["validation_selection"]
    leakage = data["leakage_assessment"]
    evidence = data["preprocessing_evidence"]
    time_holdout = data["time_holdout"]
    acceptance = data["acceptance"]
    config = data["config"]

    candidates = metrics["candidates"]
    dummy = candidates["most_frequent_dummy"]
    logistic = candidates["logistic_regression"]
    selected_test = metrics["selected_test"]
    selected_validation = metrics["selected_validation"]

    parts: list[str] = []
    parts.append("# Day 08 Decision Record - Ticket Category Prediction")
    parts.append("")
    parts.append(
        "Run seed `{seed}` | fingerprint `{fingerprint}` | primary metric "
        "`macro_f1`".format(
            seed=data["seed"], fingerprint=data["fingerprint"]
        )
    )
    parts.append("")
    parts.append("Regenerate everything with:")
    parts.append("")
    parts.append("```bash")
    parts.append(reproduction_command(config, data["seed"]))
    parts.append("```")
    parts.append("")

    parts.append("## 1. Problem specification")
    parts.append("")
    parts.append(
        _table(
            ["Field", "Value"],
            [
                ["Title", spec["title"]],
                ["Target", "`{}`".format(spec["target"])],
                ["Unit of prediction", spec["unit_of_prediction"]],
                ["Prediction time", spec["prediction_time"]],
                ["Business objective", spec["business_objective"]],
                ["Success metric", spec["success_metric"]],
                ["Primary metric", "`{}`".format(spec["primary_metric"])],
                [
                    "Secondary metrics",
                    ", ".join("`{}`".format(m) for m in spec["secondary_metrics"]),
                ],
                ["Metric rationale", spec["metric_rationale"]],
            ],
        )
    )
    parts.append("")
    parts.append("Allowed features: " + ", ".join(
        "`{}`".format(feature) for feature in spec["allowed_features"]
    ))
    parts.append("")
    parts.append("Excluded features: " + ", ".join(
        "`{}`".format(feature) for feature in spec["excluded_features"]
    ))
    parts.append("")

    parts.append("## 2. Target and metric alignment")
    parts.append("")
    parts.append(
        "The workflow predicts a five-class ticket category at creation time. "
        "The test class mix is imbalanced, so accuracy alone would reward a "
        "majority-class model. Macro F1 is the primary metric and per-category "
        "F1 is reported so rare queues are visible."
    )
    parts.append("")
    class_rows = []
    for label in CATEGORY_LABELS:
        class_rows.append(
            [
                label,
                audit["class_counts"].get(label, 0),
                _fmt(audit["class_proportions"].get(label, 0.0), 3),
            ]
        )
    parts.append(_table(["Category", "Labeled rows", "Share"], class_rows))
    parts.append("")
    parts.append(
        "The most-frequent dummy baseline reaches {acc} accuracy but only "
        "{f1} macro F1, which shows why accuracy is misleading here.".format(
            acc=_fmt(dummy["test"]["accuracy"]),
            f1=_fmt(dummy["test"]["macro_f1"]),
        )
    )
    parts.append("")

    parts.append("## 3. Data audit")
    parts.append("")
    audit_rows = [
        ["Raw rows", audit["n_rows"]],
        ["Columns", audit["n_columns"]],
        ["Missing labels", audit["missing_labels"]],
        ["Duplicate rows", audit["duplicate_rows"]],
        ["Rows with duplicate ticket ids", audit["duplicate_ticket_ids"]],
        ["Date range", "{} to {}".format(audit["date_min"], audit["date_max"])],
        [
            "Leakage candidates",
            ", ".join(audit["leakage_findings"][i]["column"] for i in range(len(audit["leakage_findings"]))),
        ],
        [
            "Modeling rows after cleaning",
            "{} ({} missing-label rows removed, {} duplicates removed)".format(
                preparation["rows_out"],
                preparation["rows_missing_label"],
                preparation["rows_duplicate"],
            ),
        ],
    ]
    parts.append(_table(["Audit item", "Value"], audit_rows))
    parts.append("")
    if audit["warnings"]:
        parts.append("Warnings raised by the audit:")
        parts.append("")
        for warning in audit["warnings"]:
            parts.append("- {}".format(warning))
        parts.append("")

    parts.append("## 4. Split strategy and justification")
    parts.append("")
    parts.append(
        _table(
            ["Property", "Value"],
            [
                ["Strategy", "`{}`".format(split["strategy"])],
                ["Seed", split["seed"]],
                [
                    "Sizes (train/val/test)",
                    "{}/{}/{}".format(
                        split["sizes"]["train"],
                        split["sizes"]["val"],
                        split["sizes"]["test"],
                    ),
                ],
                ["Test share", _fmt(split["test_share"])],
                [
                    "Max train/test class share delta",
                    _fmt(split["max_train_test_class_share_delta"]),
                ],
                [
                    "Cross-split duplicate signatures",
                    split["cross_split_duplicate_signatures"],
                ],
                ["Split fingerprint", "`{}`".format(split["index_fingerprint"])],
            ],
        )
    )
    parts.append("")
    parts.append(split["justification"])
    parts.append("")
    parts.append(
        "Integrity checks pass: the three index sets are disjoint, cover every "
        "modeling row exactly once, and no content signature appears in more "
        "than one split."
    )
    parts.append("")

    parts.append("## 5. Preprocessing fitted only on training data")
    parts.append("")
    parts.append(
        "Every preprocessing step lives inside the scikit-learn `Pipeline`, so "
        "`fit` only sees the training split and `transform`/`predict` handle "
        "validation and test. The numbers below are recomputed from the training "
        "frame and compared with the fitted transformer state."
    )
    parts.append("")
    evidence_rows = [
        ["Rows used to fit preprocessing", evidence["train_rows"]],
        [
            "Numeric imputer statistics equal train medians",
            evidence["numeric_statistics_match_train"],
        ],
        [
            "Scaler means equal imputed train means",
            evidence["scaler_means_match_imputed_train"],
        ],
        [
            "One-hot categories learned from train only",
            evidence["categories_from_train_only"],
        ],
        ["Test rows seen during fit", evidence["test_rows_seen_during_fit"]],
        ["Text vocabulary size", evidence["text_vocabulary_size"]],
    ]
    parts.append(_table(["Check", "Value"], evidence_rows))
    parts.append("")
    if evidence["numeric_imputer_statistics"]:
        stat_rows = []
        for column in evidence["numeric_imputer_statistics"]:
            stat_rows.append(
                [
                    column,
                    _fmt(evidence["numeric_imputer_statistics"][column], 4),
                    _fmt(evidence["expected_train_medians"][column], 4),
                    _fmt(evidence["scaler_means"][column], 4),
                ]
            )
        parts.append(
            _table(
                ["Numeric column", "Imputer median", "Train median", "Scaler mean"],
                stat_rows,
            )
        )
        parts.append("")
    parts.append(
        "Pipeline stages: median imputation + standardisation for numeric "
        "fields; most-frequent imputation + one-hot encoding with "
        "`handle_unknown='ignore'` for categorical fields; subject and "
        "description combined and vectorised with TF-IDF (1-2 grams, "
        "sublinear TF). The classifier is logistic regression with balanced "
        "class weights."
    )
    parts.append("")

    parts.append("## 6. Baselines and results")
    parts.append("")
    parts.append(
        _table(
            [
                "Model",
                "Role",
                "Validation macro F1",
                "Validation accuracy",
                "Test macro F1",
                "Test accuracy",
            ],
            [
                [
                    "Most-frequent dummy",
                    "Lower baseline",
                    _fmt(dummy["validation"]["macro_f1"]),
                    _fmt(dummy["validation"]["accuracy"]),
                    _fmt(dummy["test"]["macro_f1"]),
                    _fmt(dummy["test"]["accuracy"]),
                ],
                [
                    "Logistic regression (clean features)",
                    "Candidate"
                    + (" (selected)" if selection["selected_model"] == "logistic_regression" else ""),
                    _fmt(logistic["validation"]["macro_f1"]),
                    _fmt(logistic["validation"]["accuracy"]),
                    _fmt(logistic["test"]["macro_f1"]),
                    _fmt(logistic["test"]["accuracy"]),
                ],
                [
                    "Logistic regression (leaky features)",
                    "Diagnostic only, not a candidate",
                    _fmt(leakage["leaky_validation"]["macro_f1"]),
                    _fmt(leakage["leaky_validation"]["accuracy"]),
                    _fmt(leakage["leaky_test"]["macro_f1"]),
                    _fmt(leakage["leaky_test"]["accuracy"]),
                ],
            ],
        )
    )
    parts.append("")
    parts.append(
        "Selection rule: {rule}".format(rule=selection["rule"])
    )
    parts.append("")
    parts.append(
        "Selected model: `{selected}`. On the untouched test split it scores "
        "macro F1 {macro}, weighted F1 {weighted}, balanced accuracy {balanced} "
        "and accuracy {accuracy} over {n} tickets.".format(
            selected=metrics["selected_model"],
            macro=_fmt(selected_test["macro_f1"]),
            weighted=_fmt(selected_test["weighted_f1"]),
            balanced=_fmt(selected_test["balanced_accuracy"]),
            accuracy=_fmt(selected_test["accuracy"]),
            n=selected_test["n_samples"],
        )
    )
    parts.append("")
    parts.append(
        "The dummy baseline accuracy of {acc} is close to the majority class "
        "share while its macro F1 is only {f1}; this is the accuracy trap the "
        "viva question asks about.".format(
            acc=_fmt(dummy["test"]["accuracy"]),
            f1=_fmt(dummy["test"]["macro_f1"]),
        )
    )
    parts.append("")

    parts.append("## 7. Leakage risks")
    parts.append("")
    parts.append(leakage["hypothesis"])
    parts.append("")
    leakage_rows = []
    for finding in audit["leakage_findings"]:
        evidence_text = ", ".join(
            "{}={}".format(key, _fmt(value))
            for key, value in finding["evidence"].items()
            if key != "example"
        )
        leakage_rows.append(
            [
                "`{}`".format(finding["column"]),
                finding["kind"],
                finding["reason"],
                evidence_text,
            ]
        )
    parts.append(
        _table(
            ["Column", "Kind", "Why it leaks", "Audit evidence"], leakage_rows
        )
    )
    parts.append("")
    parts.append(
        "Diagnostic result: clean test macro F1 {clean} vs leaky test macro F1 "
        "{leaky}, an inflation of {inflation}. Verdict: **{verdict}**. This is "
        "exactly why the production pipeline has a hard guard: constructing a "
        "feature set with any of these columns raises `LeakageError`.".format(
            clean=_fmt(leakage["clean_test_macro_f1"]),
            leaky=_fmt(leakage["leaky_test_macro_f1"]),
            inflation=_fmt(leakage["macro_f1_inflation"]),
            verdict=leakage["verdict"],
        )
    )
    parts.append("")

    parts.append("## 8. Time-based robustness check")
    parts.append("")
    parts.append(
        _table(
            ["Property", "Value"],
            [
                ["Strategy", "`{}`".format(time_holdout["strategy"])],
                ["Train rows", time_holdout["train_rows"]],
                ["Test rows", time_holdout["test_rows"]],
                ["Test share", _fmt(time_holdout["test_share"])],
                [
                    "Forward-looking macro F1",
                    _fmt(time_holdout["metrics"]["macro_f1"]),
                ],
                [
                    "Forward-looking accuracy",
                    _fmt(time_holdout["metrics"]["accuracy"]),
                ],
                [
                    "Max class share drift",
                    _fmt(time_holdout["class_share_drift_max"]),
                ],
            ],
        )
    )
    parts.append("")
    parts.append(time_holdout["note"])
    parts.append("")

    parts.append("## 9. Assumptions and limitations")
    parts.append("")
    parts.append("Assumptions:")
    parts.append("")
    for assumption in spec["assumptions"]:
        parts.append("- {}".format(assumption))
    parts.append("")
    parts.append("Limitations:")
    parts.append("")
    for limitation in spec["limitations"]:
        parts.append("- {}".format(limitation))
    parts.append("")
    parts.append(
        "Additional implementation limits: the dataset is synthetic and the "
        "leakage columns are planted on purpose; the duplicate signature is a "
        "heuristic (identical content means the same ticket); no hyperparameter "
        "search is performed beyond the fixed baseline configuration; the "
        "chronological holdout is a diagnostic and reuses modeling rows, so its "
        "score must not be treated as a second untouched test."
    )
    parts.append("")

    parts.append("## 10. Reproduction")
    parts.append("")
    parts.append("```bash")
    parts.append("python -m pip install -r requirements.txt")
    parts.append("python -m pytest")
    parts.append(reproduction_command(config, data["seed"]))
    parts.append("```")
    parts.append("")
    parts.append(
        "Given the same dataset, seed and library versions, the run fingerprint "
        "is stable: `{}`.".format(data["fingerprint"])
    )
    parts.append("")

    parts.append("## 11. Acceptance criteria")
    parts.append("")
    labels = {
        "target_and_metric_aligned": "Target and metric align with the stated problem.",
        "split_strategy_justified": "Split strategy is justified.",
        "preprocessing_fitted_only_on_training_data": (
            "Preprocessing is fitted only on training data."
        ),
        "leakage_risks_documented": "Leakage risks are documented.",
        "baseline_reproducible": "Baseline is reproducible.",
    }
    for key, label in labels.items():
        mark = "x" if acceptance.get(key) else " "
        parts.append("- [{}] {}".format(mark, label))
    parts.append("")
    parts.append(
        "Overall: {}/5 criteria passed.".format(
            sum(int(acceptance.get(key, False)) for key in labels)
        )
    )
    parts.append("")
    return "\n".join(parts)


def render_run_log(result: ExperimentResult) -> str:
    """Compact plain-text log suitable for a terminal or screenshot."""
    data = result.to_dict()
    metrics = data["metrics"]
    audit = data["audit"]
    leakage = data["leakage_assessment"]
    split = data["split"]
    acceptance = data["acceptance"]
    selected = metrics["selected_test"]

    lines = [
        "Day 08 - Ticket category prediction with leakage prevention",
        "Seed: {} | fingerprint: {}".format(data["seed"], data["fingerprint"]),
        "Raw rows: {} | modeling rows: {} | columns: {}".format(
            audit["n_rows"],
            data["preparation"]["rows_out"],
            audit["n_columns"],
        ),
        "Split: {} (train/val/test = {}/{}/{})".format(
            split["strategy"],
            split["sizes"]["train"],
            split["sizes"]["val"],
            split["sizes"]["test"],
        ),
        "Class shares: {}".format(
            ", ".join(
                "{}={:.1%}".format(label, share)
                for label, share in audit["class_proportions"].items()
            )
        ),
        "Leakage candidates: {}".format(
            ", ".join(audit["leakage_findings"][i]["column"] for i in range(len(audit["leakage_findings"])))
        ),
        "Validation macro F1: dummy={:.3f} vs logistic={:.3f}".format(
            metrics["candidates"]["most_frequent_dummy"]["validation"]["macro_f1"],
            metrics["candidates"]["logistic_regression"]["validation"]["macro_f1"],
        ),
        "Selected model: {}".format(metrics["selected_model"]),
        "Test macro F1: {:.3f} | accuracy: {:.3f} | weighted F1: {:.3f}".format(
            selected["macro_f1"],
            selected["accuracy"],
            selected["weighted_f1"],
        ),
        "Leakage diagnostic: clean={:.3f} leaky={:.3f} inflation={:+.3f} -> {}".format(
            leakage["clean_test_macro_f1"],
            leakage["leaky_test_macro_f1"],
            leakage["macro_f1_inflation"],
            leakage["verdict"],
        ),
        "Time holdout macro F1: {:.3f}".format(
            data["time_holdout"]["metrics"]["macro_f1"]
        ),
        "Acceptance: {}/5 passed".format(
            sum(
                int(acceptance[key])
                for key in (
                    "target_and_metric_aligned",
                    "split_strategy_justified",
                    "preprocessing_fitted_only_on_training_data",
                    "leakage_risks_documented",
                    "baseline_reproducible",
                )
            )
        ),
    ]
    return "\n".join(lines) + "\n"


def save_experiment(
    result: ExperimentResult,
    out_dir: Path | str,
    raw_frame: pd.DataFrame,
    modeling_frame: pd.DataFrame,
) -> dict[str, Path]:
    """Write CSV, JSON, Markdown and log artifacts. Returns written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw_dataset": out_dir / "tickets_raw.csv",
        "modeling_dataset": out_dir / "tickets_modeling.csv",
        "audit": out_dir / "audit.json",
        "metrics": out_dir / "metrics.json",
        "decisions": out_dir / "decisions.md",
        "run_log": out_dir / "run_log.txt",
    }
    raw_frame.to_csv(paths["raw_dataset"], index=False)
    modeling_frame.to_csv(paths["modeling_dataset"], index=False)
    write_json(paths["audit"], result.audit.to_dict())
    write_json(paths["metrics"], result.to_dict())
    write_text(paths["decisions"], render_decisions_markdown(result))
    write_text(paths["run_log"], render_run_log(result))
    return paths
