"""Shared configuration for the Day 08 ticket-category leakage project.

Every module imports the column names and leakage policy from here so the
audit, the feature guard, the documentation and the tests always agree.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SEED = 42
DEFAULT_ROWS = 1200

# Minimum source rows for a meaningful five-class train/validation/test run.
# Below this, the rare 'other' category can fall under the per-class split
# requirement depending on the seed. The generator itself allows smaller frames
# for unit-level inspection, but the experiment refuses to run on them.
MIN_EXPERIMENT_ROWS = 300

# ---------------------------------------------------------------------------
# Column contract
# ---------------------------------------------------------------------------
ID_COLUMN = "ticket_id"
TIME_COLUMN = "created_at"
TARGET_COLUMN = "category"

CATEGORY_LABELS = ("billing", "technical", "account", "shipping", "other")

# Features that are legitimately known at prediction time (ticket creation).
NUMERIC_FEATURES = ("customer_tenure_days", "prior_ticket_count")
CATEGORICAL_FEATURES = ("channel", "priority", "customer_tier", "region")
TEXT_FEATURES = ("subject", "description")

LEGITIMATE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + TEXT_FEATURES

# ---------------------------------------------------------------------------
# Leakage policy
# ---------------------------------------------------------------------------
# column -> (kind, human readable reason)
LEAKAGE_REGISTRY = {
    ID_COLUMN: (
        "identifier",
        "Row identifier: unique per ticket, no reusable signal and unsafe when "
        "duplicate tickets exist.",
    ),
    "assigned_team": (
        "post_outcome",
        "The resolution queue is assigned during triage, which already used the "
        "true category. It is not known before a prediction is made.",
    ),
    "status": (
        "post_outcome",
        "Final ticket status is only known after the ticket has been handled.",
    ),
    "resolution_time_hours": (
        "post_outcome",
        "Measured after the ticket is resolved, which is after the label exists.",
    ),
    "resolution_note": (
        "post_outcome_text",
        "Free text written by the agent after the category was decided.",
    ),
    "closed_at": (
        "post_outcome",
        "Timestamp recorded only when the ticket closes.",
    ),
}

LEAKAGE_COLUMNS = frozenset(LEAKAGE_REGISTRY)

# Columns reserved for splitting/inspection, never model inputs.
NON_MODEL_COLUMNS = frozenset({TARGET_COLUMN, TIME_COLUMN}) | LEAKAGE_COLUMNS

# Signature used to detect duplicate records. Ticket id is deliberately
# excluded so that two rows with different ids but identical content still
# count as duplicates (a classic source of train/test leakage).
DUPLICATE_SIGNATURE_COLUMNS = (
    "subject",
    "description",
    TIME_COLUMN,
    "channel",
    "priority",
    "customer_tier",
    "region",
    "customer_tenure_days",
    "prior_ticket_count",
)

SUPPORTED_METRICS = (
    "macro_f1",
    "weighted_f1",
    "balanced_accuracy",
    "accuracy",
)

# Extra metrics that may be reported alongside the primary metric but are not
# valid primary choices (for example, per-class detail).
SECONDARY_METRICS = SUPPORTED_METRICS + ("per_class_f1",)
