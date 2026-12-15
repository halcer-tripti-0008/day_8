"""Synthetic historical ticket data for the Day 08 workflow.

The generator is deterministic for a given seed and intentionally plants the
data-quality problems the audit must find:

* missing labels,
* exact duplicate records (with duplicate ticket ids),
* missing operational values,
* post-outcome and target-proxy columns that would leak the label,
* mild temporal drift so a time-based holdout is informative.

Real ticket exports contain all of these problems; this makes the exercise
reproducible without shipping customer data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CATEGORY_LABELS,
    DEFAULT_ROWS,
    DEFAULT_SEED,
    ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
)

CHANNELS = ("email", "chat", "phone", "web_form")
PRIORITIES = ("low", "medium", "high", "urgent")
CUSTOMER_TIERS = ("free", "plus", "pro", "enterprise")
REGIONS = ("north_america", "europe", "apac", "latam")
STATUSES = ("closed", "pending", "open")
TEAMS = ("billing_ops", "tech_support", "account_ops", "logistics", "general_support")

TEAM_BY_CATEGORY = {
    "billing": "billing_ops",
    "technical": "tech_support",
    "account": "account_ops",
    "shipping": "logistics",
    "other": "general_support",
}

CHANNEL_WEIGHTS = {
    "billing": (0.45, 0.15, 0.10, 0.30),
    "technical": (0.25, 0.35, 0.15, 0.25),
    "account": (0.35, 0.20, 0.20, 0.25),
    "shipping": (0.30, 0.25, 0.25, 0.20),
    "other": (0.30, 0.30, 0.15, 0.25),
}

PRIORITY_WEIGHTS = {
    "billing": (0.40, 0.40, 0.15, 0.05),
    "technical": (0.15, 0.35, 0.35, 0.15),
    "account": (0.30, 0.40, 0.25, 0.05),
    "shipping": (0.30, 0.45, 0.20, 0.05),
    "other": (0.50, 0.35, 0.12, 0.03),
}

TIER_WEIGHTS = (0.35, 0.30, 0.25, 0.10)
REGION_WEIGHTS = (0.40, 0.30, 0.20, 0.10)

RESOLUTION_HOURS = {
    "billing": (6.0, 1.5),
    "technical": (30.0, 6.0),
    "account": (12.0, 2.5),
    "shipping": (48.0, 8.0),
    "other": (20.0, 4.0),
}

RESOLUTION_NOTES = {
    "billing": "Refund issued after billing adjustment.",
    "technical": "Engineer fixed the service defect and deployed a patch.",
    "account": "Account credentials were reset and verified.",
    "shipping": "Shipment traced and redelivery scheduled.",
    "other": "Information provided by the support team.",
}

TICKET_TEMPLATES = {
    "billing": (
        "charged twice for the same invoice",
        "refund not received after cancellation",
        "card payment failed but the amount was deducted",
        "invoice total does not match the plan price",
        "need a copy of last month invoice",
    ),
    "technical": (
        "application crashes when I open the dashboard",
        "login fails with a server error 500",
        "data sync stopped working on mobile",
        "api request times out every few minutes",
        "mobile app is very slow after the update",
    ),
    "account": (
        "cannot reset my password",
        "need to change the email on my account",
        "two factor authentication code is not arriving",
        "my account is locked after failed logins",
        "merge duplicate accounts into one profile",
    ),
    "shipping": (
        "order has not been delivered yet",
        "tracking page shows the parcel is delayed",
        "wrong item was shipped in my order",
        "need to change the delivery address",
        "request a return label for a damaged box",
    ),
    "other": (
        "general question about the product roadmap",
        "feature request for dark mode",
        "partnership inquiry for resellers",
        "feedback about the support experience",
        "how does the enterprise pricing work",
    ),
}

DETAIL_SENTENCES = (
    "This happens every day.",
    "Please advise on the next steps.",
    "It started after the latest release.",
    "I need this sorted today.",
    "The reference number is attached below.",
    "Happy to provide more details.",
    "This is blocking my team.",
    "I already tried restarting.",
)

START_TIMESTAMP = pd.Timestamp("2025-01-01T00:00:00")
HORIZON_DAYS = 330


def _weighted_choice(rng: np.random.Generator, options: tuple, weights: tuple) -> str:
    index = int(rng.choice(len(options), p=np.asarray(weights, dtype=float)))
    return options[index]


def generate_tickets(n_rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate a reproducible synthetic ticket export.

    Parameters
    ----------
    n_rows:
        Number of *source* tickets before planted duplicates are appended.
        At least 60 is required by the generator; the experiment additionally
        requires >= 300 rows so every rare category survives stratification.
    seed:
        Seed for ``numpy.random.default_rng``. The same seed always produces
        the exact same frame.
    """
    if not isinstance(n_rows, (int, np.integer)) or n_rows < 60:
        raise ValueError("n_rows must be an integer >= 60.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    rng = np.random.default_rng(int(seed))
    n_duplicates = max(2, n_rows // 40)
    n_missing_labels = max(2, n_rows // 35)

    rows: list[dict[str, object]] = []
    for index in range(n_rows):
        day = int(rng.integers(0, HORIZON_DAYS + 1))
        drift = day / HORIZON_DAYS

        # Billing-heavy early period, technical-heavy late period.
        weights = np.array(
            [
                0.46 * (1.25 - 0.5 * drift),
                0.24 * (0.75 + 0.9 * drift),
                0.15,
                0.10,
                0.05,
            ],
            dtype=float,
        )
        weights = weights / weights.sum()
        category = CATEGORY_LABELS[int(rng.choice(len(CATEGORY_LABELS), p=weights))]

        # 22% of tickets get text from another category so the clean baseline
        # is realistically imperfect and leakage is measurable.
        text_category = category
        if rng.random() < 0.22:
            text_category = CATEGORY_LABELS[
                int(rng.integers(0, len(CATEGORY_LABELS)))
            ]
        templates = TICKET_TEMPLATES[text_category]
        subject = templates[int(rng.integers(0, len(templates)))]
        if rng.random() < 0.12:
            subject = "Re: " + subject
        description = "{}. {}".format(
            subject,
            DETAIL_SENTENCES[int(rng.integers(0, len(DETAIL_SENTENCES)))],
        )

        channel = _weighted_choice(rng, CHANNELS, CHANNEL_WEIGHTS[category])
        if rng.random() < 0.15:
            channel = CHANNELS[int(rng.integers(0, len(CHANNELS)))]

        priority: object = _weighted_choice(
            rng, PRIORITIES, PRIORITY_WEIGHTS[category]
        )
        if rng.random() < 0.08:
            priority = np.nan

        customer_tier: object = _weighted_choice(rng, CUSTOMER_TIERS, TIER_WEIGHTS)
        if rng.random() < 0.06:
            customer_tier = np.nan

        region = _weighted_choice(rng, REGIONS, REGION_WEIGHTS)

        tenure: object = float(
            int(np.clip(rng.gamma(2.0, 120.0), 1.0, 3000.0))
        )
        if rng.random() < 0.06:
            tenure = np.nan

        prior_count: object = float(rng.poisson(2.5))
        if rng.random() < 0.06:
            prior_count = np.nan

        # Post-outcome target proxy: queue assignment follows triage.
        assigned_team = TEAM_BY_CATEGORY[category]
        if rng.random() < 0.10:
            assigned_team = TEAMS[int(rng.integers(0, len(TEAMS)))]

        status = _weighted_choice(rng, STATUSES, (0.85, 0.10, 0.05))
        created_at = START_TIMESTAMP + pd.Timedelta(
            days=day, minutes=int(rng.integers(0, 1440))
        )

        resolution_hours: float = np.nan
        resolution_note: object = np.nan
        closed_at: object = pd.NaT
        if status != "open":
            mean, sd = RESOLUTION_HOURS[category]
            resolution_hours = round(float(max(0.5, rng.normal(mean, sd))), 2)
            closed_at = created_at + pd.Timedelta(hours=resolution_hours)
            resolution_note = RESOLUTION_NOTES[category]
            if rng.random() < 0.04:
                resolution_note = np.nan

        rows.append(
            {
                ID_COLUMN: "T-{:06d}".format(index + 1),
                TIME_COLUMN: created_at,
                "subject": subject,
                "description": description,
                "channel": channel,
                "priority": priority,
                "customer_tier": customer_tier,
                "region": region,
                "customer_tenure_days": tenure,
                "prior_ticket_count": prior_count,
                TARGET_COLUMN: category,
                "assigned_team": assigned_team,
                "status": status,
                "resolution_time_hours": resolution_hours,
                "resolution_note": resolution_note,
                "closed_at": closed_at,
            }
        )

    frame = pd.DataFrame(rows)

    # Plant exact duplicate records (same content and same ticket id).
    duplicate_positions = rng.choice(len(frame), size=n_duplicates, replace=False)
    duplicates = frame.iloc[duplicate_positions].copy()
    frame = pd.concat([frame, duplicates], ignore_index=True)

    # Plant missing labels.
    missing_positions = rng.choice(len(frame), size=n_missing_labels, replace=False)
    frame.loc[missing_positions, TARGET_COLUMN] = np.nan

    # Shuffle so row order carries no signal.
    order = rng.permutation(len(frame))
    frame = frame.iloc[order].reset_index(drop=True)

    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(object)
    frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN])
    frame["closed_at"] = pd.to_datetime(frame["closed_at"])

    columns = [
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
    return frame[columns]


def save_dataset(frame: pd.DataFrame, path: Path | str) -> Path:
    """Write a ticket frame to CSV and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def load_dataset(path: Path | str) -> pd.DataFrame:
    """Load a ticket CSV produced by :func:`save_dataset` / the CLI."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Dataset not found: {}".format(path))
    frame = pd.read_csv(path, parse_dates=[TIME_COLUMN, "closed_at"])
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(
            "Dataset must contain the target column '{}'.".format(TARGET_COLUMN)
        )
    return frame
