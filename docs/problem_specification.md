# Task A - Problem Specification

## Problem statement

Given one historical support ticket at the moment it is created, predict which
resolution queue it belongs to: `billing`, `technical`, `account`, `shipping`, or
`other`. The prediction is used to route the ticket automatically and reduce
manual triage time and first-response delay.

## Prediction contract

| Field | Decision |
|---|---|
| Target | `category` (five unbalanced classes) |
| Unit of prediction | One support ticket at creation time |
| Prediction time | Immediately at creation, before triage, queue assignment, agent handling or resolution |
| Business objective | Route each new ticket to the correct queue on arrival |
| Primary metric | Macro F1 on the untouched test split |
| Secondary metrics | Weighted F1, balanced accuracy, per-category F1 |
| Success threshold | Macro F1 >= 0.75, every category F1 >= 0.55, accuracy >= 0.80 |

The specification is executable: `default_problem_specification()` returns a
frozen dataclass whose `violations()` method checks target/metric alignment,
quantified success criteria, disjoint feature policy, and leakage exclusion.
The experiment refuses to start if the specification is invalid.

## Why macro F1, not accuracy

The labeled class mix in the reference run is:

| Category | Labeled rows | Share | Test F1 (baseline) |
|---|---:|---:|---:|
| billing | 501 | 41.9% | 0.885 |
| technical | 325 | 27.2% | 0.857 |
| account | 203 | 17.0% | 0.771 |
| shipping | 100 | 8.4% | 0.739 |
| other | 67 | 5.6% | 0.595 |

A model that always predicts `billing` reaches 0.419 accuracy while its macro F1
is 0.118. Accuracy would therefore reward a useless routing model and hide
failures on the rare queues. Macro F1 weights each category equally, and
per-category F1 is reported so the weakest queue (`other`) stays visible.

## Feature policy

Only fields available at or before creation are model inputs:

| Group | Columns | Rationale |
|---|---|---|
| Numeric | `customer_tenure_days`, `prior_ticket_count` | Account context known before the ticket is handled |
| Categorical | `channel`, `priority`, `customer_tier`, `region` | Intake metadata supplied with the ticket |
| Text | `subject`, `description` | Customer-authored content at creation |

Excluded columns and why:

| Column | Kind | Reason |
|---|---|---|
| `ticket_id` | identifier | Unique identifier; cannot generalise and memorises rows |
| `assigned_team` | post-outcome | Queue assignment was made during triage using the category |
| `status` | post-outcome | Final status is only known after handling |
| `resolution_time_hours` | post-outcome | Measured after resolution |
| `resolution_note` | post-outcome text | Written by the agent after deciding the category |
| `closed_at` | post-outcome | Timestamp recorded only when the ticket closes |
| `created_at` | split metadata | Used for chronological splitting, not as a model feature |

The leakage guard in `pipeline.assert_no_leakage()` turns this policy into code:
any attempt to build a production pipeline with one of the excluded columns
raises `LeakageError`.

## Out of scope

- Predicting priority, sentiment or resolution time.
- Using customer history across tickets (not present in this export).
- Multi-label routing; every ticket has exactly one category.
- Real-time model serving; this project produces a validated offline baseline.

## Assumptions

- The recorded category is the correct operational label for the ticket.
- All allowed fields are captured before or at ticket creation.
- Duplicate content signatures describe the same underlying ticket.
- The historical snapshot represents the next scoring window closely enough for
  a benchmark; production drift is monitored separately with the chronological
  holdout.
- Every category matters operationally, including rare ones.

## Alignment checklist

- [x] Target is defined and is not a feature.
- [x] Prediction time is before every post-outcome field.
- [x] Primary metric matches the imbalanced multi-class objective.
- [x] Success metric contains measurable thresholds.
- [x] Allowed and excluded features are disjoint.
- [x] Semantic validation runs before training.
