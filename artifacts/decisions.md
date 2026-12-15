# Day 08 Decision Record - Ticket Category Prediction

Run seed `42` | fingerprint `43288abd4bc839fa` | primary metric `macro_f1`

Regenerate everything with:

```bash
python scripts/run_experiment.py --seed 42 --rows 1200
```

## 1. Problem specification

| Field | Value |
|---|---|
| Title | Ticket category prediction for queue routing |
| Target | `category` |
| Unit of prediction | One historical support ticket at the moment it is created. |
| Prediction time | Immediately at ticket creation, before triage, queue assignment, agent handling or resolution. |
| Business objective | Route every new ticket to the correct resolution queue on arrival so manual triage time and first-response latency go down. |
| Success metric | Macro F1 >= 0.75 on the untouched test set, with every category F1 >= 0.55 and at least 0.80 accuracy. |
| Primary metric | `macro_f1` |
| Secondary metrics | `weighted_f1`, `balanced_accuracy`, `per_class_f1` |
| Metric rationale | The target is imbalanced (the largest category is close to half of all tickets) and every category matters operationally, including the rare 'other' queue. Macro F1 weights all categories equally, while accuracy would be dominated by the majority class and would reward a model that always predicts 'billing'. |

Allowed features: `customer_tenure_days`, `prior_ticket_count`, `channel`, `priority`, `customer_tier`, `region`, `subject`, `description`

Excluded features: `ticket_id`, `assigned_team`, `status`, `resolution_time_hours`, `resolution_note`, `closed_at`

## 2. Target and metric alignment

The workflow predicts a five-class ticket category at creation time. The test class mix is imbalanced, so accuracy alone would reward a majority-class model. Macro F1 is the primary metric and per-category F1 is reported so rare queues are visible.

| Category | Labeled rows | Share |
|---|---|---|
| billing | 501 | 0.419 |
| technical | 325 | 0.272 |
| account | 203 | 0.170 |
| shipping | 100 | 0.084 |
| other | 67 | 0.056 |

The most-frequent dummy baseline reaches 0.419 accuracy but only 0.118 macro F1, which shows why accuracy is misleading here.

## 3. Data audit

| Audit item | Value |
|---|---|
| Raw rows | 1230 |
| Columns | 16 |
| Missing labels | 34 |
| Duplicate rows | 30 |
| Rows with duplicate ticket ids | 60 |
| Date range | 2025-01-01T14:17:00 to 2025-11-27T19:36:00 |
| Leakage candidates | ticket_id, assigned_team, status, resolution_time_hours, resolution_note, closed_at |
| Modeling rows after cleaning | 1166 (34 missing-label rows removed, 30 duplicates removed) |

Warnings raised by the audit:

- 34 rows have a missing target label and must be excluded before supervised training.
- 30 duplicate rows detected. Deduplicate before splitting to prevent duplicate leakage across train and test.
- Leakage candidates detected: ticket_id, assigned_team, status, resolution_time_hours, resolution_note, closed_at. Never use them as features.
- Class imbalance: the largest category has 41.9% of labeled rows. Report macro F1; accuracy alone is misleading.

## 4. Split strategy and justification

| Property | Value |
|---|---|
| Strategy | `stratified_random_val20_test20` |
| Seed | 42 |
| Sizes (train/val/test) | 699/233/234 |
| Test share | 0.201 |
| Max train/test class share delta | 0.002 |
| Cross-split duplicate signatures | 0 |
| Split fingerprint | `934cf1fe94270c64` |

Stratified random 60/20/20 split with a fixed seed. Stratification keeps all five categories, including the rare 'other' queue, represented in every split so macro F1 is reliable. Rows are deduplicated on content before splitting, so the same ticket cannot appear in both train and test. Validation is used only to select between baseline candidates; the test split is scored once for the selected model. A separate chronological 70/30 holdout checks forward-looking stability because ticket mix drifts over time.

Integrity checks pass: the three index sets are disjoint, cover every modeling row exactly once, and no content signature appears in more than one split.

## 5. Preprocessing fitted only on training data

Every preprocessing step lives inside the scikit-learn `Pipeline`, so `fit` only sees the training split and `transform`/`predict` handle validation and test. The numbers below are recomputed from the training frame and compared with the fitted transformer state.

| Check | Value |
|---|---|
| Rows used to fit preprocessing | 699 |
| Numeric imputer statistics equal train medians | True |
| Scaler means equal imputed train means | True |
| One-hot categories learned from train only | True |
| Test rows seen during fit | 0 |
| Text vocabulary size | 495 |

| Numeric column | Imputer median | Train median | Scaler mean |
|---|---|---|---|
| customer_tenure_days | 196.0000 | 196.0000 | 246.7840 |
| prior_ticket_count | 2.0000 | 2.0000 | 2.4435 |

Pipeline stages: median imputation + standardisation for numeric fields; most-frequent imputation + one-hot encoding with `handle_unknown='ignore'` for categorical fields; subject and description combined and vectorised with TF-IDF (1-2 grams, sublinear TF). The classifier is logistic regression with balanced class weights.

## 6. Baselines and results

| Model | Role | Validation macro F1 | Validation accuracy | Test macro F1 | Test accuracy |
|---|---|---|---|---|---|
| Most-frequent dummy | Lower baseline | 0.118 | 0.421 | 0.118 | 0.419 |
| Logistic regression (clean features) | Candidate (selected) | 0.758 | 0.807 | 0.769 | 0.821 |
| Logistic regression (leaky features) | Diagnostic only, not a candidate | 0.967 | 0.979 | 0.975 | 0.983 |

Selection rule: Choose the candidate with the highest validation macro F1; break ties toward the simpler model. The test split is scored once, after selection.

Selected model: `logistic_regression`. On the untouched test split it scores macro F1 0.769, weighted F1 0.830, balanced accuracy 0.828 and accuracy 0.821 over 234 tickets.

The dummy baseline accuracy of 0.419 is close to the majority class share while its macro F1 is only 0.118; this is the accuracy trap the viva question asks about.

## 7. Leakage risks

assigned_team, status, resolution_time_hours, resolution_note and closed_at are produced after the category is known. A model using them should score far above the clean baseline. The gap is evidence of target leakage.

| Column | Kind | Why it leaks | Audit evidence |
|---|---|---|---|
| `ticket_id` | identifier | Row identifier: unique per ticket, no reusable signal and unsafe when duplicate tickets exist. | unique_ratio=0.976 |
| `assigned_team` | post_outcome | The resolution queue is assigned during triage, which already used the true category. It is not known before a prediction is made. | majority_accuracy=0.927, majority_baseline=0.419, coverage=1.000, n_unique_values=5 |
| `status` | post_outcome | Final ticket status is only known after the ticket has been handled. | majority_accuracy=0.419, majority_baseline=0.419, coverage=1.000, n_unique_values=3 |
| `resolution_time_hours` | post_outcome | Measured after the ticket is resolved, which is after the label exists. | eta_squared=0.916, numeric=True |
| `resolution_note` | post_outcome_text | Free text written by the agent after the category was decided. | unique_ratio=0.004 |
| `closed_at` | post_outcome | Timestamp recorded only when the ticket closes. | unique_ratio=0.929, datetime=True |

Diagnostic result: clean test macro F1 0.769 vs leaky test macro F1 0.975, an inflation of 0.205. Verdict: **confirmed**. This is exactly why the production pipeline has a hard guard: constructing a feature set with any of these columns raises `LeakageError`.

## 8. Time-based robustness check

| Property | Value |
|---|---|
| Strategy | `time_ordered_val0_test30` |
| Train rows | 816 |
| Test rows | 350 |
| Test share | 0.300 |
| Forward-looking macro F1 | 0.777 |
| Forward-looking accuracy | 0.826 |
| Max class share drift | 0.121 |

Classes drift over the year, so a forward-looking score is lower than the stratified benchmark. Production should retrain on a rolling window and monitor drift.

## 9. Assumptions and limitations

Assumptions:

- The recorded category is the correct operational label for the ticket.
- All allowed fields are captured before or at ticket creation.
- Duplicate content signatures describe the same underlying ticket.
- The historical snapshot is representative of the next scoring window.

Limitations:

- Synthetic ticket text is simpler than real customer language.
- No customer or agent history beyond the ticket row is available.
- Labels recorded by agents may contain noise.
- Only five categories exist in this dataset.
- The baseline is a linear model with default regularisation.

Additional implementation limits: the dataset is synthetic and the leakage columns are planted on purpose; the duplicate signature is a heuristic (identical content means the same ticket); no hyperparameter search is performed beyond the fixed baseline configuration; the chronological holdout is a diagnostic and reuses modeling rows, so its score must not be treated as a second untouched test.

## 10. Reproduction

```bash
python -m pip install -r requirements.txt
python -m pytest
python scripts/run_experiment.py --seed 42 --rows 1200
```

Given the same dataset, seed and library versions, the run fingerprint is stable: `43288abd4bc839fa`.

## 11. Acceptance criteria

- [x] Target and metric align with the stated problem.
- [x] Split strategy is justified.
- [x] Preprocessing is fitted only on training data.
- [x] Leakage risks are documented.
- [x] Baseline is reproducible.

Overall: 5/5 criteria passed.
