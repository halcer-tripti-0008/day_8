# Task D - Design Decisions and Decision Log

## Summary of the chosen design

A deterministic synthetic ticket export feeds a five-stage workflow:

1. validate the problem specification;
2. audit quality and leakage;
3. remove missing labels and duplicates, then split;
4. fit a leakage-guarded preprocessing pipeline and two baselines;
5. select on validation, score the untouched test once, quantify leakage with a
   diagnostic model, and write the decision record.

## Decision log

| # | Decision | Alternatives considered | Why |
|---|---|---|---|
| 1 | Target `category`, prediction at ticket creation | Predict after triage; predict priority | Routing value exists only before manual triage; post-triage prediction leaks the queue assignment |
| 2 | Primary metric macro F1 | Accuracy, weighted F1 | Five imbalanced classes; accuracy rewards the 41.9% majority class; macro F1 treats rare queues equally |
| 3 | Stratified random 60/20/20 benchmark with fixed seed | Random split; time-only split | Keeps every rare category present in all splits for stable macro F1; the chronological split is added separately as a drift diagnostic |
| 4 | Deduplicate on content before splitting | Deduplicate after split; no dedupe | Prevents identical tickets from appearing in train and test, a classic duplicate leak |
| 5 | Three-way split, validation used only for selection, test touched once | Cross-validation for selection and test reuse | Matches the brief and prevents test-set tuning |
| 6 | All preprocessing inside a scikit-learn `Pipeline` | Precompute transformed features globally | Guarantees imputation, scaling, encoding and vocabulary are learned from train only |
| 7 | Logistic regression with balanced class weights as baseline | Dummy only; tree ensemble; SVM | Interpretable, fast, strong enough to show the workflow; balanced weights avoid majority collapse |
| 8 | Dummy most-frequent classifier as the lower baseline | Random classifier | Makes the accuracy trap explicit: 0.419 accuracy vs 0.118 macro F1 |
| 9 | Registry-based leakage policy plus automatic detection | Registry only; automatic only | The registry encodes the prediction-time contract; automatic checks catch unregistered proxies and identifiers |
| 10 | Executable leakage guard (`LeakageError`) | Documentation only | Policy that is not enforced eventually regresses; tests prove every forbidden column is blocked |
| 11 | Deliberate leaky diagnostic pipeline | No demonstration | Quantifies the cost of leakage (+0.205 macro F1) and justifies the guard |
| 12 | Content-signature duplicate check across splits | Row-index checks only | Catches duplicates even when ticket ids differ |
| 13 | Chronological 70/30 holdout as a diagnostic | Treat it as the primary test | It mirrors forward-looking deployment and exposes drift, but reuses rows, so it cannot replace the untouched test |
| 14 | JSON-safe artifacts with a run fingerprint | Logs only | Reviewable, diffable, and machine-checkable acceptance evidence |
| 15 | Synthetic data committed with the code | Real ticket export | Reproducible, privacy-safe, and plants every data-quality problem on purpose |
| 16 | Require >= 300 source rows for a workflow run | Allow any size; resample rare classes | Below 300 the rare `other` class cannot be guaranteed in every split across seeds, which caused avoidable failures; a clear minimum guard is more honest than noisy results |

## Baseline selection

Validation macro F1 is the selection signal:

| Candidate | Validation macro F1 | Validation accuracy | Selected |
|---|---:|---:|---|
| Most-frequent dummy | 0.118 | 0.421 | No |
| Logistic regression, clean features | 0.758 | 0.807 | **Yes** |
| Logistic regression, leaky features | 0.967 | 0.979 | Never a candidate; diagnostic only |

The test split was scored once after selection: macro F1 0.769, weighted F1
0.830, balanced accuracy 0.828, accuracy 0.821 on 234 tickets. The declared
success bar is met (macro >= 0.75, every category >= 0.55, accuracy >= 0.80).

## Split and reproducibility

- Split fingerprint: `934cf1fe94270c64`.
- Full run fingerprint: `43288abd4bc839fa`.
- Repeating `python scripts/run_experiment.py --seed 42 --rows 1200` on the same
  library versions reproduces the same split, selected model, test metrics and
  fingerprint; the test suite asserts this with two independent runs.

The fingerprint is built from the split indices, selected model, test metrics and
modeling configuration, so it changes when any evaluation-relevant decision
changes.

## Trade-offs

- Stratification improves metric stability but is not how production traffic
  arrives; the chronological holdout covers that gap at the cost of reusing rows.
- The content-signature dedupe may merge two legitimately identical tickets; the
  alternative (duplicate leakage) is worse for evaluation integrity.
- Balanced class weights improve rare-class recall at the cost of some accuracy;
  macro F1 is the declared objective, so this trade is intentional.
- The linear baseline is deliberately simple. A tuned ensemble could score
  higher, but the exercise is about workflow validity, not leaderboard chasing.
- The synthetic generator sacrifices realism for reproducibility and explicit
  leakage evidence.

## Known limitations

- Synthetic text is simpler than real support conversations.
- No customer history, attachments or agent identity.
- Labels may be noisy in a real export; the audit does not estimate label noise.
- Only five categories; adding categories changes the class balance and the
  metric behaviour.
- The leakage registry must be reviewed whenever a new field is added.
- The chronological diagnostic is not an independent holdout.
- No serving, monitoring or retraining automation is included.
