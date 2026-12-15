# Day 08 - Daily Report

## Topics learned

- Framing a ticket-routing problem with an explicit target, prediction time and
  quantified success metric.
- Why macro F1 is appropriate for a five-class imbalanced target and how
  accuracy hides rare-class failure.
- Stratified versus chronological splits, reproducibility, and duplicate-safe
  splitting.
- Fit/transform boundaries: imputation, scaling, one-hot encoding and TF-IDF must
  all be learned inside the training split.
- Target leakage, post-outcome features, identifiers and duplicate leakage, and
  how to enforce a leakage policy in code.

## What I can explain without notes

- The difference between target leakage and a merely predictive feature.
- Why `assigned_team`, `resolution_time_hours`, `resolution_note`, `status` and
  `closed_at` are unavailable at ticket creation.
- Why the test split is scored exactly once, after validation-based selection.
- Why a dummy majority classifier can show high accuracy and very low macro F1.
- When a forward-looking time split is more honest than a random split.

## Implementation completed

- A deterministic synthetic ticket export with missing labels, duplicate records,
  missing operational values, temporal drift and planted leakage.
- Task A: validated problem specification with target, prediction time, feature
  policy, macro-F1 rationale and measurable success thresholds.
- Task B: audit of class counts, missing labels, duplicate rows/ids, missing
  values and six leakage candidates, with registry plus automatic proxy and
  identifier detection.
- Task C: duplicate-safe preparation, reproducible stratified split, chronological
  holdout, leakage-guarded preprocessing pipeline, dummy and logistic baselines,
  train-only fit evidence and a leaky diagnostic.
- Task D: generated decision record (`artifacts/decisions.md`), audit JSON,
  metrics JSON, run log, assumptions and limitations.
- 174 pytest tests and a CLI (`scripts/run_experiment.py`, `python -m
  ticket_leakage`, optional console script).
- A minimum-size guard (300 source rows) after review found that smaller runs
  could not guarantee the rare category in every split.
- Dockerfile used to verify the suite on a machine whose host Python blocks
  compiled extensions.

## Tests/experiment results

- Test suite: 174 passed, including `pytest -W error`.
- Review probe: 10 seeds at 300/500/1200 rows -> 0 acceptance failures,
  0 warnings, 0 cross-split duplicates.
- Reference run (seed 42, 1200 source tickets): 1230 raw rows, 1166 modeling rows.
- Split: 699 / 233 / 234 (train / validation / test).
- Dummy baseline: macro F1 0.118, accuracy 0.419.
- Clean logistic baseline: validation macro F1 0.758; untouched test macro F1
  0.769, weighted F1 0.830, balanced accuracy 0.828, accuracy 0.821.
- Leaky diagnostic: test macro F1 0.975; inflation +0.205 -> leakage confirmed.
- Time holdout: macro F1 0.777, accuracy 0.826, class-share drift 0.121.
- Acceptance criteria: 5/5 passed. Run fingerprint `43288abd4bc839fa`.

## One bug or challenge and its root cause

**Bug:** generating the Markdown decision record failed with
`IndexError: Replacement index 0 out of range for positional args tuple`.

**Root cause:** the template contained a bare positional `{}` placeholder inside
a string that was formatted with keyword arguments only
(`.format(macro=..., accuracy=...)`). Python tried to resolve index 0. The fix
was to name the placeholder (`{selected}`) and pass the selected model name. The
lesson: templates with many fields should use named placeholders everywhere, and
the report renderer needs a direct test rather than only being exercised through
the CLI.

A second challenge was environmental: the host is Windows on ARM and its
Application Control policy blocks numpy's compiled DLL, so no pandas/sklearn
import works in the host interpreter. Reinstalling numpy did not help. I verified
the entire suite in a Linux Python 3.12 container built from `requirements.txt`,
and documented the Docker command in the README.

## One design decision and why

I enforce the feature policy with a hard `LeakageError` in
`build_pipeline()` instead of relying on documentation and reviewer discipline.
The leaky diagnostic demonstrates that a post-outcome feature can raise macro F1
from 0.769 to 0.975; without an executable guard, that kind of column can silently
re-enter a pipeline during refactoring. The guard is covered by parametrised
tests for every registered column, the target, and the reserved timestamp.

## Blocker and what I tried

**Blocker:** host Python cannot import numpy/pandas/scikit-learn because the
Application Control policy blocks `_multiarray_umath.pyd`.

**What I tried:** checked for another Python installation (only the ARM64 build
exists), reinstalled numpy from a wheel, and confirmed scipy/pandas fail for the
same reason. I did not try to disable the security policy. Instead I used the
available Docker engine, built an image from the same `requirements.txt`, and ran
the complete pytest suite and the CLI there. That container is now the documented
verification path; the code itself is a normal cross-platform scikit-learn
project.

## Tomorrow's plan

- Add probability calibration and inspect per-class confidence for routing.
- Try a class-weighted linear SVM or gradient boosting and compare with the same
  split and metric, still selecting only on validation.
- Add rolling-window retraining simulation on the chronological data to quantify
  drift over time.
- Explore cost-sensitive thresholds where misrouting a billing ticket costs more
  than misrouting `other`.
- Add a lightweight model card and a monitoring checklist for data drift and
  leakage regressions.
