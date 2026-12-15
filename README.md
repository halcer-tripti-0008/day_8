# Day 08 - Ticket Category Prediction with Leakage Prevention

A small, fully tested data-science workflow for the Day 08 brief: define the
problem, audit the data, create a reproducible split, fit preprocessing only on
training data, establish a baseline, prove that leakage inflates scores, and
record every decision.

The project ships with a deterministic synthetic ticket export so the full
workflow runs without customer data, plus a hard feature guard that refuses to
build a production pipeline from post-outcome columns.

## Results snapshot (seed 42, 1200 source tickets)

| Item | Value |
|---|---|
| Raw rows / modeling rows | 1230 / 1166 (34 missing labels, 30 duplicates removed) |
| Split | stratified random 60/20/20 -> 699 / 233 / 234 |
| Dummy baseline (test) | macro F1 0.118, accuracy 0.419 |
| Clean logistic baseline (test) | macro F1 **0.769**, accuracy 0.821, weighted F1 0.830 |
| Leaky diagnostic (test) | macro F1 0.975, inflation **+0.205** -> leakage confirmed |
| Time-based holdout | macro F1 0.777, accuracy 0.826, class-share drift 0.121 |
| Acceptance criteria | 5/5 passed |
| Run fingerprint | `43288abd4bc839fa` |

Per-category test F1: billing 0.885, technical 0.857, account 0.771,
shipping 0.739, other 0.595. The declared success bar is macro F1 >= 0.75,
every category >= 0.55 and accuracy >= 0.80, so this baseline meets it; the
rare `other` queue remains the weakest class and is documented as a limitation.

Full output lives in [`artifacts/`](artifacts/): `decisions.md`, `metrics.json`,
`audit.json`, `run_log.txt`, and both datasets.

## What the workflow demonstrates

1. **Problem framing** - target, prediction time, allowed features and metric
   are stored in a validated `ProblemSpecification`, not only in prose.
2. **Data audit** - class counts, missing labels, duplicate rows, duplicate
   ticket ids, missing values, date range, and leakage candidates.
3. **Split and baseline** - reproducible stratified split, duplicate-safe
   preparation, train-only preprocessing, paired dummy/logistic baselines.
4. **Leakage prevention** - a registry plus automatic proxy/identifier
   detection, an executable guard (`LeakageError`), and a diagnostic model that
   deliberately uses leaky columns to quantify the inflation.
5. **Decision record** - assumptions, baseline scores, leakage evidence,
   limitations and reproduction commands in Markdown and JSON.

## Project layout

```text
day_8/
|-- src/ticket_leakage/
|   |-- config.py          # column contract, leakage registry, seeds
|   |-- data.py            # deterministic synthetic ticket export
|   |-- problem.py         # validated Task A problem specification
|   |-- audit.py           # Task B audit and leakage detection
|   |-- preparation.py     # drop missing labels, deduplicate before split
|   |-- splits.py          # stratified + time splits, duplicate checks
|   |-- pipeline.py        # leakage guard, preprocessing, baselines
|   |-- evaluate.py        # macro F1 and the accuracy-is-misleading logic
|   |-- experiment.py      # end-to-end orchestration
|   |-- acceptance.py      # maps acceptance criteria to evidence
|   |-- report.py          # decision record, run log, artifact writer
|   |-- cli.py             # command line entry point
|   `-- __main__.py
|-- scripts/run_experiment.py
|-- tests/                 # pytest suite (174 tests)
|-- docs/                  # problem spec, leakage analysis, decisions, viva
|-- artifacts/             # real run output committed for review
|-- Dockerfile             # reproducible test/run environment
|-- pyproject.toml
`-- requirements.txt
```

## Setup

Requires Python 3.10+.

The workflow needs at least **300 source tickets** so every category, including
the rare `other` queue, can appear in every split. The default of 1200 is
recommended for stable estimates; the generator itself allows smaller frames for
unit-level inspection but the experiment refuses to run on them.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .          # optional: enables the ticket-leakage command
```

Run everything:

```bash
python -m pytest
python scripts/run_experiment.py --seed 42 --rows 1200
```

Equivalent module/console forms after an editable install:

```bash
python -m ticket_leakage --seed 42 --rows 1200
ticket-leakage --seed 42 --rows 1200
```

Use a real export with:

```bash
python scripts/run_experiment.py --dataset path/to/tickets.csv --outdir artifacts
```

The CSV must contain the 16 columns described in
[`docs/problem_specification.md`](docs/problem_specification.md).

### Docker (recommended on locked-down machines)

The host used to build this project is Windows on ARM; its Application Control
policy blocks compiled Python extensions with an error like
`DLL load failed while importing _multiarray_umath: An Application Control policy
has blocked this file`. The code is standard scikit-learn/pandas, and the whole
suite was verified in the container image:

```bash
docker build -t ticket-leakage .
docker run --rm -v "$PWD:/app" -w /app ticket-leakage python -m pytest
docker run --rm -v "$PWD:/app" -w /app ticket-leakage \
    python scripts/run_experiment.py --seed 42 --rows 1200
```

On PowerShell, use `-v "${PWD}:/app"`. The image installs the same
`requirements.txt`, so results are identical across platforms apart from normal
floating-point noise.

## How the pieces work

### Target and metric

- Target: `category` (billing, technical, account, shipping, other).
- Unit: one ticket at creation time, before triage or resolution.
- Primary metric: macro F1, because the largest category is ~42% of labeled
  rows and the rare `other` queue matters operationally.
- Accuracy is still reported, but only as a contrast. The most-frequent dummy
  scores 0.419 accuracy with 0.118 macro F1, which is exactly the trap the viva
  question asks about.

### Audit and preparation

The audit reports 34 missing labels, 30 exact duplicate rows (60 rows share a
ticket id), missing values in operational fields, and six leakage candidates.
Preparation drops unlabeled rows first, then deduplicates on a content signature
(`subject`, `description`, timestamp, channel, priority, tier, region, tenure,
prior count). Deduplication happens **before** the split, so duplicate content
cannot straddle train and test.

### Split

The benchmark uses a fixed-seed stratified 60/20/20 split. Validation selects
between candidates; the test set is scored once for the selected model. A
separate chronological 70/30 holdout simulates forward-looking production and
exposes temporal drift; it is diagnostic only. Every split records an index
fingerprint, sizes, class proportions and a zero cross-split duplicate count.

### Preprocessing boundary

All preprocessing is inside a scikit-learn `Pipeline`:

- numeric: median imputation -> standardisation;
- categorical: most-frequent imputation -> one-hot with
  `handle_unknown="ignore"`;
- text: subject + description -> TF-IDF (1-2 grams, sublinear TF).

`preprocessor_fit_evidence()` recomputes train medians, imputed means and
categorical levels from the training frame and compares them with fitted
transformer state. The run records `test_rows_seen_during_fit = 0`, and tests
also prove that scoring test rows does not change one-hot categories, imputer
statistics or the text vocabulary.

### Leakage guard and diagnostic

`assigned_team`, `status`, `resolution_time_hours`, `resolution_note`,
`closed_at` and `ticket_id` are registered leakage columns. Building a pipeline
with any of them raises `LeakageError` with the reason. The diagnostic pipeline
is an explicit, documented opt-out and reaches 0.975 macro F1 versus 0.769 for
the clean model - a 0.205 inflation that confirms the risk. Details and audit
evidence are in [`docs/leakage_risks.md`](docs/leakage_risks.md).

## Acceptance criteria

| Criterion | Evidence in this project |
|---|---|
| Target and metric align with the stated problem | Validated spec uses `macro_f1`; imbalance warning and dummy contrast recorded |
| Split strategy is justified | Stratified 60/20/20 (fixed seed), dedupe before split, zero cross-split duplicates, chronological robustness check |
| Preprocessing is fitted only on training data | Pipeline-scoped preprocessing; train-only statistics evidence and tests for imputer, scaler, encoder and TF-IDF |
| Leakage risks are documented | Registry + automatic detection, 6 findings with evidence, `LeakageError` guard, quantified inflation |
| Baseline is reproducible | Fixed seed, stable split/metrics fingerprint, repeated-run test, JSON artifacts |

`ExperimentResult.acceptance()` computes these five flags from run evidence, and
`tests/test_experiment.py` asserts all of them.

## Tests

```bash
python -m pytest
```

The suite contains 174 tests covering generation, audit, problem validation,
split integrity, duplicate leakage, the feature guard, train-only preprocessing,
metrics, the full experiment, the report renderer, artifact writing, the CLI, and
the utility layer. All tests pass, including a run with warnings treated as
errors (`python -m pytest -W error`).

A separate multi-seed review probe exercised 10 seeds at 300, 500 and 1200
source rows: every run passed all five acceptance checks with zero warnings and
zero cross-split duplicates. The minimum-size guard exists because below 300 raw
rows the rare class can fall under the minimum required for stratified splits,
which previously produced a raw `ValueError` from the CLI.

## Documentation

- [`docs/problem_specification.md`](docs/problem_specification.md) - Task A.
- [`docs/leakage_risks.md`](docs/leakage_risks.md) - Task B/D leakage analysis.
- [`docs/design_decisions.md`](docs/design_decisions.md) - Task D decision log.
- [`docs/viva_answers.md`](docs/viva_answers.md) - the four technical viva answers.
- [`docs/daily_report.md`](docs/daily_report.md) - filled daily report.
- [`artifacts/decisions.md`](artifacts/decisions.md) - generated decision record from the real run.

## Assumptions and limitations

- The dataset is synthetic; leakage is planted deliberately to make the audit
  observable. Ticket text is simpler than real customer language.
- Labels are assumed correct and available at the recorded category level.
- Duplicate content is treated as the same underlying ticket.
- Only five categories and no cross-ticket/customer history are available.
- The baseline is a regularised linear model with balanced class weights; no
  hyperparameter search is performed.
- The chronological holdout reuses modeling rows, so it is a diagnostic and not
  a second untouched test.
- Accuracy is reported but must not drive model selection for this target.

## Reproducibility

Given the same dataset, seed and library versions, the run fingerprint is
stable. The fingerprint hashes the split indices, selected model, test metrics
and modeling configuration. To verify:

```bash
python scripts/run_experiment.py --seed 42 --rows 1200
python scripts/run_experiment.py --seed 42 --rows 1200
```

Both runs should print fingerprint `43288abd4bc839fa` and 5/5 acceptance.
