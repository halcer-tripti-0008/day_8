# Task B/D - Leakage Risk Analysis

## Working definitions

- **Target leakage**: a feature contains information about the label that would
  not be available when a real prediction is made.
- **Post-outcome feature**: a field created or finalised after the outcome is
  known (status, resolution time, closed timestamp, resolution notes).
- **Target proxy**: an apparently innocent column that almost determines the
  label because it was derived from it (for example, the queue assigned during
  triage).
- **Duplicate leakage**: identical tickets appear in both train and test, so the
  model is scored on rows it has already seen.
- **Identifier leakage**: a near-unique id lets a model memorise rows instead of
  learning generalisable patterns.

## Audit findings (seed 42, 1200 source tickets)

| Column | Kind | Why it is unsafe | Evidence |
|---|---|---|---|
| `ticket_id` | identifier | Unique per ticket; duplicates share ids | unique ratio 0.976 |
| `assigned_team` | post-outcome / target proxy | Queue assigned during triage using the true category | majority accuracy 0.927 vs 0.419 baseline; 5 values |
| `status` | post-outcome | Only final after handling | majority accuracy 0.419 = baseline; semantically unavailable at creation |
| `resolution_time_hours` | post-outcome | Measured after resolution | eta-squared 0.916 with the target |
| `resolution_note` | post-outcome text | Written by the agent after classification | near-constant agent text (unique ratio 0.004) containing category language |
| `closed_at` | post-outcome | Timestamp recorded at closure | unique ratio 0.929 |

The audit reports 34 missing labels, 30 exact duplicate rows, and 60 rows that
share a duplicated ticket id in the raw export.

### Why `status` is listed even though it looks weak alone

`status` barely predicts this target statistically, but it is still created
after handling and therefore violates the prediction-time contract. The registry
encodes domain knowledge, not only statistical strength. A future dataset may
correlate status strongly with category, at which point an unguarded pipeline
would silently leak.

## Detection strategy

1. **Registry** (`config.LEAKAGE_REGISTRY`) - known post-outcome/identifier
   columns with a human-readable reason. This is the primary control because it
   encodes the prediction-time contract.
2. **Automatic categorical proxy** - a single column whose within-value majority
   accuracy beats the class-majority baseline by at least 0.20 with >= 50%
   coverage is flagged as a target proxy.
3. **Automatic numeric proxy** - a numeric column with eta-squared >= 0.60 is
   flagged.
4. **Automatic identifier** - a non-allowed column whose unique ratio is >= 0.95
   is flagged.
5. **Duplicate signature** - content is hashed from subject, description,
   timestamp, channel, priority, tier, region, tenure and prior count. Any
   signature appearing in more than one split aborts the run.

Automatic checks skip legitimate features so domain-approved columns are never
reported merely for being predictive.

## Quantified leakage demonstration

Two pipelines are fitted on exactly the same training rows and split:

| Feature set | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| Clean (creation-time features) | 0.758 | 0.769 | 0.821 |
| Leaky (adds `assigned_team`, `status`, `resolution_time_hours`, `resolution_note`) | 0.967 | 0.975 | 0.983 |

Inflation is +0.205 macro F1. This is the concrete cost of choosing the wrong
features: it looks like a near-perfect model and would collapse in production,
where the leaky fields do not exist yet.

The diagnostic pipeline exists only behind an explicit
`enforce_leakage_guard=False` opt-out. The default production builders always
call `assert_no_leakage` and raise `LeakageError` with the registry reason.

## Duplicate leakage control

`prepare_modeling_data()` removes unlabeled rows first (so a labeled copy of a
ticket survives), then deduplicates on the content signature **before** the
split. `assert_no_cross_split_duplicates()` recomputes signatures after the
split and raises if any content appears in more than one split. The reference
run records zero cross-split duplicate signatures.

## Residual risks and limitations

- The registry can miss a semantically leaky column that is statistically weak;
  review newly added fields against the prediction timestamp every time.
- Automatic thresholds are heuristics. They catch strong proxies, not subtle
  ones.
- The content signature is conservative: two genuinely different tickets with
  identical text, channel and timestamp would be merged. This is an accepted
  trade-off to guarantee no duplicate leakage.
- Time-based leakage within a customer (same customer filing related tickets) is
  not modelled because customer history is absent.
- The synthetic dataset plants leakage on purpose; real exports need the same
  audit before any modelling.
- Leakage prevention reduces invalid evaluation; it does not guarantee that the
  remaining features are sufficient for a good production model.
