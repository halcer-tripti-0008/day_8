# Technical Viva - Answers Without Notes

## 1. What is target leakage?

Target leakage is when a feature contains information about the target that
would not be available at the moment a real prediction must be made. The model
looks excellent offline and fails in production because the leaked field does not
exist yet, or only exists because the outcome was already decided.

Concrete example from this project: `assigned_team` looks like a normal
categorical feature, but the queue is assigned during triage after the true
category is known. A model using it reaches 0.975 test macro F1 versus 0.769 for
the clean model, a +0.205 inflation that is pure leakage. `resolution_time_hours`
(eta-squared 0.916 with the target), `resolution_note`, `status` and `closed_at`
are post-outcome in the same way.

How I prevent it:

1. Write down the prediction timestamp and allow only fields available then.
2. Register known leaky columns with reasons and exclude them by policy.
3. Enforce the policy in code: `assert_no_leakage` raises `LeakageError` before a
   pipeline can be built.
4. Audit for unregistered proxies and identifiers automatically.
5. Run a deliberate leaky diagnostic to confirm the risk and quantify the gap.

## 2. When would you use a time-based split?

Use it when the deployment is forward-looking and rows arrive over time with
drift, or when random splits would mix the future into the past. Examples:
fraud, demand, support volume, pricing, anything where the next scoring window
differs from the historical snapshot. It is also required when repeated entities
appear over time and a random split would let the model see future behaviour of
the same entity.

In this project ticket mix drifts across the year: billing is heavier early,
technical is heavier late. The chronological 70/30 holdout has a maximum class
share shift of 0.121 and scores 0.777 macro F1, close to the stratified 0.769 but
measured honestly against future-looking data. I report it as a robustness check
rather than the primary benchmark because a pure time split cannot guarantee rare
classes in every slice and reduces the amount of training data. The right
production design is a rolling time-based retrain with drift monitoring.

## 3. Why keep a final test set untouched?

Because every decision made while looking at a dataset makes that dataset a
worse estimate of future performance. If I tune features, thresholds or
hyperparameters on the test set, its score becomes optimistically biased and I no
longer know how the model will behave on genuinely unseen tickets.

The workflow therefore separates the roles:

- train: fit preprocessing and model parameters;
- validation: choose between the dummy and logistic candidates;
- test: score the already-selected model once, then report it.

The test split is deduplicated from train, stratified, fixed by seed and
fingerprinted. The run records `test_evaluated_once = True`, and the leakage
diagnostic is explicitly not a candidate. If I need another decision after seeing
the test score, I must collect new data or wait for the next holdout; I do not
reuse this test set for tuning.

## 4. Why can accuracy be misleading on imbalanced classes?

Accuracy gives every row equal weight, so the majority class dominates. A model
that always predicts the largest class can look impressive while being useless
for the classes the business cares about.

In this dataset the largest category is 41.9% of labeled rows. The most-frequent
dummy scores 0.419 accuracy but only 0.118 macro F1, with zero recall on the rare
queues. Even a 90/10 dataset would let a constant predictor reach 90% accuracy
while missing every minority case.

I use macro F1 as the primary metric because it averages per-class F1 equally;
I also report per-category F1, balanced accuracy and the confusion matrix. That
exposes exactly where the model fails: in the current baseline the rare `other`
queue has F1 0.595, far below billing's 0.885, even though overall accuracy is
0.821. Accuracy is still reported, but only as context, never as the selection
criterion.

## Likely follow-ups

**Is macro F1 always right?** No. If one class is overwhelmingly the business
priority, a cost-weighted metric or recall-at-precision may be better. The point
is to choose a metric that matches the decision, not to default to accuracy.

**Does removing leakage guarantee a good model?** No. It guarantees a valid
evaluation. The remaining creation-time features may still be insufficient; that
is a modelling question, not a leakage question.

**Why not cross-validate?** Cross-validation is a valid alternative for
selection, but it still must not touch the final test set. The brief asks for a
train/validation/test split with a baseline, and a single held-out validation set
is simpler to audit and fingerprint.
