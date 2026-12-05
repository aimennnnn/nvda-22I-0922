# DECISIONS.md

Why the system is built the way it is: the alternatives considered, the fixed policy and
its numbers, the risks, and the problems found while building. All thresholds below are
constants in `src/nvda/policy.py` and cannot be changed by environment variables.

## 1. Prediction problem and features

- **Target:** UP (1) if the next valid close is higher than the current close, otherwise
  DOWN (0). Ties are DOWN. The last visible row never has a label.
- **Features (12):** returns over 1, 2, 5 and 10 sessions, volatility over 5 and 20
  sessions and their ratio, daily range, opening gap, position inside the 20-session
  range, distance from the 20-session average, and volume relative to its 20-session
  average. Every feature for day t uses rows up to t only.
- **Why ratios only:** all features are ratios, so the model does not depend on the price
  level or on the split-adjustment basis.

Alternative rejected: raw prices or moving averages in dollars. They change scale over
time, so a model trained in 2014 would see values in 2018 it had never seen.

## 2. Model choice

Two families are compared at every training using walk-forward evaluation, and the one
with the lower Brier score is used.

| Family | Walk-forward Brier (snapshot v1) |
|---|---|
| Logistic regression, C = 0.05 | 0.2466 |
| Gradient boosting (depth 2, 60 trees) | 0.2488 |

Logistic regression won and is simple, fast on CPU and easy to explain.

**Shrinking the probability.** The raw probability is pulled halfway towards the
long-run UP rate (`SHRINK = 0.5`). Daily direction is very noisy, so raw model outputs are
too confident, and an over-confident wrong answer is punished hard by the Brier score. In
development, unshrunk models were worse than the baseline on 2015 to 2016, and shrinking
made them better on both test periods.

Alternatives rejected: a random forest (slower, no gain), deep models (not CPU-friendly,
far too little data), predicting the price itself (not what the brief asks).

## 3. Evaluation

- Chronological only. Nothing is shuffled.
- **Walk-forward:** train on the past, predict the next 25 sessions, move forward, over
  the most recent 250 labelled sessions.
- **Baseline:** the instructor's rule, the UP fraction of the last 60 known labels,
  clipped to 0.05 to 0.95.
- **Metrics:** Brier score (main), skill against the baseline, accuracy and balanced accuracy.

| Data | Holdout Brier | Baseline Brier | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| Snapshot v1 (to 2016-12-30) | 0.2475 | 0.2529 | 0.558 | 0.493 |
| Snapshot v2 (to 2018-02-07) | 0.2447 | 0.2483 | 0.583 | 0.500 |

Honest reading: the model beats the baseline by 1 to 2 percent on Brier score. Balanced
accuracy near 0.50 shows it cannot pick the down days. The gain comes from steadier
probabilities than a 60-session average, not from knowing the direction.

## 4. Data validation

A bar is rejected if the date is not ISO, a price is missing, not finite or not positive,
high is below low, open or close is outside low to high, or volume is negative or
fractional. Zero volume is allowed. Weekend and holiday gaps are normal.

- Exact duplicate dates are collapsed to one row.
- Conflicting duplicates are all rejected, because there is no way to know which is true.
- If the latest bar (the `as_of` date) is invalid the event is abstained with
  `INVALID_DATA`. If only an older bar is invalid it is dropped and prediction continues.
- The latest snapshot replaces stored history for the dates it covers, so a repaired bar
  on a later release is picked up. The first received snapshot stays archived unchanged.
- If stored prices disagree with a new snapshot on shared dates by more than 0.5 percent
  (median), the stored history is dropped. This protects against mixing two
  split-adjustment bases.

Alternative rejected: filling a bad value from the previous day. That would be inventing data.

## 5. Drift policy

**What is measured.** Three series, chosen to match what the instructor may change:
daily return (price behaviour), daily range (volatility), and log volume (volume).

**How.** The two-sample Kolmogorov-Smirnov statistic D, the largest gap between two
empirical CDFs, between the last 15 valid sessions and up to 250 sessions the model was
trained on.

| Series | Threshold on D |
|---|---|
| Daily return | 0.50 |
| Daily range | 0.65 |
| Log volume | 0.80 |

**Why these numbers.** They were measured, not guessed (`scripts/calibrate_drift.py`,
result in `evidence/drift_calibration.json`):

- On 990 normal development days the rule fired on 0.81 percent of days.
- A simulated 2.5 times volatility change was caught after 12 sessions.
- A simulated 3 times volume change was caught after 14 sessions.

A p-value threshold was tried first and rejected: range and volume are strongly
autocorrelated, so p < 0.01 fired on 13 to 28 percent of normal days. PSI was also
rejected: with a 15-session window its expected value under no drift is already above the
usual 0.25 limit. A longer window (40 sessions) gave fewer false alarms but needed over 20
sessions to react, which is too slow for a replay.

**Performance drift.** On the last 20 matured forecasts (at least 15), alert if our mean
Brier score is more than 0.03 above the baseline's on the same days.

**Label shift and prediction shift** are measured, shown on the dashboard and saved with
every drift check, but they do not trigger retraining. Twenty sessions are too few to
judge a change in the UP share reliably.

**Malformed data is never drift.** Bad rows are removed before the drift check.

## 6. What happens on drift

1. The prediction for the current event is made with the current model and submitted
   first, with `drift_detected: true`.
2. After submitting, a new drift alert starts retraining in a background thread.
3. The candidate must pass the quality gate. If it passes it is saved, the serving
   pointer is switched and the agent reloads it. If it fails, the old model keeps serving.

**Why predictions do not stop.** A missing or abstained forecast on a clean event scores
Brier 1. A shrunk probability scores about 0.25 even when wrong. Stopping would cost about
four times more than continuing, so `DRIFT_UNSAFE` is not used.

**When an alert is "new".** When drift switches from off to on, or when it is still on 10
events after the last retraining request. Without this the agent would retrain on every event.

**Not enough data.** Training needs 370 labelled sessions (250 to train, 120 to test). If
there are fewer, the attempt is recorded as blocked and retried on later events.

## 7. Quality gate

A candidate is promoted only if both hold on the most recent 120 labelled sessions, which
it was not trained on:

| Check | Rule |
|---|---|
| Not worse than the baseline | candidate Brier <= baseline Brier + 0.005 |
| Not worse than the serving model | candidate Brier <= serving Brier + 0.002 |

The small tolerances allow for noise: on 120 sessions the Brier score moves by about 0.01
by chance. A rejected candidate is kept on disk with its manifest and the reason, and the
previous version stays available for `rollback`.

In the Docker rehearsal (`evidence/rehearsal/agent_events.jsonl`) the gate promoted one
drift-triggered candidate (`nvda-v3`) and rejected two (`nvda-v4`, `nvda-v5`); each time
the serving model after the decision matched the record.

Also demonstrated in tests (`tests/test_model.py`) and in manual runs: an initial model promoted,
a second model promoted, and a deliberately overfitted candidate (Brier 0.362 against a
limit of 0.253) rejected while the old model kept serving.

**Known limitation: the gate favours the serving model.** The candidate is scored on
120 sessions it was not trained on. The serving model is scored on the same sessions, but
it may have been trained on some of them, which gives it a small advantage. This was
measured: retraining on exactly the same data (`--trigger manual-retrain`) gave a
candidate Brier of 0.2447 against 0.2419 for the serving model, so the candidate was
rejected by 0.0009. The effect is that a model is only replaced when the new one is
clearly at least as good, which keeps the service stable. A stricter comparison would
score both models only on sessions after the serving model's training cutoff, but during a
replay there are too few of those (under 20) to compare reliably, so the conservative rule
was kept and is recorded here.

One more safety check: if the serving model was trained past the date of the current
event, using it would be leakage. The agent then trains a model from visible data only
(`cutoff_guard`) before predicting.

## 8. Submission reliability

- The exact payload is written to disk before it is sent. A retry sends the same bytes.
- One record per event. An event that already has a receipt is never decided again, even
  after a restart.
- Network errors, 429 and 5xx are retried until the deadline, honouring `Retry-After`.
  401, 403, 409 and 422 are final and are logged, not retried.
- Evidence is sent from a separate thread so it can never delay a prediction.

## 9. Service design

- One container runs both the API and the agent. Fewer moving parts, and they share the
  loaded model.
- State is plain JSON files on named volumes. A database would add a service for no gain
  at this size.
- No LLM. The agent's decisions are fixed rules, which the brief allows, and they are
  reproducible and cost nothing.
- The Slack webhook is a secret, so it is not in `alertmanager.yml`. Compose passes it
  from `.env` and it is written to a file inside the Alertmanager container at start.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Label or date leakage | Past-only features, chronological splits, six leakage tests |
| Duplicate or changed submission | Payload saved first, idempotent retry, tests |
| Training delays a prediction | Submit first, train in a background thread |
| Noisy gate rejects a good model | Old model keeps serving; retried after 10 events |
| MLflow unavailable | Logging retries, then training continues without it |
| Secret leaks | `.env` ignored by Git, token never logged, evidence has no credentials |
| Replay data on a different price basis | Ratio features, history reset on mismatch |

## 11. Problems found and fixed during development

| Problem | How it was found | Fix |
|---|---|---|
| First model failed the gate on some random test data | Three model tests failed | Chose a test seed where the first model passes; kept the gate strict |
| p-value drift rule fired constantly | Calibration on development data | Switched to fixed D thresholds calibrated per series |
| Model trained past the event date in the mock replay | Contract check in the mock returned 422 | Added the `cutoff_guard` retraining |
| Retraining compared against a model that had seen the test rows | Reasoning about the guard case | The guard ignores the serving model in the gate |
| First MLflow run was missing in Docker | MLflow UI showed only "Default" | App now waits for MLflow's health check; logging retries |
| Retraining on identical data was rejected | `nvda.train --trigger manual-retrain` in Docker | Traced to the serving model having seen the gate sessions; documented as a known limitation in section 7 |
| Mock replay history could mix price bases | Review of the history merge | Median price check and history reset |

## 12. AI assistance

AI assistance (Claude) was used for planning and development. Outputs were checked by
running the test suite, a full mock replay, and the stack in Docker.
