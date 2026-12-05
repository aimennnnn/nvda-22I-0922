# PLAN.md — NVDA Market Intelligence

Roll no: 22I-0922
Status: initial plan, written before any code. Changes are added at the bottom under "Plan changes".

## 1. Goal

A service that runs by itself and, for each completed NVDA trading session, predicts
whether the next session closes higher. It gives a direction and a probability,
submits them to the instructor API during replay, watches its own data quality and
drift, and retrains itself when drift is detected.

## 2. Architecture (Docker Compose)

| Service | Job |
|---|---|
| `app` | FastAPI on port 8000 plus the agent loop running in the background |
| `mlflow` | Stores training runs, metrics and model artifacts |
| `prometheus` | Scrapes `app:8000/metrics`, checks alert rules |
| `alertmanager` | Sends alerts to Slack |
| `grafana` | Dashboard: data quality, drift, submissions, latency, model lifecycle |

Persistent named volumes: evidence, models and agent state, MLflow, Prometheus, Grafana.
All settings come from `.env`. No secrets in Git.

## 3. Main decisions (details and alternatives go in DECISIONS.md)

- **Target:** UP = 1 if next close > this close, else 0 (ties are DOWN).
- **Features:** only from data up to day t: returns over 1/2/5/10 sessions,
  rolling volatility, volume change, daily range, gap, position inside recent range.
- **Model:** start with logistic regression (simple, gives probabilities, fast on CPU).
  Compare against gradient boosting. Pick by walk-forward Brier score.
- **Evaluation:** chronological split only, walk-forward folds, never shuffle.
  Compare against the instructor baseline (historical UP fraction over 60 sessions).
  Report accuracy, balanced accuracy, Brier.
- **Data validation:** unique ascending dates, positive finite prices, low <= open/close <= high,
  volume a non-negative integer. Bad rows are rejected, never repaired by guessing.
- **Drift:** PSI between the training reference and the most recent window, on returns,
  volatility and volume change. Also a performance check on matured labels (rolling Brier).
  Malformed data counts as data quality, not drift.
- **Retraining:** every actionable drift alert triggers retraining automatically.
  If there is not enough clean labelled data, record it as blocked and retry later.
- **Quality gate:** candidate is promoted only if it beats fixed thresholds on a
  past-only holdout and is not worse than the current model. Otherwise it is rejected
  and the current model keeps serving. Previous model is kept for rollback.
- **Idempotence:** the exact payload is saved to disk before sending. Retries resend the
  same payload. One accepted decision per event, even after a restart.
- **Modes:** `DATA_MODE=offline` uses the CSV only. `DATA_MODE=replay` polls the instructor API.
  A local mock of the API contract is used for testing.

## 4. Order of work (240 minutes)

| Minutes | Work | Commit |
|---|---|---|
| 0-15 | Repo, this plan, folder layout | plan |
| 15-45 | Data loading, validation, hashing, DVC snapshot v1 | data pipeline |
| 45-85 | Features, training, walk-forward evaluation, MLflow run | model |
| 85-125 | API endpoints, metrics, agent loop, payload store, mock server | service + agent |
| 125-150 | Drift check, retraining, quality gate, promotion and rejection | adaptation |
| 150-180 | Compose, Prometheus, Grafana, Alertmanager to Slack | monitoring |
| 180-205 | Tests, GitHub Actions, image publish to GHCR | CI |
| 205-225 | DVC snapshot v2, second MLflow run, evidence export | lifecycle evidence |
| 225-240 | README, DECISIONS.md, challenge.md, submission.json, final push | docs |

## 5. Risks

| Risk | What I do about it |
|---|---|
| Time runs out | Build in mark order; every stage ends in a working commit |
| Label leakage | Features use past rows only; a test checks it |
| Daily direction is close to random | Aim for well-calibrated probabilities, not high accuracy |
| Slack webhook not ready | Set it up early, test with a manual alert |
| Duplicate or conflicting submissions | Persist payload first, resend the same bytes |
| Retraining blocks polling | Train in a separate thread; polling continues |
| Secrets leak | `.env` is git-ignored; webhook and token only read at runtime |

## 6. AI usage

AI assistance (Claude) is used for planning and coding. Every prompt is logged in
`prompts.jsonl` with what was accepted or changed and how it was verified.

## Plan changes

(none yet)
