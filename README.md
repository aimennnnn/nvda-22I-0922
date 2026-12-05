# NVDA Market Intelligence

Roll no: 22I-0922 | MLOps and Production AI Engineering, Fall 2026 | Individual open lab

A service that runs by itself. After each completed NVDA trading session it estimates the
probability that the next session closes higher, submits that prediction to the instructor
API, watches its own data quality and drift, and retrains itself when drift is detected.

This is a simulated research service. It does not place trades and is not investment advice.

## Architecture

```
                 instructor API (replay only)
                        ^   |
        predictions,    |   |  session, bars
        agent events    |   v
+---------------------------------------------+        +------------+
| app (port 8000)                             | -----> | mlflow     |  training runs,
|  FastAPI: /health /ready /prediction/latest |        | (5000)     |  params, metrics,
|           /metrics /agent/status            |        +------------+  model artifacts
|  agent loop: FETCH -> VALIDATE -> DRIFT     |
|              -> PREDICT/ABSTAIN -> SUBMIT   |        +------------+     +--------------+
|              -> (RETRAIN -> GATE ->         | <----- | prometheus | --> | alertmanager | --> Slack
|                  PROMOTE or REJECT)         | scrape | (9090)     |     | (9093)       |
+---------------------------------------------+        +------------+     +--------------+
   volumes: evidence, models, state                          ^
                                                             |
                                                       +------------+
                                                       | grafana    |
                                                       | (3000)     |
                                                       +------------+
```

| Folder | What is in it |
|---|---|
| `src/nvda/` | The application (see "Code map" below) |
| `tests/` | 52 automated tests |
| `monitoring/` | Prometheus rules, Alertmanager config, Grafana dashboard, MLflow image |
| `data/` | DVC pointer files. The CSV files themselves are not in Git. |
| `dvc-storage/` | The DVC remote, kept in the repository so `dvc pull` works after a clone |
| `evidence/` | Data and model manifests, drift calibration, rehearsal traces and receipts |
| `scripts/` | Drift calibration, DVC evaluation stage, MLflow export |

## Start

Needs Docker with Compose, Git, and DVC (`pip install dvc`).

```
git clone https://github.com/aimennnnn/nvda-22I-0922.git
cd nvda-22I-0922
dvc pull                      # restores data/nvda.csv and data/train_snapshot.csv
cp .env.example .env          # then fill in the values (Windows: copy .env.example .env)
docker compose up --build -d
docker compose ps
```

The first start trains the first model from `data/nvda.csv`, so `/ready` turns true after
about 20 seconds.

| URL | What |
|---|---|
| http://localhost:8000/health | Process is alive |
| http://localhost:8000/ready | Model is loaded (503 until then) |
| http://localhost:8000/prediction/latest | Last attempted prediction |
| http://localhost:8000/metrics | Prometheus metrics |
| http://localhost:8000/agent/status | What the agent is doing |
| http://localhost:9090 | Prometheus (alerts under /alerts) |
| http://localhost:9093 | Alertmanager |
| http://localhost:3000 | Grafana, dashboard "NVDA Market Intelligence - Operations" |
| http://localhost:5000 | MLflow, experiment `nvda-direction` |

Stop with `docker compose down`. Named volumes are kept, so models, receipts and traces
survive a restart.

## Configuration

Everything is set in `.env` (never committed). `.env.example` lists every key.

| Variable | Meaning |
|---|---|
| `ROLL_NO` | Roll number, kept as a string |
| `DATA_MODE` | `offline` (CSV only, never contacts the instructor API) or `replay` |
| `DATASET_PATH` | Development CSV inside the container, `/data/nvda.csv` |
| `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` | Instructor connection, required in replay |
| `POLL_SECONDS` | Fallback poll interval; the server's `poll_seconds` wins when present |
| `BARS_LIMIT` | Rows requested per snapshot, 1 to 1500 |
| `EVIDENCE_PATH` | Where logs and receipts are written, `/evidence` |
| `SLACK_WEBHOOK_URL` | Slack incoming webhook for alerts (secret) |
| `GRAFANA_USER`, `GRAFANA_PASSWORD` | Grafana login |

The app checks this at start and stops with a clear message if something is wrong, for
example `DATA_MODE=replay` without a token. Drift and quality thresholds are not
configurable: they are fixed in `src/nvda/policy.py`.

### Switching to replay

Edit `.env`: set `DATA_MODE=replay` and fill in `MARKET_API_URL`, `MARKET_API_TOKEN` and
`SESSION_ID`. Then run the same command, `docker compose up --build -d`. The agent starts
polling by itself. No other step is needed.

## Test and train

```
docker compose exec app python -m pytest -q -p no:cacheprovider     # test
docker compose exec app python -m nvda.train                        # train
```

`nvda.train` trains a candidate, runs the quality gate, and promotes or rejects it. In
offline mode it uses the development CSV. In replay mode it uses the data visible so far.
To see a rejection on purpose:

```
docker compose exec app python -m nvda.train --family overfit_demo --trigger demo-reject
```

## How one event is handled

1. **FETCH** the snapshot and check that session, event and date match. The raw snapshot is saved once and never overwritten.
2. **VALIDATE** every bar. Bad rows are rejected, never repaired.
3. **DRIFT_CHECK** on valid rows, and settle earlier forecasts whose outcome is now known.
4. **PREDICT**, or **ABSTAIN** if the latest bar is invalid, data is too short, or no model is loaded.
5. **SUBMIT**. The exact payload is saved to disk first, and retries send the same bytes.
6. If drift is new: **RETRAIN_REQUESTED**, **TRAIN**, **QUALITY_CHECK**, then **PROMOTE** or **REJECT**, in a background thread so polling continues.

Every step is written to `agent_events.jsonl`. In replay the important ones are also sent
to `POST /v1/agent-events`, with receipts saved in `agent_receipts.jsonl`.

Agent states at `/agent/status`: `STARTING`, `OFFLINE_IDLE`, `WAITING`, `PROCESSING`,
`SUBMITTED`, `SUBMIT_FAILED`, `CLOSED`, `FINISHED`, `CONFIG_ERROR`.

## Data versions (DVC)

| File | Version | Rows | Last date |
|---|---|---|---|
| `data/nvda.csv` | raw development CSV | 1259 | 2018-02-07 |
| `data/train_snapshot.csv` | v1, initial training snapshot | 982 | 2016-12-30 |
| `data/train_snapshot.csv` | v2, changed snapshot (current) | 1259 | 2018-02-07 |

Hashes are in `evidence/data_manifest.json`. `dvc repro` runs the `evaluate` stage in
`dvc.yaml` and writes `metrics/walk_forward.json`; `dvc metrics show` prints it.

To go back to v1: find the commit with `git log --oneline -- data/train_snapshot.csv.dvc`,
then `git checkout <commit> -- data/train_snapshot.csv.dvc dvc.lock` and `dvc checkout`.

## Model lifecycle (MLflow)

Each training is one MLflow run in the experiment `nvda-direction`, with parameters,
metrics, the model file, and tags for the data hash, DVC hash, Git commit, model version
and the gate decision. The serving model is described by `model_manifest.json` in the
evidence folder, and every promotion, rejection and rollback is one line in
`promotions.jsonl` on the `models` volume.

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:

1. `test`: restores data with `dvc pull`, runs the DVC pipeline, the tests and a training run.
2. `build`: builds the image, starts it, calls the endpoints and runs the tests inside it.
3. On `main` and on version tags it publishes the image to
   `ghcr.io/aimennnnn/nvda-22i-0922`. A tag `v1.0.0` publishes `:1.0.0` and `:latest`.

The registry login uses the token GitHub creates for each run. No secret is stored in the repository.

## Replay rehearsal (local mock)

`compose.rehearsal.yaml` adds a mock of the instructor API made from the development CSV.
It runs as a separate Compose project, so it has its own volumes and cannot change real
replay state.

```
docker compose down
docker compose -p nvda-rehearsal -f compose.yaml -f compose.rehearsal.yaml up --build -d
```

The mock releases 38 events with two malformed bars (events 3 and 7) and a market shift
from event 5. The run recorded in `evidence/rehearsal/` gave:

| What | Result |
|---|---|
| Events released / predictions accepted | 38 / 38, every one HTTP 201 on the first attempt |
| Predicted / abstained | 36 / 2 (both abstentions `INVALID_DATA`, the two malformed bars) |
| Drift first detected | event 16, eleven events after the shift began |
| Retraining | 3 drift requests: 1 promoted (`nvda-v3`), 2 rejected by the gate (`nvda-v4`, `nvda-v5`) |
| MLflow runs | 5 (`bootstrap`, `cutoff_guard`, three `drift_alert`) |
| Evidence delivered to the mock | 96 records, all receipted |
| Alerts routed by Alertmanager to Slack | `NvdaDataValidationFailure`, `NvdaDriftDetected`, `NvdaCandidateRejected` |
| Forecast quality on 36 matured labels | Brier 0.2326 vs baseline 0.2408 (skill 3.4 percent), accuracy 0.611, balanced accuracy 0.50 |

Screenshots of the dashboard, the alerts and the Slack channel are in `evidence/screenshots/`.

## Evidence

During a run everything is on the `evidence` volume. To copy it out:

```
docker compose exec app python scripts/export_mlflow.py /evidence/mlflow_runs.json
docker compose cp app:/evidence ./evidence/export
```

| File | Content |
|---|---|
| `predictions.jsonl` | One line per submission attempt: payload, HTTP status, receipt |
| `agent_events.jsonl` | Every agent step with measured values |
| `agent_receipts.jsonl` | Receipts for evidence sent to the instructor API |
| `alertmanager_notifications.jsonl` | Alerts that Alertmanager delivered (no secrets) |
| `snapshots/` | The raw snapshot received for each event |
| `model_manifest.json` | The serving model: version, hash, cutoff, data version, run id |
| `mlflow_runs.json` | Export of all training runs |

## Limitations

- **Uncertainty.** Next-day direction is close to random. On held-out data the model beats
  the baseline Brier score by about 1 to 2 percent and its balanced accuracy is about 0.50.
  It mostly says UP because NVDA rose on about 56 percent of days. The probability is the
  useful output, not the direction.
- **No guarantee of returns.** Past behaviour does not predict future prices. This must not
  be used to trade.
- **Data availability.** The service only knows daily OHLCV bars. It sees no news, earnings
  or intraday data, and it abstains when the latest bar is invalid.
- **Drift.** Detection needs about 12 to 14 sessions after a change, and retraining right
  after a change has little new data to learn from.
- **Single instance.** The agent must run as one process. Two copies would both submit.
- **Local storage.** The DVC remote is a folder in this repository and MLflow uses SQLite.
  A team would use cloud storage and a database server.
- **Image tags.** Prometheus, Alertmanager and Grafana use `latest`. Pinned versions would
  be more reproducible.

## Code map

| File | Job |
|---|---|
| `config.py` | Reads and checks environment settings |
| `data.py` | Loads bars, validates them, computes the snapshot hash |
| `features.py` | Features and labels from past data only |
| `model.py` | Model, walk-forward evaluation, baseline, quality gate |
| `policy.py` | All fixed thresholds |
| `drift.py` | Data drift (KS) and performance drift |
| `registry.py` | Model versions, serving pointer, promote, reject, rollback |
| `train.py` | Training pipeline and command line |
| `tracking.py` | MLflow logging |
| `agent.py` | The agent loop and its tools |
| `store.py` | Files that must survive a restart |
| `client.py` | HTTP client for the instructor API |
| `metrics.py` | Prometheus metrics |
| `api.py` | The REST endpoints |
| `mock.py`, `mock_server.py` | Local mock of the instructor API |

AI assistance (Claude) was used for planning and development.
