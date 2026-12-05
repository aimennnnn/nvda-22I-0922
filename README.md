# NVDA Market Intelligence

[![CI](https://github.com/aimennnnn/nvda-22I-0922/actions/workflows/ci.yml/badge.svg)](https://github.com/aimennnnn/nvda-22I-0922/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.13-blue)
![docker](https://img.shields.io/badge/docker-compose-2496ED)

Aimen Ahmad | 22I-0922 | MLOps and Production AI Engineering, Fall 2026 | Open lab

**Live link:** https://nvda-22i-0922.onrender.com

## What this is

A small service that guesses whether NVIDIA stock (NVDA) will close higher tomorrow than
it did today. It gives a direction (UP or DOWN) and a probability.

The point of the lab is not the guess itself. It is everything around it: the service has
to run on its own, check the data it gets, notice when the market starts behaving
differently, retrain itself, and tell me on Slack when something is off. Nobody runs a
notebook by hand.

This is a class project. It does not trade and it is not investment advice.

## How it works, in plain words

Every time a new trading day arrives, the service does this:

1. **Gets the new data** from the instructor's server.
2. **Checks it.** If a row is broken (missing close, negative volume, high lower than low),
   it throws that row out. It never makes up a value.
3. **Checks for drift.** Drift means the recent data looks different from what the model
   learned on.
4. **Predicts**, or says "I can't" (abstains) if today's row is broken.
5. **Sends the prediction** and saves the receipt.
6. **If drift showed up**, it trains a new model in the background. The new model only
   replaces the old one if it scores at least as well. Otherwise the old one stays.

Every step is written to a log file, so later anyone can see what happened and why.

## The tools and what I used each one for

| Tool | What it is | What it does in this project |
|---|---|---|
| **Git and GitHub** | Version control for code | Every stage is its own commit. One stage went through a branch and a pull request. |
| **DVC** | Version control for data | The CSV files are too big and change over time, so Git only keeps a small pointer file and DVC keeps the real data. I have two versions of the training data (v1 and v2). `dvc pull` brings the data back after cloning. |
| **scikit-learn** | Machine learning library | The model is a logistic regression. I also tried gradient boosting and it scored a bit worse. |
| **MLflow** | A logbook for training runs | Each training is saved with its settings, scores, the model file and which data it used. |
| **FastAPI** | Python web framework | Gives the five required endpoints, like `/health` and `/metrics`. |
| **Docker** | Packs an app and everything it needs into one image | The app runs the same on my laptop, on GitHub and anywhere else. |
| **Docker Compose** | Starts several containers together | One command starts all five services. |
| **Prometheus** | Collects numbers over time | Reads `/metrics` from the app every 5 seconds and checks the alert rules. |
| **Grafana** | Draws graphs | One dashboard with 16 panels: data quality, four kinds of drift, submissions, speed, model versions. |
| **Alertmanager** | Sends alerts out | When a Prometheus rule fires, it posts a message to my Slack channel. |
| **GitHub Actions** | Runs jobs on every push (CI) | Runs the tests, builds the Docker image, starts it and checks it answers. On `main` it also publishes the image. |
| **pytest** | Testing | 62 tests: bad data, no future data leaking in, the prediction format, no duplicate submissions, and model promotion and rejection. |
| **Kubernetes** | Runs many copies of a container (bonus) | Deployed on Docker Desktop's cluster: 2 copies of the app with health checks. Files are in `k8s/`. |

## MLOps ideas used here, and how

| MLOps idea | How I did it in this project |
|---|---|
| **Version control** | Git and GitHub. Each stage is its own commit, and one stage went through a branch and a pull request. |
| **Data versioning** | DVC. Two versions of the training data (v1 and v2), with hashes, and `dvc pull` to get them back. |
| **Data validation** | Every day of data is checked before use. Broken rows are rejected and the app skips that day instead of guessing. |
| **Experiment tracking** | MLflow. Every training run is logged with its settings, scores, data version and Git commit. |
| **Model registry and promotion** | Each trained model gets a version. A quality check decides if it is deployed or rejected, and the old one can be rolled back. |
| **Drift detection** | A KS test compares recent days with older days on three features. The app also checks if the model is scoring worse than a simple baseline. |
| **Continuous training** | When drift is found, the app retrains by itself in the background, keeps predicting meanwhile, and only swaps the model if the new one is good enough. |
| **Testing** | 62 pytest tests, including checks that no future data leaks into training. |
| **CI/CD** | GitHub Actions runs the tests, builds the Docker image and publishes it on every push. |
| **Containers** | Docker and Docker Compose run the app, MLflow, Prometheus, Alertmanager and Grafana together. |
| **Monitoring** | Prometheus collects numbers from the app and Grafana shows them on a dashboard with 16 panels. |
| **Alerting** | Alertmanager sends alerts to Slack. The hosted page also has its own live alerts list. |
| **Deployment** | The app is hosted on Render (cloud), kept awake by cron-job.org and UptimeRobot. |
| **Reproducibility** | Fixed library versions, data hashes, and a manifest saying which model is serving and what it was trained on. |

## Docker images used

Everything in this project runs from Docker images:

| Image | Where it comes from | What it runs |
|---|---|---|
| `ghcr.io/aimennnnn/nvda-22i-0922` | Built from `Dockerfile` (base `python:3.13-slim`). GitHub Actions builds and publishes it on every push to `main`. | The app |
| MLflow image | Built from `monitoring/mlflow/Dockerfile` | Experiment tracking |
| Prometheus, Alertmanager, Grafana | The official images | Monitoring, alerts, dashboard |
| Hosted app image | Built by Render from `Dockerfile.render` | The live website |

`docker compose ps` shows the five containers running from these images, and `docker images`
lists them. The Kubernetes file (`k8s/nvda.yaml`) uses the app image that Compose builds
locally (`nvda-22i-0922-app`).

## Kubernetes (bonus, done)

I ran the app on Kubernetes, using the cluster built into Docker Desktop (kubeadm, one
node, Kubernetes v1.36.1). The file is `k8s/nvda.yaml` and it has:

- a Namespace (`nvda`) and a ConfigMap for the settings
- a Deployment with 2 copies of the app
- startup, liveness and readiness health checks, so a broken copy is restarted and only
  ready copies get traffic
- a NodePort Service on port 30800 to reach it

What I saw after deploying it:

| What | Result |
|---|---|
| Node `docker-desktop` | Ready |
| Deployment `nvda-api` | Available, 2 of 2 pods |
| Pods | both Running |
| Service `nvda-api` | created, port 8000 |
| ConfigMaps | `nvda-config` (settings) and `nvda-data` (the dataset) |

Screenshots: `evidence/screenshots/kubernetes deployment and pods running.png` and
`evidence/screenshots/kubernetes node service configmaps.png`.

**The problem I had to fix first.** Kubernetes failed to start four times. The cause was
that Docker on my laptop was using an older Linux setting called cgroup v1
(`docker info` showed `Cgroup Version: 1`), and new Kubernetes versions refuse to start
on it. The fix was two lines in `C:\Users\<me>\.wslconfig`:

```
[wsl2]
kernelCommandLine = cgroup_no_v1=all
```

then `wsl --shutdown` and starting Docker Desktop again. After that the cluster started
on the first try.

The commands I used to deploy:

```powershell
kubectl create namespace nvda
kubectl create configmap nvda-data --from-file=nvda.csv=data/nvda.csv -n nvda
kubectl apply -f k8s/nvda.yaml
kubectl rollout status deployment/nvda-api -n nvda
kubectl get pods -n nvda -o wide
```

More detail (scaling, self-healing, why it runs in offline mode) is in `k8s/README.md`.

## Folder layout

```
nvda-22I-0922/
├── README.md            this file
├── PLAN.md              the plan I started with, and what changed
├── DECISIONS.md         why I made each choice, with numbers
├── challenge.md         the individual lab exercise
├── submission.json      where everything is, for the grader
├── compose.yaml         the five services
├── compose.rehearsal.yaml   adds a fake instructor server for practice runs
├── Dockerfile           how the app image is built
├── Dockerfile.render    the same app as one container, for the hosted version
├── dvc.yaml, dvc.lock   the DVC pipeline
├── .env.example         the settings you need (no real secrets)
├── .github/workflows/ci.yml   the CI job
├── src/nvda/            the app
│   ├── config.py        reads settings and stops early if one is wrong
│   ├── data.py          loads and checks the data
│   ├── features.py      turns prices into model inputs
│   ├── model.py         the model, testing and the quality check
│   ├── policy.py        every threshold, in one place
│   ├── drift.py         drift detection
│   ├── registry.py      saves model versions, promote / reject / rollback
│   ├── train.py         the training pipeline
│   ├── tracking.py      logging to MLflow
│   ├── agent.py         the loop that does the six steps above
│   ├── store.py         files that must survive a restart
│   ├── client.py        talks to the instructor's server
│   ├── metrics.py       numbers for Prometheus
│   ├── api.py           the endpoints
│   ├── console.py       the web page for connecting to the market API
│   ├── alerts.py        the alerts shown on the web page (and sent to Slack when hosted)
│   └── mock.py, mock_server.py   the fake instructor server
├── tests/               the 62 tests
├── monitoring/          Prometheus, Alertmanager, Grafana and MLflow setup
├── data/                DVC pointer files (the CSVs are not in Git)
├── dvc-storage/         where DVC keeps the real data
├── metrics/             scores from the DVC pipeline
├── scripts/             small helper scripts
├── k8s/                 Kubernetes files (bonus)
└── evidence/            proof: logs, receipts, screenshots, manifests
```

## How to run it

You need Docker, Git and DVC (`pip install dvc`).

```
git clone https://github.com/aimennnnn/nvda-22I-0922.git
cd nvda-22I-0922
dvc pull
copy .env.example .env        (on Mac or Linux: cp .env.example .env)
docker compose up --build -d
docker compose ps
```

The first start trains the first model, so give it about 30 seconds.

| Open this | To see |
|---|---|
| http://localhost:8000/health | The app is alive |
| http://localhost:8000/ready | The model is loaded |
| http://localhost:8000/prediction/latest | The latest prediction |
| http://localhost:8000/metrics | The raw numbers Prometheus reads |
| http://localhost:8000/agent/status | What the agent is doing right now |
| http://localhost:9090/alerts | Prometheus alert rules |
| http://localhost:9093 | Alertmanager |
| http://localhost:3000 | Grafana. Dashboards, then "NVDA Market Intelligence - Operations" |
| http://localhost:5000 | MLflow. Model training, then Experiments, then `nvda-direction` |

To stop: `docker compose down`. The data is kept in Docker volumes, so nothing is lost
and it carries on from where it was next time.

## Hosted version

The app is hosted on Render at https://nvda-22i-0922.onrender.com so it stays available
without my laptop.

Open the link and you get a small page with:

- **Connect to the market API**: paste the API base URL, the token and the session ID,
  press Connect, and the service starts listening, predicting and submitting by itself.
  The token is only used to call the API. It is not shown, logged or stored in a file.
- **Run the drift demo**: a button that needs no market API. It plays the last 38 days
  of the practice data inside the service, one every 10 seconds (about 7 minutes), with
  two broken days and a sudden market change put in on purpose. You can watch it skip
  the bad days, detect drift, retrain, and deploy or reject the new model by itself.
- **What is happening now**: one plain sentence that says whether it is connected, how
  many days it has handled, when the last new day arrived and how often it checks for
  the next one. The page updates by itself every 3 seconds, so there is nothing to refresh.
- **Status**: mode, agent state, last event, model version, drift, last receipt.
- **Alerts**: a live list of what the service noticed or did by itself: bad data, drift,
  retraining started, a new model deployed or rejected, a failed submission. The newest
  problem also shows as a red bar at the top of the page. The same list is at `/alerts`.
- **Latest prediction** and links to every endpoint.

What runs there: the whole app, so data checks, drift detection, training, retraining,
the quality check and submissions all work on the hosted copy. What does not run there:
Prometheus, Grafana, Alertmanager and MLflow. Render's free plan runs one container, so
those four stay in the Docker Compose stack.

Because Alertmanager is not there, the hosted app raises its own alerts (the Alerts list
above). If `DIRECT_SLACK_WEBHOOK_URL` is set in Render, it also sends each alert to Slack.

Two things to know about the free plan: it forgets its files if the service restarts,
and it would sleep when idle, so the app calls its own `/health` every 10 minutes to stay
awake. It is built from `Dockerfile.render`.

How I keep the website online on the cloud:

- **Render** hosts the app.
- **cron-job.org** calls `/health` every 5 minutes, so Render never puts it to sleep.
- **UptimeRobot** also checks `/health` every 5 minutes and emails me if the site goes down.
- The app also pings itself every 10 minutes as a third layer.

Only one copy should be connected to the market API at a time: either the hosted one
through this page, or the Compose stack through `.env`.

### How I tested it without the real market API

The real market API was not out yet, so I needed something to test against. With
Claude's help I made a fake copy of it (a mock, in `src/nvda/mock_server.py`). It sends
38 days one by one, with two broken days and a sudden market change put in on purpose.

I tested the app against it in two places:

1. **On my laptop, in Docker.** This is the practice run further down.
2. **On the hosted app.** I put the mock on Render for a short time, pasted its URL,
   token and session ID into the connect page and pressed Connect. The app switched to
   replay mode and started listening
   (`evidence/screenshots/hosted connect page test.png`).

What happened on the hosted app (5 December, 38 days sent, one every 8 seconds):

| What | Result |
|---|---|
| Days handled | 37 of 38 |
| Predictions accepted | 36 (34 predicted, 2 skipped on the two broken days) |
| Drift | noticed during the run |
| Retraining | 4 times: 2 new models deployed, 2 rejected |
| Log records delivered | 93, none left waiting |
| Score | Brier 0.2333 vs baseline 0.2427 (lower is better) |

The two days that did not go through were the first two. The model had been trained on
dates later than the replay start, so it had to be retrained before the first
prediction. On Render's small free server that took longer than the 8 seconds a day
stays open, so day 1 was sent too late and day 2 was missed. After that, 36 of 36 went
through.

I fixed this in the code: the app now does that retraining while it is still waiting
for the first day, not when the first day arrives. There is a test for it
(`test_model_trained_past_the_replay_start_is_retrained_while_waiting`). I did not have
time to run the hosted test a second time after the fix.

## Settings

All settings are in `.env`. That file is never committed because it holds secrets.

| Setting | Meaning |
|---|---|
| `ROLL_NO` | My roll number |
| `DATA_MODE` | `offline` uses only the CSV. `replay` talks to the instructor's server. |
| `DATASET_PATH` | Where the CSV is inside the container |
| `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` | Given by the instructor for the replay |
| `POLL_SECONDS` | How often to check for a new day |
| `BARS_LIMIT` | How many rows to ask for |
| `EVIDENCE_PATH` | Where logs and receipts go |
| `SLACK_WEBHOOK_URL` | My Slack webhook (secret) |
| `GRAFANA_USER`, `GRAFANA_PASSWORD` | Grafana login |

If something is missing or wrong, the app refuses to start and says what the problem is.

**For the replay:** set `DATA_MODE=replay`, fill in the three instructor values, and run
`docker compose up --build -d` again. It starts listening by itself.

## Test and train

```
docker compose exec app python -m pytest -q -p no:cacheprovider
docker compose exec app python -m nvda.train
```

The second command trains a new model and runs the quality check on it. To watch a bad
model get rejected on purpose:

```
docker compose exec app python -m nvda.train --family overfit_demo --trigger demo-reject
```

## What I do about drift

I check three things, because these are what the brief says can change: the daily price
move, how wide the day's range is, and the volume. I compare the last 15 days with the
data the model trained on.

When drift shows up, the service **keeps predicting**. It sends the prediction first and
retrains afterwards. Stopping would cost more marks than a careful guess.

The dashboard also shows label shift and prediction shift, so four kinds of drift are
visible. The full reasoning and the numbers are in `DECISIONS.md`.

## Data versions

I made two versions of the training data on purpose, and both are saved with DVC.
Version 1 stops at the end of 2016. Version 2 adds 277 newer days. So there is a
"before" and an "after", and I can go back to the old one any time.

| File | Version | Rows | Ends on |
|---|---|---|---|
| `data/nvda.csv` | the full file | 1259 | 2018-02-07 |
| `data/train_snapshot.csv` | v1 | 982 | 2016-12-30 |
| `data/train_snapshot.csv` | v2 (current) | 1259 | 2018-02-07 |

The hashes are in `evidence/data_manifest.json`. `dvc repro` re-runs the evaluation and
`dvc metrics show` prints the scores.

To get version 1 back:

```powershell
git checkout b6146ab -- data/train_snapshot.csv.dvc
dvc checkout
```

## CI

On every push and pull request, GitHub Actions:

1. Gets the data back with `dvc pull`.
2. Runs the DVC pipeline, the tests and one training.
3. Builds the Docker image, starts it and calls its endpoints.
4. On `main`, publishes the image to `ghcr.io/aimennnnn/nvda-22i-0922`.

The badge at the top of this page shows whether the last run passed.

## Practice run (rehearsal)

The real instructor server is only available later, so I built a fake one from the CSV to
practise against. It sends 38 days, two of them with broken data, and changes the market
behaviour from day 5.

```
docker compose down
docker compose -p nvda-rehearsal -f compose.yaml -f compose.rehearsal.yaml up --build -d
```

What happened in my run (files in `evidence/rehearsal/`):

| What | Result |
|---|---|
| Days sent / predictions accepted | 38 / 38 |
| Predicted / abstained | 36 / 2 (the two broken days) |
| Drift first noticed | day 16 |
| Retraining | 3 times: 1 new model accepted, 2 rejected |
| Training runs in MLflow | 5 |
| Log records delivered | 96, all with receipts |
| Slack alerts | bad data, drift, rejected model |
| Score | Brier 0.2326 vs baseline 0.2408 (lower is better) |

Screenshots are in `evidence/screenshots/`:

| Screenshot | What it shows |
|---|---|
| `docker_compose.png` | The containers running in Docker |
| `github pull req checks.png` | The CI checks passing on the pull request |
| `git merge.png` | The pull request merged |
| `mlflow training runs.png` | The training runs in MLflow |
| `prometheus alert rulez.png` | The alert rules in Prometheus |
| `grafana dashboard drift.png` | The drift graphs in Grafana |
| `grafana dashboard lifecycle etc.png` | The model and submission graphs in Grafana |
| `slack alerts.png` | The alerts arriving in Slack |
| `slack alerts app down and rejected.png` | More Slack alerts: rejected model, and the app going down and coming back |
| `mlflow three runs.png` | The three training runs in MLflow (one accepted, two rejected) |
| `grafana dashboard idle.png` | The Grafana dashboard with no drift, for comparison |
| `drift demo page live.png` | The app page during the drift demo: day 21, drift detected, model nvda-v5 |
| `grafana drift demo live.png` | Grafana during the drift demo: drift detected, bad data rejected, model retrained to a new version |
| `render deploy live.png` | The app deployed and live on Render |
| `kubernetes deployment and pods running.png` | Kubernetes: the deployment available with 2 of 2 pods running |
| `kubernetes node service configmaps.png` | Kubernetes: the node ready, the service and the config maps |
| `hosted connect page test.png` | The hosted page after connecting it to the mock API |
| `hosted test last prediction with drift.png` | The last prediction of the hosted test: day 38, model nvda-v3, drift detected |

## Evidence

| File | What it holds |
|---|---|
| `predictions.jsonl` | Every submission attempt, with the reply |
| `agent_events.jsonl` | Every step the agent took, with the measured values |
| `agent_receipts.jsonl` | Receipts for the log records sent to the server |
| `alertmanager_notifications.jsonl` | The alerts that were sent |
| `snapshots/` | The data exactly as it was received each day |
| `model_manifest.json` | Which model is serving, and what it was trained on |
| `mlflow_runs.json` | All training runs |

To copy the live ones out of Docker:

```
docker compose exec app python scripts/export_mlflow.py /evidence/mlflow_runs.json
docker compose cp app:/evidence ./evidence/export
```

## What it can't do

- The model beats the simple baseline by 1 to 3 percent. It mostly says UP because NVDA went up on
  about 56 percent of days.
- **No promise of profit.** Do not trade with this.
- **It only sees daily prices and volume.** No news, no earnings, nothing during the day.
- **Drift takes time to notice,** about 12 to 14 days after a change.
- **The quality check leans towards the old model.** I explain why in `DECISIONS.md`.
- **Only one copy should run in replay mode.** Two copies would both try to submit.
- **Storage is local.** The DVC data lives in this repo and MLflow uses a small file
  database. A real team would use cloud storage.
