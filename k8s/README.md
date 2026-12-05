# Kubernetes deployment (bonus)

Runs the API on Kubernetes with health probes and more than one replica.

| Part | Where in `nvda.yaml` |
|---|---|
| Liveness probe | `/health`: is the process alive? If not, the pod is restarted. |
| Readiness probe | `/ready`: is a model loaded? Until then the pod gets no traffic. |
| Startup probe | Gives the app up to 60 seconds to start before liveness applies. |
| Resources | Requests and limits per pod |
| Rolling update | `maxUnavailable: 0`, so a new pod must be ready before an old one stops |
| Service | NodePort 30800, spreads requests across the ready pods |

## Deploy

The image is the one built by `docker compose up --build`, used from the local Docker
store (Docker Desktop Kubernetes).

```
kubectl create namespace nvda
kubectl create configmap nvda-data --from-file=nvda.csv=data/nvda.csv -n nvda
kubectl apply -f k8s/nvda.yaml
kubectl rollout status deployment/nvda-api -n nvda
kubectl get pods -n nvda -o wide
curl http://localhost:30800/health
curl http://localhost:30800/ready
```

## Scale

```
kubectl scale deployment nvda-api -n nvda --replicas=4
kubectl rollout status deployment/nvda-api -n nvda
kubectl get pods -n nvda -o wide
```

`/health` returns the pod name in `instance`, so repeated calls show different pods answering.

## Self-healing

```
kubectl delete pod <one pod name> -n nvda
kubectl get pods -n nvda
```

The Deployment starts a replacement to get back to the requested number of replicas.

## Why offline mode here

On Kubernetes the service runs with `DATA_MODE=offline`. Each pod trains its model from
the CSV at start and serves the API. Replay mode must run as exactly one instance,
because the agent submits predictions: several replicas would each submit for the same
event. The graded replay therefore uses Docker Compose, as the brief requires.

Status: deployed on the Docker Desktop cluster (kubeadm, one node, Kubernetes v1.36.1). The deployment was Available with 2 of 2 pods Running, the node was Ready, and the service and both config maps were created. Screenshots are in `evidence/screenshots/` (the two files starting with `kubernetes`).

The cluster failed to start at first because Docker was on cgroup v1, which new Kubernetes versions refuse. Adding `kernelCommandLine = cgroup_no_v1=all` under `[wsl2]` in `.wslconfig`, then `wsl --shutdown`, fixed it.

## Remove

```
kubectl delete namespace nvda
```
