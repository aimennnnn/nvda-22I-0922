"""Student-hosted REST API (port 8000). The agent starts automatically with the service."""
import os
import socket
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .client import MarketClient
from .config import load_settings
from .console import register_console
from .logging_config import configure_logging

APP_VERSION = os.getenv("APP_VERSION", "dev")
GIT_COMMIT = os.getenv("GIT_COMMIT", "unknown")


def keep_awake(public_url: str, stop) -> None:
    import requests
    while not stop.wait(600):
        try:
            requests.get(public_url.rstrip("/") + "/health", timeout=10)
        except requests.RequestException:
            pass


def create_app(agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    state = {"agent": agent}

    @asynccontextmanager
    async def lifespan(_app):
        if state["agent"] is None:
            configure_logging(os.getenv("LOG_LEVEL", "INFO"))
            settings = load_settings()                     # fails fast on bad configuration
            client = MarketClient(settings.market_api_url, settings.market_api_token) \
                if settings.data_mode == "replay" else None
            state["agent"] = Agent(settings, client=client)
        if start_agent:
            threading.Thread(target=state["agent"].run_forever, name="agent", daemon=True).start()
        public_url = os.getenv("KEEP_AWAKE_URL") or os.getenv("RENDER_EXTERNAL_URL")
        if public_url:
            threading.Thread(target=keep_awake, args=(public_url, state["agent"].stop_flag),
                             name="keep-awake", daemon=True).start()
        yield
        state["agent"].stop_flag.set()

    app = FastAPI(title="NVDA Market Intelligence", version=APP_VERSION, lifespan=lifespan)

    @app.get("/health")
    def health():
        """Is the process alive? (Says nothing about the model.)"""
        a = state["agent"]
        return {"status": "ok", "roll_no": a.s.roll_no, "application_version": APP_VERSION,
                "model_version": a.model_version(), "git_commit": GIT_COMMIT,
                "data_mode": a.s.data_mode, "instance": socket.gethostname()}

    @app.get("/ready")
    def ready():
        """Can it do useful work? Needs a loaded model and a writable evidence folder."""
        a = state["agent"]
        ok = a.model is not None and os.access(a.store.evidence, os.W_OK)
        return JSONResponse({"ready": bool(ok), "model_version": a.model_version()},
                            status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        a = state["agent"]
        if a.latest_prediction is None:
            return JSONResponse({"error_code": "NO_PREDICTION", "message": "no attempt yet"},
                                status_code=404)
        return a.latest_prediction

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status():
        a = state["agent"]
        st = a.status
        return {"roll_no": a.s.roll_no, "last_event_id": st.get("last_event_id"),
                "state": st.get("state"), "last_action": st.get("last_action"),
                "model_version": a.model_version(), "drift_detected": bool(st.get("drift_detected")),
                "last_receipt_id": st.get("last_receipt_id")}

    @app.post("/internal/alerts")
    async def alert_webhook(request: Request):
        """Alertmanager also posts every notification here. We keep a redacted record
        (alert names, status, times; no webhook URL) as delivery evidence."""
        a = state["agent"]
        body = await request.json()
        for alert in body.get("alerts", []) if isinstance(body, dict) else []:
            a.store.append("alertmanager_notifications.jsonl", {
                "received_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
                "receiver": body.get("receiver"), "status": alert.get("status"),
                "alertname": alert.get("labels", {}).get("alertname"),
                "severity": alert.get("labels", {}).get("severity"),
                "summary": alert.get("annotations", {}).get("summary"),
                "starts_at": alert.get("startsAt"), "ends_at": alert.get("endsAt")})
        return {"ok": True}

    register_console(app, state)
    return app


app = create_app()
