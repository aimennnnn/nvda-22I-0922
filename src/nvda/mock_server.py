"""HTTP wrapper around MockMarket, for a full local replay rehearsal.

Start:  docker compose --profile mock up -d     (see README)
It releases one event every MOCK_EVENT_SECONDS seconds, like the instructor would.
"""
import os
import threading
import time

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from .data import load_csv_bars
from .mock import MockMarket, apply_shift

EVENT_SECONDS = float(os.getenv("MOCK_EVENT_SECONDS", "8"))
WARMUP = int(os.getenv("MOCK_WARMUP_ROWS", "1220"))
_bars = load_csv_bars(os.getenv("DATASET_PATH", "data/nvda.csv"))
SHIFT_AT = int(os.getenv("MOCK_SHIFT_AT", "0"))               # event number where drift starts
if SHIFT_AT > 0:
    _bars = apply_shift(_bars, WARMUP + SHIFT_AT - 1, float(os.getenv("MOCK_SHIFT_FACTOR", "3")))
market = MockMarket(
    _bars, warmup=WARMUP,
    session_id=os.getenv("SESSION_ID", "mock-01"), token=os.getenv("MARKET_API_TOKEN", "mock-token"),
    roll_no=os.getenv("ROLL_NO", "22I-0000"), window_seconds=EVENT_SECONDS * 0.8, poll_seconds=2)
for item in filter(None, os.getenv("MOCK_FAULTS", "").split(",")):
    number, kind = item.split(":")
    market.faults[int(number)] = kind
app = FastAPI(title="Mock instructor API")


def _token(authorization: str | None):
    return (authorization or "").removeprefix("Bearer ").strip()


def _send(reply):
    headers = {"Retry-After": str(reply.retry_after)} if reply.retry_after else None
    return JSONResponse(reply.body, status_code=reply.status, headers=headers)


@app.get("/v1/session")
def session(authorization: str | None = Header(None)):
    return _send(market.session(_token(authorization)))


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str | None = Header(None)):
    return _send(market.get_bars(limit, _token(authorization)))


@app.post("/v1/predictions")
async def predictions(request: Request, authorization: str | None = Header(None)):
    return _send(market.post_prediction(await request.json(), _token(authorization)))


@app.post("/v1/agent-events")
async def agent_events(request: Request, authorization: str | None = Header(None)):
    return _send(market.post_agent_event(await request.json(), _token(authorization)))


@app.get("/admin/summary")
def summary():
    return {"phase": market.phase, "released": market.released, "total": market.total_events,
            "predictions": len(market.predictions), "evidence": len(market.evidence)}


def _driver():
    time.sleep(float(os.getenv("MOCK_START_DELAY", "20")))
    while market.advance():
        time.sleep(EVENT_SECONDS * 0.8)
        market.close()
        time.sleep(EVENT_SECONDS * 0.2)
    market.finish()


threading.Thread(target=_driver, daemon=True).start()
