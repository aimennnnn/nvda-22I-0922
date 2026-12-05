"""HTTP client for the instructor API. Only used when DATA_MODE=replay."""
from dataclasses import dataclass

import requests


class TransportError(Exception):
    """Network problem or timeout: no HTTP status was received."""


@dataclass
class Reply:
    status: int
    body: dict
    retry_after: float | None = None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {token}"      # never logged

    def _call(self, method: str, path: str, **kw) -> Reply:
        try:
            r = self.http.request(method, f"{self.base}{path}", timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            raise TransportError(type(exc).__name__) from exc         # no URL/token in the message
        try:
            body = r.json()
        except ValueError:
            body = {"error_code": "NON_JSON", "message": r.text[:200]}
        retry = r.headers.get("Retry-After")
        try:
            retry = float(retry) if retry is not None else None
        except ValueError:
            retry = None
        return Reply(r.status_code, body if isinstance(body, dict) else {"body": body}, retry)

    def get_session(self) -> Reply:
        return self._call("GET", "/v1/session")

    def get_bars(self, limit: int) -> Reply:
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload: dict) -> Reply:
        return self._call("POST", "/v1/predictions", json=payload)

    def post_agent_event(self, payload: dict) -> Reply:
        return self._call("POST", "/v1/agent-events", json=payload)
