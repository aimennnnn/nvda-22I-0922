"""All runtime settings come from environment variables (see .env.example).

Decision thresholds (drift, quality gate) are NOT here on purpose: the brief says
runtime settings must not override frozen decision criteria. They live in policy.py.
"""
import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str            # "offline" or "replay"
    dataset_path: str
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: str
    model_dir: str
    state_dir: str
    mlflow_tracking_uri: str


def load_settings() -> Settings:
    s = Settings(
        roll_no=os.getenv("ROLL_NO", "").strip(),            # kept as a string (leading zeros)
        data_mode=os.getenv("DATA_MODE", "offline").strip().lower(),
        dataset_path=os.getenv("DATASET_PATH", "data/nvda.csv").strip(),
        market_api_url=os.getenv("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=os.getenv("MARKET_API_TOKEN", "").strip(),
        session_id=os.getenv("SESSION_ID", "").strip(),
        poll_seconds=_int("POLL_SECONDS", 5),
        bars_limit=_int("BARS_LIMIT", 750),
        evidence_path=os.getenv("EVIDENCE_PATH", "evidence/runtime").strip(),
        model_dir=os.getenv("MODEL_DIR", "models").strip(),
        state_dir=os.getenv("STATE_DIR", "state").strip(),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "").strip(),
    )
    validate_settings(s)
    return s


def validate_settings(s: Settings) -> None:
    """Fail fast with a clear message instead of failing later inside a request."""
    if s.data_mode not in {"offline", "replay"}:
        raise RuntimeError(f"DATA_MODE must be 'offline' or 'replay', got {s.data_mode!r}")
    if not s.roll_no:
        raise RuntimeError("ROLL_NO is required")
    if s.poll_seconds <= 0:
        raise RuntimeError("POLL_SECONDS must be positive")
    if not 1 <= s.bars_limit <= 1500:
        raise RuntimeError("BARS_LIMIT must be between 1 and 1500")
    if s.data_mode == "replay":
        missing = [n for n, v in [("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)] if not v]
        if missing:
            raise RuntimeError("DATA_MODE=replay needs: " + ", ".join(missing))
