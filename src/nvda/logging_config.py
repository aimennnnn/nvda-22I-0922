"""Structured JSON logs to stdout (one object per line). Secrets are never logged."""
import json
import logging
import sys
from datetime import datetime, timezone

EXTRA_FIELDS = ("event", "event_id", "model_version", "duration_ms", "status")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        out = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "level": record.levelname, "logger": record.name, "message": record.getMessage()}
        for field in EXTRA_FIELDS:
            if hasattr(record, field):
                out[field] = getattr(record, field)
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
