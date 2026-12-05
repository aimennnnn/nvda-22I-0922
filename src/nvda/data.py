"""Load, validate and hash daily bars.

A "bar" is one dict: {date, open, high, low, close, volume} = one trading session.
Rule: bad rows are rejected and reported. We never repair a row by guessing.
"""
import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]


@dataclass
class ValidationResult:
    frame: pd.DataFrame                 # clean rows, ascending date, one row per date
    issues: list = field(default_factory=list)   # [{"date":..., "code":..., "detail":...}]

    @property
    def ok(self) -> bool:
        return not self.issues


def load_csv_bars(path: str) -> list[dict]:
    """Read the development CSV into raw bars. Numbers are parsed, nothing is fixed."""
    bars = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")
        for row in reader:
            bars.append({
                "date": (row["date"] or "").strip(),
                "open": _num(row["open"]), "high": _num(row["high"]),
                "low": _num(row["low"]), "close": _num(row["close"]),
                "volume": _num(row["volume"], as_int=True),
            })
    return bars


def _num(text, as_int=False):
    """Parse a CSV cell. Unparseable or empty cells become None (flagged later)."""
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    if as_int and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_bar(bar) -> str | None:
    """Return None if the bar is valid, otherwise a short error code."""
    if not isinstance(bar, dict):
        return "NOT_AN_OBJECT"
    try:
        date.fromisoformat(str(bar.get("date")))
        if len(str(bar.get("date"))) != 10:
            return "BAD_DATE"
    except ValueError:
        return "BAD_DATE"
    for col in PRICE_COLS:
        if not _is_number(bar.get(col)):
            return f"BAD_{col.upper()}"
        if bar[col] <= 0:
            return f"NONPOSITIVE_{col.upper()}"
    vol = bar.get("volume")
    if not _is_number(vol) or vol < 0 or float(vol) != int(vol):
        return "BAD_VOLUME"
    if bar["high"] < bar["low"]:
        return "HIGH_BELOW_LOW"
    if not bar["low"] <= bar["open"] <= bar["high"]:
        return "OPEN_OUTSIDE_RANGE"
    if not bar["low"] <= bar["close"] <= bar["high"]:
        return "CLOSE_OUTSIDE_RANGE"
    return None


def validate_bars(bars: list) -> ValidationResult:
    """Keep only valid rows. Report every rejected row with a reason.

    Duplicate dates: exact copies are collapsed to one row (reported).
    Conflicting copies are all rejected, because we cannot know which one is true.
    """
    issues, good = [], {}
    conflicted = set()
    for bar in bars if isinstance(bars, list) else []:
        code = check_bar(bar)
        d = bar.get("date") if isinstance(bar, dict) else None
        if code:
            issues.append({"date": d, "code": code})
            continue
        clean = {c: bar[c] for c in COLUMNS}
        clean["volume"] = int(clean["volume"])
        if d in good:
            if good[d] == clean:
                issues.append({"date": d, "code": "DUPLICATE_DATE_IDENTICAL"})
            else:
                conflicted.add(d)
                issues.append({"date": d, "code": "DUPLICATE_DATE_CONFLICT"})
            continue
        good[d] = clean
    for d in conflicted:
        good.pop(d, None)
    frame = pd.DataFrame([good[d] for d in sorted(good)], columns=COLUMNS)
    for col in PRICE_COLS:
        frame[col] = frame[col].astype(float)
    frame["volume"] = frame["volume"].astype("int64")
    return ValidationResult(frame=frame.reset_index(drop=True), issues=issues)


def canonical_sha256(bars: list) -> str | None:
    """SHA-256 of the received snapshot, exactly as the brief defines it.

    Stable sort by date, sorted keys, compact separators, UTF-8, NaN not allowed.
    Returns None if the snapshot cannot be serialized (only allowed for INVALID_DATA).
    """
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")))   # sorted() is stable
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, AttributeError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
