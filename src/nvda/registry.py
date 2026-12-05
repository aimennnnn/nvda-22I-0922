"""Model store on disk: versions, the serving pointer, promotion, rejection and rollback.

models/
  versions/nvda-v1/model.joblib + manifest.json
  current.json        <- which version is serving, and the one before it (for rollback)
  promotions.jsonl    <- one line per promote / reject / rollback decision
"""
import json
import os
import time
from pathlib import Path

import joblib

from .data import file_sha256


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json_atomic(path: Path, obj) -> None:
    """Write to a temp file then rename, so a crash never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Registry:
    def __init__(self, model_dir: str):
        self.root = Path(model_dir)
        (self.root / "versions").mkdir(parents=True, exist_ok=True)

    # ---- reading ----
    def pointer(self) -> dict:
        p = self.root / "current.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def manifest(self, version: str) -> dict:
        return json.loads((self.root / "versions" / version / "manifest.json").read_text("utf-8"))

    def current_manifest(self) -> dict | None:
        version = self.pointer().get("version")
        return self.manifest(version) if version else None

    def load(self, version: str):
        return joblib.load(self.root / "versions" / version / "model.joblib")

    def load_current(self):
        m = self.current_manifest()
        return (self.load(m["model_version"]), m) if m else (None, None)

    # ---- writing ----
    def next_version(self) -> str:
        nums = [int(p.name.split("-v")[-1]) for p in (self.root / "versions").glob("nvda-v*")]
        return f"nvda-v{max(nums, default=0) + 1}"

    def save_candidate(self, model, info: dict) -> dict:
        version = self.next_version()
        folder = self.root / "versions" / version
        folder.mkdir(parents=True)
        path = folder / "model.joblib"
        joblib.dump(model, path)
        manifest = {"model_version": version, "model_path": str(path),
                    "model_sha256": file_sha256(str(path)), "created_utc": now_utc(), **info}
        write_json_atomic(folder / "manifest.json", manifest)
        return manifest

    def _log(self, record: dict) -> None:
        with open(self.root / "promotions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp_utc": now_utc(), **record}) + "\n")

    def promote(self, version: str, reason: dict) -> None:
        old = self.pointer().get("version")
        write_json_atomic(self.root / "current.json", {"version": version, "previous": old})
        self._log({"decision": "PROMOTE", "new_version": version, "old_version": old, **reason})

    def reject(self, version: str, reason: dict) -> None:
        self._log({"decision": "REJECT", "candidate_version": version,
                   "serving_version": self.pointer().get("version"), **reason})

    def rollback(self, reason: str = "manual") -> str | None:
        ptr = self.pointer()
        if not ptr.get("previous"):
            return None
        write_json_atomic(self.root / "current.json",
                          {"version": ptr["previous"], "previous": ptr["version"]})
        self._log({"decision": "ROLLBACK", "new_version": ptr["previous"],
                   "old_version": ptr["version"], "reason": reason})
        return ptr["previous"]

    def history(self) -> list:
        p = self.root / "promotions.jsonl"
        return [json.loads(x) for x in p.read_text("utf-8").splitlines()] if p.exists() else []
