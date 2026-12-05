"""DVC pipeline stage: past-only evaluation of the training snapshot.

Run through DVC:   dvc repro        (see dvc.yaml)
Output: metrics/walk_forward.json   (compare data versions with: dvc metrics diff)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

from nvda import model as M  # noqa: E402
from nvda import policy  # noqa: E402
from nvda.data import file_sha256, load_csv_bars, validate_bars  # noqa: E402


def main(data_path: str, out_path: str) -> None:
    checked = validate_bars(load_csv_bars(data_path))
    X, y, rows = M.training_table(checked.frame)
    walk = {family: M.walk_forward(X, y, rows, family) for family in policy.FAMILIES}
    chosen = min(walk, key=lambda f: walk[f]["brier"])
    train_rows, test_rows = M.holdout_split(rows)
    holdout = M.evaluate_on(M.fit(X, y, train_rows, chosen), X, y, test_rows)
    result = {"data": {"path": data_path, "sha256": file_sha256(data_path),
                       "valid_rows": int(len(checked.frame)), "rejected_rows": len(checked.issues),
                       "first_date": str(checked.frame["date"].iloc[0]),
                       "last_date": str(checked.frame["date"].iloc[-1])},
              "selected_family": chosen,
              "walk_forward": {f: {k: round(v, 5) for k, v in m.items()} for f, m in walk.items()},
              "holdout": {k: round(v, 5) for k, v in holdout.items()},
              "gate": M.quality_gate(holdout, None)["passed"]}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["walk_forward"], indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
