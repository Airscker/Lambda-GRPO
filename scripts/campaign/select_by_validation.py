#!/usr/bin/env python3
"""Pick the learning rate whose full run has the best validation score.

    python scripts/campaign/select_by_validation.py RUN [RUN ...]

The runs must differ only in their learning rate and must have been evaluated
with ``evaluate.py --no-test`` (or without it). Writes
$CAMPAIGN_DIR/eval/tuning/BACKBONE-TASK-METHOD/validation_selection.json and
prints the selected run, learning rate and evaluation guidance. Used for
DiffusionNFT, whose learning rate is chosen on full-budget runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EVAL_FULL, EVAL_TUNING, now, parse_run, read_json, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    groups = {"-".join(name.split("-")[:3]) for name in args.runs}
    if len(groups) != 1:
        raise SystemExit(f"Runs belong to different groups: {sorted(groups)}")
    rows = []
    for name in args.runs:
        path = EVAL_FULL / "validation" / name / "choice.json"
        if not path.exists():
            raise SystemExit(f"{name} has no validation choice; run evaluate.py first")
        choice = read_json(path)
        rows.append({**choice, "learning_rate": parse_run(name)["lr"]})
    best = max(rows, key=lambda row: row["validation_score"])
    group = groups.pop()
    selection = {
        "group": group,
        "candidates": rows,
        "run": best["run"],
        "learning_rate": best["learning_rate"],
        "guidance": best["guidance"],
        "selected_at": now(),
    }
    write_json(EVAL_TUNING / group / "validation_selection.json", selection)
    print(f"{group}: {best['run']} (learning rate {best['learning_rate']}, guidance {best['guidance']})")


if __name__ == "__main__":
    main()
