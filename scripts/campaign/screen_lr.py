#!/usr/bin/env python3
"""Learning-rate screen: 20-update runs at three learning rates, scored on the tuning subset.

    python scripts/campaign/screen_lr.py GROUP [GROUP ...] --gpus 0,1,2

GROUP is BACKBONE-TASK-METHOD, optionally followed by fixed run options such
as -clip0.0001 (e.g. sd35-ocr-flow-clip0.0001). For every group the script

1. trains GROUP-smoke-lrLR for each learning rate of the grid (20 updates,
   seed 42, checkpoints at updates 10 and 20);
2. evaluates checkpoint 20 of each run on the 64-prompt tuning subset of the
   validation split (PickScore: the first 64 validation prompts; OCR and
   GenEval: dataset/splits/*_tuning_indices.txt);
3. selects the learning rate with the highest mean reward and writes
   $CAMPAIGN_DIR/eval/tuning/GROUP/group_selection.json, whose "full_run" is
   the name of the matching 480-update run.

Default grids: PickScore with FLUX or with a non-lambda method uses
{1e-4, 3e-4, 6e-4}; every other group uses {5e-5, 1e-4, 2e-4}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    EVAL_TUNING,
    PRIMARY_METRIC,
    checkpoint_dir,
    eval_command,
    now,
    parse_gpus,
    read_selection,
    run_checked,
    run_on_gpus,
    write_json,
)
from train import run_one  # noqa: E402

SCREEN_STEP = 20


def default_rates(backbone: str, task: str, method: str) -> list[str]:
    if task == "pickscore" and (backbone == "flux" or method != "lambda"):
        return ["0.0001", "0.0003", "0.0006"]
    return ["0.00005", "0.0001", "0.0002"]


def split_group(group: str) -> tuple[str, str, str, str]:
    parts = group.split("-")
    if len(parts) < 3:
        raise SystemExit(f"GROUP must be BACKBONE-TASK-METHOD[-options]: {group}")
    suffix = "".join(f"-{part}" for part in parts[3:])
    return parts[0], parts[1], parts[2], suffix


def candidates(group: str, rates: list[str] | None) -> list[tuple[str, str]]:
    backbone, task, method, suffix = split_group(group)
    grid = rates or default_rates(backbone, task, method)
    return [(rate, f"{backbone}-{task}-{method}-smoke-lr{rate}{suffix}") for rate in grid]


def full_run(group: str, rate: str) -> str:
    backbone, task, method, suffix = split_group(group)
    return f"{backbone}-{task}-{method}-full-lr{rate}{suffix}"


def evaluate_candidate(item: tuple[str, str], gpu: str) -> dict:
    group, name = item
    out_dir = EVAL_TUNING / group / name
    if not (out_dir / "selection.json").exists():
        if not checkpoint_dir(name, SCREEN_STEP).exists():
            raise FileNotFoundError(f"{name} has no checkpoint {SCREEN_STEP}")
        command = eval_command(name, out_dir, "tuning", str(SCREEN_STEP))
        run_checked(command, gpu, EVAL_TUNING / "process_logs" / f"{name}.log")
    score, step = read_selection(name, out_dir)
    return {"run": name, "gpu": gpu, "state": "complete", "score": score, "checkpoint_step": step}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--rates", nargs="*", help="Learning rates to screen (default: the grid above)")
    parser.add_argument("--gpus", default="0")
    args = parser.parse_args()
    gpus = parse_gpus(args.gpus)

    plan = {group: candidates(group, args.rates) for group in args.groups}
    names = [name for group in plan for _, name in plan[group]]
    trained = run_on_gpus(names, gpus, lambda name, gpu: run_one(name, gpu))
    failed = {row["run"] for row in trained if row["state"] == "failed"}

    items = [(group, name) for group in plan for _, name in plan[group] if name not in failed]
    scored = {row["run"]: row for row in run_on_gpus(items, gpus, evaluate_candidate) if row["state"] == "complete"}

    for group, runs in plan.items():
        task = split_group(group)[1]
        rows = [
            {"learning_rate": rate, "run": name, "screen_score": scored[name]["score"]}
            for rate, name in runs
            if name in scored
        ]
        if len(rows) != len(runs):
            print(f"{group}: incomplete screen, no selection written", flush=True)
            continue
        winner = max(rows, key=lambda row: row["screen_score"])
        selection = {
            "group": group,
            "metric": PRIMARY_METRIC[task],
            "candidates": rows,
            "winner": winner,
            "full_run": full_run(group, winner["learning_rate"]),
            "selected_at": now(),
        }
        write_json(EVAL_TUNING / group / "group_selection.json", selection)
        print(f"{group}: learning rate {winner['learning_rate']} -> {selection['full_run']}", flush=True)


if __name__ == "__main__":
    main()
