#!/usr/bin/env python3
"""Summarize single-seed full runs and compare lambda-Controlled GRPO with the baselines.

    python scripts/analysis/summarize_single_seed.py [RUN ...]

Without RUN arguments, the runs are the "full_run" entries of every
$CAMPAIGN_DIR/eval/tuning/*/group_selection.json written by
scripts/campaign/screen_lr.py. Every run must have been evaluated with
scripts/campaign/evaluate.py. For each (backbone, task), the lambda run is
compared with the flow and rationorm runs by a paired prompt bootstrap
(10,000 resamples, seed 20260901).

Outputs in $CAMPAIGN_DIR/eval/summary_single_seed/: results.csv,
paired_comparisons.csv and results.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "campaign"))

from common import EVAL_FULL, EVAL_TUNING, parse_run, read_json  # noqa: E402

METRICS = {
    "pickscore": ["pickscore"],
    "ocr": ["ocr_reward", "exact_match", "substring_match"],
    "geneval": ["geneval", "accuracy", "strict_accuracy"],
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def selection_row(name: str, task: str, stage: str) -> dict:
    payload = read_json(EVAL_FULL / stage / name / "selection.json")
    if task == "ocr":
        return payload["best_by_mean_ocr_reward"]
    return payload[name]


def test_rows(name: str, task: str, step: int) -> list[dict]:
    base = EVAL_FULL / "test" / name
    if task == "ocr":
        return read_jsonl(base / f"checkpoint-{step}_per_image.jsonl")
    return read_jsonl(base / f"{name}_checkpoint-{step}_per_image.jsonl")


def bootstrap_delta(values: np.ndarray, seed: int = 20260901, draws: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 500):
        count = min(500, draws - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        estimates[start : start + count] = values[indices].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def paired_comparison(backbone: str, task: str, baseline: str, rows_by_method: dict[str, list[dict]]) -> list[dict]:
    ours = {int(row["dataset_prompt_idx"]): row for row in rows_by_method["lambda"]}
    other = {int(row["dataset_prompt_idx"]): row for row in rows_by_method[baseline]}
    indices = sorted(set(ours) & set(other))
    if len(indices) != len(ours) or len(indices) != len(other):
        raise ValueError(f"Unpaired test rows for {backbone}/{task}: lambda vs {baseline}")
    output = []
    for metric in METRICS[task]:
        deltas = np.asarray([float(ours[i][metric]) - float(other[i][metric]) for i in indices], dtype=np.float64)
        low, high = bootstrap_delta(deltas)
        output.append(
            {
                "backbone": backbone,
                "task": task,
                "comparison": f"lambda_minus_{baseline}",
                "metric": metric,
                "num_pairs": len(indices),
                "baseline_mean": float(np.mean([float(other[i][metric]) for i in indices])),
                "lambda_mean": float(np.mean([float(ours[i][metric]) for i in indices])),
                "mean_delta": float(deltas.mean()),
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
                "lambda_win_rate": float(np.mean(deltas > 0)),
                "tie_rate": float(np.mean(deltas == 0)),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row}) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def default_runs() -> list[str]:
    return [read_json(path)["full_run"] for path in sorted(EVAL_TUNING.glob("*/group_selection.json"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    runs = args.runs or default_runs()
    if not runs:
        raise SystemExit("No runs given and no learning-rate screens found")

    summary = []
    test_data: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for name in runs:
        run = parse_run(name)
        backbone, task, method = run["backbone"], run["task"], run["method"]
        screen = selection_row(name, task, "screen")
        step = int(screen["checkpoint_step"])
        validation = selection_row(name, task, "screen" if task == "geneval" else "validation")
        test = selection_row(name, task, "test")
        row = {
            "run": name,
            "backbone": backbone,
            "task": task,
            "method": method,
            "learning_rate": run.get("lr"),
            "selected_checkpoint": step,
        }
        for prefix, values in (("validation", validation), ("test", test)):
            for key, value in values.items():
                if isinstance(value, (int, float)) and key != "checkpoint_step":
                    row[f"{prefix}_{key}"] = value
        summary.append(row)
        test_data.setdefault((backbone, task), {})[method] = test_rows(name, task, step)

    comparisons = []
    for (backbone, task), rows_by_method in sorted(test_data.items()):
        if "lambda" not in rows_by_method:
            continue
        for baseline in ("flow", "rationorm"):
            if baseline in rows_by_method:
                comparisons.extend(paired_comparison(backbone, task, baseline, rows_by_method))

    out = EVAL_FULL.parent / "summary_single_seed"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "results.csv", summary)
    write_csv(out / "paired_comparisons.csv", comparisons)
    payload = {"summary": summary, "paired_comparisons": comparisons}
    (out / "results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
