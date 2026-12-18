#!/usr/bin/env python3
"""Summarize the multi-seed SD3.5 campaign: seeds, matched ablation, and diagnostics.

    python scripts/analysis/summarize_multi_seed.py [--campaign DIR] [--out DIR]

Reads the evaluator outputs under ``$CAMPAIGN_DIR/eval/full`` and the training
logs of every run named sd35-{pickscore,ocr}-METHOD-full-lrLR[-clipC]-seedS,
and writes CSV tables plus a Markdown summary (default:
``$CAMPAIGN_DIR/eval/summary_multi_seed``). Only runs with a finished test
evaluation enter the result tables; every other run is listed with its status.

Statistics:
* per seed: paired prompt bootstrap of the method difference, 10,000 resamples
  (seed 20260901);
* across seeds: mean and SD of each method's test metric, the per-seed paired
  differences, and the number of seeds favouring the first method;
* seed-averaged: per-prompt differences averaged over the shared seeds, then a
  prompt bootstrap (prompt uncertainty conditional on the seed set);
* the 2x2 factorial of ratio construction (centered / calibrated) and damping.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(
    r"^(?P<backbone>sd35)-(?P<task>pickscore|ocr)-(?P<method>[a-z]+)-full-lr(?P<lr>[0-9.]+)(?:-clip(?P<clip>[0-9.e-]+))?-seed(?P<seed>\d+)$"
)
METRICS = {"pickscore": ["pickscore"], "ocr": ["ocr_reward", "cer", "exact_match", "substring_match"]}
PRIMARY = {"pickscore": "pickscore", "ocr": "ocr_reward"}
TAU = {"pickscore": -math.log(0.99) / 5, "ocr": -math.log(0.95) / 5}
LATE_START = 5
WINDOW = 50
LAMBDA_KEY_RE = re.compile(r"^phase0/timestep_(\d+)/lambda_center$")
# Contrasts: (method A, method B); differences are A - B.
CONTRASTS = [
    ("lambda", "rationorm"),
    ("lambda", "flow"),
    ("lambda", "nft"),             # DiffusionNFT at the selected learning rate and guidance
    ("lambda", "lambdanorm"),      # effect of damping given calibration
    ("lambda", "lambdacoredamp"),  # effect of calibration given damping
    ("lambdanorm", "lambdacore"),  # effect of calibration without damping
    ("lambdacoredamp", "lambdacore"),  # effect of damping without calibration
    ("lambdastop", "lambda"),      # budget enforced on each sampled batch vs the full method
    ("lambdastop", "rationorm"),
    ("lambdastop", "flow"),
]
FACTORIAL = {
    ("center", "off"): "lambdacore",
    ("center", "on"): "lambdacoredamp",
    ("calibrated", "off"): "lambdanorm",
    ("calibrated", "on"): "lambda",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_ci(values: np.ndarray, seed: int = 20260901, draws: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    for start in range(0, draws, 500):
        count = min(500, draws - start)
        idx = rng.integers(0, len(values), size=(count, len(values)))
        estimates[start : start + count] = values[idx].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


class Campaign:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.eval = root / "eval" / "full"

    def nft_selection(self, backbone: str, task: str) -> dict | None:
        path = self.root / "eval" / "tuning" / f"{backbone}-{task}-nft" / "validation_selection.json"
        return read_json(path) if path.exists() else None

    def nft_choice(self, config: str) -> dict | None:
        path = self.eval / "validation" / config / "choice.json"
        return read_json(path) if path.exists() else None

    def runs(self) -> list[str]:
        names = set()
        for directory in self.root.iterdir() if self.root.exists() else []:
            if directory.is_dir() and NAME_RE.match(directory.name):
                names.add(directory.name)
        return sorted(names)

    def selected_step(self, config: str) -> int | None:
        path = self.eval / "test" / config / "selection.json"
        if not path.exists():
            return None
        task = NAME_RE.match(config)["task"]
        payload = read_json(path)
        row = payload["best_by_mean_ocr_reward"] if task == "ocr" else payload[config]
        return int(row["checkpoint_step"])

    def test_rows(self, config: str, step: int) -> dict[int, dict]:
        task = NAME_RE.match(config)["task"]
        base = self.eval / "test" / config
        path = base / (f"checkpoint-{step}_per_image.jsonl" if task == "ocr" else f"{config}_checkpoint-{step}_per_image.jsonl")
        rows = read_jsonl(path)
        out = {}
        for row in rows:
            if task == "ocr" and "cer" not in row and "ocr_reward" in row:
                row["cer"] = 1.0 - float(row["ocr_reward"])
            out[int(row["dataset_prompt_idx"])] = row
        return out

    def training(self, config: str, step: int | None) -> dict:
        run_dir = self.root / config
        metrics_paths = sorted(run_dir.glob("**/metrics.jsonl"))
        epochs_paths = sorted(run_dir.glob("**/epochs.jsonl"))
        rows = read_jsonl(metrics_paths[0]) if metrics_paths else []
        epochs = read_jsonl(epochs_paths[0]) if epochs_paths else []
        stall = read_json(run_dir / "stall.json") if (run_dir / "stall.json").exists() else None
        out: dict = {
            "updates_logged": len(rows),
            "last_global_step": max((int(r.get("global_step", -1)) for r in rows), default=None),
            "stalled": stall is not None,
            "stall_global_step": stall["global_step"] if stall else None,
        }
        if rows and step is not None:
            window = [r for r in rows if int(r.get("global_step", -1)) <= step][-WINDOW:]
            late = []
            for r in window:
                values = [float(v) for k, v in r.items() if (m := LAMBDA_KEY_RE.match(k)) and int(m.group(1)) >= LATE_START]
                if values:
                    late.append(float(np.mean(values)))
            clips = [float(r["clipfrac"]) for r in window if r.get("clipfrac") is not None]
            ess = [float(r["phase0/path_ess"]) for r in window if r.get("phase0/path_ess") is not None]
            if late:
                out["late_lambda_window_mean"] = float(np.mean(late))
            if clips:
                out["clipfrac_window_mean"] = float(np.mean(clips))
            if ess:
                out["path_ess_window_mean"] = float(np.mean(ess))
        if rows:
            out.update(training_health(rows))
        if epochs:
            skipped = [bool(e.get("skipped")) for e in epochs]
            out["epochs_logged"] = len(epochs)
            out["skipped_epoch_fraction"] = float(np.mean(skipped))
            out["skipped_epochs"] = int(sum(skipped))
            out["rollout_images"] = len(epochs) * ROLLOUT_IMAGES_PER_EPOCH
            ratios = [float(e["zero_std_ratio"]) for e in epochs if "zero_std_ratio" in e]
            if ratios:
                out["zero_std_group_fraction_mean"] = float(np.mean(ratios))
            at_max = [float(e["zero_std_group_frac_at_max"]) for e in epochs if "zero_std_group_frac_at_max" in e]
            at_min = [float(e["zero_std_group_frac_at_min"]) for e in epochs if "zero_std_group_frac_at_min" in e]
            if at_max:
                out["zero_std_groups_saturated_share"] = float(np.mean(at_max))
            if at_min:
                out["zero_std_groups_collapsed_share"] = float(np.mean(at_min))
        return out


ROLLOUT_IMAGES_PER_EPOCH = 8  # two sampled batches of four images, every campaign config
MAX_GRAD_NORM = 1.0  # config/base.py train.max_grad_norm, shared by every campaign run
HEALTH_WINDOW = 50


def late_lambda(row: dict) -> float | None:
    values = [float(v) for k, v in row.items() if (m := LAMBDA_KEY_RE.match(k)) and int(m.group(1)) >= LATE_START]
    return float(np.mean(values)) if values else None


def training_health(rows: list[dict]) -> dict:
    """Whole-run training health, independent of the selected checkpoint.

    Rollout rewards are logged on every update for both reward models, so the
    PickScore of the OCR rollouts serves as an image-quality guard for OCR runs.
    """
    out: dict = {}
    first, last = rows[:HEALTH_WINDOW], rows[-HEALTH_WINDOW:]
    for key in ("reward_ocr", "reward_pickscore"):
        a = [float(r[key]) for r in first if r.get(key) is not None]
        b = [float(r[key]) for r in last if r.get(key) is not None]
        if a and b:
            out[f"train_{key}_first{HEALTH_WINDOW}"] = float(np.mean(a))
            out[f"train_{key}_last{HEALTH_WINDOW}"] = float(np.mean(b))
    norms = [float(r["grad_norm"]) for r in rows if r.get("grad_norm") is not None]
    if norms:
        out["grad_norm_median"] = float(np.median(norms))
        out["grad_clip_active_fraction"] = float(np.mean([n > MAX_GRAD_NORM for n in norms]))
    lam = [late_lambda(r) for r in rows]
    pairs = [(float(r["clipfrac"]), l) for r, l in zip(rows, lam) if l is not None and l > 0 and r.get("clipfrac") is not None]
    if len(pairs) > 2:
        clips, lams = np.array([p[0] for p in pairs]), np.log([p[1] for p in pairs])
        if clips.std() > 0 and lams.std() > 0:
            out["clipfrac_loglambda_corr"] = float(np.corrcoef(clips, lams)[0, 1])
    lam_valid = [l for l in lam if l is not None]
    if len(lam_valid) >= 20:
        rolling = np.convolve(lam_valid, np.ones(20) / 20, mode="valid")
        out["late_lambda_first20"] = float(rolling[0])
        out["late_lambda_peak20"] = float(rolling.max())
    if len(lam_valid) >= WINDOW:
        # Same trailing window as the windowed-lambda figure (scripts/plots/plot_windowed_lambda.py).
        rolling = np.convolve(lam_valid, np.ones(WINDOW) / WINDOW, mode="valid")
        out[f"late_lambda_roll{WINDOW}_median"] = float(np.median(rolling))
        out[f"late_lambda_roll{WINDOW}_max"] = float(rolling.max())
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=os.environ.get("CAMPAIGN_DIR", str(ROOT / "logs" / "campaign")))
    parser.add_argument("--out", default=None, help="Output directory (default: CAMPAIGN/eval/summary_multi_seed)")
    args = parser.parse_args()
    campaign = Campaign(Path(args.campaign).resolve())
    out = Path(args.out) if args.out else campaign.root / "eval" / "summary_multi_seed"

    per_run = []
    rows_by = {}  # (task, method, seed) -> {prompt: row}
    for config in campaign.runs():
        parsed = NAME_RE.match(config).groupdict()
        backbone, task, method, seed = parsed["backbone"], parsed["task"], parsed["method"], int(parsed["seed"])
        step = campaign.selected_step(config)
        record = {"config": config, "backbone": backbone, "task": task, "method": method, "seed": seed, "lr": parsed["lr"],
                  "clip": parsed["clip"], "selected_step": step, "tau": TAU[task]}
        if method == "nft":
            selected = campaign.nft_selection(backbone, task)
            choice = campaign.nft_choice(config)
            record["nft_guidance"] = choice["guidance"] if choice else None
            record["nft_validation_score"] = choice["validation_score"] if choice else None
            if selected is None:
                record["role"] = "lr-candidate (selection pending)"
            elif parsed["lr"] == selected["learning_rate"]:
                record["role"] = "selected"
            else:
                record["role"] = "lr-candidate (not selected)"
        record.update(campaign.training(config, step))
        if record.get("late_lambda_window_mean") is not None:
            record["late_lambda_over_tau"] = record["late_lambda_window_mean"] / TAU[task]
        if step is not None:
            rows = campaign.test_rows(config, step)
            if record.get("role", "selected") == "selected":
                assert (task, method, seed) not in rows_by, f"two evaluated runs for {(task, method, seed)}"
                rows_by[(task, method, seed)] = rows
            record["num_test_prompts"] = len(rows)
            for metric in METRICS[task]:
                values = [float(r[metric]) for r in rows.values() if metric in r]
                if values:
                    record[f"test_{metric}"] = float(np.mean(values))
        per_run.append(record)
    write_csv(out / "per_run.csv", per_run)

    # Across-seed summary per (task, method).
    summary = []
    grouped = defaultdict(list)
    for record in per_run:
        if record.get("role", "selected") != "selected":
            continue  # DiffusionNFT learning-rate candidates are reported in their own table
        grouped[(record["task"], record["method"])].append(record)
    for (task, method), records in sorted(grouped.items()):
        row = {"task": task, "method": method, "runs": len(records),
               "evaluated_seeds": sorted(r["seed"] for r in records if r.get("selected_step") is not None),
               "stalled_seeds": sorted(r["seed"] for r in records if r.get("stalled"))}
        for metric in METRICS[task] + ["late_lambda_window_mean", "late_lambda_over_tau", "clipfrac_window_mean", "skipped_epoch_fraction"]:
            key = metric if metric.startswith(("late", "clip", "skipped")) else f"test_{metric}"
            values = [r[key] for r in records if r.get(key) is not None]
            if values:
                row[f"{key}_mean"] = float(np.mean(values))
                row[f"{key}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
        summary.append(row)
    write_csv(out / "summary_by_method.csv", summary)

    # Paired contrasts.
    contrasts = []
    for task in METRICS:
        for a, b in CONTRASTS:
            seeds = sorted(s for (t, m, s) in rows_by if t == task and m == a and (t, b, s) in rows_by)
            if not seeds:
                continue
            seed_avg_deltas = defaultdict(list)
            for metric in METRICS[task]:
                per_seed = []
                for seed in seeds:
                    ra, rb = rows_by[(task, a, seed)], rows_by[(task, b, seed)]
                    shared = sorted(set(ra) & set(rb))
                    deltas = np.array([float(ra[i][metric]) - float(rb[i][metric]) for i in shared])
                    low, high = bootstrap_ci(deltas)
                    per_seed.append(float(deltas.mean()))
                    contrasts.append({"task": task, "contrast": f"{a} - {b}", "metric": metric, "seed": seed,
                                      "pairs": len(shared), "delta": float(deltas.mean()), "ci_low": low, "ci_high": high,
                                      "win_rate": float(np.mean(deltas > 0)), "tie_rate": float(np.mean(deltas == 0))})
                    for i, d in zip(shared, deltas):
                        seed_avg_deltas[(metric, i)].append(d)
                averaged = np.array([np.mean(v) for (m, _), v in seed_avg_deltas.items() if m == metric and len(v) == len(seeds)])
                low, high = bootstrap_ci(averaged) if len(averaged) else (float("nan"), float("nan"))
                contrasts.append({"task": task, "contrast": f"{a} - {b}", "metric": metric, "seed": "avg",
                                  "seeds": len(seeds), "pairs": len(averaged), "delta": float(averaged.mean()) if len(averaged) else float("nan"),
                                  "ci_low": low, "ci_high": high,
                                  "seed_deltas": [round(x, 6) for x in per_seed],
                                  "seeds_favoring_a": int(sum(d > 0 for d in per_seed)),
                                  "seed_delta_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")})
    write_csv(out / "paired_contrasts.csv", contrasts)

    # 2x2 factorial on the primary metric, seed by seed.
    factorial = []
    for task in METRICS:
        metric = PRIMARY[task]
        seeds = sorted({s for (t, m, s) in rows_by if t == task and m in FACTORIAL.values()})
        for seed in seeds:
            cells = {}
            for key, method in FACTORIAL.items():
                rows = rows_by.get((task, method, seed))
                if rows:
                    cells[key] = float(np.mean([float(r[metric]) for r in rows.values()]))
            if len(cells) == 4:
                cal = 0.5 * ((cells[("calibrated", "off")] - cells[("center", "off")]) + (cells[("calibrated", "on")] - cells[("center", "on")]))
                damp = 0.5 * ((cells[("center", "on")] - cells[("center", "off")]) + (cells[("calibrated", "on")] - cells[("calibrated", "off")]))
                inter = (cells[("calibrated", "on")] - cells[("calibrated", "off")]) - (cells[("center", "on")] - cells[("center", "off")])
                factorial.append({"task": task, "metric": metric, "seed": seed,
                                  **{f"{r}_{d}": v for (r, d), v in cells.items()},
                                  "calibration_main_effect": cal, "damping_main_effect": damp, "interaction": inter})
    write_csv(out / "factorial.csv", factorial)

    # Markdown summary.
    lines = ["# Multi-seed campaign summary", "", f"Campaign: `{campaign.root}`", "",
             "Generated by `scripts/analysis/summarize_multi_seed.py`.", "",
             "## Runs", "", "| Run | Selected step | Test primary | Late λ / τ (50-update window) | Clip fraction | Skipped epochs | Sampled epochs (rollout images) | Stalled |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in per_run:
        lines.append(f"| `{r['config']}` | {fmt(r.get('selected_step'))} | {fmt(r.get('test_' + PRIMARY[r['task']]))} | "
                     f"{fmt(r.get('late_lambda_over_tau'), 2)} | {fmt(r.get('clipfrac_window_mean'), 3)} | "
                     f"{fmt(r.get('skipped_epoch_fraction'), 3)} | {fmt(r.get('epochs_logged'))} ({fmt(r.get('rollout_images'))}) | "
                     f"{'yes @' + str(r['stall_global_step']) if r.get('stalled') else 'no'} |")
    lines += ["", "## Training health (whole run, independent of the selected checkpoint)", "",
              "Rollout rewards are means over the first and last 50 logged updates. Rollout PickScore is logged on every task and serves as an image-quality guard. "
              "Grad-clip active is the share of updates whose pre-clip gradient norm exceeds the clipping threshold of 1.0, where a per-sample loss weight no longer changes the update size.", "",
              "| Run | Task reward first→last | Rollout PickScore first→last | Late λ first→peak (20-update mean) | Peak / τ | "
              f"λ/τ, {WINDOW}-update mean: median, max | Grad-clip active | corr(clip, log λ) | Stalled |",
              "|---|---|---|---|---:|---:|---:|---:|---|"]
    for r in per_run:
        tk = f"reward_{'ocr' if r['task'] == 'ocr' else 'pickscore'}"
        lines.append(
            f"| `{r['config']}` | {fmt(r.get(f'train_{tk}_first{HEALTH_WINDOW}'), 3)}→{fmt(r.get(f'train_{tk}_last{HEALTH_WINDOW}'), 3)} | "
            f"{fmt(r.get(f'train_reward_pickscore_first{HEALTH_WINDOW}'), 3)}→{fmt(r.get(f'train_reward_pickscore_last{HEALTH_WINDOW}'), 3)} | "
            f"{fmt(r.get('late_lambda_first20'), 4)}→{fmt(r.get('late_lambda_peak20'), 4)} | "
            f"{fmt(r['late_lambda_peak20'] / r['tau'] if r.get('late_lambda_peak20') is not None else None, 1)} | "
            f"{fmt(r[f'late_lambda_roll{WINDOW}_median'] / r['tau'] if r.get(f'late_lambda_roll{WINDOW}_median') is not None else None, 2)}, "
            f"{fmt(r[f'late_lambda_roll{WINDOW}_max'] / r['tau'] if r.get(f'late_lambda_roll{WINDOW}_max') is not None else None, 2)} | "
            f"{fmt(r.get('grad_clip_active_fraction'), 2)} | {fmt(r.get('clipfrac_loglambda_corr'), 2)} | "
            f"{'yes @' + str(r['stall_global_step']) if r.get('stalled') else 'no'} |")
    lines += ["", "## Across seeds", "", "| Task | Method | Seeds evaluated | Primary mean ± SD | Stalled seeds |", "|---|---|---|---:|---|"]
    for s in summary:
        key = f"test_{PRIMARY[s['task']]}"
        lines.append(f"| {s['task']} | {s['method']} | {s['evaluated_seeds']} | {fmt(s.get(key + '_mean'))} ± {fmt(s.get(key + '_sd'))} | {s['stalled_seeds']} |")
    lines += ["", "## Paired contrasts (seed-averaged, primary and strict metrics)", "",
              "| Task | Contrast | Metric | Seeds | Δ | 95% CI (prompts) | Per-seed Δ | Seeds favouring first |", "|---|---|---|---:|---:|---|---|---:|"]
    for c in contrasts:
        if c["seed"] != "avg":
            continue
        lines.append(f"| {c['task']} | {c['contrast']} | {c['metric']} | {c['seeds']} | {fmt(c['delta'])} | "
                     f"[{fmt(c['ci_low'])}, {fmt(c['ci_high'])}] | {c['seed_deltas']} | {c['seeds_favoring_a']}/{c['seeds']} |")
    nft_rows = [r for r in per_run if r["method"] == "nft"]
    if nft_rows:
        lines += ["", "## DiffusionNFT (learning rate and guidance chosen on validation; test evaluated once)", "",
                  "Screen and validation scores use the 64-prompt tuning subset and the 256-prompt validation split, not the test split, "
                  "so they are not comparable with the test column.", "",
                  "| Run | Role | Guidance | Selected step | Validation score | Test primary |", "|---|---|---:|---:|---:|---:|"]
        for r in nft_rows:
            lines.append(f"| `{r['config']}` | {r.get('role')} | {fmt(r.get('nft_guidance'))} | {fmt(r.get('selected_step'))} | "
                         f"{fmt(r.get('nft_validation_score'))} | {fmt(r.get('test_' + PRIMARY[r['task']]))} |")
        for backbone, task in sorted({(r["backbone"], r["task"]) for r in nft_rows}):
            sel = campaign.nft_selection(backbone, task)
            if sel:
                lines.append(f"\n{backbone} {task}: selected learning rate {sel['learning_rate']} at guidance {sel['guidance']} "
                             f"from {[(c['learning_rate'], c['guidance'], round(c['validation_score'], 5)) for c in sel['candidates']]}.")
    if factorial:
        lines += ["", "## 2×2 factorial (primary metric)", "", "| Task | Seed | center/off | center/on | calibrated/off | calibrated/on | Calibration effect | Damping effect | Interaction |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for f in factorial:
            lines.append(f"| {f['task']} | {f['seed']} | {fmt(f['center_off'])} | {fmt(f['center_on'])} | {fmt(f['calibrated_off'])} | "
                         f"{fmt(f['calibrated_on'])} | {fmt(f['calibration_main_effect'])} | {fmt(f['damping_main_effect'])} | {fmt(f['interaction'])} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/results.md ({len(per_run)} runs, {len(rows_by)} evaluated)")


if __name__ == "__main__":
    main()
