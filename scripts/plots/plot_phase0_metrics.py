import argparse
import json
import os
import re

import matplotlib.pyplot as plt
import pandas as pd


TIMESTEP_RE = re.compile(r"^phase0/timestep_(\d+)/(.*)$")


def load_metrics(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def phase0_frame(rows):
    records = []
    for row in rows:
        step = row.get("global_step")
        for key, value in row.items():
            match = TIMESTEP_RE.match(key)
            if not match:
                continue
            timestep, metric = match.groups()
            records.append(
                {
                    "global_step": step,
                    "timestep": int(timestep),
                    "metric": metric,
                    "value": value,
                }
            )

    if not records:
        raise ValueError(f"No phase0/timestep_* metrics found in {path}")

    frame = pd.DataFrame.from_records(records)
    return frame.pivot_table(
        index=["global_step", "timestep"],
        columns="metric",
        values="value",
        aggfunc="mean",
    ).reset_index()


def summarize_by_timestep(frame, last_n=None):
    if last_n is not None:
        steps = sorted(frame["global_step"].dropna().unique())[-last_n:]
        frame = frame[frame["global_step"].isin(steps)]

    numeric_columns = [
        column
        for column in frame.columns
        if column not in {"global_step", "timestep"}
    ]
    mean = frame.groupby("timestep", as_index=False)[numeric_columns].mean()
    std = frame.groupby("timestep", as_index=False)[numeric_columns].std().fillna(0)
    return mean.sort_values("timestep"), std.sort_values("timestep")


def plot_with_band(ax, x, mean, std, label):
    ax.plot(x, mean, marker="o", label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.15)


def metric_column(frame, name, fallback=None):
    if name in frame.columns:
        return frame[name]
    if fallback and fallback in frame.columns:
        return frame[fallback]
    raise KeyError(name)


def plot_phase0(frame, output_dir, last_n=None):
    os.makedirs(output_dir, exist_ok=True)
    summary, spread = summarize_by_timestep(frame, last_n=last_n)
    timesteps = summary["timestep"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    lambda_center = metric_column(summary, "lambda_center", fallback="lambda_proxy")
    lambda_center_spread = metric_column(spread, "lambda_center", fallback="lambda_proxy")
    lambda_var = metric_column(summary, "lambda_total_var", fallback="lambda_var")
    lambda_var_spread = metric_column(spread, "lambda_total_var", fallback="lambda_var")

    plot_with_band(axes[0, 0], timesteps, lambda_center, lambda_center_spread, "lambda center")
    plot_with_band(axes[0, 0], timesteps, -2 * summary["log_ratio_mean"], 2 * spread["log_ratio_mean"], "-2 mean(log r)")
    axes[0, 0].set_title("Reduced Log-Ratio Center")
    axes[0, 0].set_xlabel("timestep")
    axes[0, 0].legend()

    plot_with_band(axes[0, 1], timesteps, lambda_var, lambda_var_spread, "pred total var")
    plot_with_band(axes[0, 1], timesteps, summary["log_ratio_var"], spread["log_ratio_var"], "var(log r)")
    axes[0, 1].set_title("Reduced Log-Ratio Variance")
    axes[0, 1].set_xlabel("timestep")
    axes[0, 1].legend()

    plot_with_band(axes[1, 0], timesteps, summary["ess_step"], spread["ess_step"], "step ESS/n")
    axes[1, 0].set_title("Per-Step ESS")
    axes[1, 0].set_xlabel("timestep")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()

    if {"ratio_mean", "ratio_median"}.issubset(summary.columns):
        plot_with_band(axes[1, 1], timesteps, summary["ratio_mean"], spread["ratio_mean"], "mean(r)")
        plot_with_band(axes[1, 1], timesteps, summary["ratio_median"], spread["ratio_median"], "median(r)")
    axes[1, 1].set_title("Ratio Moments")
    axes[1, 1].set_xlabel("timestep")
    axes[1, 1].legend()

    figure_path = os.path.join(output_dir, "phase0_diagnostics.png")
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)
    return figure_path


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 0 lambda diagnostics from metrics.jsonl.")
    parser.add_argument("metrics_jsonl")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--last-n", type=int, default=None, help="Average over the last N global steps.")
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(os.path.dirname(args.metrics_jsonl), "plots")
    rows = load_metrics(args.metrics_jsonl)
    frame = phase0_frame(rows)
    figure_path = plot_phase0(frame, output_dir, last_n=args.last_n)
    frame.to_csv(os.path.join(output_dir, "phase0_metrics_long.csv"), index=False)
    print(figure_path)


if __name__ == "__main__":
    main()
