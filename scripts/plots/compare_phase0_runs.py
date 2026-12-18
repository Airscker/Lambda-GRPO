import argparse
import json
import os
import re

import matplotlib.pyplot as plt
import pandas as pd


TIMESTEP_RE = re.compile(r"^phase0/timestep_(\d+)/(.*)$")
LAMBDA_TIMESTEP_RE = re.compile(r"^lambda_control/timestep_(\d+)/(.*)$")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_frame(path, label, last_n):
    rows = load_jsonl(path)
    if last_n is not None:
        rows = rows[-last_n:]

    records = []
    scalar_records = []
    for row in rows:
        scalar_record = {
            "label": label,
            "global_step": row.get("global_step"),
            "path_ess": row.get("phase0/path_ess"),
            "clipfrac": row.get("clipfrac"),
            "loss": row.get("loss"),
        }
        scalar_record.update(
            {
                key: value
                for key, value in row.items()
                if key.startswith("reward_") or key in {"reward_std_mean", "zero_std_ratio"}
            }
        )
        scalar_records.append(scalar_record)
        for key, value in row.items():
            match = TIMESTEP_RE.match(key)
            if match:
                timestep, metric = match.groups()
                records.append(
                    {
                        "label": label,
                        "global_step": row.get("global_step"),
                        "timestep": int(timestep),
                        "metric": metric,
                        "value": value,
                    }
                )
                continue

            match = LAMBDA_TIMESTEP_RE.match(key)
            if match:
                timestep, metric = match.groups()
                records.append(
                    {
                        "label": label,
                        "global_step": row.get("global_step"),
                        "timestep": int(timestep),
                        "metric": f"lambda_control_{metric}",
                        "value": value,
                    }
                )

    if not records:
        raise ValueError(f"No phase0/timestep_* metrics found in {path}")

    frame = pd.DataFrame.from_records(records)
    frame = frame.pivot_table(
        index=["label", "global_step", "timestep"],
        columns="metric",
        values="value",
        aggfunc="mean",
    ).reset_index()
    scalars = pd.DataFrame.from_records(scalar_records)
    return frame, scalars


def summarize(frame):
    numeric_columns = [
        column
        for column in frame.columns
        if column not in {"label", "global_step", "timestep"}
    ]
    mean = frame.groupby(["label", "timestep"], as_index=False)[numeric_columns].mean()
    std = frame.groupby(["label", "timestep"], as_index=False)[numeric_columns].std().fillna(0)
    return mean, std


def plot_metric(ax, mean, std, metric, ylabel=None, transform=None):
    for label in mean["label"].unique():
        mean_run = mean[mean["label"] == label].sort_values("timestep")
        std_run = std[std["label"] == label].sort_values("timestep")
        y = mean_run[metric]
        yerr = std_run[metric]
        if transform is not None:
            y, yerr = transform(y, yerr)
        x = mean_run["timestep"]
        ax.plot(x, y, marker="o", label=label)
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.12)
    ax.set_xlabel("timestep")
    ax.set_ylabel(ylabel or metric)
    ax.legend()


def metric_series(frame, metric, fallback=None):
    if metric in frame.columns:
        return frame[metric]
    if fallback and fallback in frame.columns:
        return frame[fallback]
    raise KeyError(metric)


def comparison_table(frame, scalars):
    last_timestep = frame["timestep"].max()
    late = frame[frame["timestep"] == last_timestep]
    rows = []
    for label in sorted(frame["label"].unique()):
        late_run = late[late["label"] == label]
        scalar_run = scalars[scalars["label"] == label]
        row = {
            "label": label,
            "late_timestep": int(last_timestep),
            "late_lambda_center": metric_series(late_run, "lambda_center", fallback="lambda_proxy").mean(),
            "late_lambda_var": metric_series(late_run, "lambda_var", fallback="pred_log_ratio_var").mean(),
            "late_lambda_center_var": metric_series(late_run, "lambda_center_var").mean()
            if "lambda_center_var" in late_run.columns
            else None,
            "late_lambda_total_var": metric_series(late_run, "lambda_total_var").mean()
            if "lambda_total_var" in late_run.columns
            else None,
            "late_log_ratio_mean": late_run["log_ratio_mean"].mean(),
            "late_log_ratio_var": late_run["log_ratio_var"].mean(),
            "late_ratio_median": late_run["ratio_median"].mean(),
            "late_ess_step": late_run["ess_step"].mean(),
            "path_ess": scalar_run["path_ess"].dropna().mean(),
            "clipfrac": scalar_run["clipfrac"].dropna().mean(),
            "loss": scalar_run["loss"].dropna().mean(),
        }
        for metric in (
            "lambda_control_z_mean",
            "lambda_control_z_var",
            "lambda_control_z_clipfrac",
            "lambda_control_clipped_ratio_mean",
        ):
            if metric in late_run.columns:
                row[f"late_{metric}"] = late_run[metric].dropna().mean()
        for metric in sorted(column for column in scalar_run.columns if column.startswith("reward_")):
            row[metric] = scalar_run[metric].dropna().mean()
        if "reward_std_mean" in scalar_run.columns:
            row["reward_std_mean"] = scalar_run["reward_std_mean"].dropna().mean()
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def plot_comparison(frame, scalars, output_dir, output_prefix):
    os.makedirs(output_dir, exist_ok=True)
    mean, std = summarize(frame)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    if "lambda_center" not in mean.columns and "lambda_proxy" in mean.columns:
        mean["lambda_center"] = mean["lambda_proxy"]
        std["lambda_center"] = std["lambda_proxy"]
    plot_metric(axes[0, 0], mean, std, "lambda_center", "lambda center")
    axes[0, 0].set_title("Reduced Log-Ratio Center")
    plot_metric(
        axes[0, 1],
        mean,
        std,
        "log_ratio_mean",
        "mean(log r)",
    )
    axes[0, 1].set_title("Log-Ratio Mean Shift")
    plot_metric(axes[1, 0], mean, std, "ratio_median", "median(r)")
    axes[1, 0].set_title("Typical Ratio")
    plot_metric(axes[1, 1], mean, std, "ess_step", "ESS/n")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_title("Per-Step ESS")

    figure_path = os.path.join(output_dir, f"{output_prefix}.png")
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    table = comparison_table(frame, scalars)
    table_path = os.path.join(output_dir, f"{output_prefix}_summary.csv")
    table.to_csv(table_path, index=False)

    return figure_path, table_path


def parse_run(spec):
    if "=" not in spec:
        raise ValueError("Run specs must use LABEL=PATH")
    label, path = spec.split("=", 1)
    return label, path


def main():
    parser = argparse.ArgumentParser(description="Compare Phase 0 metrics across runs.")
    parser.add_argument("--run", action="append", required=True, help="Run spec as LABEL=metrics.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-prefix", default="phase0_baseline_vs_zclip")
    parser.add_argument("--last-n", type=int, default=50)
    args = parser.parse_args()

    frames = []
    scalars = []
    for run in args.run:
        label, path = parse_run(run)
        frame, scalar = run_frame(path, label, args.last_n)
        frames.append(frame)
        scalars.append(scalar)

    frame = pd.concat(frames, ignore_index=True)
    scalar_frame = pd.concat(scalars, ignore_index=True)
    figure_path, table_path = plot_comparison(frame, scalar_frame, args.output_dir, args.output_prefix)
    print(figure_path)
    print(table_path)


if __name__ == "__main__":
    main()
