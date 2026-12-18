"""Plot the tiny-SD3 baseline-vs-z-clip comparison at the final timestep.

Reads the late-timestep summary CSV written by ``compare_phase0_runs.py``
(labels ``baseline`` and ``zclip``).

Usage:
    python scripts/plots/plot_baseline_vs_zclip.py \
        figures/phase0_comparison_summary.csv \
        --output figures/phase0_baseline_vs_zclip.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Each entry: (CSV column, axis label, transform) where the transform maps the
# raw value to a "pathology magnitude" for which smaller is better.
METRICS = [
    ("late_lambda_proxy", r"$\lambda^{\mathrm{center}}_7$", lambda v: v),
    ("late_log_ratio_mean", r"$|\mathbb{E}[\log r_7]|$", lambda v: np.abs(v)),
    ("late_ratio_median", r"$1-\mathrm{median}(r_7)$", lambda v: 1.0 - v),
    ("clipfrac", "clip fraction", lambda v: v),
]

LABEL_ORDER = ["baseline", "zclip"]
LABEL_DISPLAY = {"baseline": "baseline", "zclip": r"$\lambda$-$z$ clip"}
LABEL_COLOR = {"baseline": "#d1495b", "zclip": "#2e78b6"}


def main():
    parser = argparse.ArgumentParser(
        description="Plot baseline vs z-clip late-timestep pathology magnitudes."
    )
    parser.add_argument("summary_csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.summary_csv).set_index("label")
    labels = [label for label in LABEL_ORDER if label in frame.index]

    metric_labels = [m[1] for m in METRICS]
    x = np.arange(len(METRICS))
    width = 0.8 / max(len(labels), 1)

    fig, ax = plt.subplots(figsize=(8.0, 4.5), constrained_layout=True)
    for i, label in enumerate(labels):
        values = [transform(frame.loc[label, column]) for column, _, transform in METRICS]
        offset = (i - (len(labels) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=LABEL_DISPLAY.get(label, label),
            color=LABEL_COLOR.get(label),
        )
        ax.bar_label(bars, fmt="%.2g", padding=2, fontsize=8)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("late-timestep magnitude (log scale, lower is better)")
    ax.set_title("Baseline vs $\\lambda$-$z$ clipping at the final timestep")
    ax.legend()

    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
