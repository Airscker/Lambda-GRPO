#!/usr/bin/env python3
"""Windowed late-step lambda relative to the budget tau, per method and seed.

Reads the training logs of the multi-seed campaign (``$CAMPAIGN_DIR``) and
plots, for every full-budget run of lambda-Controlled GRPO, RatioNorm and
Flow-GRPO, the trailing 50-update mean of the
late-step lambda (timesteps k >= 5, the quantity the budget constrains) divided
by the task's tau.  One line per seed; runs that stopped under the
zero-advantage rule end in an open circle.  The figure uses training logs only,
so it does not depend on any checkpoint selection.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from summarize_multi_seed import NAME_RE, ROOT, TAU, WINDOW, late_lambda, read_jsonl  # noqa: E402

METHODS = [  # categorical slots 1-3 of the reference palette, fixed order
    ("lambda", "λ-Controlled GRPO", "#2a78d6"),
    ("rationorm", "RatioNorm", "#eb6834"),
    ("flow", "Flow-GRPO", "#1baf7a"),
]
TASKS = [("pickscore", "SD3.5 Medium, PickScore"), ("ocr", "SD3.5 Medium, hard OCR")]
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def trajectories(campaign: Path, task: str, method: str) -> list[dict]:
    out = []
    for run_dir in sorted(campaign.iterdir()):
        m = NAME_RE.match(run_dir.name)
        if not m or m["task"] != task or m["method"] != method:
            continue
        paths = sorted(run_dir.glob("**/metrics.jsonl"))
        if not paths:
            continue
        rows = read_jsonl(paths[0])
        steps = np.array([int(r["global_step"]) for r in rows])
        lam = np.array([late_lambda(r) for r in rows], dtype=float)
        if len(lam) < WINDOW:
            continue
        # Trailing mean over full windows only; lambda = 0 on the first update after sampling is kept.
        rolled = np.convolve(lam, np.ones(WINDOW) / WINDOW, mode="valid")
        out.append({"seed": int(m["seed"]), "x": steps[WINDOW - 1:], "y": rolled / TAU[task],
                    "stalled": (run_dir / "stall.json").exists()})
    return out


def spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Spread label positions (in log10 units) so neighbours are at least min_gap apart."""
    order = np.argsort(ys)
    placed = list(np.array(ys, dtype=float)[order])
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    shift = (np.mean(np.array(ys)[order]) - np.mean(placed))  # re-centre the block on the data
    placed = [p + shift for p in placed]
    out = [0.0] * len(ys)
    for rank, idx in enumerate(order):
        out[idx] = placed[rank]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=os.environ.get("CAMPAIGN_DIR", str(ROOT / "logs" / "campaign")))
    parser.add_argument("--out", default=str(ROOT / "figures" / "sd35_windowed_lambda"), help="Output path without suffix")
    args = parser.parse_args()
    campaign = Path(args.campaign).resolve()

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
                         "axes.linewidth": 0.8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True, constrained_layout=True)
    data = {(t, m): trajectories(campaign, t, m) for t, _ in TASKS for m, _, _ in METHODS}
    all_y = np.concatenate([tr["y"] for v in data.values() for tr in v])
    lo = 10 ** math.floor(math.log10(max(all_y[all_y > 0].min(), 1e-3)))
    hi = 10 ** math.ceil(math.log10(all_y.max()))

    for ax, (task, title) in zip(axes, TASKS):
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, 480)
        ax.grid(True, which="major", color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axhline(1.0, color=INK_2, linewidth=0.9, zorder=2)
        ax.text(6, 1.12, "budget τ", color=INK_2, fontsize=7, va="bottom", ha="left")
        ends = []
        for method, label, color in METHODS:
            runs = data[(task, method)]
            for tr in runs:
                ax.plot(tr["x"], tr["y"], color=color, linewidth=1.3, solid_capstyle="round", solid_joinstyle="round", zorder=3)
                if tr["stalled"]:
                    ax.plot(tr["x"][-1], tr["y"][-1], marker="o", markersize=5, markerfacecolor="white",
                            markeredgecolor=color, markeredgewidth=1.3, zorder=4)
            if runs:
                # Anchor the label on a real line end: among the runs that end last (shortest leader),
                # the one whose final value is the median.
                last = max(int(tr["x"][-1]) for tr in runs)
                pool = sorted((tr for tr in runs if int(tr["x"][-1]) == last), key=lambda tr: tr["y"][-1])
                anchor = pool[len(pool) // 2]
                ends.append((label, color, float(anchor["y"][-1]), int(anchor["x"][-1])))
        # Direct labels in ink at the right edge, with leader lines from the seed-averaged line end.
        if ends:
            targets = spread_labels([math.log10(e[2]) for e in ends], min_gap=0.22)
            for (label, color, y_end, x_end), y_lab in zip(ends, targets):
                ax.annotate(label, xy=(x_end, y_end), xytext=(492, 10 ** y_lab), textcoords="data",
                            color=INK, fontsize=7, va="center", ha="left", annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=0, shrinkB=2))
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("optimizer update")
    axes[0].set_ylabel(f"late-step λ / τ ({WINDOW}-update mean)")
    handles = [plt.Line2D([], [], color=c, linewidth=1.3, label=l) for _, l, c in METHODS]
    handles.append(plt.Line2D([], [], color=INK_2, marker="o", markersize=5, markerfacecolor="white", linewidth=0,
                              label="run stopped (50 zero-advantage epochs)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=7)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    print(f"wrote {out}.pdf/.png; runs per (task, method): " + ", ".join(f"{t}/{m}={len(v)}" for (t, m), v in data.items()))


if __name__ == "__main__":
    main()
