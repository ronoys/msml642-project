"""Create readable, single-purpose presentation charts from the hard benchmark."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


METHODS = ["guided_sac", "guided_td3", "safe_scripted"]
LABELS = {
    "guided_sac": "Guided SAC",
    "guided_td3": "Guided TD3",
    "safe_scripted": "Scripted baseline",
}
COLORS = {
    "guided_sac": "#2563A6",
    "guided_td3": "#E06B1A",
    "safe_scripted": "#4A9D69",
}


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9DEE7", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=13)


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)


def bar_chart(summary, column, title, ylabel, filename, output, formatter, ylim=None, target=None):
    ordered = summary.set_index("method").loc[METHODS].reset_index()
    values = ordered[column].to_numpy()
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    bars = ax.bar(
        [LABELS[m] for m in METHODS], values,
        color=[COLORS[m] for m in METHODS], width=0.58,
    )
    style_axis(ax)
    ax.set_title(title, fontsize=23, weight="bold", pad=20)
    ax.set_ylabel(ylabel, fontsize=15, labelpad=12)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(0, max(values) * 1.23)
    if target is not None:
        ax.axhline(target, color="#9C3D78", linestyle="--", linewidth=2.2, label="95% target")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(frameon=False, fontsize=13, loc="upper right")
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + span * 0.025,
                formatter(value), ha="center", va="bottom", fontsize=17, weight="bold")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.17)
    save(fig, output / filename)


def speed_chart(data, output):
    grouped = data.groupby(["method", "nominal_speed_m_s"], as_index=False).agg(
        success_rate=("success", "mean"), trials=("success", "size")
    )
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for method in METHODS:
        part = grouped[grouped.method == method].sort_values("nominal_speed_m_s")
        ax.plot(part.nominal_speed_m_s, part.success_rate * 100, marker="o", markersize=9,
                linewidth=3, color=COLORS[method], label=LABELS[method])
    style_axis(ax)
    ax.axhline(95, color="#9C3D78", linestyle="--", linewidth=2.2, label="95% target")
    ax.set_title("Success decreases as conveyor speed increases", fontsize=23, weight="bold", pad=20)
    ax.set_xlabel("Conveyor speed (m/s)", fontsize=15, labelpad=12)
    ax.set_ylabel("Success rate", fontsize=15, labelpad=12)
    ax.set_ylim(0, 105)
    ax.set_yticks(np.arange(0, 101, 20), [f"{v}%" for v in np.arange(0, 101, 20)])
    ax.legend(frameon=False, fontsize=13, ncol=2, loc="lower left")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.16)
    save(fig, output / "success_by_conveyor_speed.png")


def heatmap(data, method, output):
    part = data[data.method == method]
    pivot = part.pivot_table(index="clearance_m", columns="nominal_speed_m_s", values="success", aggfunc="mean")
    pivot = pivot.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    image = ax.imshow(pivot.values * 100, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
    ax.set_title(f"{LABELS[method]} success by task difficulty", fontsize=23, weight="bold", pad=20)
    ax.set_xlabel("Conveyor speed (m/s)", fontsize=15, labelpad=12)
    ax.set_ylabel("Clearance per side (mm)", fontsize=15, labelpad=12)
    ax.set_xticks(range(len(pivot.columns)), [f"{v:.3f}" for v in pivot.columns], fontsize=13)
    ax.set_yticks(range(len(pivot.index)), [f"{v * 1000:.0f}" for v in pivot.index], fontsize=13)
    for row in range(len(pivot.index)):
        for col in range(len(pivot.columns)):
            value = pivot.values[row, col] * 100
            color = "white" if value < 45 else "#17202A"
            ax.text(col, row, f"{value:.0f}%", ha="center", va="center", fontsize=13,
                    weight="bold", color=color)
    cbar = fig.colorbar(image, ax=ax, pad=0.025)
    cbar.set_label("Success rate", fontsize=14, labelpad=10)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=12)
    fig.subplots_adjust(left=0.12, right=0.93, top=0.86, bottom=0.16)
    save(fig, output / f"threshold_heatmap_{method}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="artifacts/results/guided_long_hard_20261201")
    args = parser.parse_args()
    root = Path(args.results)
    benchmark = root / "hard_benchmark"
    output = benchmark / "presentation_plots"
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(benchmark / "hard_evaluation_episodes.csv")
    summary = pd.read_csv(benchmark / "hard_method_summary.csv")

    bar_chart(summary, "success_rate", "Guided SAC remains reliable under stress", "Success rate",
              "overall_success_rate.png", output, lambda x: f"{x:.1%}", ylim=(0, 1.12), target=0.95)
    bar_chart(summary, "mean_episode_steps", "Guided SAC completes placements in fewer steps", "Mean episode steps",
              "placement_efficiency.png", output, lambda x: f"{x:.1f}")
    bar_chart(summary, "mean_rim_collisions", "Guided SAC reduces contact with the box rim", "Mean rim contacts per episode",
              "rim_collision_comparison.png", output, lambda x: f"{x:.1f}")
    speed_chart(data, output)
    for method in METHODS:
        heatmap(data, method, output)
    print(f"Presentation charts: {output.resolve()}")


if __name__ == "__main__":
    main()
