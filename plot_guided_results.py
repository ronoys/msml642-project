"""Create report-ready comparison and learning plots for residual RL."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


LABELS = {"guided_sac": "Guided SAC", "guided_td3": "Guided TD3", "safe_scripted": "Scripted baseline"}
COLORS = {"guided_sac": "#2b6cb0", "guided_td3": "#dd6b20", "safe_scripted": "#38a169"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--pure-results-dir", default=None, help="Optional original pure SAC/TD3 experiment")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    results = Path(args.results_dir) if args.results_dir else Path((root / "artifacts/results/GUIDED_LATEST.txt").read_text().strip())
    plots = results / "plots"
    plots.mkdir(exist_ok=True)
    summary = pd.read_csv(results / "method_summary.csv")
    evaluation = pd.read_csv(results / "evaluation_episodes.csv")
    progress = pd.read_csv(results / "training_progress.csv")
    summary["label"] = summary.method.map(LABELS)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    columns = ["success_rate", "mean_horizontal_error_m", "mean_episode_steps", "mean_return"]
    titles = ["Held-out success rate", "Horizontal placement error", "Steps per placement", "Mean episode return"]
    ylabels = ["Success rate", "Meters", "Simulation steps", "Return"]
    for ax, column, title, ylabel in zip(axes.flat, columns, titles, ylabels):
        ax.bar(summary.label, summary[column], color=[COLORS[m] for m in summary.method])
        ax.set(title=title, ylabel=ylabel)
        if column == "success_rate":
            ax.set_ylim(0, 1.08)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Safety-guided RL compared with the scripted baseline", fontsize=14)
    fig.tight_layout()
    fig.savefig(plots / "guided_method_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for method, group in progress.groupby("method"):
        group = group.sort_values("timesteps")
        axes[0].plot(group.timesteps, group.episode_return.rolling(30, min_periods=5).mean(), label=LABELS[method], color=COLORS[method])
        axes[1].plot(group.timesteps, group.episode_steps.rolling(30, min_periods=5).mean(), label=LABELS[method], color=COLORS[method])
    for ax in axes:
        ax.axvline(6_000, color="#777777", linestyle="--", linewidth=1)
        ax.axvline(13_000, color="#777777", linestyle="--", linewidth=1)
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set(ylabel="Rolling mean return", title="Residual-policy learning over time")
    axes[1].set(xlabel="Training timesteps", ylabel="Rolling episode steps")
    fig.tight_layout()
    fig.savefig(plots / "guided_learning_curves.png", dpi=180)
    plt.close(fig)

    grid = evaluation.groupby(["method", "speed_m_s", "clearance_m"], as_index=False).agg(
        success_rate=("success", "mean"),
        horizontal_error_m=("horizontal_error_m", "mean"),
        episode_steps=("episode_steps", "mean"),
    )
    grid.to_csv(results / "condition_summary.csv", index=False)

    pure_results = Path(args.pure_results_dir) if args.pure_results_dir else Path((root / "artifacts/results/LATEST.txt").read_text().strip())
    pure_path = pure_results / "overall_method_summary.csv"
    if pure_path.exists():
        pure = pd.read_csv(pure_path)
        pure = pure[pure.method.str.startswith(("SAC", "TD3"))].copy()
        pure["method"] = pure.method.map(lambda value: "pure_sac" if value.startswith("SAC") else "pure_td3")
        pure = pure.rename(columns={"final_distance_m": "mean_final_distance_m", "horizontal_error_m": "mean_horizontal_error_m", "rim_collisions": "mean_rim_collisions"})
        combined = pd.concat(
            [
                pure[["method", "success_rate", "mean_return", "mean_final_distance_m", "mean_horizontal_error_m", "mean_rim_collisions", "mean_episode_steps", "evaluation_episodes"]],
                summary[["method", "success_rate", "mean_return", "mean_final_distance_m", "mean_horizontal_error_m", "mean_rim_collisions", "mean_episode_steps", "evaluation_episodes"]],
            ],
            ignore_index=True,
        )
        pure_runs = pd.read_csv(pure_results / "training_runs.csv")
        time_map = {
            "pure_sac": float(pure_runs[pure_runs.algorithm == "sac"].training_seconds.iloc[0]),
            "pure_td3": float(pure_runs[pure_runs.algorithm == "td3"].training_seconds.iloc[0]),
        }
        guided_runs = pd.read_csv(results / "training_runs.csv")
        time_map.update(dict(zip(guided_runs.method, guided_runs.training_seconds)))
        time_map["safe_scripted"] = 0.0
        combined["training_seconds"] = combined.method.map(time_map)
        combined.to_csv(results / "all_method_comparison.csv", index=False)
        display = {
            "pure_sac": "Pure SAC",
            "pure_td3": "Pure TD3",
            "guided_sac": "Guided SAC",
            "guided_td3": "Guided TD3",
            "safe_scripted": "Scripted",
        }
        combined["label"] = combined.method.map(display)
        bar_colors = ["#9bbfdf", "#f6ad75", "#2b6cb0", "#dd6b20", "#38a169"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        for ax, column, title, ylabel in zip(
            axes,
            ("success_rate", "mean_horizontal_error_m", "training_seconds"),
            ("Held-out success", "Placement error", "Training cost"),
            ("Success rate", "Horizontal error (m)", "Training seconds"),
        ):
            ax.bar(combined.label, combined[column], color=bar_colors)
            ax.set(title=title, ylabel=ylabel)
            ax.tick_params(axis="x", rotation=35, labelsize=8)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylim(0, 1.08)
        fig.suptitle("Pure RL, safety-guided RL, and scripted baseline")
        fig.tight_layout()
        fig.savefig(plots / "all_methods_comparison.png", dpi=180)
        plt.close(fig)
    print(f"Guided plots: {plots}")


if __name__ == "__main__":
    main()
