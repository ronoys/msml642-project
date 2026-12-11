"""Create report-ready plots from raw evaluation CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.results_dir:
        results = Path(args.results_dir)
    else:
        results = Path((root / "artifacts/results/LATEST.txt").read_text().strip())
    plots = results / "plots"
    plots.mkdir(exist_ok=True)
    data = pd.read_csv(results / "evaluation_episodes.csv")
    data["method"] = data.apply(
        lambda row: "scripted" if row.algorithm == "scripted" else f"{row.algorithm.upper()}-{row.reward_mode}-{'curr' if row.curriculum else 'direct'}",
        axis=1,
    )

    by_speed = data.groupby(["method", "speed_m_s"], as_index=False).agg(success_rate=("success", "mean"))
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in by_speed.groupby("method"):
        ax.plot(group.speed_m_s, group.success_rate, marker="o", label=method)
    ax.set(xlabel="Conveyor speed (m/s)", ylabel="Placement success rate", ylim=(-0.05, 1.05), title="Success vs. conveyor speed")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "success_vs_speed.png", dpi=180)
    plt.close(fig)

    by_clearance = data.groupby(["method", "clearance_m"], as_index=False).agg(success_rate=("success", "mean"))
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in by_clearance.groupby("method"):
        ax.plot(group.clearance_m, group.success_rate, marker="o", label=method)
    ax.set(xlabel="Clearance per side (m)", ylabel="Placement success rate", ylim=(-0.05, 1.05), title="Success vs. box clearance")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "success_vs_clearance.png", dpi=180)
    plt.close(fig)

    metrics = data.groupby("method", as_index=False).agg(
        success_rate=("success", "mean"),
        mean_return=("episode_return", "mean"),
        final_distance_m=("final_distance_m", "mean"),
        horizontal_error_m=("horizontal_error_m", "mean"),
        rim_collisions=("rim_collisions", "mean"),
        mean_episode_steps=("episode_steps", "mean"),
        evaluation_episodes=("success", "size"),
    )
    # Normal-approximation intervals are sufficient for the report overview;
    # raw rows remain available for bootstrap or exact intervals later.
    metrics["success_se"] = np.sqrt(
        metrics.success_rate * (1.0 - metrics.success_rate) / metrics.evaluation_episodes.clip(lower=1)
    )
    metrics["success_ci95_low"] = (metrics.success_rate - 1.96 * metrics.success_se).clip(lower=0.0)
    metrics["success_ci95_high"] = (metrics.success_rate + 1.96 * metrics.success_se).clip(upper=1.0)
    metrics.to_csv(results / "overall_method_summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column, title in zip(
        axes,
        ("success_rate", "final_distance_m", "rim_collisions"),
        ("Overall success", "Final distance (m)", "Rim collisions"),
    ):
        axis.bar(metrics.method, metrics[column])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=70, labelsize=7)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots / "method_comparison.png", dpi=180)
    plt.close(fig)

    failure = (
        data.assign(outcome=data.apply(lambda row: "success" if row.success else str(row.termination_reason), axis=1))
        .groupby(["method", "outcome"], as_index=False)
        .size()
    )
    failure.to_csv(results / "outcome_counts.csv", index=False)
    pivot = failure.pivot(index="method", columns="outcome", values="size").fillna(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", stacked=True, ax=ax)
    ax.set(xlabel="Method", ylabel="Evaluation episodes", title="Successful and failed evaluation outcomes")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots / "outcome_breakdown.png", dpi=180)
    plt.close(fig)

    progress_path = results / "training_progress.csv"
    if progress_path.exists() and progress_path.stat().st_size:
        progress = pd.read_csv(progress_path)
        if not progress.empty:
            progress["success_rolling"] = progress.groupby("run_id")["success"].transform(
                lambda values: values.rolling(25, min_periods=1).mean()
            )
            fig, ax = plt.subplots(figsize=(9, 5))
            for run_id, group in progress.groupby("run_id"):
                ax.plot(group.timesteps, group.success_rolling, label=run_id)
            ax.set(xlabel="Training timesteps", ylabel="Rolling success rate (25 episodes)", ylim=(-0.05, 1.05), title="Learning progress")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(plots / "learning_curves.png", dpi=180)
            plt.close(fig)
    print(f"Plots and summary saved under: {results}")


if __name__ == "__main__":
    main()
