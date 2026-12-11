"""Evaluate guided policies on a randomized, near-threshold task grid."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC, TD3

from guided_env import GuidedResidualEnv
from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import SafePlacementController


METHODS = ("guided_sac", "guided_td3", "safe_scripted")
COLORS = {"guided_sac": "#2b6cb0", "guided_td3": "#dd6b20", "safe_scripted": "#38a169"}
LABELS = {"guided_sac": "Guided SAC", "guided_td3": "Guided TD3", "safe_scripted": "Scripted baseline"}


def evaluate(method, model, speeds, clearances, episodes, residual_scale, rows):
    start = time.perf_counter()
    for speed in speeds:
        for clearance in clearances:
            base = MovingBoxPlacementEnv(
                conveyor_speed=speed,
                clearance=clearance,
                horizon=240,
                shaped_reward=True,
                start_jitter=0.055,
                speed_jitter=0.004,
            )
            if method == "safe_scripted":
                env = base
                controller = SafePlacementController()
            else:
                env = GuidedResidualEnv(base, residual_scale=residual_scale)
                controller = None
            for episode in range(episodes):
                seed = 70_000 + episode + int(speed * 10_000) + int(clearance * 100_000)
                obs, reset_info = env.reset(seed=seed)
                total = 0.0
                final = {}
                wall_start = time.perf_counter()
                for step in range(240):
                    if controller is not None:
                        action = controller.predict(obs)
                    else:
                        action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += float(reward)
                    final = info
                    if terminated or truncated:
                        break
                rows.append({
                    "method": method,
                    "nominal_speed_m_s": speed,
                    "actual_speed_m_s": float(final.get("conveyor_speed", np.nan)),
                    "clearance_m": clearance,
                    "episode": episode,
                    "eval_seed": seed,
                    "success": int(bool(final.get("is_success", False))),
                    "episode_return": total,
                    "episode_steps": step + 1,
                    "wall_seconds": time.perf_counter() - wall_start,
                    "final_distance_m": float(final.get("distance", np.nan)),
                    "horizontal_error_m": float(final.get("horizontal_error", np.nan)),
                    "rim_collisions": int(final.get("rim_collisions", 0)),
                    "release_step": int(final.get("release_step", -1)),
                    "termination_reason": final.get("termination_reason", "unknown"),
                })
            env.close()
    return time.perf_counter() - start


def plot_results(output, data, summary):
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    condition = data.groupby(["method", "nominal_speed_m_s", "clearance_m"], as_index=False).agg(
        success_rate=("success", "mean"),
        horizontal_error_m=("horizontal_error_m", "mean"),
        rim_collisions=("rim_collisions", "mean"),
        episode_steps=("episode_steps", "mean"),
    )
    condition.to_csv(output / "condition_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, column, title, ylabel in zip(
        axes,
        ("success_rate", "mean_horizontal_error_m", "mean_episode_steps"),
        ("Overall accuracy", "Placement precision", "Placement efficiency"),
        ("Success rate", "Horizontal error (m)", "Episode steps"),
    ):
        ax.bar(summary.method.map(LABELS), summary[column], color=[COLORS[m] for m in summary.method])
        ax.set(title=title, ylabel=ylabel)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    axes[0].axhline(0.95, color="#b83280", linestyle="--", label="95% target")
    axes[0].set_ylim(0.9, 1.01)
    axes[0].legend()
    fig.suptitle("Hard randomized benchmark")
    fig.tight_layout()
    fig.savefig(plots / "hard_method_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, method in zip(axes, METHODS):
        pivot = condition[condition.method == method].pivot(index="clearance_m", columns="nominal_speed_m_s", values="success_rate")
        pivot = pivot.sort_index(ascending=False)
        image = ax.imshow(pivot.values, vmin=0.75, vmax=1.0, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), [f"{v:.3f}" for v in pivot.columns], rotation=35)
        ax.set_yticks(range(len(pivot.index)), [f"{v:.3f}" for v in pivot.index])
        ax.set(title=LABELS[method], xlabel="Speed (m/s)")
        if ax is axes[0]:
            ax.set_ylabel("Clearance per side (m)")
        for row in range(len(pivot.index)):
            for col in range(len(pivot.columns)):
                ax.text(col, row, f"{pivot.values[row, col]:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.03, label="Success rate")
    fig.suptitle("Failure thresholds by speed and clearance")
    fig.subplots_adjust(left=0.07, right=0.92, bottom=0.18, top=0.84, wspace=0.25)
    fig.savefig(plots / "success_threshold_heatmaps.png", dpi=180)
    plt.close(fig)

    by_speed = data.groupby(["method", "nominal_speed_m_s"], as_index=False).agg(success_rate=("success", "mean"))
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in by_speed.groupby("method"):
        ax.plot(group.nominal_speed_m_s, group.success_rate, marker="o", linewidth=2.5, label=LABELS[method], color=COLORS[method])
    ax.axhline(0.95, color="#b83280", linestyle="--", label="95% target")
    ax.set(xlabel="Nominal conveyor speed (m/s)", ylabel="Success rate", ylim=(0.75, 1.01), title="Accuracy as conveyor speed increases")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "success_vs_hard_speed.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guided-results", default=None)
    parser.add_argument("--episodes", type=int, default=9, help="Episodes per condition and method; 9 gives 972 total")
    parser.add_argument("--residual-scale", type=float, default=0.08)
    # The final row deliberately crosses the observed failure boundary while the
    # rest of the grid remains difficult but feasible. With nine trials per cell
    # this produces 972 held-out episodes across the three methods.
    parser.add_argument("--speeds", default="0.025,0.035,0.045,0.050,0.055,0.065")
    parser.add_argument("--clearances", default="0.020,0.018,0.016,0.014,0.012,0.010")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    guided = Path(args.guided_results) if args.guided_results else Path((root / "artifacts/results/GUIDED_LATEST.txt").read_text().strip())
    speeds = [float(value) for value in args.speeds.split(",")]
    clearances = [float(value) for value in args.clearances.split(",")]
    output = guided / "hard_benchmark"
    output.mkdir(exist_ok=True)
    load_env_sac = GuidedResidualEnv(MovingBoxPlacementEnv(0.025, 0.020, horizon=240), residual_scale=args.residual_scale)
    load_env_td3 = GuidedResidualEnv(MovingBoxPlacementEnv(0.025, 0.020, horizon=240), residual_scale=args.residual_scale)
    models = {
        "guided_sac": SAC.load(guided / "models/guided_sac.zip", env=load_env_sac),
        "guided_td3": TD3.load(guided / "models/guided_td3.zip", env=load_env_td3),
    }
    rows, runtimes = [], {}
    for method in METHODS:
        runtimes[method] = evaluate(method, models.get(method), speeds, clearances, args.episodes, args.residual_scale, rows)
        print(f"{method}: completed in {runtimes[method]:.1f}s")
    load_env_sac.close()
    load_env_td3.close()
    data = pd.DataFrame(rows)
    data.to_csv(output / "hard_evaluation_episodes.csv", index=False)
    summary = data.groupby("method", as_index=False).agg(
        success_rate=("success", "mean"),
        successes=("success", "sum"),
        evaluation_episodes=("success", "size"),
        mean_return=("episode_return", "mean"),
        mean_final_distance_m=("final_distance_m", "mean"),
        mean_horizontal_error_m=("horizontal_error_m", "mean"),
        mean_rim_collisions=("rim_collisions", "mean"),
        mean_episode_steps=("episode_steps", "mean"),
        mean_wall_seconds=("wall_seconds", "mean"),
    )
    summary["benchmark_seconds"] = summary.method.map(runtimes)
    summary.to_csv(output / "hard_method_summary.csv", index=False)
    plot_results(output, data, summary)
    print(summary.to_string(index=False))
    print(f"Hard benchmark: {output.resolve()}")


if __name__ == "__main__":
    main()
