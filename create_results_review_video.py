"""Create a concise, honest video review of one completed experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from record_comparison_video import run_clip, title_frames


WIDTH, HEIGHT = 640, 480


def fit_frame(frame):
    return cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def chart_frame(progress, cutoff):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    colors = {"sac": "#2b6cb0", "td3": "#dd6b20"}
    for run_id, group in progress.groupby("run_id"):
        algorithm = run_id.split("__", 1)[0]
        group = group.sort_values("timesteps")
        group = group[group.timesteps <= cutoff]
        if group.empty:
            continue
        rolling = group.success.rolling(25, min_periods=5).mean()
        ax.plot(group.timesteps, rolling, linewidth=3, label=algorithm.upper(), color=colors.get(algorithm))
    ax.axvline(27_000, color="#777777", linestyle="--", linewidth=1)
    ax.axvline(58_500, color="#777777", linestyle="--", linewidth=1)
    ax.text(4_000, 0.94, "stationary / wide", fontsize=8)
    ax.text(31_000, 0.94, "medium", fontsize=8)
    ax.text(62_000, 0.94, "fast / snug", fontsize=8)
    ax.set(
        xlim=(0, 90_000),
        ylim=(-0.03, 1.03),
        xlabel="Training timesteps",
        ylabel="Rolling training success (25 episodes)",
        title="Learning during the one-hour run",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return fit_frame(frame)


def summary_frames(summary, count=55):
    frame = np.full((HEIGHT, WIDTH, 3), 248, dtype=np.uint8)
    cv2.putText(frame, "Held-out evaluation", (34, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2, cv2.LINE_AA)
    y = 145
    colors = {"SAC": (176, 108, 43), "TD3": (32, 107, 221), "SCRIPTED": (60, 145, 65)}
    for label, rate, detail in summary:
        cv2.putText(frame, label, (48, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, colors[label], 2, cv2.LINE_AA)
        cv2.putText(frame, f"{rate:.0%}", (245, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (25, 25, 25), 2, cv2.LINE_AA)
        cv2.putText(frame, detail, (340, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (65, 65, 65), 1, cv2.LINE_AA)
        y += 78
    cv2.putText(frame, "Conclusion: training improved, but learned policies did not generalize.", (34, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (25, 25, 25), 1, cv2.LINE_AA)
    return [frame.copy() for _ in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    results = Path(args.results_dir) if args.results_dir else Path((root / "artifacts/results/LATEST.txt").read_text().strip())
    progress = pd.read_csv(results / "training_progress.csv")
    runs = pd.read_csv(results / "training_runs.csv")
    evaluation = pd.read_csv(results / "evaluation_episodes.csv")

    frames = title_frames(
        ["One-hour experiment review", "SAC + HER vs TD3 + HER vs scripted baseline", "Training trend followed by final-policy behavior"],
        count=35,
    )
    for cutoff in np.linspace(5_000, 90_000, 75):
        frames.append(chart_frame(progress, cutoff))
    frames.extend([frames[-1].copy() for _ in range(25)])

    for algorithm in ("sac", "td3", "scripted"):
        row = runs[runs.algorithm == algorithm].iloc[0]
        frames.extend(title_frames([f"Final {algorithm.upper()} policy", "speed=0.025 m/s, clearance=0.025 m", "Deterministic held-out episode"], count=24))
        frames.extend(run_clip(row, speed=0.025, clearance=0.025, episode=0, stride=4))

    summary = []
    for label, algorithm in (("SAC", "sac"), ("TD3", "td3"), ("SCRIPTED", "scripted")):
        group = evaluation[evaluation.algorithm == algorithm]
        rate = float(group.success.mean())
        summary.append((label, rate, f"{int(group.success.sum())}/{len(group)} successes"))
    frames.extend(summary_frames(summary))
    output = results / "results_review.mp4"
    imageio.mimsave(output, frames, fps=20, macro_block_size=16)
    print(f"Results review video: {output}")


if __name__ == "__main__":
    main()
