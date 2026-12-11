"""Run a scripted demonstration and save reproducible Phase 1 evidence."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import ScriptedPlacementController


def telemetry_frame(obs, step, clearance, speed, trail):
    """Draw a diagnostic frame from actual MuJoCo state telemetry."""
    state = obs["observation"]
    eef, cube, box = state[0:3], state[6:9], state[12:15]
    trail.append(cube.copy())
    history = np.asarray(trail)
    fig, (top, side) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=100)
    fig.suptitle(f"Moving-Box Placement - Simulation Telemetry (step {step})", fontsize=14, weight="bold")

    # Top-down workspace view.
    top.add_patch(plt.Rectangle((-0.06, -0.55), 0.36, 1.1, color="#273142", alpha=0.25, label="conveyor"))
    half = 0.02 + clearance
    top.add_patch(plt.Rectangle((box[0] - half, box[1] - half), 2 * half, 2 * half, fill=False, linewidth=3, edgecolor="#1775d1", label="moving box"))
    top.plot([-0.55, eef[0]], [0.0, eef[1]], "-o", color="#555555", linewidth=4, label="Panda reach")
    top.scatter(eef[0], eef[1], s=90, color="#ff9f1c", label="end effector")
    top.scatter(cube[0], cube[1], s=110, marker="s", color="#e63946", label="object")
    top.plot(history[:, 0], history[:, 1], color="#e63946", alpha=0.35, linewidth=2)
    top.set(xlim=(-0.65, 0.45), ylim=(-0.58, 0.58), xlabel="x position (m)", ylabel="y position (m)", title="Top view")
    top.set_aspect("equal")
    top.grid(alpha=0.2)

    # Side view emphasizes alignment and release height.
    side.add_patch(plt.Rectangle((-0.55, 0.815), 1.1, 0.03, color="#273142", alpha=0.35))
    side.add_patch(plt.Rectangle((box[1] - half, box[2] - 0.006), 2 * half, 0.11, fill=False, linewidth=3, edgecolor="#1775d1"))
    side.plot([0.0, eef[1]], [0.82, eef[2]], "-o", color="#555555", linewidth=4)
    side.scatter(eef[1], eef[2], s=90, color="#ff9f1c")
    side.scatter(cube[1], cube[2], s=110, marker="s", color="#e63946")
    side.set(xlim=(-0.58, 0.58), ylim=(0.75, 1.35), xlabel="conveyor direction y (m)", ylabel="height z (m)", title=f"Side view - belt {speed:.3f} m/s")
    side.grid(alpha=0.2)
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--speed", type=float, default=0.025)
    parser.add_argument("--clearance", type=float, default=0.03)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    log_path = root / "artifacts/logs/scripted_demo.csv"
    video_path = root / "artifacts/videos/phase1_demo.mp4"
    frame_path = root / "artifacts/frames/phase1_scene.png"
    env = MovingBoxPlacementEnv(
        conveyor_speed=args.speed,
        clearance=args.clearance,
        horizon=300,
        render_mode=None,
    )
    controller = ScriptedPlacementController()
    rows = []
    frames = []
    trail = []
    successes = 0

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=episode)
        controller.reset()
        if episode == 0:
            trail = []
        total_reward = 0.0
        final_info = {}
        for step in range(300):
            action = controller.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if args.video and episode == 0 and step % 2 == 0:
                frames.append(telemetry_frame(obs, step, args.clearance, args.speed, trail))
            final_info = info
            if terminated or truncated:
                break
        successes += int(final_info.get("is_success", False))
        rows.append(
            {
                "episode": episode,
                "steps": step + 1,
                "success": final_info.get("is_success", False),
                "total_reward": round(total_reward, 3),
                "final_distance_m": round(final_info.get("distance", -1.0), 4),
                "termination_reason": final_info.get("termination_reason", "unknown"),
                "conveyor_speed_m_s": args.speed,
                "clearance_m": args.clearance,
            }
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if frames:
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(frame_path, frames[0])
        imageio.mimsave(video_path, frames, fps=10, macro_block_size=16)
    env.close()
    print(f"Completed {args.episodes} episodes; successes={successes}")
    print(f"Log: {log_path}")
    if frames:
        print(f"Telemetry frame: {frame_path}")
        print(f"Telemetry video: {video_path}")


if __name__ == "__main__":
    main()
