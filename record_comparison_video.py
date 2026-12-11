"""Record fast-forward native robosuite clips for multiple methods/conditions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import pandas as pd

from experiment_utils import load_agent
from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import ScriptedPlacementController


WIDTH, HEIGHT = 640, 480


def label_frame(frame, lines, color=(255, 255, 255)):
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (WIDTH, 82), (20, 20, 20), thickness=-1)
    for index, line in enumerate(lines):
        cv2.putText(output, line, (14, 27 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return output


def title_frames(lines, count=20):
    frame = np.full((HEIGHT, WIDTH, 3), 25, dtype=np.uint8)
    for index, line in enumerate(lines):
        size = 0.8 if index == 0 else 0.62
        cv2.putText(frame, line, (35, 170 + index * 42), cv2.FONT_HERSHEY_SIMPLEX, size, (245, 245, 245), 2, cv2.LINE_AA)
    return [frame.copy() for _ in range(count)]


def run_clip(method_row, speed, clearance, episode, stride):
    algorithm = method_row.algorithm
    env = MovingBoxPlacementEnv(
        conveyor_speed=speed,
        clearance=clearance,
        horizon=220,
        shaped_reward=method_row.reward_mode == "shaped",
    )
    obs, _ = env.reset(seed=20_000 + episode)
    if algorithm == "scripted":
        policy = ScriptedPlacementController()
        policy.reset()
    else:
        policy = load_agent(algorithm, Path(method_row.model_path), env=env)
    renderer = mujoco.Renderer(env.rs_env.sim.model._model, height=HEIGHT, width=WIDTH)
    frames = []
    total_reward = 0.0
    final_info = {}
    try:
        for step in range(220):
            if algorithm == "scripted":
                action = policy.predict(obs)
            else:
                action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if step % stride == 0:
                renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                status = "SUCCESS" if info.get("is_success") else "running"
                frames.append(
                    label_frame(
                        renderer.render(),
                        [
                            f"{method_row.run_id} | episode {episode + 1}",
                            f"speed={speed:.3f} m/s  clearance={clearance:.3f} m  step={step}  {status}",
                        ],
                    )
                )
            final_info = info
            if terminated or truncated:
                break
    finally:
        renderer.close()
        env.close()
    result = "SUCCESS" if final_info.get("is_success", False) else "FAILURE"
    frames.extend(
        title_frames(
            [
                f"{method_row.run_id}: {result}",
                f"return={total_reward:.2f}, distance={final_info.get('distance', np.nan):.3f} m",
                f"rim collisions={final_info.get('rim_collisions', 0)}",
            ],
            count=10,
        )
    )
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--stride", type=int, default=4, help="Keep one of every N simulation frames")
    parser.add_argument("--max-methods", type=int, default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    results = Path(args.results_dir) if args.results_dir else Path((root / "artifacts/results/LATEST.txt").read_text().strip())
    runs = pd.read_csv(results / "training_runs.csv")
    runs = runs[(runs.algorithm == "scripted") | runs.model_path.map(lambda value: Path(str(value)).exists())]
    preferred = []
    for algorithm in ("scripted", "sac", "td3"):
        group = runs[runs.algorithm == algorithm]
        if not group.empty:
            preferred.append(group.iloc[[0]])
    selected = pd.concat(preferred, ignore_index=True) if preferred else runs.iloc[0:0]
    remaining = runs[~runs.run_id.isin(selected.run_id)].head(max(0, args.max_methods - len(selected)))
    runs = pd.concat([selected, remaining], ignore_index=True).head(args.max_methods)
    conditions = [(0.0, 0.05), (0.03, 0.03), (0.05, 0.01)]
    all_frames = title_frames(["Moving-Box Placement Comparison", "Native robosuite / MuJoCo camera", f"{len(runs)} methods, {len(conditions)} conditions"])
    for row in runs.itertuples(index=False):
        for speed, clearance in conditions:
            for episode in range(args.episodes):
                all_frames.extend(title_frames([row.run_id, f"speed={speed:.3f} m/s, clearance={clearance:.3f} m", f"evaluation episode {episode + 1}"], count=8))
                all_frames.extend(run_clip(row, speed, clearance, episode, args.stride))
    output = results / "comparison_fast_forward.mp4"
    imageio.mimsave(output, all_frames, fps=20, macro_block_size=16)
    print(f"Comparison video: {output}")


if __name__ == "__main__":
    main()
