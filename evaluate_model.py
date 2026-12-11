"""Deterministically evaluate one saved SAC/TD3 model and export episode data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiment_utils import load_agent
from moving_box_env import MovingBoxPlacementEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("sac", "td3"), default="sac")
    parser.add_argument("--model", required=True)
    parser.add_argument("--speed", type=float, default=0.0)
    parser.add_argument("--clearance", type=float, default=0.06)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", default="artifacts/logs/deterministic_evaluation.csv")
    args = parser.parse_args()

    env = MovingBoxPlacementEnv(
        conveyor_speed=args.speed,
        clearance=args.clearance,
        horizon=200,
        shaped_reward=True,
    )
    model = load_agent(args.algorithm, Path(args.model), env=env)
    rows = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=30_000 + episode)
        total_reward = 0.0
        final_info = {}
        for step in range(200):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            final_info = info
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": episode,
                "success": int(bool(final_info.get("is_success", False))),
                "steps": step + 1,
                "return": total_reward,
                "final_distance_m": final_info.get("distance"),
                "rim_collisions": final_info.get("rim_collisions", 0),
                "release_step": final_info.get("release_step", -1),
                "speed_m_s": args.speed,
                "clearance_m": args.clearance,
            }
        )
    env.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    successes = sum(row["success"] for row in rows)
    print(f"Deterministic success rate: {successes}/{len(rows)} = {successes / len(rows):.1%}")
    print(f"Raw evaluation data: {output}")


if __name__ == "__main__":
    main()

