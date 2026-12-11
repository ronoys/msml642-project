"""Small SAC+HER training entry point for Phase 2 and pipeline checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import HerReplayBuffer, SAC
from stable_baselines3.common.monitor import Monitor

from moving_box_env import MovingBoxPlacementEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=0.03)
    parser.add_argument("--clearance", type=float, default=0.03)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--name", default="sac_her_phase1")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    model_dir = root / "artifacts/models"
    log_dir = root / "artifacts/logs/sac"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(
        MovingBoxPlacementEnv(
            conveyor_speed=args.speed,
            clearance=args.clearance,
            randomize=args.randomize,
            horizon=args.horizon,
            shaped_reward=True,
        )
    )
    model = SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
        learning_starts=args.horizon + 1,
        buffer_size=50_000,
        batch_size=128,
        verbose=1,
        tensorboard_log=str(log_dir),
        seed=args.seed,
    )
    model.learn(total_timesteps=args.steps, progress_bar=False)
    path = model_dir / args.name
    model.save(path)
    env.close()
    print(f"Saved model: {path}.zip")


if __name__ == "__main__":
    main()
