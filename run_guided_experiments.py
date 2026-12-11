"""Train and compare safety-guided residual SAC and TD3 policies."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import pandas as pd
from stable_baselines3 import HerReplayBuffer, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from guided_env import GuidedResidualEnv
from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import SafePlacementController


SPEEDS = (0.015, 0.025, 0.040)
CLEARANCES = (0.040, 0.025, 0.015)


def make_guided_env(speed, clearance, residual_scale=0.08, randomized=False):
    base = MovingBoxPlacementEnv(
        conveyor_speed=speed,
        clearance=clearance,
        horizon=220,
        shaped_reward=True,
        start_jitter=0.045 if randomized else 0.0,
        speed_jitter=0.003 if randomized else 0.0,
    )
    return Monitor(GuidedResidualEnv(base, residual_scale=residual_scale))


class ProgressCallback(BaseCallback):
    def __init__(self, method, rows):
        super().__init__(verbose=0)
        self.method = method
        self.rows = rows

    def _on_step(self):
        for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
            if done and "episode" in info:
                episode = info["episode"]
                self.rows.append({
                    "method": self.method,
                    "timesteps": self.num_timesteps,
                    "episode_return": float(episode["r"]),
                    "episode_steps": int(episode["l"]),
                    "success": int(bool(info.get("is_success", False))),
                    "final_distance_m": float(info.get("distance", np.nan)),
                    "horizontal_error_m": float(info.get("horizontal_error", np.nan)),
                    "rim_collisions": int(info.get("rim_collisions", 0)),
                })
        return True


def train(algorithm, steps, output, progress_rows, residual_scale, hard_curriculum=False):
    method = f"guided_{algorithm}"
    cls = SAC if algorithm == "sac" else TD3
    model = None
    elapsed = 0.0
    if hard_curriculum:
        stages = ((0.025, 0.025, int(steps * 0.3)), (0.040, 0.016, int(steps * 0.35)))
        stages += ((0.055, 0.012, steps - sum(item[2] for item in stages)),)
    else:
        stages = ((0.015, 0.040, int(steps * 0.3)), (0.025, 0.025, int(steps * 0.35)))
        stages += ((0.040, 0.015, steps - sum(item[2] for item in stages)),)
    start = time.perf_counter()
    previous = None
    for stage, (speed, clearance, stage_steps) in enumerate(stages):
        env = make_guided_env(speed, clearance, residual_scale, randomized=hard_curriculum)
        callback = ProgressCallback(method, progress_rows)
        if model is None:
            model = cls(
                "MultiInputPolicy",
                env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
                learning_starts=500,
                buffer_size=max(20_000, steps * 3),
                batch_size=128,
                learning_rate=3e-4,
                gamma=0.98,
                verbose=1,
                seed=0,
            )
        else:
            model.set_env(env)
        model.learn(stage_steps, callback=callback, reset_num_timesteps=stage == 0)
        if previous is not None:
            previous.close()
        previous = env
    elapsed = time.perf_counter() - start
    path = output / "models" / method
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    if previous is not None:
        previous.close()
    return model, path.with_suffix(".zip"), elapsed


def evaluate_method(method, model, episodes, rows, residual_scale):
    for speed in SPEEDS:
        for clearance in CLEARANCES:
            if method == "safe_scripted":
                env = MovingBoxPlacementEnv(speed, clearance, horizon=220, shaped_reward=True)
                controller = SafePlacementController()
            else:
                env = GuidedResidualEnv(
                    MovingBoxPlacementEnv(speed, clearance, horizon=220, shaped_reward=True),
                    residual_scale=residual_scale,
                )
                controller = None
            for episode in range(episodes):
                obs, _ = env.reset(seed=30_000 + episode)
                total = 0.0
                final = {}
                for step in range(220):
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
                    "speed_m_s": speed,
                    "clearance_m": clearance,
                    "episode": episode,
                    "success": int(bool(final.get("is_success", False))),
                    "episode_return": total,
                    "episode_steps": step + 1,
                    "final_distance_m": float(final.get("distance", np.nan)),
                    "horizontal_error_m": float(final.get("horizontal_error", np.nan)),
                    "rim_collisions": int(final.get("rim_collisions", 0)),
                    "termination_reason": final.get("termination_reason", "unknown"),
                })
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--residual-scale", type=float, default=0.08)
    parser.add_argument("--hard-curriculum", action="store_true", help="Train with randomized starts/speeds and tighter, faster stages")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output) if args.output else root / "artifacts/results" / datetime.now().strftime("guided_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    progress_rows, evaluation_rows, run_rows = [], [], []
    models = {}
    for algorithm in ("sac", "td3"):
        model, path, elapsed = train(algorithm, args.steps, output, progress_rows, args.residual_scale, args.hard_curriculum)
        models[f"guided_{algorithm}"] = model
        run_rows.append({"method": f"guided_{algorithm}", "training_steps": args.steps, "training_seconds": elapsed, "model_path": str(path)})
    for method in ("guided_sac", "guided_td3"):
        evaluate_method(method, models[method], args.episodes, evaluation_rows, args.residual_scale)
    evaluate_method("safe_scripted", None, args.episodes, evaluation_rows, args.residual_scale)
    pd.DataFrame(progress_rows).to_csv(output / "training_progress.csv", index=False)
    data = pd.DataFrame(evaluation_rows)
    data.to_csv(output / "evaluation_episodes.csv", index=False)
    summary = data.groupby("method", as_index=False).agg(
        success_rate=("success", "mean"),
        mean_return=("episode_return", "mean"),
        mean_final_distance_m=("final_distance_m", "mean"),
        mean_horizontal_error_m=("horizontal_error_m", "mean"),
        mean_rim_collisions=("rim_collisions", "mean"),
        mean_episode_steps=("episode_steps", "mean"),
        evaluation_episodes=("success", "size"),
    )
    summary["successes"] = summary.success_rate * summary.evaluation_episodes
    summary.to_csv(output / "method_summary.csv", index=False)
    pd.DataFrame(run_rows).to_csv(output / "training_runs.csv", index=False)
    (root / "artifacts/results/GUIDED_LATEST.txt").write_text(str(output.resolve()) + "\n")
    print(summary.to_string(index=False))
    print(f"Guided results: {output.resolve()}")


if __name__ == "__main__":
    main()
