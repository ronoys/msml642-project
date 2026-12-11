"""Shared training, evaluation, and data-export utilities."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from stable_baselines3 import HerReplayBuffer, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import ScriptedPlacementController


@dataclass(frozen=True)
class RunSpec:
    algorithm: str
    reward_mode: str
    curriculum: bool
    seed: int
    train_steps: int

    @property
    def run_id(self) -> str:
        curriculum_name = "curriculum" if self.curriculum else "direct"
        return f"{self.algorithm}__{self.reward_mode}__{curriculum_name}__seed-{self.seed}"


class EpisodeMetricsCallback(BaseCallback):
    def __init__(self, run_id: str, stage: int, rows: List[dict]):
        super().__init__(verbose=0)
        self.run_id = run_id
        self.stage = stage
        self.rows = rows

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done and "episode" in info:
                episode = info["episode"]
                self.rows.append(
                    {
                        "run_id": self.run_id,
                        "stage": self.stage,
                        "timesteps": self.num_timesteps,
                        "episode_return": float(episode["r"]),
                        "episode_length": int(episode["l"]),
                        "success": int(bool(info.get("is_success", False))),
                        "final_distance_m": float(info.get("distance", np.nan)),
                        "rim_collisions": int(info.get("rim_collisions", 0)),
                        "speed_m_s": float(info.get("conveyor_speed", np.nan)),
                        "clearance_m": float(info.get("clearance", np.nan)),
                    }
                )
        return True


def make_env(speed: float, clearance: float, reward_mode: str, horizon: int = 220):
    return Monitor(
        MovingBoxPlacementEnv(
            conveyor_speed=speed,
            clearance=clearance,
            horizon=horizon,
            shaped_reward=reward_mode == "shaped",
            randomize=False,
        )
    )


def curriculum_stages(total_steps: int, curriculum: bool) -> List[Tuple[float, float, int]]:
    if not curriculum:
        return [(0.04, 0.015, total_steps)]
    fractions = (0.30, 0.35, 0.35)
    conditions = ((0.0, 0.05), (0.02, 0.03), (0.04, 0.015))
    counts = [max(1, int(total_steps * value)) for value in fractions]
    counts[-1] += total_steps - sum(counts)
    return [(speed, clearance, count) for (speed, clearance), count in zip(conditions, counts)]


def train_agent(spec: RunSpec, output_dir: Path, progress_rows: List[dict]):
    if spec.algorithm not in {"sac", "td3"}:
        raise ValueError(f"Unsupported trainable algorithm: {spec.algorithm}")
    algorithm_class = SAC if spec.algorithm == "sac" else TD3
    stages = curriculum_stages(spec.train_steps, spec.curriculum)
    training_horizon = min(220, max(40, min(stage[2] for stage in stages) - 1))
    model = None
    previous_env = None
    start_time = time.perf_counter()
    model_dir = output_dir / "models"
    tensorboard_dir = output_dir / "tensorboard"
    model_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    for stage_index, (speed, clearance, stage_steps) in enumerate(stages):
        env = make_env(speed, clearance, spec.reward_mode, horizon=training_horizon)
        callback = EpisodeMetricsCallback(spec.run_id, stage_index, progress_rows)
        if model is None:
            # HER needs one complete episode before it can sample relabeled goals.
            learning_starts = min(1000, max(training_horizon + 1, spec.train_steps // 10))
            common = dict(
                policy="MultiInputPolicy",
                env=env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
                learning_starts=learning_starts,
                buffer_size=max(10_000, min(200_000, spec.train_steps * 4)),
                batch_size=128,
                learning_rate=3e-4,
                gamma=0.98,
                verbose=1,
                tensorboard_log=str(tensorboard_dir),
                seed=spec.seed,
            )
            model = algorithm_class(**common)
        else:
            model.set_env(env)
        model.learn(
            total_timesteps=stage_steps,
            callback=callback,
            reset_num_timesteps=stage_index == 0,
            tb_log_name=spec.run_id,
            progress_bar=False,
        )
        if previous_env is not None:
            previous_env.close()
        previous_env = env

    model_path = model_dir / spec.run_id
    model.save(model_path)
    if previous_env is not None:
        previous_env.close()
    return model, model_path.with_suffix(".zip"), time.perf_counter() - start_time


def load_agent(algorithm: str, path: Path, env=None):
    if algorithm == "sac":
        return SAC.load(path, env=env)
    if algorithm == "td3":
        return TD3.load(path, env=env)
    raise ValueError(algorithm)


def evaluate_policy(
    spec: RunSpec,
    model,
    speeds: Sequence[float],
    clearances: Sequence[float],
    episodes: int,
    rows: List[dict],
):
    for speed in speeds:
        for clearance in clearances:
            env = MovingBoxPlacementEnv(
                conveyor_speed=speed,
                clearance=clearance,
                horizon=220,
                shaped_reward=spec.reward_mode == "shaped",
            )
            controller = ScriptedPlacementController() if spec.algorithm == "scripted" else None
            for episode in range(episodes):
                eval_seed = 10_000 + spec.seed * 1_000 + episode
                obs, _ = env.reset(seed=eval_seed)
                if controller:
                    controller.reset()
                total_reward = 0.0
                final_info: Dict = {}
                for step in range(220):
                    if controller:
                        action = controller.predict(obs)
                    else:
                        action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += float(reward)
                    final_info = info
                    if terminated or truncated:
                        break
                rows.append(
                    {
                        "run_id": spec.run_id,
                        "algorithm": spec.algorithm,
                        "reward_mode": spec.reward_mode,
                        "curriculum": int(spec.curriculum),
                        "training_seed": spec.seed,
                        "train_steps": spec.train_steps,
                        "eval_seed": eval_seed,
                        "episode": episode,
                        "speed_m_s": speed,
                        "clearance_m": clearance,
                        "success": int(bool(final_info.get("is_success", False))),
                        "episode_return": total_reward,
                        "episode_steps": step + 1,
                        "final_distance_m": float(final_info.get("distance", np.nan)),
                        "horizontal_error_m": float(final_info.get("horizontal_error", np.nan)),
                        "rim_collisions": int(final_info.get("rim_collisions", 0)),
                        "release_step": int(final_info.get("release_step", -1)),
                        "termination_reason": final_info.get("termination_reason", "unknown"),
                    }
                )
            env.close()


def write_csv(path: Path, rows: Iterable[dict]):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2) + "\n")
