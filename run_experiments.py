"""Train comparison agents and export raw per-episode evaluation data."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from experiment_utils import RunSpec, evaluate_policy, train_agent, write_csv, write_manifest


PROFILES = {
    "smoke": {"steps": 400, "episodes": 1, "seeds": [0], "speeds": [0.0, 0.04], "clearances": [0.05, 0.015]},
    "quick": {"steps": 5_000, "episodes": 3, "seeds": [0], "speeds": [0.0, 0.02, 0.04], "clearances": [0.05, 0.03, 0.015]},
    # Intended command: shaped reward + curriculum only, SAC / TD3 / scripted.
    # At roughly 90-100 simulation steps/s on the reference Mac, 90k steps per
    # learned method leaves time for evaluation, plots, and video within 1 hour.
    "one_hour": {"steps": 90_000, "episodes": 8, "seeds": [0], "speeds": [0.015, 0.025, 0.04], "clearances": [0.04, 0.025, 0.015]},
    "full": {"steps": 50_000, "episodes": 10, "seeds": [0, 1, 2], "speeds": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05], "clearances": [0.05, 0.04, 0.03, 0.02, 0.015, 0.01]},
}


def parse_csv_values(value, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--algorithms", default="sac,td3,scripted")
    parser.add_argument("--rewards", default="shaped,sparse")
    parser.add_argument("--curricula", default="true,false")
    parser.add_argument("--seeds", default=None, help="Comma-separated override")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--experiment-id", default=None)
    args = parser.parse_args()

    profile = dict(PROFILES[args.profile])
    if args.seeds:
        profile["seeds"] = parse_csv_values(args.seeds, int)
    if args.steps is not None:
        profile["steps"] = args.steps
    if args.episodes is not None:
        profile["episodes"] = args.episodes
    algorithms = parse_csv_values(args.algorithms, str)
    rewards = parse_csv_values(args.rewards, str)
    curricula = [value.lower() == "true" for value in parse_csv_values(args.curricula, str)]

    root = Path(__file__).resolve().parent
    experiment_id = args.experiment_id or datetime.now().strftime("experiment_%Y%m%d_%H%M%S")
    output_dir = root / "artifacts/results" / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_rows, progress_rows, training_rows = [], [], []

    specs = []
    for algorithm in algorithms:
        if algorithm == "scripted":
            specs.append(RunSpec("scripted", "shaped", False, 0, 0))
            continue
        for reward in rewards:
            for curriculum in curricula:
                for seed in profile["seeds"]:
                    specs.append(RunSpec(algorithm, reward, curriculum, seed, profile["steps"]))

    for spec in specs:
        print(f"\n=== {spec.run_id} ===")
        model = None
        model_path = ""
        elapsed = 0.0
        if spec.algorithm != "scripted":
            model, model_path, elapsed = train_agent(spec, output_dir, progress_rows)
        evaluate_policy(
            spec,
            model,
            profile["speeds"],
            profile["clearances"],
            profile["episodes"],
            evaluation_rows,
        )
        training_rows.append(
            {
                "run_id": spec.run_id,
                "algorithm": spec.algorithm,
                "reward_mode": spec.reward_mode,
                "curriculum": int(spec.curriculum),
                "seed": spec.seed,
                "train_steps": spec.train_steps,
                "training_seconds": round(elapsed, 3),
                "model_path": str(model_path),
            }
        )

    write_csv(output_dir / "evaluation_episodes.csv", evaluation_rows)
    write_csv(output_dir / "training_progress.csv", progress_rows)
    write_csv(output_dir / "training_runs.csv", training_rows)
    frame = pd.DataFrame(evaluation_rows)
    summary = (
        frame.groupby(["run_id", "algorithm", "reward_mode", "curriculum", "speed_m_s", "clearance_m"], as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_return=("episode_return", "mean"),
            mean_final_distance_m=("final_distance_m", "mean"),
            mean_horizontal_error_m=("horizontal_error_m", "mean"),
            mean_rim_collisions=("rim_collisions", "mean"),
            mean_episode_steps=("episode_steps", "mean"),
            evaluation_episodes=("success", "size"),
        )
    )
    summary.to_csv(output_dir / "evaluation_summary.csv", index=False)
    write_manifest(
        output_dir / "manifest.json",
        {"experiment_id": experiment_id, "profile": args.profile, "settings": profile, "run_ids": [spec.run_id for spec in specs]},
    )
    (root / "artifacts/results/LATEST.txt").write_text(str(output_dir) + "\n")
    print(f"\nRaw data and models: {output_dir}")


if __name__ == "__main__":
    main()
