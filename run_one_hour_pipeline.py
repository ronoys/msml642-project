"""Run the bounded final experiment pipeline and produce report artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def run(command, cwd, env):
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=90_000, help="Timesteps for each of SAC and TD3")
    parser.add_argument("--episodes", type=int, default=8, help="Evaluation episodes per condition")
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    python = str(root / ".venv/bin/python")
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = str(root / ".mplconfig")
    experiment_id = time.strftime("one_hour_%Y%m%d_%H%M%S")

    run([python, "validate_setup.py"], root, env)
    run([python, "validate_task_physics.py"], root, env)
    run([python, "-m", "pytest", "-q"], root, env)
    run(
        [
            python,
            "run_experiments.py",
            "--profile", "one_hour",
            "--algorithms", "sac,td3,scripted",
            "--rewards", "shaped",
            "--curricula", "true",
            "--steps", str(args.steps),
            "--episodes", str(args.episodes),
            "--experiment-id", experiment_id,
        ],
        root,
        env,
    )
    results = root / "artifacts/results" / experiment_id
    run([python, "plot_results.py", "--results-dir", str(results)], root, env)
    if not args.skip_video:
        run([python, "create_results_review_video.py", "--results-dir", str(results)], root, env)
        run([python, "record_moving_conveyor_video.py"], root, env)
    print(f"\nCOMPLETE: {results}")


if __name__ == "__main__":
    main()
