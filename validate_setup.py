"""Phase 1 smoke tests with a machine-readable report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from moving_box_env import MovingBoxPlacementEnv


def main():
    root = Path(__file__).resolve().parent
    report_path = root / "artifacts/logs/setup_validation.json"
    checks = {}
    env = MovingBoxPlacementEnv(horizon=25)
    try:
        check_env(env, skip_render_check=True)
        checks["gymnasium_api"] = "PASS"
        obs, info = env.reset(seed=7)
        checks["observation_shape"] = "PASS" if obs["observation"].shape == (21,) else "FAIL"
        initial_box_y = float(obs["observation"][13])
        finite = bool(np.all(np.isfinite(obs["observation"])))
        checks["finite_observations"] = "PASS" if finite else "FAIL"
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        checks["conveyor_motion"] = "PASS" if obs["observation"][13] > initial_box_y else "FAIL"
        checks["finite_reward"] = "PASS" if np.isfinite(reward) else "FAIL"
        checks["robot_action_step"] = "PASS"
        checks["reset"] = "PASS"
    finally:
        env.close()
    report = {
        "summary": "PASS" if all(v == "PASS" for v in checks.values()) else "FAIL",
        "checks": checks,
        "note": "This validates setup and environment operation, not learned-policy performance.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
