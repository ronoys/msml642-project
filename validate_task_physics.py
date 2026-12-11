"""Validate the project's hold, release, placement, and retention assumptions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from moving_box_env import MovingBoxPlacementEnv
from record_moving_conveyor_video import safe_tracking_action


def main():
    root = Path(__file__).resolve().parent
    output = root / "artifacts/logs/task_physics_validation.json"
    env = MovingBoxPlacementEnv(conveyor_speed=0.025, clearance=0.020, horizon=300)
    checks = {}
    details = {"hold_model": "kinematic while grasped; MuJoCo dynamics after release"}
    try:
        obs, _ = env.reset(seed=123)
        initial_offset = env._cube_pos() - env._eef_pos()
        offsets = []
        hold = np.array([0.2, 0.0, 0.1, 0.0, 1.0], dtype=np.float32)
        for _ in range(10):
            obs, _, _, _, _ = env.step(hold)
            offsets.append(env._cube_pos() - env._eef_pos())
        max_hold_error = float(np.max(np.linalg.norm(np.asarray(offsets) - initial_offset, axis=1)))
        checks["cube_follows_gripper_while_held"] = "PASS" if max_hold_error < 1e-5 else "FAIL"
        details["max_hold_offset_error_m"] = max_hold_error

        # Reset and use the verified moving-target controller for the release.
        obs, _ = env.reset(seed=456)
        final_info = {}
        for _ in range(220):
            obs, _, terminated, truncated, final_info = env.step(safe_tracking_action(obs))
            if terminated or truncated:
                break
        checks["successful_release_into_moving_box"] = "PASS" if final_info.get("is_success") else "FAIL"
        checks["grasp_state_clears_on_release"] = "PASS" if not final_info.get("grasped", True) else "FAIL"
        details["release_step"] = int(final_info.get("release_step", -1))
        details["rim_collisions"] = int(final_info.get("rim_collisions", 0))

        # Move the empty gripper upward while the released cube remains dynamic.
        for _ in range(30):
            obs, _, _, _, final_info = env.step(np.array([0.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32))
        cube = env._cube_pos()
        box = env._box_pos()
        horizontal = float(np.linalg.norm(cube[:2] - box[:2]))
        retained = horizontal < env.rs_env.box_half_inner and cube[2] < box[2] + 0.09
        checks["cube_retained_after_arm_withdrawal"] = "PASS" if retained else "FAIL"
        details["retention_horizontal_error_m"] = horizontal
        details["cube_box_relative_z_m"] = float(cube[2] - box[2])
    finally:
        env.close()

    report = {
        "summary": "PASS" if all(value == "PASS" for value in checks.values()) else "FAIL",
        "checks": checks,
        "details": details,
        "scope_note": "The proposal starts with an already-held object. Finger contact forces are not claimed because the held phase is intentionally kinematic.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
