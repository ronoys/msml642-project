"""Simple box-tracking controller used to validate the Phase 1 setup."""

from __future__ import annotations

import numpy as np


class ScriptedPlacementController:
    def __init__(self):
        self.release_started = False

    def reset(self):
        self.release_started = False

    def predict(self, observation):
        state = observation["observation"]
        eef = state[0:3]
        box = state[12:15]
        speed = state[18]
        # Lead the moving box slightly and approach from above.
        target = box + np.array([0.0, 0.02 + 0.20 * speed, 0.18])
        horizontal_error = np.linalg.norm(eef[:2] - target[:2])
        if horizontal_error < 0.045:
            target[2] = box[2] + 0.085
        error = target - eef
        xyz = np.clip(error / 0.05, -1.0, 1.0)
        if horizontal_error < 0.035 and abs(error[2]) < 0.035:
            self.release_started = True
        gripper = -1.0 if self.release_started else 1.0
        return np.array([xyz[0], xyz[1], xyz[2], 0.0, gripper], dtype=np.float32)


class SafePlacementController:
    """Collision-aware moving-target controller used by residual RL."""

    def reset(self):
        pass

    def predict(self, observation):
        relative = observation["achieved_goal"][:3]
        desired = observation["desired_goal"][:3]
        error = relative - desired
        horizontal = float(np.linalg.norm(error[:2]))
        clearance = float(observation["observation"][19])
        release_tolerance = min(0.012, max(0.006, 0.80 * clearance))
        descent_tolerance = min(0.016, release_tolerance + 0.004)
        target_relative_z = 0.16 if horizontal > descent_tolerance else float(desired[2])
        xyz_error = np.array(
            [-error[0], -error[1], target_relative_z - relative[2]],
            dtype=np.float32,
        )
        xyz = np.clip(xyz_error / 0.05, -1.0, 1.0)
        vertical = abs(float(relative[2] - desired[2]))
        release = -1.0 if horizontal < release_tolerance and vertical < 0.011 else 1.0
        return np.array([xyz[0], xyz[1], xyz[2], 0.0, release], dtype=np.float32)
