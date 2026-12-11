"""Residual-action wrapper for safe, sample-efficient robot learning."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from scripted_controller import SafePlacementController


class GuidedResidualEnv(gym.Wrapper):
    """Apply small learned corrections around a validated controller.

    The learned policy controls a bounded residual on xyz / wrist motion. The
    safety controller retains release authority so random exploration cannot
    drop the cube far from the moving basket.
    """

    def __init__(self, env, residual_scale: float = 0.08):
        super().__init__(env)
        self.residual_scale = float(residual_scale)
        self.controller = SafePlacementController()
        self.last_observation = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.controller.reset()
        self.last_observation = observation
        return observation, info

    def step(self, residual_action):
        residual_action = np.asarray(residual_action, dtype=np.float32)
        base = self.controller.predict(self.last_observation)
        action = base.copy()
        action[:4] = np.clip(base[:4] + self.residual_scale * residual_action[:4], -1.0, 1.0)
        # Keep the verified release gate; the policy learns motion corrections.
        action[4] = base[4]
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["residual_scale"] = self.residual_scale
        info["base_action_norm"] = float(np.linalg.norm(base[:4]))
        info["residual_action_norm"] = float(np.linalg.norm(residual_action[:4]))
        self.last_observation = observation
        return observation, reward, terminated, truncated, info
