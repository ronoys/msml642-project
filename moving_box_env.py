"""Goal-conditioned moving-box placement environment built on robosuite.

The Phase 1 version starts with the cube kinematically held below the Panda
end-effector.  Opening the gripper releases it into MuJoCo physics.  This keeps
the project focused on placement, as specified in the proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from robosuite.environments.manipulation.lift import Lift


@dataclass
class TaskConfig:
    conveyor_speed: float = 0.03
    clearance: float = 0.03
    horizon: int = 300
    control_freq: int = 20
    shaped_reward: bool = True
    randomize: bool = False
    start_y: float = -0.34
    start_jitter: float = 0.0
    speed_jitter: float = 0.0


class MovingBoxRobosuite(Lift):
    """Lift environment extended with a conveyor and a slide-joint box."""

    def __init__(self, task_config: TaskConfig, **kwargs: Any):
        self.task_config = task_config
        self.box_half_inner = 0.02 + task_config.clearance
        super().__init__(
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=kwargs.pop("has_offscreen_renderer", False),
            use_camera_obs=False,
            reward_shaping=False,
            horizon=task_config.horizon,
            control_freq=task_config.control_freq,
            ignore_done=True,
            hard_reset=False,
            **kwargs,
        )

    def _load_model(self):
        super()._load_model()
        worldbody = self.model.worldbody

        # The visual conveyor sits slightly above the existing robosuite table.
        ET.SubElement(
            worldbody,
            "geom",
            name="conveyor",
            type="box",
            pos="0.12 0 0.825",
            size="0.18 0.55 0.015",
            rgba="0.15 0.18 0.22 1",
            friction="0.8 0.02 0.001",
            contype="1",
            conaffinity="1",
        )

        box = ET.SubElement(worldbody, "body", name="moving_box", pos="0.12 0 0.85")
        ET.SubElement(
            box,
            "joint",
            name="box_slide",
            type="slide",
            axis="0 1 0",
            range="-1.2 4.0",
            damping="1",
        )
        inner = self.box_half_inner
        wall = 0.008
        height = 0.055
        color = "0.12 0.42 0.85 1"
        ET.SubElement(box, "geom", name="box_floor", type="box", pos="0 0 0", size=f"{inner + wall} {inner + wall} 0.006", rgba=color)
        ET.SubElement(box, "geom", name="box_wall_px", type="box", pos=f"{inner + wall} 0 {height}", size=f"{wall} {inner + 2 * wall} {height}", rgba=color)
        ET.SubElement(box, "geom", name="box_wall_nx", type="box", pos=f"{-inner - wall} 0 {height}", size=f"{wall} {inner + 2 * wall} {height}", rgba=color)
        ET.SubElement(box, "geom", name="box_wall_py", type="box", pos=f"0 {inner + wall} {height}", size=f"{inner} {wall} {height}", rgba=color)
        ET.SubElement(box, "geom", name="box_wall_ny", type="box", pos=f"0 {-inner - wall} {height}", size=f"{inner} {wall} {height}", rgba=color)
        ET.SubElement(box, "site", name="box_goal", type="sphere", pos=f"0 0 {0.02}", size="0.008", rgba="0.1 1 0.2 0.7")
        ET.SubElement(box, "geom", name="basket_payload_0", type="box", pos="0 0 0.028", size="0.02 0.02 0.02", rgba="0.85 0.12 0.12 0", contype="0", conaffinity="0")

        # Additional carriers make the conveyor read as a continuous
        # stream. They are visual-only so they cannot disturb the active
        # placement task or create contacts with the robot.
        for carrier_index in range(1, 10):
            carrier = ET.SubElement(worldbody, "body", name=f"carrier_box_{carrier_index}", pos="0.12 0 0.85")
            ET.SubElement(
                carrier,
                "joint",
                name=f"carrier_slide_{carrier_index}",
                type="slide",
                axis="0 1 0",
                range="-4.0 4.0",
                damping="1",
            )
            prefix = f"carrier_{carrier_index}"
            geom_args = {"rgba": color, "contype": "1", "conaffinity": "1"}
            ET.SubElement(carrier, "geom", name=f"{prefix}_floor", type="box", pos="0 0 0", size=f"{inner + wall} {inner + wall} 0.006", **geom_args)
            ET.SubElement(carrier, "geom", name=f"{prefix}_wall_px", type="box", pos=f"{inner + wall} 0 {height}", size=f"{wall} {inner + 2 * wall} {height}", **geom_args)
            ET.SubElement(carrier, "geom", name=f"{prefix}_wall_nx", type="box", pos=f"{-inner - wall} 0 {height}", size=f"{wall} {inner + 2 * wall} {height}", **geom_args)
            ET.SubElement(carrier, "geom", name=f"{prefix}_wall_py", type="box", pos=f"0 {inner + wall} {height}", size=f"{inner} {wall} {height}", **geom_args)
            ET.SubElement(carrier, "geom", name=f"{prefix}_wall_ny", type="box", pos=f"0 {-inner - wall} {height}", size=f"{inner} {wall} {height}", **geom_args)
            ET.SubElement(carrier, "geom", name=f"basket_payload_{carrier_index}", type="box", pos="0 0 0.028", size="0.02 0.02 0.02", rgba="0.85 0.12 0.12 0", contype="0", conaffinity="0")


class MovingBoxPlacementEnv(gym.Env):
    """Gymnasium / HER wrapper around the custom robosuite scene."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        conveyor_speed: float = 0.03,
        clearance: float = 0.03,
        horizon: int = 300,
        shaped_reward: bool = True,
        randomize: bool = False,
        render_mode: Optional[str] = None,
        start_y: float = -0.34,
        start_jitter: float = 0.0,
        speed_jitter: float = 0.0,
    ):
        super().__init__()
        # MuJoCo contacts and robosuite object sampling are intentionally stochastic.
        self.spec = EnvSpec(
            "MovingBoxPlacement-v0",
            entry_point="moving_box_env:MovingBoxPlacementEnv",
            nondeterministic=True,
        )
        self.config = TaskConfig(
            conveyor_speed,
            clearance,
            horizon,
            20,
            shaped_reward,
            randomize,
            start_y,
            start_jitter,
            speed_jitter,
        )
        self._nominal_speed = float(conveyor_speed)
        self.render_mode = render_mode
        self.rs_env = MovingBoxRobosuite(
            self.config,
            has_offscreen_renderer=render_mode == "rgb_array",
        )
        self.dt = 1.0 / self.config.control_freq
        self.step_count = 0
        self.grasped = True
        self.released_once = False
        self.release_step = -1
        self.rim_collisions = 0
        self._box_start = float(start_y)
        self._cube_joint = self.rs_env.cube.joints[0]
        self._cube_body_id = self.rs_env.sim.model.body_name2id(self.rs_env.cube.root_body)
        eef_ids = self.rs_env.robots[0].eef_site_id
        self._eef_site_id = eef_ids["right"] if isinstance(eef_ids, dict) else eef_ids
        self._eef_site_name = self.rs_env.sim.model.site_id2name(self._eef_site_id)
        self._box_joint_id = self.rs_env.sim.model.joint_name2id("box_slide")
        self._box_qpos_addr = self.rs_env.sim.model.get_joint_qpos_addr("box_slide")
        self._box_body_id = self.rs_env.sim.model.body_name2id("moving_box")
        self._basket_body_ids = [
            self._box_body_id,
            *(self.rs_env.sim.model.body_name2id(f"carrier_box_{index}") for index in range(1, 10)),
        ]
        self._payload_geom_ids = [
            self.rs_env.sim.model.geom_name2id(f"basket_payload_{index}")
            for index in range(10)
        ]
        self.active_basket = 0
        self._carrier_qpos_addrs = [
            self.rs_env.sim.model.get_joint_qpos_addr(f"carrier_slide_{index}")
            for index in range(1, 10)
        ]
        self._carrier_joint_ids = [
            self.rs_env.sim.model.joint_name2id(f"carrier_slide_{index}")
            for index in range(1, 10)
        ]
        self._cube_geom_ids = {
            self.rs_env.sim.model.geom_name2id(name)
            for name in self.rs_env.cube.contact_geoms
        }
        rim_names = ["box_wall_px", "box_wall_nx", "box_wall_py", "box_wall_ny"]
        rim_names.extend(
            f"carrier_{index}_wall_{side}"
            for index in range(1, 10)
            for side in ("px", "nx", "py", "ny")
        )
        self._rim_geom_ids = {
            self.rs_env.sim.model.geom_name2id(name) for name in rim_names
        }

        # dx, dy, dz, yaw, gripper. +1 holds; -1 releases.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self._state_size = 21
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(-np.inf, np.inf, shape=(self._state_size,), dtype=np.float32),
                # Goal is expressed in the moving box frame, so it stays fixed
                # throughout an episode and remains valid for HER relabeling.
                # The fourth component represents grasp state: 1 held, 0 released.
                "achieved_goal": spaces.Box(-2.0, 2.0, shape=(4,), dtype=np.float32),
                "desired_goal": spaces.Box(-2.0, 2.0, shape=(4,), dtype=np.float32),
            }
        )

    @property
    def unwrapped_env(self) -> MovingBoxRobosuite:
        return self.rs_env

    def _box_pos(self) -> np.ndarray:
        return self.rs_env.sim.data.body_xpos[self._basket_body_ids[self.active_basket]].copy()

    def set_active_basket(self, index: int):
        """Select which conveyor basket is the current placement target."""
        self.active_basket = int(index)

    def mark_basket_filled(self, index: int):
        """Leave a visible payload in a completed moving basket."""
        self.rs_env.sim.model.geom_rgba[self._payload_geom_ids[int(index)]] = np.array([0.85, 0.12, 0.12, 1.0])
        self.rs_env.sim.forward()

    def reload_gripper(self):
        """Load the next item while preserving the continuous conveyor scene."""
        self.grasped = True
        self.released_once = False
        self.release_step = -1
        self.rim_collisions = 0
        self._hold_cube_at_eef()

    def _cube_pos(self) -> np.ndarray:
        return self.rs_env.sim.data.body_xpos[self._cube_body_id].copy()

    def _eef_pos(self) -> np.ndarray:
        return self.rs_env.sim.data.site_xpos[self._eef_site_id].copy()

    def _hold_cube_at_eef(self):
        if not self.grasped:
            return
        position = self._eef_pos() + np.array([0.0, 0.0, -0.055])
        self.rs_env.sim.data.set_joint_qpos(
            self._cube_joint,
            np.concatenate((position, np.array([1.0, 0.0, 0.0, 0.0]))),
        )
        self.rs_env.sim.data.set_joint_qvel(self._cube_joint, np.zeros(6))
        self.rs_env.sim.forward()

    def _set_box_position(self, y: float):
        self.rs_env.sim.data.qpos[self._box_qpos_addr] = y
        self.rs_env.sim.data.qvel[self.rs_env.sim.model.jnt_dofadr[self._box_joint_id]] = self.config.conveyor_speed
        # Keep one carrier ahead and one behind the active target. Wrapping
        # creates a steady train without changing the controlled target.
        for offset, qpos_addr, joint_id in zip(
            (-0.20 * index for index in range(1, 10)),
            self._carrier_qpos_addrs,
            self._carrier_joint_ids,
        ):
            carrier_y = y + offset
            self.rs_env.sim.data.qpos[qpos_addr] = carrier_y
            self.rs_env.sim.data.qvel[self.rs_env.sim.model.jnt_dofadr[joint_id]] = self.config.conveyor_speed
        self.rs_env.sim.forward()

    def _get_obs(self) -> Dict[str, np.ndarray]:
        eef = self._eef_pos()
        cube = self._cube_pos()
        box = self._box_pos()
        eef_vel = np.asarray(self.rs_env.sim.data.get_site_xvelp(self._eef_site_name)).copy()
        cube_vel = np.asarray(self.rs_env.sim.data.get_body_xvelp(self.rs_env.cube.root_body)).copy()
        relative = box - cube
        state = np.concatenate(
            (
                eef,
                eef_vel,
                cube,
                cube_vel,
                box,
                relative,
                np.array([self.config.conveyor_speed, self.config.clearance, float(self.grasped)]),
            )
        ).astype(np.float32)
        relative_goal = cube - box
        return {
            "observation": state,
            "achieved_goal": np.concatenate((relative_goal, [float(self.grasped)])).astype(np.float32),
            "desired_goal": np.array([0.0, 0.0, 0.026, 0.0], dtype=np.float32),
        }

    def compute_reward(self, achieved_goal, desired_goal, info):
        achieved = np.asarray(achieved_goal)
        desired = np.asarray(desired_goal)
        distance = np.linalg.norm(achieved[..., :3] - desired[..., :3], axis=-1)
        released = np.abs(achieved[..., 3] - desired[..., 3]) < 0.5
        success = (distance < 0.045) & released
        if self.config.shaped_reward:
            # Only pressure the policy to release once it is near the target;
            # releasing far away remains unrecoverable and receives no bonus.
            release_readiness = np.exp(-distance / 0.08)
            held_near_goal_penalty = (~released) * 0.25 * release_readiness
            return (-distance - held_near_goal_penalty + 2.0 * success).astype(np.float32)
        return np.where(success, 1.0, -1.0).astype(np.float32)

    def _has_rim_contact(self) -> bool:
        # A "rim collision" means striking a wall while entering the box.
        # Do not label harmless contact after the released cube has already
        # settled below the rim as an approach collision.
        cube = self._cube_pos()
        box = self._box_pos()
        if (not self.grasped) and cube[2] < box[2] + 0.09:
            return False
        for index in range(self.rs_env.sim.data.ncon):
            contact = self.rs_env.sim.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & self._cube_geom_ids and pair & self._rim_geom_ids:
                return True
        return False

    def _is_success(self) -> bool:
        cube = self._cube_pos()
        box = self._box_pos()
        horizontal = np.linalg.norm(cube[:2] - box[:2])
        low_enough = cube[2] < box[2] + 0.09
        return bool((not self.grasped) and horizontal < self.rs_env.box_half_inner and low_enough)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rs_env.reset()
        self.step_count = 0
        self.grasped = True
        self.released_once = False
        self.release_step = -1
        self.rim_collisions = 0
        if self.config.randomize:
            self.config.conveyor_speed = float(self.np_random.uniform(0.015, 0.05))
            self._box_start = float(self.np_random.uniform(-0.38, -0.28))
        else:
            speed_delta = float(self.np_random.uniform(-self.config.speed_jitter, self.config.speed_jitter))
            self.config.conveyor_speed = max(0.0, self._nominal_speed + speed_delta)
            self._box_start = float(
                self.config.start_y
                + self.np_random.uniform(-self.config.start_jitter, self.config.start_jitter)
            )
        self._set_box_position(self._box_start)
        self._hold_cube_at_eef()
        obs = self._get_obs()
        return obs, {"is_success": False, "conveyor_speed": self.config.conveyor_speed}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.step_count += 1

        # Map task action to robosuite OSC_POSE: xyz, axis-angle, gripper.
        robo_action = np.zeros(self.rs_env.action_dim, dtype=np.float32)
        robo_action[:3] = action[:3]
        robo_action[5] = action[3]
        robo_action[-1] = action[4]

        if self.grasped:
            self._hold_cube_at_eef()
        self.rs_env.step(robo_action)

        # Kinematic conveyor motion is deterministic and independent of contact.
        box_y = self._box_start + self.config.conveyor_speed * self.step_count * self.dt
        self._set_box_position(box_y)

        if self.grasped and action[4] < -0.25:
            self.grasped = False
            self.released_once = True
            self.release_step = self.step_count
        else:
            self._hold_cube_at_eef()

        obs = self._get_obs()
        success = self._is_success()
        distance = float(np.linalg.norm(obs["achieved_goal"][:3] - obs["desired_goal"][:3]))
        horizontal_error = float(np.linalg.norm(obs["achieved_goal"][:2] - obs["desired_goal"][:2]))
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], {}))
        rim_contact = self._has_rim_contact()
        self.rim_collisions += int(rim_contact)

        box_out_of_reach = box_y > 0.50
        terminated = success or box_out_of_reach
        truncated = self.step_count >= self.config.horizon
        info = {
            "is_success": success,
            "distance": distance,
            "horizontal_error": horizontal_error,
            "rim_contact": rim_contact,
            "rim_collisions": self.rim_collisions,
            "box_y": float(box_y),
            "grasped": self.grasped,
            "release_step": self.release_step,
            "conveyor_speed": self.config.conveyor_speed,
            "clearance": self.config.clearance,
            "termination_reason": "success" if success else "box_out_of_reach" if box_out_of_reach else "timeout" if truncated else "running",
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        image = self.rs_env.sim.render(camera_name="frontview", height=480, width=640)
        return np.flipud(image)

    def close(self):
        self.rs_env.close()
