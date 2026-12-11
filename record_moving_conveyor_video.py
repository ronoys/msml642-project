"""Record one continuous item-per-basket moving-conveyor demonstration."""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from moving_box_env import MovingBoxPlacementEnv


def safe_tracking_action(obs):
    relative = obs["achieved_goal"][:3]
    desired = obs["desired_goal"][:3]
    error = relative - desired
    horizontal = float(np.linalg.norm(error[:2]))
    target_relative_z = 0.16 if horizontal > 0.020 else 0.026
    xyz_error = np.array([-error[0], -error[1], target_relative_z - relative[2]], dtype=np.float32)
    xyz = np.clip(xyz_error / 0.05, -1.0, 1.0)
    vertical = abs(float(relative[2] - desired[2]))
    release = -1.0 if horizontal < 0.018 and vertical < 0.011 else 1.0
    return np.array([xyz[0], xyz[1], xyz[2], 0.0, release], dtype=np.float32)


def main():
    output = Path(__file__).resolve().parent / "artifacts" / "progress_evidence" / "moving_conveyor_demo.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    env = MovingBoxPlacementEnv(
        conveyor_speed=0.025,
        clearance=0.020,
        horizon=3000,
        shaped_reward=True,
    )
    obs, _ = env.reset(seed=40_000)
    renderer = mujoco.Renderer(env.rs_env.sim.model._model, height=480, width=640)
    frames = []
    successes = 0
    collisions = 0

    # Baskets are ordered from the front of the conveyor toward the back.
    # All ten remain in the same uninterrupted simulation.
    basket_order = tuple(range(10))
    env.set_active_basket(basket_order[0])
    obs = env._get_obs()
    try:
        for basket_number, basket_index in enumerate(basket_order):
            env.set_active_basket(basket_index)
            obs = env._get_obs()
            # Let the next separated basket enter the robot's reliable work
            # zone before tracking it. The belt and camera remain continuous.
            while env._box_pos()[1] < -0.48:
                hold_action = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                obs, _, _, _, _ = env.step(hold_action)
                if env.step_count % 2 == 0:
                    renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                    frames.append(renderer.render().copy())
            placed = False
            for local_step in range(360):
                obs, _, _, _, info = env.step(safe_tracking_action(obs))
                if local_step % 2 == 0:
                    renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                    frames.append(renderer.render().copy())
                if info.get("is_success"):
                    successes += 1
                    collisions += int(info.get("rim_collisions", 0))
                    env.mark_basket_filled(basket_index)
                    placed = True
                    print(f"basket={basket_index} success step={env.step_count} y={env._box_pos()[1]:.3f}")
                    if basket_number < len(basket_order) - 1:
                        # Open gripper and lift away first. The next cube is
                        # loaded only after the empty hand reaches the top.
                        for lift_step in range(30):
                            lift_action = np.array([0.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32)
                            obs, _, _, _, lift_info = env.step(lift_action)
                            if lift_step % 2 == 0:
                                renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                                frames.append(renderer.render().copy())
                            if obs["observation"][2] > env._box_pos()[2] + 0.20:
                                break
                        env.reload_gripper()
                        env.set_active_basket(basket_order[basket_number + 1])
                        obs = env._get_obs()
                    break
            if not placed:
                print(f"basket={basket_index} failed step={env.step_count} y={env._box_pos()[1]:.3f} horizontal={info.get('horizontal_error'):.3f}")
                break

        # Keep the belt moving until the tenth completed basket exits the view.
        for tail_step in range(950):
            zero_action = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            obs, _, _, _, _ = env.step(zero_action)
            if tail_step % 2 == 0:
                renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                frames.append(renderer.render().copy())
    finally:
        renderer.close()
        env.close()

    imageio.mimsave(output, frames, fps=15, macro_block_size=16)
    print(f"video={output}")
    print(f"successes={successes}/{len(basket_order)} rim_collisions={collisions}")


if __name__ == "__main__":
    main()
