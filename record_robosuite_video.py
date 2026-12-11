"""Record the actual robosuite / MuJoCo camera during a scripted episode."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco

from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import ScriptedPlacementController


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="frontview")
    parser.add_argument("--speed", type=float, default=0.025)
    parser.add_argument("--clearance", type=float, default=0.03)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    video_path = root / "artifacts/videos/robosuite_native_demo.mp4"
    frame_path = root / "artifacts/frames/robosuite_native_scene.png"
    env = MovingBoxPlacementEnv(
        conveyor_speed=args.speed,
        clearance=args.clearance,
        horizon=300,
        render_mode=None,
    )
    controller = ScriptedPlacementController()
    obs, _ = env.reset(seed=0)
    controller.reset()

    # Use MuJoCo's native renderer on the exact model and data owned by robosuite.
    model = env.rs_env.sim.model._model
    data = env.rs_env.sim.data._data
    renderer = mujoco.Renderer(model, height=480, width=640)
    frames = []
    final_info = {}
    try:
        for step in range(300):
            action = controller.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            renderer.update_scene(data, camera=args.camera)
            frames.append(renderer.render().copy())
            final_info = info
            if terminated or truncated:
                # Hold the completed placement for one second.
                frames.extend([frames[-1].copy() for _ in range(20)])
                break
    finally:
        renderer.close()
        env.close()

    frame_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(frame_path, frames[0])
    imageio.mimsave(video_path, frames, fps=20, macro_block_size=16)
    print(f"Success: {final_info.get('is_success', False)}")
    print(f"Native frame: {frame_path}")
    print(f"Native robosuite video: {video_path}")


if __name__ == "__main__":
    main()

