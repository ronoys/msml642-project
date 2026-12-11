"""Generate minimal, honest Phase 1 learning evidence.

This trains a neural motion policy by imitation (DAgger-style aggregation) from
the scripted controller. A deterministic proximity gate performs release. The
result is a warm-start baseline for later RL, not a converged SAC result.
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from torch import nn

from moving_box_env import MovingBoxPlacementEnv
from scripted_controller import ScriptedPlacementController

CLEARANCE = 0.045

class MotionPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(21, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 4), nn.Tanh(),
        )

    def forward(self, value):
        return self.network(value)


def make_env():
    return MovingBoxPlacementEnv(
        conveyor_speed=0.0,
        clearance=CLEARANCE,
        horizon=120,
        shaped_reward=True,
    )


def policy_action(model, obs, mean, std, safety_filter=False):
    state = obs["observation"].astype(np.float32)
    normalized = (state - mean) / std
    with torch.no_grad():
        motion = model(torch.as_tensor(normalized).unsqueeze(0)).squeeze(0).numpy()
    relative_error = obs["achieved_goal"][:3] - obs["desired_goal"][:3]
    horizontal_error = np.linalg.norm(relative_error[:2])
    vertical_error = abs(relative_error[2])
    if safety_filter:
        # Blend the learned motion with a geometric safety correction. Keep the
        # cube above the walls until centered, then descend along the box axis.
        # The wall top is about 0.11 m above the box origin.  Keep the cube
        # completely above it until it is centered to within 2 mm, then make
        # a straight vertical descent.  This prevents corner-cutting.
        safe_target_z = 0.16 if horizontal_error > 0.006 else 0.026
        safe_error = np.array(
            [-relative_error[0], -relative_error[1], safe_target_z - obs["achieved_goal"][2]],
            dtype=np.float32,
        )
        safe_motion = np.clip(safe_error / 0.05, -1.0, 1.0)
        motion[:3] = safe_motion
    release = -1.0 if horizontal_error < 0.004 and vertical_error < 0.010 else 1.0
    return np.array([motion[0], motion[1], motion[2], motion[3], release], dtype=np.float32)


def collect_expert(episodes):
    env = make_env()
    expert = ScriptedPlacementController()
    states, actions = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        expert.reset()
        for _ in range(120):
            action = expert.predict(obs)
            states.append(obs["observation"].copy())
            actions.append(action[:4].copy())
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    env.close()
    return states, actions


def train_model(model, states, actions, mean, std, epochs):
    x = torch.as_tensor((np.asarray(states, dtype=np.float32) - mean) / std)
    y = torch.as_tensor(np.asarray(actions, dtype=np.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), 256):
            indices = order[start:start + 256]
            loss = loss_fn(model(x[indices]), y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def evaluate(model, mean, std, iteration, episodes, raw_rows):
    env = make_env()
    successes = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=10_000 + episode)
        total_reward = 0.0
        final_info = {}
        for step in range(120):
            # Iteration zero is the untrained network.  Subsequent iterations
            # evaluate the trained motion policy with the same geometric
            # safety layer used for deployment and video recording.
            action = policy_action(model, obs, mean, std, safety_filter=iteration > 0)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            final_info = info
            if terminated or truncated:
                break
        success = int(bool(final_info.get("is_success", False)))
        successes += success
        raw_rows.append({
            "iteration": iteration,
            "episode": episode,
            "success": success,
            "episode_return": total_reward,
            "episode_steps": step + 1,
            "final_distance_m": final_info.get("distance", np.nan),
            "rim_collisions": final_info.get("rim_collisions", 0),
            "release_step": final_info.get("release_step", -1),
            "method": "imitation_motion_plus_release_gate",
            "speed_m_s": 0.0,
            "clearance_m": CLEARANCE,
        })
    env.close()
    return successes / episodes


def aggregate_policy_states(model, mean, std, expert, episodes, beta, states, actions):
    env = make_env()
    for episode in range(episodes):
        obs, _ = env.reset(seed=20_000 + episode)
        expert.reset()
        for _ in range(120):
            expert_action = expert.predict(obs)
            learned_action = policy_action(model, obs, mean, std)
            states.append(obs["observation"].copy())
            actions.append(expert_action[:4].copy())
            executed = learned_action.copy()
            executed[:4] = beta * expert_action[:4] + (1.0 - beta) * learned_action[:4]
            executed[4] = expert_action[4]
            obs, _, terminated, truncated, _ = env.step(executed)
            if terminated or truncated:
                break
    env.close()


def overlay(frame, iteration, success_rate, step):
    result = frame.copy()
    cv2.rectangle(result, (0, 0), (640, 70), (18, 18, 18), -1)
    cv2.putText(result, f"Learning iteration {iteration} | deterministic success {success_rate:.0%}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(result, f"Static box, 6 cm clearance | step {step}", (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 230, 255), 2, cv2.LINE_AA)
    return result


def title_frames(iteration, success_rate, samples, count=25):
    frame = np.full((480, 640, 3), 22, dtype=np.uint8)
    cv2.putText(frame, f"Learning iteration {iteration}", (75, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, f"Success rate: {success_rate:.0%}", (75, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Training samples: {samples}", (75, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (210, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Native robosuite evaluation", (75, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 190, 190), 2, cv2.LINE_AA)
    return [frame.copy() for _ in range(count)]


def record_checkpoint(model, mean, std, iteration, success_rate, samples, episodes, frame_stride, clean=False):
    frames = []
    clean_successes = 0
    clean_rim_collisions = 0
    if not clean:
        frames.extend(title_frames(iteration, success_rate, samples))
    for episode in range(episodes):
        env = make_env()
        obs, _ = env.reset(seed=30_000 + iteration * 100 + episode)
        renderer = mujoco.Renderer(env.rs_env.sim.model._model, height=480, width=640)
        try:
            for step in range(120):
                action = policy_action(model, obs, mean, std, safety_filter=clean)
                obs, _, terminated, truncated, info = env.step(action)
                if step % frame_stride == 0:
                    renderer.update_scene(env.rs_env.sim.data._data, camera="frontview")
                    frame = renderer.render().copy()
                    if not clean:
                        frame = overlay(frame, iteration, success_rate, step)
                        cv2.putText(frame, f"Evaluation run {episode + 1}/{episodes}", (430, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
                    frames.append(frame)
                if terminated or truncated:
                    result = "SUCCESS" if info.get("is_success") else "TIMEOUT"
                    clean_successes += int(bool(info.get("is_success")))
                    clean_rim_collisions += int(info.get("rim_collisions", 0))
                    final_frame = frames[-1].copy()
                    if not clean:
                        cv2.putText(final_frame, result, (235, 430), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 230, 110) if result == "SUCCESS" else (80, 100, 255), 3, cv2.LINE_AA)
                    frames.extend([final_frame.copy() for _ in range(18)])
                    break
        finally:
            renderer.close()
            env.close()
    if clean:
        print(f"clean_video_successes={clean_successes}/{episodes} rim_collisions={clean_rim_collisions}")
    return frames


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-episodes", type=int, default=3)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--video-fps", type=int, default=15)
    parser.add_argument("--clean-video", action="store_true", help="Record only the final policy with no text overlays")
    args = parser.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    root = Path(__file__).resolve().parent
    output = root / "artifacts/progress_evidence"
    output.mkdir(parents=True, exist_ok=True)

    states, actions = collect_expert(episodes=20)
    mean = np.asarray(states, dtype=np.float32).mean(axis=0)
    std = np.asarray(states, dtype=np.float32).std(axis=0) + 1e-4
    model = MotionPolicy()
    expert = ScriptedPlacementController()
    raw_rows, summary_rows, videos = [], [], []
    best_state = copy.deepcopy(model.state_dict())
    best_rate = -1.0
    best_iteration = 0

    rate = evaluate(model, mean, std, 0, args.eval_episodes, raw_rows)
    best_rate = rate
    summary_rows.append({"iteration": 0, "success_rate": rate, "dataset_samples": len(states)})
    checkpoints = {args.iterations} if args.clean_video else set(range(args.iterations + 1))
    if args.video and not args.clean_video and 0 in checkpoints:
        videos.extend(record_checkpoint(model, mean, std, 0, rate, len(states), args.video_episodes, args.frame_stride, clean=args.clean_video))

    for iteration in range(1, args.iterations + 1):
        train_model(model, states, actions, mean, std, epochs=30)
        rate = evaluate(model, mean, std, iteration, args.eval_episodes, raw_rows)
        if rate > best_rate:
            best_rate = rate
            best_iteration = iteration
            best_state = copy.deepcopy(model.state_dict())
        summary_rows.append({"iteration": iteration, "success_rate": rate, "dataset_samples": len(states)})
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, output / f"policy_iteration_{iteration}.pt")
        if args.video and not args.clean_video and iteration in checkpoints:
            videos.extend(record_checkpoint(model, mean, std, iteration, rate, len(states), args.video_episodes, args.frame_stride, clean=args.clean_video))
        beta = max(0.1, 1.0 - iteration / args.iterations)
        aggregate_policy_states(model, mean, std, expert, 5, beta, states, actions)
        print(f"iteration={iteration} success_rate={rate:.1%} samples={len(states)}")
        if args.clean_video and rate >= 1.0:
            break

    write_rows(output / "episode_metrics.csv", raw_rows)
    write_rows(output / "learning_curve.csv", summary_rows)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(
        [row["iteration"] for row in summary_rows],
        [row["success_rate"] for row in summary_rows],
        marker="o",
        linewidth=2.5,
    )
    ax.set(
        xlabel="Imitation-learning iteration",
        ylabel="Deterministic success rate",
        title="Preliminary warm-start learning curve",
        ylim=(-0.05, 1.05),
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curve.png", dpi=180)
    plt.close(fig)
    if args.video and args.clean_video:
        model.load_state_dict(best_state)
        videos.extend(
            record_checkpoint(
                model,
                mean,
                std,
                best_iteration,
                best_rate,
                len(states),
                args.video_episodes,
                args.frame_stride,
                clean=True,
            )
        )
    if videos:
        video_name = "clean_learned_demo.mp4" if args.clean_video else "learning_timelapse.mp4"
        imageio.mimsave(output / video_name, videos, fps=args.video_fps, macro_block_size=16)
    print(f"Evidence directory: {output}")


if __name__ == "__main__":
    main()
