import numpy as np

from moving_box_env import MovingBoxPlacementEnv


def test_reset_and_step():
    env = MovingBoxPlacementEnv(horizon=10)
    obs, info = env.reset(seed=0)
    assert obs["observation"].shape == (21,)
    assert obs["achieved_goal"].shape == (4,)
    assert obs["desired_goal"].shape == (4,)
    assert np.all(np.isfinite(obs["observation"]))
    next_obs, reward, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
    assert next_obs["observation"][13] > obs["observation"][13]
    assert np.isfinite(reward)
    env.close()


def test_release_command():
    env = MovingBoxPlacementEnv(horizon=10)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([0, 0, 0, 0, -1], dtype=np.float32))
    assert info["grasped"] is False
    env.close()
