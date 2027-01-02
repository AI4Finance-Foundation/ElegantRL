import numpy as np
import pytest
import torch as th

from elegantrl.envs.PointChasingEnv import PointChasingDiscreteEnv, PointChasingVecEnv


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_point_chasing_discrete_get_action_matches_step_decoding(dim):
    env = PointChasingDiscreteEnv(dim=dim)
    assert env.if_discrete is True
    assert env.action_dim == 3 ** dim

    for action_idx in range(env.action_dim):
        expected_vec = np.array(
            [((action_idx // (3 ** i)) % 3) - 1 for i in range(dim)],
            dtype=np.float32,
        )
        # State layout: [p0, v0, p1, v1], so get_action computes p0 - p1.
        state = np.concatenate((expected_vec, np.zeros(dim), np.zeros(dim), np.zeros(dim))).astype(np.float32)
        decoded_idx = env.get_action(state)
        assert isinstance(decoded_idx, int)
        assert decoded_idx == action_idx


def test_point_chasing_discrete_step_moves_toward_target():
    env = PointChasingDiscreteEnv(dim=2)
    env.reset()
    # Place p1 at [2.0, -2.0] and p0 at [0.0, 0.0] so p0 - p1 = [-2.0, +2.0] -> [-1, +1] -> action index 6.
    env.p0 = np.zeros(2)
    env.v0 = np.zeros(2)
    env.p1 = np.array([2.0, -2.0])
    env.v1 = np.zeros(2)
    state = env.get_state()
    action_idx = env.get_action(state)
    assert action_idx == 6

    env.step(action_idx)
    # With action = [-1, +1] / sqrt(2), v1 moves negative in dim 0 and positive in dim 1.
    assert env.v1[0] < 0.0
    assert env.v1[1] > 0.0


def test_point_chasing_vec_env_cpu_fallback_and_rollout():
    for sim_gpu_id in (0, -1, -5):
        env = PointChasingVecEnv(dim=3, env_num=4, sim_gpu_id=sim_gpu_id)
        if not th.cuda.is_available() or sim_gpu_id < 0:
            assert env.device == th.device("cpu")

    env = PointChasingVecEnv(dim=2, env_num=4, sim_gpu_id=0)
    states, info = env.reset()
    assert isinstance(info, dict)
    assert states.shape == (4, env.state_dim)
    assert states.device == env.device

    for _ in range(8):
        actions = env.get_action(states)
        assert actions.shape == (4, env.action_dim)
        states, rewards, terminal, truncate, info = env.step(actions)
        assert states.shape == (4, env.state_dim)
        assert rewards.shape == (4,)
        assert terminal.shape == (4,)
        assert truncate.shape == (4,)
        assert isinstance(info, dict)
        assert th.isfinite(states).all()
        assert th.isfinite(rewards).all()
