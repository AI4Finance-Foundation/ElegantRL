import math

import numpy as np
import pytest
import torch as th

from elegantrl.envs.PointChasingEnv import (
    PointChasingDiscreteEnv,
    PointChasingEnv,
    PointChasingVecEnv,
)


@pytest.fixture(autouse=True)
def _restore_grad_mode():
    prev = th.is_grad_enabled()
    th.set_grad_enabled(True)
    try:
        yield
    finally:
        th.set_grad_enabled(prev)


def _count_saved_tensor_bytes(fn):
    saved_bytes = [0]

    def pack(t):
        saved_bytes[0] += t.numel() * t.element_size()
        return t

    def unpack(t):
        return t

    with th.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = fn()
    del out
    return saved_bytes[0]


def test_point_chasing_vec_env_updates_distances_after_auto_reset():
    env = PointChasingVecEnv(dim=2, env_num=4, sim_gpu_id=-1)
    env.reset()

    # Force envs 0 and 2 to terminate on this step (distance < dim), while envs 1 and 3 remain active.
    env.p0s[0] = th.tensor([0.1, 0.0])
    env.p1s[0] = th.tensor([0.1, 0.0])
    env.p0s[2] = th.tensor([0.0, 0.1])
    env.p1s[2] = th.tensor([0.0, 0.1])
    env.v0s.zero_()
    env.v1s.zero_()
    env.distances = (env.p0s - env.p1s).square().sum(dim=1).sqrt()

    actions = env.get_action(env.get_state())
    next_states, rewards, terminal, truncate, info = env.step(actions)

    assert terminal[0].item() == 1.0 and terminal[2].item() == 1.0
    assert terminal[1].item() == 0.0 and terminal[3].item() == 0.0
    assert not truncate.any()
    assert isinstance(info, dict)
    assert th.is_grad_enabled()

    # After auto-reset, reset envs must have zeroed velocities, cur_steps == 0,
    # and self.distances matching the NEW post-reset state (not the old terminal distance ~0).
    expected_dists = {}
    for idx in (0, 2):
        assert th.equal(env.v0s[idx], th.zeros(2))
        assert th.equal(env.v1s[idx], th.zeros(2))
        assert env.cur_steps[idx].item() == 0.0
        expected_dist = (env.p0s[idx] - env.p1s[idx]).square().sum().sqrt()
        expected_dists[idx] = expected_dist
        assert th.allclose(env.distances[idx], expected_dist, atol=1e-6)
        assert env.distances[idx].item() > env.dim

    # On the very next step, reward must match (post_reset_dist - next_dist - 0.02 * action_l2)
    # rather than suffering a bogus -6..8 penalty from stale terminal distance.
    step2_act = env.get_action(next_states)
    _, r2, _, _, _ = env.step(step2_act)
    for idx in (0, 2):
        prev_dist = expected_dists[idx]
        cur_dist = (env.p0s[idx] - env.p1s[idx]).square().sum().sqrt()
        act_l2 = max(float(step2_act[idx].square().sum().sqrt().item()), 1.0)
        expected_r = float((prev_dist - cur_dist - act_l2 * 0.02).item())
        assert math.isclose(float(r2[idx].item()), expected_r, rel_tol=1e-4, abs_tol=1e-4)


def test_point_chasing_vec_env_zero_autograd_retention_and_no_state_leak():
    env = PointChasingVecEnv(dim=3, env_num=8, sim_gpu_id=-1)
    assert _count_saved_tensor_bytes(lambda: env.reset()) == 0
    assert th.is_grad_enabled()

    actions = th.randn((8, 3), requires_grad=True)
    assert actions.grad is None
    assert _count_saved_tensor_bytes(lambda: env.step(actions)) == 0
    assert th.is_grad_enabled()

    states, rewards, terminal, truncate, _ = env.step(actions)
    assert not states.requires_grad and states.grad_fn is None
    assert not rewards.requires_grad and rewards.grad_fn is None
    assert not terminal.requires_grad and terminal.grad_fn is None
    assert not truncate.requires_grad and truncate.grad_fn is None
    assert not env.p0s.requires_grad and env.p0s.grad_fn is None
    assert not env.distances.requires_grad and env.distances.grad_fn is None
    assert actions.grad is None


def test_point_chasing_vec_env_reset_env_i_device_and_distance_sync():
    env = PointChasingVecEnv(dim=4, env_num=6, sim_gpu_id=-1)
    env.reset()
    env.p0s[3] = th.zeros(4)
    env.p1s[3] = th.zeros(4)
    env.distances[3] = 0.0
    env.reset_env_i(3)
    expected = (env.p0s[3] - env.p1s[3]).square().sum().sqrt()
    assert th.allclose(env.distances[3], expected, atol=1e-6)
    assert th.equal(env.v0s[3], th.zeros(4))
    assert th.equal(env.v1s[3], th.zeros(4))
    assert env.cur_steps[3].item() == 0.0


@pytest.mark.parametrize("dim", [1, 2, 4, 8])
def test_point_chasing_single_env_matches_reference_dynamics_and_no_input_mutation(dim):
    env = PointChasingEnv(dim=dim)
    env.reset()
    env.p0 = np.linspace(-1.0, 1.0, dim)
    env.v0 = np.full(dim, 0.25)
    env.p1 = np.linspace(2.0, -3.0, dim)
    env.v1 = np.full(dim, -0.5)
    env.distance = math.sqrt(float(np.dot(env.p0 - env.p1, env.p0 - env.p1)))
    env.cur_step = 0

    raw_act = np.full(dim, 2.5, dtype=np.float32)
    raw_act_copy = raw_act.copy()

    p0_ref, v0_ref, p1_ref, v1_ref = env.p0.copy(), env.v0.copy(), env.p1.copy(), env.v1.copy()
    dist_ref = env.distance

    np.random.seed(123)
    next_s, reward, term, trunc, info = env.step(raw_act)
    assert np.array_equal(raw_act, raw_act_copy)
    assert next_s.shape == (4 * dim,) and isinstance(info, dict)

    act_l2 = max(float((raw_act ** 2).sum() ** 0.5), 1.0)
    act_scaled = raw_act / act_l2
    v1_exp = v1_ref * 0.75 + act_scaled
    p1_exp = p1_ref + v1_exp * 0.01
    np.random.seed(123)
    v0_exp = v0_ref * 0.50 + np.random.rand(dim)
    p0_exp = p0_ref + v0_exp * 0.01
    dist_exp = float(((p0_exp - p1_exp) ** 2).sum() ** 0.5)
    r_exp = dist_ref - dist_exp - act_l2 * 0.02
    s_exp = np.hstack((p0_exp, v0_exp, p1_exp, v1_exp))

    assert np.allclose(next_s, s_exp, atol=1e-6)
    assert math.isclose(reward, r_exp, rel_tol=1e-6, abs_tol=1e-6)
    assert term == (dist_exp < dim)
    assert trunc is False


@pytest.mark.parametrize("dim", [2, 4, 8])
def test_point_chasing_discrete_step_and_get_action_all_actions(dim):
    env = PointChasingDiscreteEnv(dim=dim)
    assert env.action_dim == 3 ** dim
    for action_idx in range(env.action_dim):
        env.reset()
        env.p0 = np.ones(dim)
        env.v0 = np.zeros(dim)
        env.p1 = np.zeros(dim)
        env.v1 = np.zeros(dim)
        env.step(action_idx)
        expected = np.array([((action_idx // (3 ** i)) % 3) - 1 for i in range(dim)], dtype=np.float64)
        l2 = max(float(np.sqrt(np.dot(expected, expected))), 1.0)
        assert np.allclose(env.v1, expected / l2, atol=1e-6)
