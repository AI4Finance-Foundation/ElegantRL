import math
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch as th

from elegantrl.agents.AgentTD3 import Actor, AgentDDPG, AgentTD3, Critic, CriticTwin, OrnsteinUhlenbeckNoise
from elegantrl.train import Config, ReplayBuffer


@pytest.fixture(autouse=True)
def _restore_default_grad_mode():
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


def _make_td3_args(batch_size=8, num_ensembles=4, if_use_per=False, lambda_fit_cum_r=0.0, criterion=None):
    env_args = {
        "env_name": "DummyContinuousEnv",
        "num_envs": 1,
        "max_step": 32,
        "state_dim": 4,
        "action_dim": 3,
        "if_discrete": False,
    }
    args = Config(agent_class=AgentTD3, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = batch_size
    args.num_ensembles = num_ensembles
    args.if_use_per = if_use_per
    args.lambda_fit_cum_r = lambda_fit_cum_r
    if criterion is not None:
        args.criterion = criterion
    return args


def _fill_continuous_buffer(max_size=32, steps=16, state_dim=4, action_dim=3, if_use_per=False, args=None):
    th.manual_seed(123)
    buf = ReplayBuffer(
        max_size=max_size,
        state_dim=state_dim,
        action_dim=action_dim,
        gpu_id=-1,
        num_seqs=1,
        if_use_per=if_use_per,
        if_discrete=False,
        args=args if args is not None else Config(),
    )
    buf.update(
        (
            th.randn(steps, 1, state_dim),
            th.tanh(th.randn(steps, 1, action_dim)),
            th.randn(steps, 1),
            th.ones(steps, 1),
            th.ones(steps, 1),
        )
    )
    if args is not None and getattr(args, "lambda_fit_cum_r", 0.0) != 0:
        buf.cum_rewards[: buf.cur_size] = th.randn(steps, 1)
    return buf


def test_ou_noise_exact_mean_reverting_step_and_sign():
    # Exact step: x_{t+1} = (1 - theta * dt) * x_t + theta * mu * dt + sigma * sqrt(dt) * eps
    theta, sigma, dt = 0.2, 0.5, 0.05
    ou = OrnsteinUhlenbeckNoise(size=3, theta=theta, sigma=sigma, ou_noise=np.array([1.0, -2.0, 0.5]), dt=dt)
    captured = {}

    def _mock_normal(loc=0.0, scale=1.0, size=None):
        captured["loc"] = loc
        captured["scale"] = scale
        captured["size"] = size
        return np.full(size, 2.0)

    with patch.object(np.random, "normal", side_effect=_mock_normal):
        x1 = ou()
    assert captured["loc"] == 0.0
    assert math.isclose(captured["scale"], sigma * math.sqrt(dt), rel_tol=1e-12)
    assert captured["size"] == 3
    decayed = (1.0 - theta * dt) * np.array([1.0, -2.0, 0.5])
    expected = decayed + 2.0
    assert np.allclose(x1, expected, atol=1e-12)
    # Positive noise increases state rather than being subtracted
    assert np.all(ou.ou_noise > decayed)

    # Non-zero long-run mean mu
    ou_mu = OrnsteinUhlenbeckNoise(size=2, theta=0.5, sigma=0.0, ou_noise=0.0, dt=0.1, mu=2.0)
    xs = [ou_mu() for _ in range(40)]
    expected_last = 2.0 * (1.0 - (1.0 - 0.5 * 0.1) ** 40)
    assert np.allclose(xs[-1], np.full(2, expected_last), atol=1e-10)


def test_ou_noise_statistical_mean_reversion_and_shapes():
    np.random.seed(2027)
    theta, sigma, dt, mu = 0.5, 0.4, 0.05, 0.25
    ou = OrnsteinUhlenbeckNoise(size=(16, 4), theta=theta, sigma=sigma, ou_noise=np.full((16, 4), 5.0), dt=dt, mu=mu)
    traj = [ou() for _ in range(300)]
    assert all(x.shape == (16, 4) for x in traj)
    # Expected mean at step t is mu + (x0 - mu) * (1 - theta * dt)^t
    decay_10 = (1.0 - theta * dt) ** 10
    assert abs(float(np.mean(traj[10])) - (mu + (5.0 - mu) * decay_10)) < 0.25
    samples = np.stack(traj[150:], axis=0)
    emp_mean = float(np.mean(samples))
    theo_var = (sigma ** 2) / (2.0 * theta - (theta ** 2) * dt)
    emp_var = float(np.var(samples))
    assert abs(emp_mean - mu) < 0.05
    assert abs(emp_var - theo_var) / theo_var < 0.12

    # Tuple / int / scalar size and property setter synchronization
    ou_int = OrnsteinUhlenbeckNoise(size=3, theta=0.15, sigma=0.3, dt=1e-2)
    assert ou_int().shape == (3,)
    ou_int.theta = 0.3
    ou_int.sigma = 0.6
    ou_int.dt = 0.04
    ou_int.mu = -0.5
    assert math.isclose(ou_int._decay, 1.0 - 0.3 * 0.04)
    assert math.isclose(ou_int._noise_scale, 0.6 * math.sqrt(0.04))
    assert math.isclose(ou_int._drift, 0.3 * -0.5 * 0.04)

    ou_scalar = OrnsteinUhlenbeckNoise(size=())
    val = ou_scalar()
    assert isinstance(val, (float, np.floating))

    # Array-valued theta / mu should not fail boolean truthiness checks
    ou_arr = OrnsteinUhlenbeckNoise(size=2, theta=np.array([0.15, 0.25]), sigma=0.0, ou_noise=0.0, dt=0.1, mu=np.zeros(2))
    assert np.allclose(ou_arr(), np.zeros(2))
    ou_arr.mu = np.array([1.0, -2.0])
    assert np.allclose(ou_arr(), np.array([0.015, -0.05]), atol=1e-12)
    ou_arr.theta = np.zeros(2)
    assert np.allclose(ou_arr(), np.array([0.015, -0.05]), atol=1e-12)

    with pytest.raises(ValueError):
        OrnsteinUhlenbeckNoise(size=2, dt=-0.01)


def test_agent_ddpg_and_td3_explore_noise_std_resolution():
    env_args = {
        "env_name": "DummyContinuousEnv",
        "num_envs": 1,
        "max_step": 16,
        "state_dim": 4,
        "action_dim": 2,
        "if_discrete": False,
    }
    args = Config(agent_class=AgentDDPG, env_class=object, env_args=env_args)
    args.explore_noise_std = 0.25
    ddpg = AgentDDPG([16, 16], state_dim=4, action_dim=2, gpu_id=-1, args=args)
    assert ddpg.explore_noise_std == pytest.approx(0.25)

    # Explicit 0.0 is preserved
    args_zero = Config(agent_class=AgentDDPG, env_class=object, env_args=env_args)
    args_zero.explore_noise_std = 0.0
    ddpg_zero = AgentDDPG([16, 16], state_dim=4, action_dim=2, gpu_id=-1, args=args_zero)
    assert ddpg_zero.explore_noise_std == 0.0

    # Legacy explore_noise fallback when explore_noise_std is absent
    legacy_args = SimpleNamespace(
        if_discrete=False,
        if_off_policy=True,
        gamma=0.99,
        max_step=16,
        num_envs=1,
        batch_size=8,
        repeat_times=1.0,
        reward_scale=1.0,
        learning_rate=1e-4,
        clip_grad_norm=3.0,
        soft_update_tau=5e-3,
        state_value_tau=0.0,
        buffer_init_size=8,
        explore_noise=0.17,
    )
    ddpg_legacy = AgentDDPG([16, 16], state_dim=4, action_dim=2, gpu_id=-1, args=legacy_args)
    assert ddpg_legacy.explore_noise_std == pytest.approx(0.17)

    # explore_noise_std takes precedence when both are defined
    legacy_args.explore_noise_std = 0.31
    ddpg_both = AgentDDPG([16, 16], state_dim=4, action_dim=2, gpu_id=-1, args=legacy_args)
    assert ddpg_both.explore_noise_std == pytest.approx(0.31)


def test_actor_get_action_noise_clip_deterministic_and_no_grad():
    th.manual_seed(0)
    actor = Actor(net_dims=[64, 64], state_dim=4, action_dim=4)
    # Force large pre-tanh outputs inside (-1 + 0.1, 1 - 0.1) to test noise_clip strictly
    with th.no_grad():
        actor.net[-1].weight.mul_(5.0)
        actor.net[-1].bias.zero_()
    state = th.randn(128, 4)
    action_avg = actor(state)

    assert _count_saved_tensor_bytes(lambda: actor.get_action(state, action_std=0.5, noise_clip=0.1)) == 0
    clipped = actor.get_action(state, action_std=0.5, noise_clip=0.1)
    assert not clipped.requires_grad and clipped.grad_fn is None
    assert th.is_grad_enabled()
    assert float(clipped.min()) >= -1.0 and float(clipped.max()) <= 1.0

    interior = action_avg.abs() < 0.85
    assert int(interior.sum()) > 50
    diff = (clipped - action_avg).abs()
    assert float(diff[interior].max()) <= 0.1 + 1e-6

    # Deterministic fast path with action_std == 0.0 avoids RNG completely
    det_a = actor.get_action(state, action_std=0.0)
    det_b = actor.get_action(state, action_std=0.0)
    assert th.equal(det_a, det_b)
    assert th.allclose(det_a, action_avg)

    # Zero / negative noise_clip fast path also avoids RNG for tensor action_std
    clip0_a = actor.get_action(state, action_std=0.5, noise_clip=0.0)
    assert th.equal(clip0_a, action_avg)
    clip_neg_tensor = actor.get_action(state, action_std=th.tensor(0.1), noise_clip=-0.1)
    assert th.equal(clip_neg_tensor, action_avg)
    clip_zero_tensor = actor.get_action(state, action_std=th.tensor(0.1), noise_clip=0.0)
    assert th.equal(clip_zero_tensor, action_avg)

    # Non-CPU device consistency (meta device)
    with th.device("meta"):
        meta_actor = Actor(net_dims=[16], state_dim=4, action_dim=3)
    meta_out = meta_actor.get_action(th.empty(8, 4, device="meta"), action_std=0.1, noise_clip=0.2)
    assert meta_out.device.type == "meta" and meta_out.shape == (8, 3)


@pytest.mark.parametrize("if_use_per", [False, True])
@pytest.mark.parametrize("lambda_fit_cum_r", [0.0, 0.2])
@pytest.mark.parametrize("criterion_factory", [lambda: th.nn.MSELoss(reduction="none"), lambda: th.nn.SmoothL1Loss(reduction="none")])
def test_agent_td3_update_objectives_matches_reference_and_preserves_grad_flags(if_use_per, lambda_fit_cum_r, criterion_factory):
    def _run_reference(agent, buf, update_t, eps_tensor):
        with th.no_grad():
            if agent.if_use_per:
                (state, action, reward, undone, unmask, next_state, is_weight, is_index) = buf.sample_for_per(agent.batch_size)
            else:
                state, action, reward, undone, unmask, next_state = buf.sample(agent.batch_size)
                is_weight, is_index = None, None
            action_avg = agent.act.net(next_state).tanh()
            next_action = (action_avg + (eps_tensor * agent.policy_noise_std).clamp(-agent.policy_noise_clip, agent.policy_noise_clip)).clamp(-1.0, 1.0)
            next_q = agent.cri_target.get_q_values(next_state, next_action).min(dim=1)[0]
            q_label = reward + undone * agent.gamma * next_q

        q_values = agent.cri.get_q_values(state, action)
        q_labels = q_label.view((-1, 1)).repeat(1, q_values.shape[1])
        td_error = agent.criterion(q_values, q_labels).mean(dim=1) * unmask
        if agent.if_use_per:
            obj_critic = (td_error * is_weight).mean()
            buf.td_error_update_for_per(is_index.detach(), td_error.detach())
        else:
            obj_critic = td_error.mean()
        if agent.lambda_fit_cum_r != 0:
            cum_reward_mean = buf.cum_rewards[buf.ids0, buf.ids1].detach().mean().repeat(q_values.shape[1])
            obj_critic = obj_critic + agent.criterion(cum_reward_mean, q_values.mean(dim=0)).mean() * agent.lambda_fit_cum_r
        agent.optimizer_backward(agent.cri_optimizer, obj_critic)
        agent.soft_update(agent.cri_target, agent.cri, agent.soft_update_tau)

        if update_t % agent.update_freq == 0:
            action_pg = agent.act(state)
            obj_actor = agent.cri(state, action_pg).mean()
            agent.optimizer_backward(agent.act_optimizer, -obj_actor)
            agent.soft_update(agent.act_target, agent.act, agent.soft_update_tau)
            return obj_critic.item(), obj_actor.item()
        return obj_critic.item(), float("nan")

    args_ref = _make_td3_args(if_use_per=if_use_per, lambda_fit_cum_r=lambda_fit_cum_r, criterion=criterion_factory())
    args_opt = _make_td3_args(if_use_per=if_use_per, lambda_fit_cum_r=lambda_fit_cum_r, criterion=criterion_factory())

    th.manual_seed(77)
    agent_ref = AgentTD3([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args_ref)
    agent_opt = AgentTD3([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args_opt)
    agent_opt.act.load_state_dict(agent_ref.act.state_dict())
    agent_opt.act_target.load_state_dict(agent_ref.act_target.state_dict())
    agent_opt.cri.load_state_dict(agent_ref.cri.state_dict())
    agent_opt.cri_target.load_state_dict(agent_ref.cri_target.state_dict())

    buf_ref = _fill_continuous_buffer(if_use_per=if_use_per, args=args_ref)
    buf_opt = _fill_continuous_buffer(if_use_per=if_use_per, args=args_opt)
    if lambda_fit_cum_r != 0:
        buf_opt.cum_rewards[: buf_opt.cur_size].copy_(buf_ref.cum_rewards[: buf_ref.cur_size])

    for update_t in (0, 1):
        eps = th.randn(args_opt.batch_size, 3)

        th.manual_seed(900 + update_t)
        with warnings.catch_warnings(record=True) as w_ref:
            warnings.simplefilter("always")
            c_ref, a_ref = _run_reference(agent_ref, buf_ref, update_t, eps)

        th.manual_seed(900 + update_t)
        with warnings.catch_warnings(record=True) as w_opt:
            warnings.simplefilter("always")
            with patch.object(th.Tensor, "normal_", lambda self, mean=0.0, std=1.0: self.copy_(eps)):
                c_opt, a_opt = agent_opt.update_objectives(buf_opt, update_t)

        assert len(w_ref) == 0 and len(w_opt) == 0
        assert math.isclose(c_opt, c_ref, rel_tol=1e-5, abs_tol=1e-5)
        if update_t % agent_opt.update_freq == 0:
            assert math.isfinite(a_opt) and math.isclose(a_opt, a_ref, rel_tol=1e-5, abs_tol=1e-5)
        else:
            assert math.isnan(a_opt) and math.isnan(a_ref)

        assert all(p.requires_grad for p in agent_opt.cri.parameters())
        for p_ref, p_opt in zip(agent_ref.cri.parameters(), agent_opt.cri.parameters()):
            assert th.allclose(p_ref, p_opt, atol=1e-5, rtol=1e-4)
        for p_ref, p_opt in zip(agent_ref.act.parameters(), agent_opt.act.parameters()):
            assert th.allclose(p_ref, p_opt, atol=1e-5, rtol=1e-4)


def test_agent_td3_restores_critic_requires_grad_on_actor_error_and_state_dict_compat():
    args = _make_td3_args()
    agent = AgentTD3([16], state_dim=4, action_dim=3, gpu_id=-1, args=args)
    buf = _fill_continuous_buffer(args=args)

    assert set(agent.act.state_dict().keys()) == set(Actor([16], 4, 3).state_dict().keys())
    assert set(agent.cri.state_dict().keys()) == set(CriticTwin([16], 4, 3, num_ensembles=4).state_dict().keys())
    assert set(Critic([16], 4, 3).state_dict().keys()) == set(Critic([16], 4, 3).state_dict().keys())

    # Freeze one critic parameter and make actor step raise; ensure requires_grad flags restore cleanly
    first_param = next(agent.cri.parameters())
    first_param.requires_grad_(False)
    orig_backward = agent.optimizer_backward

    def _fail_on_act(opt, objective):
        if opt is agent.act_optimizer:
            raise RuntimeError("boom")
        return orig_backward(opt, objective)

    with patch.object(agent, "optimizer_backward", side_effect=_fail_on_act):
        with pytest.raises(RuntimeError, match="boom"):
            agent.update_objectives(buf, update_t=0)

    cri_reqs = [p.requires_grad for p in agent.cri.parameters()]
    assert cri_reqs[0] is False
    assert all(cri_reqs[1:])
