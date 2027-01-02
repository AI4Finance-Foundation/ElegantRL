"""CPU contracts for GRPO mathematics, policy updates and ElegantRL training."""

import math
from copy import deepcopy

import numpy as np
import pytest
import torch as th
from torch import nn

from elegantrl.agents import AgentDiscreteGRPO, AgentDiscretePPO, AgentGRPO, AgentPPO
from elegantrl.agents.AgentGRPO import compute_group_relative_advantages, compute_k3_kl
from elegantrl.train import (
    Config,
    train_agent_multiprocessing,
    train_agent_single_process,
)
from examples.demo_GRPO import train_grpo


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = th.get_num_threads()
    th.set_num_threads(1)
    yield
    th.set_num_threads(threads)


@pytest.fixture(autouse=True)
def isolated_rng_and_grad_mode():
    rng = np.random.get_state()
    with th.random.fork_rng(devices=[]), th.enable_grad():
        th.manual_seed(17)
        try:
            yield
        finally:
            np.random.set_state(rng)


def _config(cls=AgentGRPO, num_envs=1, **options):
    env_args = {
        "env_name": "Tiny", "state_dim": 3, "action_dim": 2, "max_step": 3,
        "num_envs": num_envs, "if_discrete": cls is AgentDiscreteGRPO,
    }
    args = Config(cls, _TinyEnv, env_args)
    args.gpu_id = -1
    args.net_dims = [16, 16]
    args.repeat_times = 1
    args.batch_size = 4
    args.num_threads = 1
    args.learning_rate = 0.003
    for name, value in options.items():
        setattr(args, name, value)
    return args


def _agent(cls=AgentGRPO, **options):
    args = _config(cls, **options)
    return cls(args.net_dims, args.state_dim, args.action_dim, gpu_id=-1, args=args)


def _one_step_episodes(rewards, **options):
    rewards = th.as_tensor(rewards).reshape(-1, 1)
    return compute_group_relative_advantages(rewards, th.zeros_like(rewards), th.ones_like(rewards), **options)


@pytest.mark.parametrize("count", [1, 4, 5, 6, 8])
@pytest.mark.parametrize("std_normalize", [False, True])
def test_analytical_groups_and_partial_final_group(count, std_normalize):
    rewards = th.tensor([1., 3., 5., 7., 20., 30., 40., 50.], dtype=th.float64)[:count]
    adv, valid, stats = _one_step_episodes(rewards, group_size=4, std_normalize=std_normalize)
    assert adv.dtype == rewards.dtype and adv.device == rewards.device
    assert valid.all() and valid.dtype == th.bool
    assert stats["num_groups"] == math.ceil(count / 4)
    for group, expected_mean, expected_std in zip(adv[:, 0].split(4), [4, 35], [math.sqrt(5), math.sqrt(125)]):
        assert group.mean().item() == pytest.approx(0, abs=1e-15)
        if len(group) == 1:
            assert group.item() == 0
            continue
        if len(group) == 2:
            expected_mean, expected_std = 25, 5
        values = rewards[:4] if expected_mean == 4 else rewards[4:]
        expected = values - expected_mean
        if std_normalize:
            expected /= expected_std + 1e-8
        th.testing.assert_close(group, expected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("value", [0.3, 1 / 3, -100.7])
def test_constant_groups_exact_zero(mode, value):
    adv, valid, _ = _one_step_episodes(th.full((13,), value), group_size=7, advantage_mode=mode)
    assert valid.all() and th.equal(adv, th.zeros_like(adv))
    near_equal = th.tensor([0., 1e-12], dtype=th.float64)
    assert not _one_step_episodes(near_equal, advantage_mode=mode)[0].count_nonzero()


@pytest.mark.parametrize("gamma", [0., 0.5, 1.])
@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("normalize", [True, False])
def test_discounted_multi_step_scores(gamma, mode, normalize):
    rewards = th.tensor([[1.], [2.], [4.], [8.], [6.]], dtype=th.float64)
    undones = th.tensor([[1], [0], [1], [1], [0]])
    adv, valid, _ = compute_group_relative_advantages(
        rewards, undones, th.ones_like(undones), gamma=gamma, advantage_mode=mode,
        std_normalize=normalize, adv_eps=0.125,
    )
    a, b = 1 + gamma * 2, 4 + gamma * 8 + gamma**2 * 6
    scores = [a, b] if mode == "episode" else [a, 2, b, 8 + gamma * 6, 6]
    expected = th.tensor(scores, dtype=th.float64)
    expected -= expected.mean()
    if normalize:
        expected /= expected.std(unbiased=False) + 0.125
    if mode == "episode":
        expected = expected[[0, 0, 1, 1, 1]]
    assert valid.all()
    th.testing.assert_close(adv[:, 0], expected)


@pytest.mark.parametrize("dtype", [th.bool, th.float32, th.int64])
def test_completion_order_time_limits_and_input_integrity(dtype):
    # Completed returns in (end, env) order are 6, 9, 7, 14. The last two tie on end time.
    rewards = th.arange(1., 11.).reshape(5, 2)
    undones = th.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=dtype)
    unmasks = th.tensor([[1, 1], [1, 1], [0, 1], [1, 0], [1, 1]], dtype=dtype)
    inputs = rewards, undones, unmasks
    before = [x.clone() for x in inputs]
    adv, valid, stats = compute_group_relative_advantages(*inputs, group_size=2, gamma=1., std_normalize=False)
    for original, current in zip(before, inputs):
        assert th.equal(original, current)
    expected = th.tensor([[1.5, -1.5], [1.5, -1.5], [1.5, 3.5], [-3.5, 3.5], [0., 0.]])
    assert th.equal(adv, expected)
    assert th.equal(valid, expected != 0)
    assert stats == {
        "num_trajectories": 4, "num_completed_trajectories": 4, "num_incomplete_trajectories": 2,
        "num_groups": 2, "valid_steps": 8, "total_steps": 10, "used_incomplete_fallback": False,
    }


def test_terminal_and_truncation_together_count_once():
    rewards = th.tensor([[1], [2], [6]])
    undones = th.tensor([[True], [False], [False]])
    unmasks = th.tensor([[True], [False], [True]])
    adv, valid, stats = compute_group_relative_advantages(
        rewards, undones, unmasks, gamma=1., group_size=2, std_normalize=False,
    )
    assert valid.all() and stats["num_completed_trajectories"] == stats["num_trajectories"] == 2
    assert stats["num_groups"] == 1
    th.testing.assert_close(adv[:, 0], th.tensor([-1.5, -1.5, 1.5]))


@pytest.mark.parametrize("dtype", [th.float16, th.bfloat16])
@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("normalize", [True, False])
def test_low_precision_rewards(dtype, mode, normalize):
    rewards = th.tensor([[60000., -60000.], [60000., -60000.], [1., 2.]], dtype=dtype)
    mask = th.ones_like(rewards, dtype=th.bool)
    mask[-1] = False
    options = {"gamma": 1., "advantage_mode": mode, "std_normalize": normalize}
    adv, valid, _ = compute_group_relative_advantages(rewards, mask, mask, **options)
    expected = compute_group_relative_advantages(rewards.double(), mask, mask, **options)[0]
    assert valid.all() and th.isfinite(adv).all()
    th.testing.assert_close(adv, expected.float(), rtol=0., atol=0.)


def test_unnormalized_bfloat16_returns_can_exceed_float32_range():
    value = th.finfo(th.bfloat16).max
    rewards = th.tensor([[value, -value], [value, -value]], dtype=th.bfloat16)
    mask = th.tensor([[True, True], [False, False]])
    adv, _, _ = compute_group_relative_advantages(rewards, mask, mask, gamma=1., std_normalize=False)
    th.testing.assert_close(adv, rewards.double() * 2)


@pytest.mark.parametrize("mode", ["episode", "rtg"])
def test_truncation_and_uneven_tails(mode):
    # Two complete time limits, one unfinished tail and a column that never ends.
    rewards = th.tensor([[1., 2., 100.], [1., 2., 100.], [999., 2., 100.]])
    undones = th.ones_like(rewards)
    unmasks = th.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 1]])
    options = {"gamma": 1., "std_normalize": False, "advantage_mode": mode}
    adv, valid, stats = compute_group_relative_advantages(rewards, undones, unmasks, **options)
    assert stats["num_completed_trajectories"] == 2
    assert stats["num_incomplete_trajectories"] == 2
    assert stats["valid_steps"] == 5
    assert valid.tolist() == [[True, True, False], [True, True, False], [False, True, False]]
    assert not adv[~valid].count_nonzero()
    expected = [-2., 2., -2., 2., 2.] if mode == "episode" else [-1., 3., -2., 1., -1.]
    th.testing.assert_close(adv[valid], th.tensor(expected))

    adv, valid, stats = compute_group_relative_advantages(
        rewards, undones, unmasks, include_incomplete_episodes=True, adv_clip=0.25, **options,
    )
    assert valid.all() and stats["num_trajectories"] == 4 and not stats["used_incomplete_fallback"]
    assert adv.min() == -0.25 and adv.max() == 0.25 and adv[2, 0] == 0.25


@pytest.mark.parametrize("include", [False, True])
def test_no_episode_ends_falls_back_to_all_columns(include):
    rewards = th.tensor([[1., 5.], [2., 4.]])
    mask = th.ones_like(rewards)
    adv, valid, stats = compute_group_relative_advantages(
        rewards, mask, mask, gamma=1., std_normalize=False, include_incomplete_episodes=include,
    )
    assert valid.all() and stats["used_incomplete_fallback"]
    assert stats["num_completed_trajectories"] == 0 and stats["num_trajectories"] == 2
    assert adv.tolist() == [[-3., 3.], [-3., 3.]]


def test_single_trajectory_groups_normalize_steps_only_in_rtg_mode():
    rewards = th.tensor([[1.], [3.], [6.], [4.], [2.]])
    undones = th.tensor([[1], [0], [1], [1], [0]])
    inputs = rewards, undones, th.ones_like(undones)
    options = {"group_size": 1, "gamma": 1., "std_normalize": False}
    episode, valid, _ = compute_group_relative_advantages(*inputs, **options)
    assert valid.all() and not episode.count_nonzero()
    rtg, valid, stats = compute_group_relative_advantages(*inputs, advantage_mode="rtg", **options)
    assert valid.all() and stats["num_groups"] == 2
    # Each group centers its own returns: [4, 3] and [12, 6, 2].
    th.testing.assert_close(rtg[:, 0], th.tensor([0.5, -0.5, 16 / 3, -2 / 3, -14 / 3]))


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_empty_rollout(shape):
    agent = _agent()
    empty = th.empty(shape)
    adv, valid, stats = agent.get_advantages(empty, empty, empty)
    assert adv.shape == valid.shape == shape and valid.dtype == th.bool
    assert stats["valid_steps"] == stats["num_groups"] == 0
    assert stats["used_incomplete_fallback"] is False
    assert agent.update_net((empty,) * 6) == (0., 0., 0.)
    assert agent.last_update_stats["num_updates"] == agent.last_update_stats["update_step"] == 0


def test_k3_formula_near_zero_and_gradient():
    delta = th.tensor([-3., -1e-5, 0., 1e-5, 2.], dtype=th.float64)
    new = th.zeros_like(delta, requires_grad=True)
    kl = compute_k3_kl(delta, new)
    expected = th.tensor([math.expm1(x) - x for x in delta.tolist()], dtype=th.float64)
    th.testing.assert_close(kl, expected, rtol=1e-9, atol=0.)
    assert kl[2].item() == 0.
    kl.sum().backward()
    th.testing.assert_close(new.grad, 1 - delta.exp())
    assert th.equal(new.grad.sign(), -delta.sign())
    th.testing.assert_close(compute_k3_kl(delta.float(), new.float()), expected.float(), rtol=1e-6, atol=0.)


@pytest.mark.parametrize("dtype", [th.float16, th.bfloat16, th.float32, th.float64])
def test_k3_nonnegative_and_overflow_safe(dtype):
    delta = th.cat((th.linspace(-100, 100, 1001), th.tensor([-1e4, 1e4]))).to(dtype)
    kl = compute_k3_kl(delta, th.zeros_like(delta))
    assert (kl >= 0).all() and th.isfinite(kl).all()
    assert kl[-1].item() == pytest.approx(math.expm1(20) - 20)
    assert kl[-2].item() == pytest.approx(math.expm1(-20) + 20)
    assert th.isfinite(compute_k3_kl(delta, th.zeros_like(delta), 1e4)).all()


@pytest.mark.parametrize("clamp", [True, False, 0., -1., math.nan, math.inf])
def test_invalid_k3_clamp(clamp):
    with pytest.raises(ValueError, match="clamp_val"):
        compute_k3_kl(th.zeros(1), th.zeros(1), clamp)


def test_asymmetric_surrogate_gradient_and_clip_fraction(monkeypatch):
    agent = _agent(ratio_clip_low=0.2, ratio_clip_high=0.3, lambda_entropy=0.)
    ratios = th.tensor([1.4, 0.6, 1.25, 0.9, 1.4, 0.6], dtype=th.float64)
    new = ratios.log().requires_grad_()
    old = th.zeros_like(new, requires_grad=True)
    adv = th.tensor([2., -2., 2., -2., -2., 2.])
    monkeypatch.setattr(agent.act, "get_logprob_entropy", lambda s, a: (new, th.zeros_like(new)))
    monkeypatch.setattr(agent, "optimizer_backward", lambda opt, loss: loss.backward())
    kl, surrogate, entropy, approx, fraction = agent.update_objectives(None, None, old, adv)
    assert kl == entropy == 0. and old.grad is None
    assert fraction == pytest.approx(2 / 6)
    assert surrogate == pytest.approx((2.6 - 1.6 + 2.5 - 1.8 - 2.8 + 1.2) / 6)
    assert approx == pytest.approx((ratios - 1 - ratios.log()).mean().item())
    assert new.grad[:2].tolist() == [0., 0.]
    th.testing.assert_close(new.grad[2:], -adv[2:] * ratios[2:] / 6)


def test_large_log_ratio_clamp_keeps_loss_and_gradient_finite(monkeypatch):
    agent = _agent(kl_log_ratio_clamp=1000.)
    new = th.zeros(2, requires_grad=True)
    monkeypatch.setattr(agent.act, "get_logprob_entropy", lambda s, a: (new, th.zeros_like(new)))
    monkeypatch.setattr(agent, "optimizer_backward", lambda opt, loss: loss.backward())
    metrics = agent.update_objectives(None, None, th.full((2,), -200.), th.tensor([-1., 1.]))
    assert all(math.isfinite(metric) for metric in metrics)
    assert th.isfinite(new.grad).all()


def test_entropy_bonus_increases_gaussian_entropy():
    agent = _agent(lambda_entropy=0.5)
    states = th.zeros(4, 3)
    actions, old = agent.explore_action(states)
    agent.update_objectives(states, actions, old, th.zeros(4))
    assert (agent.act.action_std_log.grad < 0).all()
    assert (agent.act.action_std_log > 0).all()


def test_reference_penalty_gradient_and_detached_reference(monkeypatch):
    agent = _agent(kl_beta=0.4, lambda_entropy=0.)
    new = th.tensor([0., -1.], requires_grad=True)
    ref = th.tensor([-1., 0.], requires_grad=True)
    monkeypatch.setattr(agent.act, "get_logprob_entropy", lambda s, a: (new, th.zeros_like(new)))
    monkeypatch.setattr(agent, "optimizer_backward", lambda opt, loss: loss.backward())
    kl, *_ = agent.update_objectives(None, None, new.detach(), th.zeros(2), ref)
    assert kl == pytest.approx(compute_k3_kl(ref, new).mean().item())
    th.testing.assert_close(new.grad, 0.4 * (1 - (ref - new).exp()) / 2)
    assert ref.grad is None


class _TinyEnv:
    """Three-step time limits with action-dependent rewards and vector auto-reset."""

    def __init__(self, num_envs=1, tensor_obs=False):
        self.num_envs = num_envs
        self.tensor_obs = tensor_obs
        self.t = 0

    def _obs(self):
        if self.num_envs > 1:
            return th.arange(self.num_envs * 3, dtype=th.float32).view(self.num_envs, 3) + self.t
        obs = np.arange(3, dtype=np.float32) + self.t
        return th.from_numpy(obs) if self.tensor_obs else obs

    def reset(self):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        if self.num_envs == 1:
            reward = float(np.asarray(action).sum()) + self.t
            return self._obs(), reward, False, self.t == 3, {}
        reward = action.view(self.num_envs, -1).sum(1).float() + self.t
        truncated = th.full((self.num_envs,), self.t == 3, dtype=th.bool)
        self.t %= 3
        return self._obs(), reward, th.zeros_like(truncated), truncated, {}


def _rollout(agent, steps=7, tensor_obs=False):
    env = _TinyEnv(agent.num_envs, tensor_obs)
    agent.last_state = env.reset()[0]
    return agent.explore_env(env, horizon_len=steps)


@pytest.mark.parametrize("num_envs", [1, 3])
def test_rollout_requires_initial_state(num_envs):
    agent = _agent(num_envs=num_envs)
    with pytest.raises(ValueError, match=r"agent\.last_state must be initialized before calling explore_env"):
        agent.explore_env(_TinyEnv(num_envs), horizon_len=1)


def test_single_discrete_action_is_python_int():
    class StrictEnv(_TinyEnv):
        def step(self, action):
            assert type(action) is int
            obs, reward, terminal, truncate, info = super().step(action)
            return obs, np.float32(reward), np.bool_(terminal), np.bool_(truncate), info

    agent = _agent(AgentDiscreteGRPO)
    env = StrictEnv()
    agent.last_state = env.reset()[0]
    _, actions, _, rewards, undones, unmasks = agent.explore_env(env, horizon_len=4)
    assert undones.all() and unmasks[:, 0].tolist() == [True, True, False, True]
    th.testing.assert_close(rewards[:, 0], actions[:, 0] + th.tensor([1., 2., 3., 1.]))


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
def test_vector_env_device_and_column_outputs(cls):
    class ColumnEnv(_TinyEnv):
        device = th.device("cpu")

        def step(self, action):
            assert action.device == self.device
            obs, reward, terminal, truncate, info = super().step(action)
            return obs.double().numpy(), reward[:, None].numpy(), terminal[:, None], truncate[:, None].numpy(), info

    args = _config(cls, num_envs=3)
    agent = cls([16], 3, 2, gpu_id=0 if th.cuda.is_available() else -1, args=args)
    env = ColumnEnv(3)
    agent.last_state = env.reset()[0]
    buffer = agent.explore_env(env, horizon_len=4)
    states, actions, _, rewards, undones, unmasks = buffer
    assert all(x.device == agent.device for x in (*buffer, agent.last_state))
    assert states.dtype == rewards.dtype == agent.last_state.dtype == th.float32
    assert agent.last_state.shape == (3, 3)
    assert undones.all() and (~unmasks).nonzero().tolist() == [[2, 0], [2, 1], [2, 2]]
    expected = actions.float() if agent.if_discrete else actions.tanh().sum(-1)
    th.testing.assert_close(rewards, expected + rewards.new_tensor([[1], [2], [3], [1]]))
    # CPU worker buffers and masks may be consumed by a GPU learner.
    cpu_buffer = [x.cpu() for x in buffer]
    assert agent.get_advantages(rewards, *cpu_buffer[-2:])[1].device == agent.device
    assert all(math.isfinite(x) for x in agent.update_net(cpu_buffer))


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
@pytest.mark.parametrize("num_envs,tensor_obs", [(1, False), (1, True), (3, True)])
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_rollout_contract_and_grad_mode(cls, num_envs, tensor_obs, grad_enabled):
    agent = _agent(cls, num_envs=num_envs, repeat_times=1.6, batch_size=5, kl_beta=0.1)
    with th.set_grad_enabled(grad_enabled):
        buffer = _rollout(agent, tensor_obs=tensor_obs)
        assert th.is_grad_enabled() == grad_enabled
        states, actions, logprobs, rewards, undones, unmasks = buffer
        assert states.shape == (7, num_envs, 3)
        assert agent.last_state.shape == (num_envs, 3)
        assert actions.shape == ((7, num_envs) if agent.if_discrete else (7, num_envs, 2))
        assert actions.dtype == (th.int32 if agent.if_discrete else th.float32)
        assert logprobs.shape == rewards.shape == undones.shape == unmasks.shape == (7, num_envs)
        assert logprobs.dtype == rewards.dtype == states.dtype == th.float32
        assert undones.dtype == unmasks.dtype == th.bool
        assert undones.all() and (~unmasks).sum() == 2 * num_envs
        assert all(not x.requires_grad and x.grad_fn is None for x in buffer)
        expected = agent.act.get_logprob_entropy(states.flatten(0, 1), actions.flatten(0, 1))[0]
        th.testing.assert_close(logprobs.flatten(), expected)
        before = [x.clone() for x in buffer]
        result = agent.update_net(buffer)
        assert all(th.equal(a, b) for a, b in zip(before, buffer))
        assert th.is_grad_enabled() == grad_enabled
    assert len(result) == 3 and all(type(x) is float and math.isfinite(x) for x in result)
    stats = agent.last_update_stats
    assert stats["valid_steps"] == 6 * num_envs
    assert stats["num_updates"] == 2 * math.ceil(6 * num_envs / 5)
    assert stats["mean_ref_kl"] == result[0]
    assert stats["mean_approx_kl"] >= 0 and 0 <= stats["mean_clip_fraction"] <= 1


def test_worker_buffers_concatenate_and_visit_valid_steps_once_per_epoch(monkeypatch):
    agent = _agent(repeat_times=2)
    buffer = [th.cat(pair, dim=1) for pair in zip(_rollout(agent), _rollout(agent))]
    buffer[0][:, :, 0] = th.arange(14).view(7, 2)
    seen = []

    def capture(states, *args):
        seen.extend(states[:, 0].tolist())
        return (0.,) * 5

    monkeypatch.setattr(agent, "update_objectives", capture)
    agent.update_net(buffer)
    assert len(seen) == 24
    assert sorted(seen[:12]) == sorted(seen[12:]) == list(range(12))


def test_short_minibatch_weight_and_normalization(monkeypatch):
    agent = _agent(batch_size=5, state_value_tau=1.)
    buffer = _rollout(agent)
    buffer[0][-1] = 1000.  # Incomplete tail must not influence normalization.
    states = buffer[0][:6, 0]

    def measure(s, *args):
        assert not agent.act.state_avg.count_nonzero()
        return (0., float(len(s)), 0., 0., 0.)

    monkeypatch.setattr(agent, "update_objectives", measure)
    assert agent.update_net(buffer)[1] == pytest.approx((5 * 5 + 1) / 6)
    th.testing.assert_close(agent.act.state_avg, states.mean(0))
    th.testing.assert_close(agent.act.state_std, states.std(0))


def test_update_exception_restores_grad_mode(monkeypatch):
    agent = _agent()

    def fail(*args):
        assert th.is_grad_enabled()
        raise RuntimeError("minibatch failure")

    monkeypatch.setattr(agent, "update_objectives", fail)
    with th.no_grad():
        with pytest.raises(RuntimeError, match="minibatch failure"):
            agent.update_net(_rollout(agent))
        assert not th.is_grad_enabled()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_update_rejects_silent_broadcasting(index):
    agent = _agent()
    buffer = list(_rollout(agent))
    buffer[index] = buffer[index].unsqueeze(-1)
    with pytest.raises(ValueError, match="expected"):
        agent.update_net(buffer)


def test_nonfinite_logprob_does_not_corrupt_adam():
    agent = _agent()
    buffer = _rollout(agent)
    buffer[2].fill_(math.nan)
    with pytest.raises(ValueError, match="nonfinite"):
        agent.update_net(buffer)
    assert not agent.act_optimizer.state


def _mixed_actor(agent):
    actor = deepcopy(agent.act)
    actor.net = nn.Sequential(nn.BatchNorm1d(3), nn.Dropout(0.5), nn.Linear(3, 2))
    actor.train()
    actor.net[-1].eval()
    return actor


def _snapshot(actor):
    return [sub.training for sub in actor.modules()], [x.clone() for x in actor.buffers()]


def _assert_unchanged(actor, snapshot):
    modes, buffers = snapshot
    assert modes == [sub.training for sub in actor.modules()]
    assert len(buffers) == 3
    for before, after in zip(buffers, actor.buffers()):
        assert th.equal(before, after)


@pytest.mark.parametrize("num_envs", [1, 3])
def test_mixed_modes_rollout_and_reference_logprobs(num_envs, monkeypatch):
    agent = _agent(num_envs=num_envs, kl_beta=0.1)
    agent.act = _mixed_actor(agent)
    expected = deepcopy(agent.act).eval()
    snapshot = _snapshot(agent.act)
    state = th.randn(num_envs, 3, requires_grad=True)
    actions, lp = agent.explore_action(state)
    assert not actions.requires_grad and not lp.requires_grad
    th.testing.assert_close(lp, expected.get_logprob_entropy(state, actions)[0])
    _assert_unchanged(agent.act, snapshot)
    buffer = _rollout(agent, steps=6)
    states, actions, logprobs = (x.flatten(0, 1) for x in buffer[:3])
    th.testing.assert_close(logprobs, expected.get_logprob_entropy(states, actions)[0])
    _assert_unchanged(agent.act, snapshot)

    agent.ref_act = deepcopy(agent.act).requires_grad_(False)
    ref_snapshot = _snapshot(agent.ref_act)

    def check_reference(s, a, old, adv, ref):
        assert not ref.requires_grad
        th.testing.assert_close(ref, expected.get_logprob_entropy(s, a)[0])
        return (0.,) * 5

    monkeypatch.setattr(agent, "update_objectives", check_reference)
    agent.update_net(buffer)
    _assert_unchanged(agent.ref_act, ref_snapshot)


@pytest.mark.parametrize("path", ["action", "single", "vector", "reference"])
def test_mixed_modes_restored_on_exception(path, monkeypatch):
    agent = _agent(num_envs=2 if path == "vector" else 1, kl_beta=0.1)
    actor = _mixed_actor(agent)
    snapshot = _snapshot(actor)

    def fail(*args):
        assert not th.is_grad_enabled()
        assert not any(sub.training for sub in actor.modules())
        raise RuntimeError("forward failure")

    monkeypatch.setattr(actor.net[-1], "forward", fail)
    with pytest.raises(RuntimeError, match="forward failure"):
        if path == "reference":
            agent.ref_act = actor
            agent.update_net(_rollout(agent))
        else:
            agent.act = actor
            if path == "action":
                agent.explore_action(th.randn(2, 3))
            else:
                _rollout(agent)
    _assert_unchanged(actor, snapshot)


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
@pytest.mark.parametrize("default_config", [False, True])
def test_default_constructor(cls, default_config):
    args = Config() if default_config else None
    agent = cls([16], 3, 2, gpu_id=-1, args=args)
    assert agent.if_discrete is (cls is AgentDiscreteGRPO)
    assert agent.if_off_policy is False
    assert _rollout(agent)[1].shape == ((7, 1) if agent.if_discrete else (7, 1, 2))


@pytest.mark.parametrize("cls,ppo_cls", [(AgentGRPO, AgentPPO), (AgentDiscreteGRPO, AgentDiscretePPO)])
@pytest.mark.parametrize("beta", [0., 0.1])
def test_actor_only_architecture_and_on_policy_defaults(cls, ppo_cls, beta):
    args = Config(agent_class=cls)
    assert args.if_off_policy is False and args.buffer_size is None
    assert args.batch_size == 128 and args.horizon_len == 2048 and args.repeat_times == 8
    agent = _agent(cls, kl_beta=beta)
    ppo = ppo_cls([16, 16], 3, 2, gpu_id=-1, args=_config(cls))
    assert agent.if_off_policy is False and agent.act_target is agent.act
    assert agent.cri is agent.cri_target is agent.cri_optimizer is None
    assert agent.save_attr_names == {"act", "act_target", "act_optimizer", "ref_act"}
    assert type(agent.act) is type(ppo.act)
    assert (agent.ref_act is None) == (beta == 0)

    def count(net):
        return sum(p.numel() for p in net.parameters() if p.requires_grad) if net is not None else 0

    trainable = count(agent.act) + count(agent.ref_act) + count(agent.cri)
    assert trainable == count(ppo.act)
    assert 0.5 <= trainable / (count(ppo.act) + count(ppo.cri)) < 0.52


def test_critic_free_returns_and_normalization():
    agent = _agent(kl_beta=0.1, state_value_tau=0.25, gamma=0.5)
    agent.act_target = deepcopy(agent.act)
    ref = deepcopy(agent.ref_act.state_dict())
    states = th.arange(24.).reshape(4, 2, 3)
    agent.update_avg_std_for_normalization(states)
    for net in (agent.act, agent.act_target):
        th.testing.assert_close(net.state_avg, states.flatten(0, 1).mean(0) * 0.25)
        th.testing.assert_close(net.state_std, states.flatten(0, 1).std(0) * 0.25 + 0.75)
    agent.act_target = None
    agent.update_avg_std_for_normalization(states[0, :1])
    assert th.isfinite(agent.act.state_avg).all() and th.isfinite(agent.act.state_std).all()
    th.testing.assert_close(agent.ref_act.state_dict(), ref)
    returns = agent.get_cumulative_rewards(th.tensor([[1., 2.], [4., 6.], [8., 10.]]),
                                           th.tensor([[1, 0], [0, 1], [1, 1]]))
    assert returns.tolist() == [[3., 2.], [4., 11.], [8., 10.]]


def test_reference_snapshot_refresh_and_manual_sync():
    agent = _agent(kl_beta=0.2, ref_update_interval=2, batch_size=128)
    ref = agent.ref_act
    before = deepcopy(ref.state_dict())
    assert agent.update_net(_rollout(agent))[0] == 0.
    th.testing.assert_close(ref.state_dict(), before)
    assert agent.update_net(_rollout(agent))[0] > 0.
    assert agent.last_update_stats["update_step"] == 2
    assert agent.ref_act is ref
    th.testing.assert_close(ref.state_dict(), agent.act.state_dict())
    assert agent.update_net(_rollout(agent))[0] == 0.
    agent.sync_ref_policy()
    assert not ref.training and all(not p.requires_grad and p.grad is None for p in ref.parameters())
    assert agent.update_net(_rollout(agent))[0] == 0.
    agent.ref_act = None
    assert agent.update_net(_rollout(agent))[0] == 0.


def test_reference_chunks_preserve_order_and_batchnorm_state():
    agent = _agent(kl_beta=0.1)
    agent.ref_act = _mixed_actor(agent).requires_grad_(False)
    snapshot = _snapshot(agent.ref_act)
    states = th.randn(2049, 3, requires_grad=True)
    actions = th.randn(2049, 2)
    expected = deepcopy(agent.ref_act).eval().get_logprob_entropy(states, actions)[0]
    batches = []
    agent.ref_act.net.register_forward_pre_hook(lambda module, inputs: batches.append(len(inputs[0])))
    actual = agent._reference_logprobs(states, actions)
    assert batches == [1024, 1024, 1] and not actual.requires_grad
    th.testing.assert_close(actual, expected)
    _assert_unchanged(agent.ref_act, snapshot)


def test_target_kl_breaks_both_loops():
    agent = _agent(target_kl=1e-9, repeat_times=5, batch_size=2)
    buffer = _rollout(agent)
    buffer[2].add_(0.1)
    agent.update_net(buffer)
    stats = agent.last_update_stats
    assert stats["early_stopped"] and stats["num_updates"] == stats["update_step"] == 0
    assert not agent.act_optimizer.state  # Already above target before the first step.
    assert stats["mean_approx_kl"] > agent.target_kl


def test_empty_checkpoint_directory_preserves_agent(tmp_path):
    agent = _agent(kl_beta=0.1)
    agent.update_net(_rollout(agent))
    actor, optimizer, ref = agent.act, agent.act_optimizer, agent.ref_act
    agent.save_or_load_agent(str(tmp_path), if_save=False)
    assert agent.act is agent.act_target is actor
    assert agent.act_optimizer is optimizer and agent.ref_act is ref


def test_resume_preserves_reference_refresh_schedule(tmp_path):
    agent = _agent(kl_beta=0.1, ref_update_interval=2)
    agent.update_net(_rollout(agent))
    agent.save_or_load_agent(str(tmp_path), if_save=True)
    resumed = _agent(kl_beta=0.1, ref_update_interval=2)
    resumed.save_or_load_agent(str(tmp_path), if_save=False)
    resumed.update_net(_rollout(resumed))
    assert resumed.last_update_stats["update_step"] == 2
    th.testing.assert_close(resumed.ref_act.state_dict(), resumed.act.state_dict())


@pytest.mark.parametrize("capturable", [False, True])
def test_checkpoint_adam_device_placement(tmp_path, capturable):
    agent = _agent()
    agent.update_net(_rollout(agent))
    agent.act_optimizer.param_groups[0]["capturable"] = capturable
    agent.save_or_load_agent(str(tmp_path), if_save=True)
    loaded = _agent()
    # The meta device exercises load_state_dict's device routing on CPU-only builds.
    loaded.device = th.device("cuda:0" if th.cuda.is_available() else "meta")
    loaded.save_or_load_agent(str(tmp_path), if_save=False)
    assert loaded.act_optimizer.state
    for state in loaded.act_optimizer.state.values():
        assert state["step"].ndim == 0
        assert state["step"].device == (loaded.device if capturable else th.device("cpu"))
        assert state["exp_avg"].device == state["exp_avg_sq"].device == loaded.device
    if loaded.device.type == "cuda":
        loaded.update_net(_rollout(loaded))


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
@pytest.mark.parametrize("beta", [0., 0.1])
def test_checkpoint_roundtrip_and_resumed_update(tmp_path, cls, beta):
    agent = _agent(cls, kl_beta=beta, state_value_tau=0.25)
    agent.update_avg_std_for_normalization(th.randn(4, 3))
    agent.update_net(_rollout(agent))
    cwd = tmp_path / "run"
    agent.save_or_load_agent(str(cwd), if_save=True)
    assert {p.stem for p in cwd.glob("*.pth")} == (
        {"act", "act_target", "act_optimizer"} | ({"ref_act"} if beta else set())
    )
    loaded = _agent(cls, kl_beta=beta)
    loaded.save_or_load_agent(str(cwd), if_save=False)
    assert loaded.act_target is loaded.act
    th.testing.assert_close(loaded.act.state_dict(), agent.act.state_dict())
    th.testing.assert_close(loaded.act_optimizer.state_dict(), agent.act_optimizer.state_dict())
    assert all(a is b for a, b in zip(loaded.act.parameters(), loaded.act_optimizer.param_groups[0]["params"]))
    if beta:
        th.testing.assert_close(loaded.ref_act.state_dict(), agent.ref_act.state_dict())
        assert not loaded.ref_act.training and all(not p.requires_grad for p in loaded.ref_act.parameters())
    else:
        assert loaded.ref_act is None
    loaded.update_net(_rollout(loaded))
    assert any(not th.equal(a, b) for a, b in zip(agent.act.parameters(), loaded.act.parameters()))


def test_actor_only_checkpoint_rebinds_adam_and_initializes_reference(tmp_path):
    original = _agent()
    th.save(original.act, tmp_path / "act.pth")
    agent = _agent(kl_beta=0.1)
    agent.save_or_load_agent(str(tmp_path), if_save=False)
    assert agent.act_optimizer.param_groups[0]["params"][0] is next(agent.act.parameters())
    th.testing.assert_close(agent.ref_act.state_dict(), original.act.state_dict())


@pytest.mark.parametrize("name,value", [
    ("group_size", 0), ("group_size", True), ("group_size", 1.5),
    ("adv_eps", 0.), ("adv_eps", math.nan), ("adv_eps", None), ("adv_clip", -1.), ("adv_clip", math.inf),
    ("gamma", -0.1), ("gamma", 1.1), ("gamma", math.nan), ("advantage_mode", "gae"),
])
def test_invalid_advantage_args(name, value):
    with pytest.raises(ValueError, match=name):
        _agent(**{name: value})
    with pytest.raises(ValueError, match=name):
        _one_step_episodes([1., 2.], **{name: value})


@pytest.mark.parametrize("name,value", [
    ("kl_beta", -1.), ("kl_beta", math.inf), ("kl_log_ratio_clamp", 0.), ("kl_log_ratio_clamp", math.nan),
    ("ratio_clip", 1.), ("ratio_clip", -0.2), ("ratio_clip_low", 1.), ("ratio_clip_low", math.nan),
    ("ratio_clip_high", None), ("target_kl", "bad"),
    ("ratio_clip_high", 0.), ("ratio_clip_high", math.inf), ("lambda_entropy", -0.1), ("lambda_entropy", math.inf),
    ("ref_update_interval", 0), ("ref_update_interval", True), ("ref_update_interval", 2.5),
    ("target_kl", 0.), ("target_kl", math.nan), ("batch_size", 0), ("repeat_times", 0.), ("repeat_times", math.inf),
])
def test_invalid_agent_args(name, value):
    with pytest.raises(ValueError, match=name):
        _agent(**{name: value})


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("name", [
    "group_size", "gamma", "adv_eps", "adv_clip", "ratio_clip", "ratio_clip_low", "ratio_clip_high",
    "kl_beta", "kl_log_ratio_clamp", "lambda_entropy", "target_kl", "ref_update_interval", "batch_size",
    "repeat_times", "num_envs", "reward_scale", "state_value_tau", "learning_rate", "clip_grad_norm",
])
def test_boolean_numeric_arguments(name, value):
    with pytest.raises(ValueError, match=name):
        _agent(**{name: value})
    if name in {"group_size", "gamma", "adv_eps", "adv_clip"}:
        with pytest.raises(ValueError, match=name):
            _one_step_episodes([1., 2.], **{name: value})


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_demo_rejects_invalid_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        train_grpo("cartpole", gpu_id=-1, steps=steps)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_nonfinite_rewards(value):
    with pytest.raises(ValueError, match="finite"):
        _one_step_episodes([1., value])


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("bad", [th.ones(2), th.ones(2, 3), th.ones(2, 1, 1), [1, 1]])
def test_invalid_rollout_inputs(index, bad):
    inputs = [th.ones(2, 1)] * 3
    inputs[index] = bad
    with pytest.raises(ValueError):
        compute_group_relative_advantages(*inputs)


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
@pytest.mark.parametrize("num_envs", [1, 2])
def test_train_agent_single_process_and_evaluator(tmp_path, cls, num_envs):
    args = _config(cls, num_envs=num_envs, cwd=str(tmp_path), if_remove=False, horizon_len=7,
                   eval_per_step=1, eval_times=2, break_step=7, kl_beta=0.1, if_over_write=True)
    train_agent_single_process(args)
    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.shape == (2, 8) and np.isfinite(recorder).all()
    assert recorder[:, 0].tolist() == [7., 14.]
    assert (recorder[:, 4] >= 0).all() and (recorder[:, 6] > 0).all()
    for filename in ("LearningCurve.jpg", "actor.pt", "act.pth", "act_target.pth", "act_optimizer.pth", "ref_act.pth"):
        assert (tmp_path / filename).stat().st_size > 0
    assert not list(tmp_path.glob("cri*.pth"))


def test_multiprocessing_worker_learner_and_evaluator(tmp_path):
    args = _config(AgentDiscreteGRPO, cwd=str(tmp_path), if_remove=False, horizon_len=7,
                   eval_per_step=1, eval_times=2, num_workers=2, break_step=13, kl_beta=0.1)
    train_agent_multiprocessing(args)
    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.shape == (1, 7) and np.isfinite(recorder).all()
    assert recorder[0, 0] == 14 and recorder[0, 6] > 0
    for filename in ("LearningCurve.jpg", "act.pth", "act_optimizer.pth", "ref_act.pth"):
        assert (tmp_path / filename).stat().st_size > 0


@pytest.mark.parametrize("cls", [AgentGRPO, AgentDiscreteGRPO])
def test_seeded_training_reproducible(cls):
    def run():
        th.manual_seed(42)
        agent = _agent(cls, num_envs=3, kl_beta=0.01, repeat_times=2)
        metrics = agent.update_net(_rollout(agent))
        return agent.act.state_dict(), metrics, agent.last_update_stats

    first, second = run(), run()
    th.testing.assert_close(first[0], second[0], rtol=0., atol=0.)
    assert first[1:] == second[1:]
