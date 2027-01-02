import warnings
import numpy as np
import pytest
import torch as th
from torch import nn

from elegantrl.agents.AgentBase import ActorBase, AgentBase, CriticBase, build_mlp
from elegantrl.train import Config


@pytest.fixture(autouse=True)
def _restore_default_grad_mode():
    prev = th.is_grad_enabled()
    th.set_grad_enabled(True)
    try:
        yield
    finally:
        th.set_grad_enabled(prev)


class _DummySingleEnv:
    def __init__(self, state_dim: int = 4):
        self.state_dim = state_dim
        self.num_envs = 1
        self._step = 0

    def reset(self):
        self._step = 0
        return np.ones(self.state_dim, dtype=np.float32) * 0.25, {}

    def step(self, action):
        self._step += 1
        terminal = self._step >= 4
        truncate = self._step == 3
        return np.full(self.state_dim, float(self._step) * 0.1, dtype=np.float32), 1.5, terminal, truncate, {}


class _DummyVecEnv:
    def __init__(self, num_envs: int = 3, state_dim: int = 4):
        self.num_envs = num_envs
        self.state_dim = state_dim
        self._step = 0

    def step(self, action):
        self._step += 1
        terminal = th.full((self.num_envs,), self._step >= 4, dtype=th.bool)
        truncate = th.full((self.num_envs,), self._step == 3, dtype=th.bool)
        state = th.full((self.num_envs, self.state_dim), float(self._step) * 0.1, dtype=th.float32)
        reward = th.ones((self.num_envs,), dtype=th.float32)
        return state, reward, terminal, truncate, {}


class _DummyActor(ActorBase):
    def __init__(self, net_dims, state_dim, action_dim):
        super().__init__(state_dim, action_dim)
        self.net = build_mlp([state_dim, *net_dims, action_dim])

    def get_action(self, state, action_std):
        out = self.net(state).tanh()
        noise = th.randn_like(out) * action_std
        return (out + noise).clamp(-1.0, 1.0)


class _DummyCritic(CriticBase):
    def __init__(self, net_dims, state_dim, action_dim):
        super().__init__(state_dim, action_dim)
        self.net = build_mlp([state_dim + action_dim, *net_dims, 1])


class _DummyAgent(AgentBase):
    def __init__(self, net_dims, state_dim, action_dim, num_envs=1, if_discrete=False):
        args = Config()
        args.num_envs = num_envs
        args.if_discrete = if_discrete
        args.if_off_policy = True
        args.batch_size = 4
        args.repeat_times = 1.0
        super().__init__(net_dims, state_dim, action_dim, gpu_id=-1, args=args)
        self.act = _DummyActor(net_dims, state_dim, action_dim)
        self.cri = _DummyCritic(net_dims, state_dim, action_dim)
        self.act_target = _DummyActor(net_dims, state_dim, action_dim)
        self.cri_target = _DummyCritic(net_dims, state_dim, action_dim)
        self.act_target.load_state_dict(self.act.state_dict())
        self.cri_target.load_state_dict(self.cri.state_dict())
        self.act_optimizer = th.optim.Adam(self.act.parameters(), lr=self.learning_rate)
        self.cri_optimizer = th.optim.Adam(self.cri.parameters(), lr=self.learning_rate)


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


def test_rollout_and_cum_rewards_use_no_grad():
    agent_vec = _DummyAgent([32, 32], state_dim=4, action_dim=2, num_envs=3, if_discrete=False)
    state = th.randn(3, 4)
    agent_vec.last_state = state

    saved_ea = _count_saved_tensor_bytes(lambda: agent_vec.explore_action(state))
    assert saved_ea == 0
    action = agent_vec.explore_action(state)
    assert not action.requires_grad and action.grad_fn is None
    assert th.is_grad_enabled()

    saved_vec = _count_saved_tensor_bytes(lambda: agent_vec._explore_vec_env(_DummyVecEnv(3, 4), horizon_len=8))
    assert saved_vec == 0
    outputs = agent_vec._explore_vec_env(_DummyVecEnv(3, 4), horizon_len=8)
    for t in outputs:
        assert not t.requires_grad and t.grad_fn is None
        assert t.device == agent_vec.device
    assert th.is_grad_enabled()

    agent_one = _DummyAgent([16, 16], state_dim=4, action_dim=2, num_envs=1, if_discrete=False)
    agent_one.last_state = th.randn(1, 4)
    saved_one = _count_saved_tensor_bytes(lambda: agent_one._explore_one_env(_DummySingleEnv(4), horizon_len=6))
    assert saved_one == 0
    s, a, r, u, m = agent_one._explore_one_env(_DummySingleEnv(4), horizon_len=6)
    assert s.shape == (6, 1, 4)
    assert a.shape == (6, 1, 2)
    assert r.shape == (6, 1)
    assert u.shape == (6, 1)
    assert m.shape == (6, 1)
    for t in (s, a, r, u, m):
        assert not t.requires_grad and t.grad_fn is None
    assert th.is_grad_enabled()

    rewards = th.randn(6, 3, 1)
    undones = th.ones(6, 3, 1)
    saved_cum = _count_saved_tensor_bytes(lambda: agent_vec.get_cumulative_rewards(rewards, undones))
    assert saved_cum == 0
    cum_r = agent_vec.get_cumulative_rewards(rewards, undones)
    assert not cum_r.requires_grad and cum_r.grad_fn is None
    assert cum_r.shape == (6, 3, 1)
    assert th.is_grad_enabled()


def test_update_net_preserves_grad_mode_on_normal_and_error():
    agent = _DummyAgent([16], state_dim=4, action_dim=2)
    dummy_buf = type("_Buf", (), {"cur_size": 8})()

    def _ok_update(buffer, update_t):
        return 0.5, 0.25

    agent.update_objectives = _ok_update

    th.set_grad_enabled(True)
    agent.update_net(dummy_buf)
    assert th.is_grad_enabled()

    th.set_grad_enabled(False)
    try:
        agent.update_net(dummy_buf)
        assert not th.is_grad_enabled()
    finally:
        th.set_grad_enabled(True)

    def _err_update(buffer, update_t):
        raise ValueError("simulated failure")

    agent.update_objectives = _err_update
    with pytest.raises(ValueError, match="simulated failure"):
        agent.update_net(dummy_buf)
    assert th.is_grad_enabled()


def test_optimizer_backward_amp_reuses_grad_scaler_without_warnings():
    agent = _DummyAgent([16], state_dim=4, action_dim=2)
    assert agent._amp_grad_scaler is None

    created = []

    class _TrackingGradScaler:
        def __init__(self, device="cuda", enabled=True):
            self.device = device
            self.enabled = enabled
            self.calls = 0
            created.append(self)

        def scale(self, outputs):
            self.calls += 1
            return outputs

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

    orig_scaler = th.amp.GradScaler
    th.amp.GradScaler = _TrackingGradScaler
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                loss_c = (agent.cri(th.randn(4, 4), th.randn(4, 2)) ** 2).mean()
                agent.optimizer_backward_amp(agent.cri_optimizer, loss_c)
                loss_a = (agent.act(th.randn(4, 4)) ** 2).mean()
                agent.optimizer_backward_amp(agent.act_optimizer, loss_a)
        assert len(caught) == 0
    finally:
        th.amp.GradScaler = orig_scaler

    assert len(created) == 1
    assert agent._amp_grad_scaler is created[0]
    assert created[0].calls == 6


@pytest.mark.parametrize("tau", [0.0, 5e-3, 0.25, 1.0])
def test_soft_update_uses_foreach_lerp_and_matches_reference(monkeypatch, tau):
    th.manual_seed(10)
    target = _DummyActor([64, 64], state_dim=8, action_dim=4)
    current = _DummyActor([64, 64], state_dim=8, action_dim=4)
    expected = [cur.data * tau + tar.data * (1.0 - tau) for tar, cur in zip(target.parameters(), current.parameters())]

    calls = []
    orig_foreach = th._foreach_lerp_

    def _spy_foreach(tensors1, tensors2, weight):
        calls.append(len(tensors1))
        return orig_foreach(tensors1, tensors2, weight)

    monkeypatch.setattr(th, "_foreach_lerp_", _spy_foreach)
    AgentBase.soft_update(target, current, tau)

    assert calls == [len(list(target.parameters()))]
    for tar, exp in zip(target.parameters(), expected):
        assert th.allclose(tar.data, exp, atol=1e-6, rtol=1e-5)


def test_soft_update_edge_cases_self_empty_mixed_dtypes_and_mismatched_len():
    # Self-update fast no-op
    net = _DummyActor([16], state_dim=4, action_dim=2)
    before = [p.data.clone() for p in net.parameters()]
    AgentBase.soft_update(net, net, 0.5)
    for p, b in zip(net.parameters(), before):
        assert th.equal(p.data, b)

    # Empty parameter module
    AgentBase.soft_update(nn.Identity(), nn.Identity(), 0.1)

    # Mixed dtypes including float32, float64, and non-float int64 parameter
    class _MixedNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.w32 = nn.Parameter(th.tensor([1.0, 2.0], dtype=th.float32))
            self.w64 = nn.Parameter(th.tensor([3.0, 4.0], dtype=th.float64))
            self.wint = nn.Parameter(th.tensor([10, 20], dtype=th.int64), requires_grad=False)

    t_mix = _MixedNet()
    c_mix = _MixedNet()
    with th.no_grad():
        c_mix.w32.fill_(5.0)
        c_mix.w64.fill_(9.0)
        c_mix.wint.fill_(30)
    AgentBase.soft_update(t_mix, c_mix, 0.5)
    assert th.allclose(t_mix.w32.data, th.tensor([3.0, 3.5], dtype=th.float32))
    assert th.allclose(t_mix.w64.data, th.tensor([6.0, 6.5], dtype=th.float64))
    assert th.equal(t_mix.wint.data, th.tensor([20, 25], dtype=th.int64))

    # Mismatched parameter counts match zip() behavior
    class _TwoParam(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.a = nn.Parameter(th.full((4,), v))
            self.b = nn.Parameter(th.full((4,), v))

    class _OneParam(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.a = nn.Parameter(th.full((4,), v))

    t2 = _TwoParam(1.0)
    c1 = _OneParam(5.0)
    AgentBase.soft_update(t2, c1, 0.25)
    assert th.allclose(t2.a.data, th.full((4,), 2.0))
    assert th.allclose(t2.b.data, th.full((4,), 1.0))
