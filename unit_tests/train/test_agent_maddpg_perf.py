import math
from unittest.mock import patch

import numpy as np
import pytest
import torch as th

from elegantrl.agents.MAgentMADDPG import AgentMADDPG
from elegantrl.train import Config, ReplayBuffer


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


def _make_maddpg(n_agents=3, net_dim=32, state_dim=4, action_dim=2, lr=1e-3, gamma=0.95):
    th.manual_seed(42)
    agent = AgentMADDPG()
    agent.init(
        net_dim=net_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=lr,
        gamma=gamma,
        n_agents=n_agents,
        if_use_per=False,
        env_num=1,
        agent_id=-1,
    )
    return agent


def test_maddpg_init_builds_decentralized_actors_and_centralized_critics():
    agent = _make_maddpg(n_agents=3, net_dim=[64, 32], state_dim=5, action_dim=2, lr=5e-4, gamma=0.98)
    assert agent.n_agents == 3
    assert agent.n_states == 5
    assert agent.n_actions == 2
    assert agent.gamma == 0.98
    assert agent.device == th.device("cpu")

    for sub in agent.agents:
        # Decentralized actor: state_dim -> state_dim, out -> action_dim
        act_linears = [m for m in sub.act.modules() if isinstance(m, th.nn.Linear)]
        assert act_linears[0].in_features == 5
        assert act_linears[-1].out_features == 2
        # Centralized critic: joint_state + joint_action -> 1
        cri_linears = [m for m in sub.cri.modules() if isinstance(m, th.nn.Linear)]
        assert cri_linears[0].in_features == 3 * (5 + 2)
        assert cri_linears[-1].out_features == 1
        # Configured learning rate honored
        assert math.isclose(sub.act_optimizer.param_groups[0]["lr"], 5e-4)
        assert math.isclose(sub.cri_optimizer.param_groups[0]["lr"], 5e-4)

    with pytest.raises(ValueError):
        AgentMADDPG().init(32, 4, 2, n_agents=0)


def test_maddpg_select_actions_and_explore_use_no_grad_and_handle_bool_done():
    agent = _make_maddpg(n_agents=3, net_dim=32, state_dim=4, action_dim=2)
    states = th.randn(3, 6, 4)

    assert _count_saved_tensor_bytes(lambda: agent.select_actions(states)) == 0
    assert th.is_grad_enabled()
    actions = agent.select_actions(states)
    assert len(actions) == 3
    for a in actions:
        assert a.shape == (6, 2)
        assert not a.requires_grad and a.grad_fn is None
        assert float(a.min()) >= -1.0 and float(a.max()) <= 1.0

    class _DummyMAEnv:
        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            return np.zeros((3, 4), dtype=np.float32), {}

        def step(self, acts):
            next_s = np.ones((3, 4), dtype=np.float32)
            reward = [1.0, 2.0, 3.0]
            # np.bool_(True) fails `done[i] is True` in baseline code
            done = [np.bool_(True), np.bool_(True), np.bool_(True)]
            truncate = [False, False, False]
            return next_s, reward, done, truncate, {}

    env = _DummyMAEnv()
    assert _count_saved_tensor_bytes(lambda: agent._explore_one_env(env, target_step=5)) == 0
    traj = agent._explore_one_env(env, target_step=5)
    assert len(traj) == 5
    assert env.reset_calls >= 6  # initial auto-reset + 5 episode resets triggered by np.bool_(True)


def test_maddpg_update_agent_masks_terminal_dones_in_bellman_target():
    # Zero rewards and zero weights -> critic bias controls Q; terminal done=True must yield target=0,
    # whereas done=False yields target=gamma * Q_target.
    agent = _make_maddpg(n_agents=2, net_dim=16, state_dim=4, action_dim=2, lr=0.0, gamma=0.9)
    for sub in agent.agents:
        for p in sub.cri_target.parameters():
            p.data.zero_()
        # Set critic target final bias to +2.0 so Q_target(s', a') == 2.0 everywhere
        cri_linears = [m for m in sub.cri_target.modules() if isinstance(m, th.nn.Linear)]
        cri_linears[-1].bias.data.fill_(2.0)
        for p in sub.cri.parameters():
            p.data.zero_()
        cri_cur_linears = [m for m in sub.cri.modules() if isinstance(m, th.nn.Linear)]
        cri_cur_linears[-1].bias.data.fill_(0.0)

    obs = th.zeros(4, 2, 4)
    next_obs = th.zeros(4, 2, 4)
    acts = th.zeros(4, 2, 2)
    rewards = th.zeros(4, 2)
    dones = th.tensor([[True, False], [True, False], [True, False], [True, False]])

    captured = {}
    orig_criterion = agent.agents[0].criterion

    def _spy_criterion(pred, target):
        captured["target"] = target.detach().clone()
        return orig_criterion(pred, target)

    with patch.object(agent.agents[0], "criterion", side_effect=_spy_criterion):
        agent.update_agent(rewards, dones, acts, obs, next_obs, index=0)

    # Agent 0 has done=True on all 4 samples -> Bellman target MUST be 0.0, NOT 0.9 * 2.0 = 1.8!
    assert th.allclose(captured["target"], th.zeros(4), atol=1e-6)

    with patch.object(agent.agents[1], "criterion", side_effect=_spy_criterion):
        agent.update_agent(rewards, dones, acts, obs, next_obs, index=1)

    # Agent 1 has done=False on all 4 samples -> Bellman target MUST be 0.9 * 2.0 = 1.8!
    assert th.allclose(captured["target"], th.full((4,), 1.8), atol=1e-6)


def test_maddpg_update_net_supports_replay_buffer_and_repeat_times_and_preserves_cri_requires_grad():
    agent = _make_maddpg(n_agents=3, net_dim=32, state_dim=4, action_dim=2, lr=1e-3)
    buf = ReplayBuffer(
        max_size=64,
        state_dim=3 * 4,
        action_dim=3 * 2,
        gpu_id=-1,
        num_seqs=1,
        if_use_per=False,
        if_discrete=False,
        args=Config(),
    )
    buf.update(
        (
            th.randn(32, 1, 12),
            th.randn(32, 1, 6).tanh(),
            th.randn(32, 1),
            th.ones(32, 1),
            th.ones(32, 1),
        )
    )

    # Also check repeat_times == 0 is a clean no-op
    w_before = [p.detach().clone() for p in agent.agents[0].cri.parameters()]
    agent.update_net(buf, batch_size=8, repeat_times=0, soft_update_tau=0.1)
    for p0, p1 in zip(w_before, agent.agents[0].cri.parameters()):
        assert th.equal(p0, p1)

    # Spy on target actor forward calls: O(n_agents) per update, NOT O(n_agents^2)
    call_counts = [0, 0, 0]
    orig_fwds = []
    for i, sub in enumerate(agent.agents):
        orig_fwds.append(sub.act_target.forward)

        def _make_spy(idx, fn):
            def _spy(*a, **kw):
                call_counts[idx] += 1
                return fn(*a, **kw)

            return _spy

        sub.act_target.forward = _make_spy(i, orig_fwds[i])

    agent.update_net(buf, batch_size=8, repeat_times=2.0, soft_update_tau=0.05)
    # 2 update iterations * 1 call per agent = 2 (vs 2 * 3 * 3 = 18 if O(N^2))
    assert call_counts == [2, 2, 2]

    # All critic parameters must have requires_grad restored to True and grad is None/clean
    for sub in agent.agents:
        for p in sub.cri.parameters():
            assert p.requires_grad is True
        # Actor and critic weights must have updated
        assert any(
            not th.equal(p0, p1)
            for p0, p1 in zip(w_before, agent.agents[0].cri.parameters())
        )


def test_maddpg_save_or_load_agent_creates_dirs_and_loads_under_pytorch_26(tmp_path):
    agent1 = _make_maddpg(n_agents=2, net_dim=16, state_dim=4, action_dim=2)
    save_dir = str(tmp_path / "maddpg_ckpt")
    agent1.save_or_load_agent(save_dir, if_save=True)
    for idx in (0, 1):
        assert (tmp_path / "maddpg_ckpt" / str(idx) / "act.pth").is_file()
        assert (tmp_path / "maddpg_ckpt" / str(idx) / "cri.pth").is_file()

    th.manual_seed(999)
    agent2 = AgentMADDPG()
    agent2.init(net_dim=16, state_dim=4, action_dim=2, n_agents=2, agent_id=-1)
    agent2.save_or_load_agent(save_dir, if_save=False)

    for idx in (0, 1):
        for p1, p2 in zip(agent1.agents[idx].act.parameters(), agent2.agents[idx].act.parameters()):
            assert th.allclose(p1, p2)
        for p1, p2 in zip(agent1.agents[idx].cri.parameters(), agent2.agents[idx].cri.parameters()):
            assert th.allclose(p1, p2)
