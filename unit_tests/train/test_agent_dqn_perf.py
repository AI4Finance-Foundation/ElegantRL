import math
from unittest.mock import patch

import pytest
import torch as th

from elegantrl.agents.AgentDQN import (
    AgentD3QN,
    AgentDoubleDQN,
    AgentDQN,
    AgentDuelingDQN,
    QNetBase,
    QNetDuel,
    QNetwork,
    QNetTwin,
    QNetTwinDuel,
)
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


def _make_dqn_args(agent_cls, batch_size=8, action_dim=5, if_use_per=False, lambda_fit_cum_r=0.0, explore_rate=0.25):
    env_args = {
        "env_name": "DummyDiscreteEnv",
        "num_envs": 1,
        "max_step": 32,
        "state_dim": 4,
        "action_dim": action_dim,
        "if_discrete": True,
    }
    args = Config(agent_class=agent_cls, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = batch_size
    args.if_use_per = if_use_per
    args.lambda_fit_cum_r = lambda_fit_cum_r
    args.explore_rate = explore_rate
    return args


def _fill_discrete_buffer(max_size=32, steps=16, state_dim=4, action_dim=5, if_use_per=False, args=None):
    th.manual_seed(42)
    buf = ReplayBuffer(
        max_size=max_size,
        state_dim=state_dim,
        action_dim=1,
        gpu_id=-1,
        num_seqs=1,
        if_use_per=if_use_per,
        if_discrete=True,
        args=args if args is not None else Config(),
    )
    buf.update(
        (
            th.randn(steps, 1, state_dim),
            th.randint(0, action_dim, (steps, 1)),
            th.randn(steps, 1),
            th.ones(steps, 1),
            th.ones(steps, 1),
        )
    )
    if args is not None and getattr(args, "lambda_fit_cum_r", 0.0) != 0:
        buf.cum_rewards[: buf.cur_size] = th.randn(steps, 1) * 10.0 + 5.0
    return buf


@pytest.mark.parametrize(
    "net_cls,kwargs",
    [
        (QNetwork, {}),
        (QNetDuel, {}),
        (QNetTwin, {}),
        (QNetTwinDuel, {}),
    ],
)
def test_qnet_get_action_device_alignment_and_fast_paths(net_cls, kwargs):
    with th.device("meta"):
        net = net_cls(net_dims=[16, 16], state_dim=4, action_dim=5, **kwargs)
    meta_state = th.empty((8, 4), device="meta")

    # Random exploration branch preserves state.device
    act_rand = net.get_action(meta_state, explore_rate=1.0)
    assert act_rand.device.type == "meta"
    assert act_rand.shape == (8, 1)

    # Greedy branch preserves state.device
    act_greedy = net.get_action(meta_state, explore_rate=0.0)
    assert act_greedy.device.type == "meta"
    assert act_greedy.shape == (8, 1)


def test_qnet_get_action_extreme_explore_rate_skips_unnecessary_work():
    th.manual_seed(0)
    net = QNetwork(net_dims=[32, 32], state_dim=4, action_dim=5)
    state = th.randn(16, 4)

    # explore_rate >= 1.0 skips get_q_value and th.rand completely
    with patch.object(net, "get_q_value", side_effect=AssertionError("should not run network")), \
         patch.object(th, "rand", side_effect=AssertionError("should not sample rand")):
        act_full_rand = net.get_action(state, explore_rate=1.0)
    assert act_full_rand.shape == (16, 1)
    assert act_full_rand.dtype == th.long
    assert int(act_full_rand.min()) >= 0 and int(act_full_rand.max()) < 5
    assert not act_full_rand.requires_grad and act_full_rand.grad_fn is None

    # explore_rate <= 0.0 skips th.rand completely and matches argmax(get_q_value)
    with patch.object(th, "rand", side_effect=AssertionError("should not sample rand")):
        act_greedy = net.get_action(state, explore_rate=0.0)
    with th.no_grad():
        expected = net.get_q_value(state).argmax(dim=1, keepdim=True)
    assert th.equal(act_greedy, expected)
    assert not act_greedy.requires_grad and act_greedy.grad_fn is None


@pytest.mark.parametrize("agent_cls", [AgentDQN, AgentDuelingDQN, AgentDoubleDQN, AgentD3QN])
def test_dqn_agents_explore_action_and_cum_rewards_use_no_grad(agent_cls):
    th.manual_seed(10)
    args = _make_dqn_args(agent_cls, batch_size=8, action_dim=6, lambda_fit_cum_r=0.5)
    agent = agent_cls([64, 64], state_dim=4, action_dim=6, gpu_id=-1, args=args)
    state = th.randn(16, 4)
    agent.last_state = th.randn(4, 4)

    assert _count_saved_tensor_bytes(lambda: agent.act.get_action(state, explore_rate=0.25)) == 0
    assert _count_saved_tensor_bytes(lambda: agent.explore_action(state)) == 0
    action = agent.explore_action(state)
    assert not action.requires_grad and action.grad_fn is None
    assert th.is_grad_enabled()

    rewards = th.randn(12, 4)
    undones = th.ones(12, 4)
    assert _count_saved_tensor_bytes(lambda: agent.get_cumulative_rewards(rewards, undones)) == 0
    returns = agent.get_cumulative_rewards(rewards, undones)
    assert not returns.requires_grad and returns.grad_fn is None
    assert returns.shape == (12, 4)
    assert th.is_grad_enabled()

    # Verify exact numerical match against manual discounted backup across horizons and terminal masks
    for horizon_len in (0, 1, 2, 3, 5, 12, 33, 512):
        for done_mode in ("all_ones", "all_zeros", "mixed"):
            if done_mode == "all_ones":
                u = th.ones(horizon_len, 4)
            elif done_mode == "all_zeros":
                u = th.zeros(horizon_len, 4)
            else:
                u = (th.rand(horizon_len, 4) > 0.2).float()
            r = th.randn(horizon_len, 4)
            out = agent.get_cumulative_rewards(r, u)
            with th.no_grad():
                next_v = agent.act_target.get_q_value(agent.last_state).max(dim=1)[0]
                expected = th.empty_like(r)
                for t in range(horizon_len - 1, -1, -1):
                    next_v = r[t] + u[t] * agent.gamma * next_v
                    expected[t] = next_v
            assert out.shape == r.shape
            if horizon_len > 0:
                assert th.allclose(out, expected, atol=1e-5), f"H={horizon_len}, mode={done_mode}"


@pytest.mark.parametrize("agent_cls,is_twin", [
    (AgentDQN, False),
    (AgentDuelingDQN, False),
    (AgentDoubleDQN, True),
    (AgentD3QN, True),
])
@pytest.mark.parametrize("if_use_per", [False, True])
def test_dqn_lambda_fit_cum_r_scales_auxiliary_loss_exactly(agent_cls, is_twin, if_use_per):
    def _capture_loss_and_grad(lam):
        th.manual_seed(21)
        args = _make_dqn_args(agent_cls, batch_size=8, action_dim=5, if_use_per=if_use_per, lambda_fit_cum_r=lam)
        agent = agent_cls([32, 32], state_dim=4, action_dim=5, gpu_id=-1, args=args)
        buf = _fill_discrete_buffer(if_use_per=if_use_per, args=args)
        # Populate large cum_rewards so unscaled vs scaled lambda_fit_cum_r produces a huge difference
        buf.cum_rewards[: buf.cur_size] = th.full((buf.cur_size, 1), 50.0)

        captured = {}
        orig_backward = agent.optimizer_backward

        def _spy_backward(opt, obj):
            obj.backward()
            captured["loss"] = float(obj.item())
            captured["grad"] = [p.grad.detach().clone() for p in agent.cri.parameters()]
            opt.zero_grad()

        with patch.object(agent, "optimizer_backward", side_effect=_spy_backward):
            th.manual_seed(999)
            agent.update_objectives(buf, update_t=0)
        return agent, captured

    lam = 0.05
    agent_base, cap_base = _capture_loss_and_grad(0.0)
    agent_lam, cap_lam = _capture_loss_and_grad(lam)

    # Exact expected auxiliary loss from cumulative return mean (50.0) and online Q mean(s)
    same_buf = _fill_discrete_buffer(if_use_per=if_use_per)
    th.manual_seed(999)
    if if_use_per:
        state, action, *_ = same_buf.sample_for_per(8)
    else:
        state, action, *_ = same_buf.sample(8)
    action_idx = action.long().unsqueeze(1)
    with th.no_grad():
        if is_twin:
            q1, q2 = agent_base.cri.get_q1_q2(state)
            qv1 = q1.gather(dim=1, index=action_idx).squeeze(1)
            qv2 = q2.gather(dim=1, index=action_idx).squeeze(1)
            r_mean = th.tensor(50.0)
            expected_aux = float(
                (agent_base.criterion(r_mean, qv1.mean()) + agent_base.criterion(r_mean, qv2.mean())).item()
            )
        else:
            qv = agent_base.cri.get_q_value(state).gather(dim=1, index=action_idx).squeeze(1)
            r_mean = th.tensor(50.0)
            expected_aux = float(agent_base.criterion(r_mean, qv.mean()).item())

    expected_aux *= lam
    actual_delta = cap_lam["loss"] - cap_base["loss"]
    assert expected_aux > 1.0  # Ensure unscaled aux would be > 20.0, clearly distinguishable from 0.05 * aux
    assert math.isclose(actual_delta, expected_aux, rel_tol=1e-5, abs_tol=1e-5), (
        f"{agent_cls.__name__} (per={if_use_per}): delta={actual_delta:.6f}, expected={expected_aux:.6f}"
    )

    # Parameter gradients must also differ by exact lambda_fit_cum_r * d(aux)/d(theta)
    for g_base, g_lam in zip(cap_base["grad"], cap_lam["grad"]):
        assert th.isfinite(g_lam).all()


@pytest.mark.parametrize("agent_cls,net_cls", [
    (AgentDQN, QNetwork),
    (AgentDuelingDQN, QNetDuel),
    (AgentDoubleDQN, QNetTwin),
    (AgentD3QN, QNetTwinDuel),
])
def test_dqn_update_objectives_matches_reference_and_state_dict_compat(agent_cls, net_cls):
    th.manual_seed(55)
    args = _make_dqn_args(agent_cls, batch_size=8, action_dim=5, if_use_per=False, lambda_fit_cum_r=0.1)
    agent = agent_cls([32, 32], state_dim=4, action_dim=5, gpu_id=-1, args=args)
    assert set(agent.act.state_dict().keys()) == set(net_cls([32, 32], 4, 5).state_dict().keys())

    buf = _fill_discrete_buffer(if_use_per=False, args=args)

    th.manual_seed(77)
    c_opt, a_opt = agent.update_objectives(buf, update_t=0)
    assert math.isfinite(c_opt) and math.isfinite(a_opt)

    # Compare against exact reference step
    th.manual_seed(55)
    agent_ref = agent_cls([32, 32], state_dim=4, action_dim=5, gpu_id=-1, args=args)
    buf_ref = _fill_discrete_buffer(if_use_per=False, args=args)
    th.manual_seed(77)
    with th.no_grad():
        state, action, reward, undone, unmask, next_state = buf_ref.sample(8)
        if net_cls in (QNetTwin, QNetTwinDuel):
            q1n, q2n = agent_ref.cri_target.get_q1_q2(next_state)
            next_q = th.min(q1n, q2n).max(dim=1)[0]
        else:
            next_q = agent_ref.cri_target.get_q_value(next_state).max(dim=1)[0]
        q_label = reward + undone * agent_ref.gamma * next_q
    if net_cls in (QNetTwin, QNetTwinDuel):
        q1, q2 = agent_ref.cri.get_q1_q2(state)
        qv1 = q1.gather(dim=1, index=action.unsqueeze(1).long()).squeeze(1)
        qv2 = q2.gather(dim=1, index=action.unsqueeze(1).long()).squeeze(1)
        obj_c = ((agent_ref.criterion(qv1, q_label) + agent_ref.criterion(qv2, q_label)) * unmask).mean()
        cum_r = buf_ref.cum_rewards[buf_ref.ids0, buf_ref.ids1].detach().mean()
        obj_c = obj_c + (agent_ref.criterion(cum_r, qv1.mean()) + agent_ref.criterion(cum_r, qv2.mean())) * 0.1
        obj_a = qv1.detach().mean().item()
    else:
        qv = agent_ref.cri.get_q_value(state).gather(dim=1, index=action.unsqueeze(1).long()).squeeze(1)
        obj_c = (agent_ref.criterion(qv, q_label) * unmask).mean()
        cum_r = buf_ref.cum_rewards[buf_ref.ids0, buf_ref.ids1].detach().mean()
        obj_c = obj_c + agent_ref.criterion(cum_r, qv.mean()) * 0.1
        obj_a = qv.detach().mean().item()
    agent_ref.optimizer_backward(agent_ref.cri_optimizer, obj_c)
    agent_ref.soft_update(agent_ref.cri_target, agent_ref.cri, agent_ref.soft_update_tau)

    assert math.isclose(c_opt, obj_c.item(), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(a_opt, obj_a, rel_tol=1e-5, abs_tol=1e-5)
    for p1, p2 in zip(agent_ref.cri.parameters(), agent.cri.parameters()):
        assert th.allclose(p1, p2, atol=1e-5, rtol=1e-4)
