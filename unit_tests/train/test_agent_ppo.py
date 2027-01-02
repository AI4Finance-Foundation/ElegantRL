import math
import numpy as np
import pytest
import torch as th

from elegantrl.agents.AgentPPO import (
    AgentA2C,
    AgentDiscreteA2C,
    AgentDiscretePPO,
    AgentPPO,
    ActorDiscretePPO,
    ActorPPO,
)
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
    def __init__(self, state_dim: int = 4, if_discrete: bool = False):
        self.state_dim = state_dim
        self.if_discrete = if_discrete
        self.num_envs = 1
        self._step = 0

    def reset(self):
        self._step = 0
        return np.ones(self.state_dim, dtype=np.float32) * 0.5, {}

    def step(self, action):
        self._step += 1
        terminal = self._step >= 4
        truncate = self._step == 3
        state = np.full(self.state_dim, float(self._step) * 0.1, dtype=np.float32)
        return state, 1.0, terminal, truncate, {}


class _DummyVecEnv:
    def __init__(self, num_envs: int = 2, state_dim: int = 4):
        self.num_envs = num_envs
        self.state_dim = state_dim
        self._step = 0

    def reset(self):
        self._step = 0
        return th.ones((self.num_envs, self.state_dim), dtype=th.float32) * 0.5, {}

    def step(self, action):
        self._step += 1
        terminal = th.full((self.num_envs,), self._step >= 4, dtype=th.bool)
        truncate = th.full((self.num_envs,), self._step == 3, dtype=th.bool)
        state = th.full((self.num_envs, self.state_dim), float(self._step) * 0.1, dtype=th.float32)
        reward = th.ones((self.num_envs,), dtype=th.float32)
        return state, reward, terminal, truncate, {}


def _make_config(num_envs: int = 1, if_discrete: bool = False, state_value_tau: float = 0.0, repeat_times: float = 1.0):
    args = Config()
    args.num_envs = num_envs
    args.if_discrete = if_discrete
    args.if_off_policy = False
    args.state_value_tau = state_value_tau
    args.batch_size = 4
    args.repeat_times = repeat_times
    return args


@pytest.mark.parametrize(
    "agent_cls,if_discrete",
    [
        (AgentPPO, False),
        (AgentA2C, False),
        (AgentDiscretePPO, True),
        (AgentDiscreteA2C, True),
    ],
)
def test_ppo_target_networks_norm_and_checkpoint(tmp_path, agent_cls, if_discrete):
    args = _make_config(if_discrete=if_discrete, state_value_tau=0.2)
    agent = agent_cls(net_dims=[16, 16], state_dim=4, action_dim=3 if if_discrete else 2, gpu_id=-1, args=args)

    assert agent.act_target is agent.act
    assert agent.cri_target is agent.cri

    states = th.arange(32, dtype=th.float32).reshape(8, 4)
    agent.update_avg_std_for_normalization(states)

    expected_avg = (states.mean(dim=0, keepdim=True) * 0.2).squeeze(0)
    expected_std = ((1.0 - 0.2) + states.std(dim=0, keepdim=True) * 0.2).clamp_min(1e-4).squeeze(0)
    for net in (agent.act, agent.cri, agent.act_target, agent.cri_target):
        assert th.allclose(net.state_avg, expected_avg)
        assert th.allclose(net.state_std, expected_std)

    agent.save_or_load_agent(str(tmp_path), if_save=True)
    for name in ("act.pth", "cri.pth", "act_target.pth", "cri_target.pth", "act_optimizer.pth", "cri_optimizer.pth"):
        assert (tmp_path / name).is_file()

    saved_act_target = th.load(tmp_path / "act_target.pth", map_location="cpu", weights_only=False)
    saved_cri_target = th.load(tmp_path / "cri_target.pth", map_location="cpu", weights_only=False)
    assert th.allclose(saved_act_target.net[0].weight, agent.act.net[0].weight)
    assert th.allclose(saved_cri_target.net[0].weight, agent.cri.net[0].weight)


def test_ppo_clipped_surrogate_values_and_gradients():
    th.manual_seed(0)
    args = _make_config(num_envs=1, if_discrete=False)
    args.lambda_entropy = 0.0
    args.ratio_clip = 0.25
    agent = AgentPPO(net_dims=[8], state_dim=3, action_dim=1, gpu_id=-1, args=args)

    # Zero all actor parameters so new_logprob == -0.5 * log(2*pi).
    with th.no_grad():
        for p in agent.act.parameters():
            p.zero_()
    base_logprob = -0.5 * math.log(2.0 * math.pi)

    # Test cases: (advantage, ratio)
    # (A>0, r>1+clip) clipped -> grad 0
    # (A>0, r<1-clip) unclipped -> grad A
    # (A>0, in [1-clip, 1+clip]) unclipped -> grad A
    # (A<0, r>1+clip) unclipped -> grad A
    # (A<0, r<1-clip) clipped -> grad 0
    # (A<0, in [1-clip, 1+clip]) unclipped -> grad A
    cases = [
        (2.0, 1.60),
        (2.0, 0.50),
        (2.0, 1.10),
        (-2.0, 1.60),
        (-2.0, 0.50),
        (-2.0, 0.90),
    ]
    states = th.zeros((len(cases), 1, 3), dtype=th.float32)
    actions = th.zeros((len(cases), 1, 1), dtype=th.float32)
    unmasks = th.ones((len(cases), 1), dtype=th.bool)
    advantages = th.tensor([[c[0]] for c in cases], dtype=th.float32)
    reward_sums = th.zeros((len(cases), 1), dtype=th.float32)
    logprobs = th.tensor([[base_logprob - math.log(c[1])] for c in cases], dtype=th.float32)
    buffer = (states, actions, unmasks, logprobs, advantages, reward_sums)

    # Directly verify the surrogate forward and gradient against reference PPO formula.
    ratio = th.tensor([c[1] for c in cases], dtype=th.float32, requires_grad=True)
    adv = advantages.squeeze(1)
    ref_surr = th.minimum(adv * ratio, adv * ratio.clamp(0.75, 1.25))
    ref_obj = ref_surr.mean()
    ref_obj.backward()

    # Verify AgentPPO.update_objectives computes exact obj_surrogate and zeroes gradients when clipped.
    agent.batch_size = len(cases)
    # Replace uniform random sampling with deterministic full-batch indices to isolate surrogate check.
    orig_randint = th.randint

    def _det_randint(high, size, requires_grad=False, device=None):
        return th.arange(high, dtype=th.int64, device=device)

    th.randint = _det_randint
    try:
        agent.cri_optimizer.zero_grad(set_to_none=True)
        agent.act_optimizer.zero_grad(set_to_none=True)

        # Capture exact surrogate before step by monkeypatching optimizer_backward to inspect gradient.
        captured = {}
        orig_opt_bwd = agent.optimizer_backward

        def _capture_bwd(opt, objective):
            if opt is agent.act_optimizer:
                objective.backward()
                captured["surrogate_loss_grad_ratio"] = ratio.grad.clone()
                captured["act_log_std_grad"] = agent.act.action_std_log.grad.clone()
                captured["act_out_bias_grad"] = agent.act.net[-1].bias.grad.clone()
                opt.zero_grad()
            else:
                opt.zero_grad()

        agent.optimizer_backward = _capture_bwd
        try:
            _, obj_surrogate, _ = agent.update_objectives(buffer, update_t=0)
        finally:
            agent.optimizer_backward = orig_opt_bwd
    finally:
        th.randint = orig_randint

    assert math.isclose(obj_surrogate, ref_obj.item(), rel_tol=1e-5, abs_tol=1e-6)

    # Clipped entries (index 0: A=2, r=1.6; index 4: A=-2, r=0.5) must receive exact zero gradient.
    assert captured["surrogate_loss_grad_ratio"][0].item() == 0.0
    assert captured["surrogate_loss_grad_ratio"][4].item() == 0.0
    # Unclipped entries must match reference gradients elementwise.
    for idx in (1, 2, 3, 5):
        assert math.isclose(
            captured["surrogate_loss_grad_ratio"][idx].item(),
            ratio.grad[idx].item(),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )

    # Also verify end-to-end zero actor gradient when every sample is clipped (lambda_entropy=0).
    clipped_buffer = (
        th.zeros((2, 1, 3), dtype=th.float32),
        th.zeros((2, 1, 1), dtype=th.float32),
        th.ones((2, 1), dtype=th.bool),
        th.tensor([[base_logprob - math.log(1.6)], [base_logprob - math.log(0.5)]], dtype=th.float32),
        th.tensor([[2.0], [-2.0]], dtype=th.float32),
        th.zeros((2, 1), dtype=th.float32),
    )
    agent.batch_size = 2
    th.randint = _det_randint
    try:
        agent.act_optimizer.zero_grad(set_to_none=True)
        agent.update_objectives(clipped_buffer, update_t=0)
        for name, param in agent.act.named_parameters():
            if param.grad is not None:
                assert th.all(param.grad == 0.0), f"Expected zero gradient on clipped sample for {name}"
    finally:
        th.randint = orig_randint


@pytest.mark.parametrize("agent_cls", [AgentPPO, AgentA2C])
def test_critic_values_bound_truncated_batches(agent_cls):
    agent = agent_cls(net_dims=[16], state_dim=4, action_dim=2, gpu_id=-1, args=_make_config(num_envs=3))
    agent.last_state = th.randn(3, 4)
    states = th.randn(701, 3, 4)
    with th.no_grad():
        expected = agent.cri(states).squeeze(-1)
    batches = []
    hook = agent.cri.register_forward_pre_hook(lambda _, inputs: batches.append(inputs[0].numel() // 4))
    try:
        values = agent._critic_values(states, 1024 // 3)
        th.testing.assert_close(values, expected)
        assert not values.requires_grad
        mask = th.zeros_like(values, dtype=th.bool)
        adv = agent.get_advantages(states, th.ones_like(values), ~mask, mask, values)
        th.testing.assert_close(adv, th.ones_like(values))
        assert max(batches) <= 1024
    finally:
        hook.remove()


@pytest.mark.parametrize("if_use_v_trace", [True, False])
def test_get_advantages_does_not_mutate_inputs(if_use_v_trace):
    th.manual_seed(1)
    args = _make_config(num_envs=2)
    agent = AgentPPO(net_dims=[16], state_dim=4, action_dim=2, gpu_id=-1, args=args)
    agent.if_use_v_trace = if_use_v_trace
    agent.last_state = th.randn(2, 4)

    states = th.randn(5, 2, 4)
    rewards = th.randn(5, 2)
    undones = th.tensor([[True, True], [True, True], [True, False], [False, True], [True, True]])
    unmasks = th.tensor([[True, True], [False, True], [True, False], [True, True], [True, True]])
    values = th.randn(5, 2)

    rewards_before = rewards.clone()
    undones_before = undones.clone()

    adv = agent.get_advantages(states, rewards, undones, unmasks, values)

    assert th.equal(rewards, rewards_before)
    assert th.equal(undones, undones_before)
    assert adv.shape == (5, 2)
    assert th.isfinite(adv).all()

    # Check exact numerical agreement with reference computation that uses cloned buffers.
    ref_rewards = rewards.clone()
    ref_undones = undones.clone()
    truncated = ~unmasks
    with th.no_grad():
        ref_rewards[truncated] += agent.cri(states[truncated]).squeeze(1)
        ref_undones[truncated] = False
        masks = ref_undones * agent.gamma
        next_v = agent.cri(agent.last_state).squeeze(-1)
        ref_adv = th.empty_like(values)
        running = th.zeros_like(next_v)
        for t in range(4, -1, -1):
            if if_use_v_trace:
                next_v = ref_rewards[t] + masks[t] * next_v
                ref_adv[t] = running = next_v - values[t] + masks[t] * agent.lambda_gae_adv * running
                next_v = values[t]
            else:
                ref_adv[t] = ref_rewards[t] - values[t] + masks[t] * running
                running = values[t] + agent.lambda_gae_adv * ref_adv[t]
    assert th.allclose(adv, ref_adv, atol=1e-6)


@pytest.mark.parametrize(
    "agent_cls,if_discrete,horizon_len,num_envs",
    [
        (AgentPPO, False, 1, 1),
        (AgentPPO, False, 4, 1),
        (AgentPPO, False, 2, 2),
        (AgentPPO, False, 3, 1),
        (AgentDiscretePPO, True, 1, 1),
        (AgentDiscretePPO, True, 4, 1),
        (AgentDiscretePPO, True, 2, 2),
        (AgentDiscretePPO, True, 3, 1),
        (AgentA2C, False, 1, 1),
        (AgentA2C, False, 4, 1),
        (AgentA2C, False, 3, 1),
    ],
)
def test_update_net_small_buffer_no_nan_and_preserves_grad_mode(agent_cls, if_discrete, horizon_len, num_envs):
    th.manual_seed(2)
    args = _make_config(num_envs=num_envs, if_discrete=if_discrete, repeat_times=1.0)
    args.batch_size = max(1, min(4, horizon_len * num_envs))
    args.repeat_times = max(1.0, float(args.batch_size) / float(horizon_len))
    agent = agent_cls(net_dims=[8], state_dim=3, action_dim=4 if if_discrete else 2, gpu_id=-1, args=args)
    agent.last_state = th.randn(num_envs, 3)

    states = th.randn(horizon_len, num_envs, 3)
    actions = (
        th.randint(0, 4, (horizon_len, num_envs), dtype=th.int32)
        if if_discrete
        else th.randn(horizon_len, num_envs, 2)
    )
    logprobs = th.randn(horizon_len, num_envs)
    rewards = th.randn(horizon_len, num_envs)
    undones = th.ones(horizon_len, num_envs)
    unmasks = th.ones(horizon_len, num_envs, dtype=th.bool)
    buffer = (states, actions, logprobs, rewards, undones, unmasks)

    # Verify grad-enabled caller mode is preserved after update_net.
    th.set_grad_enabled(True)
    obj_c, obj_a, obj_e = agent.update_net(buffer)
    assert th.is_grad_enabled()
    assert np.isfinite(obj_c) and np.isfinite(obj_a) and np.isfinite(obj_e)

    # Verify grad-disabled caller mode is also preserved after update_net.
    th.set_grad_enabled(False)
    try:
        obj_c2, obj_a2, obj_e2 = agent.update_net(buffer)
        assert not th.is_grad_enabled()
        assert np.isfinite(obj_c2) and np.isfinite(obj_a2) and np.isfinite(obj_e2)
    finally:
        th.set_grad_enabled(True)


def test_rollout_methods_run_under_no_grad():
    args_single = _make_config(num_envs=1, if_discrete=False)
    agent_cont = AgentPPO(net_dims=[16], state_dim=4, action_dim=2, gpu_id=-1, args=args_single)
    agent_cont.last_state = th.randn(1, 4)

    state = th.randn(1, 4)
    act, lp = agent_cont.explore_action(state)
    assert not act.requires_grad and act.grad_fn is None
    assert not lp.requires_grad and lp.grad_fn is None
    assert th.is_grad_enabled()

    s, a, l, r, u, m = agent_cont._explore_one_env(_DummySingleEnv(4), horizon_len=6)
    for t in (s, a, l, r, u, m):
        assert not t.requires_grad and t.grad_fn is None
    assert th.is_grad_enabled()

    args_vec = _make_config(num_envs=3, if_discrete=False)
    agent_vec = AgentPPO(net_dims=[16], state_dim=4, action_dim=2, gpu_id=-1, args=args_vec)
    agent_vec.last_state = th.randn(3, 4)
    sv, av, lv, rv, uv, mv = agent_vec._explore_vec_env(_DummyVecEnv(3, 4), horizon_len=6)
    for t in (sv, av, lv, rv, uv, mv):
        assert not t.requires_grad and t.grad_fn is None
    assert th.is_grad_enabled()

    args_disc = _make_config(num_envs=1, if_discrete=True)
    agent_disc = AgentDiscretePPO(net_dims=[16], state_dim=4, action_dim=5, gpu_id=-1, args=args_disc)
    agent_disc.last_state = th.randn(1, 4)
    sd, ad, ld, rd, ud, md = agent_disc._explore_one_env(_DummySingleEnv(4, if_discrete=True), horizon_len=5)
    for t in (sd, ad, ld, rd, ud, md):
        assert not t.requires_grad and t.grad_fn is None
    assert ad.dtype == th.int32
    assert th.is_grad_enabled()


def test_actor_ppo_analytical_ops_match_normal_distribution():
    th.manual_seed(42)
    for batch_size, state_dim, action_dim in [(1, 4, 2), (16, 8, 6)]:
        actor = ActorPPO(net_dims=[32, 32], state_dim=state_dim, action_dim=action_dim)
        with th.no_grad():
            actor.action_std_log.uniform_(-1.2, 0.8)
        state = th.randn(batch_size, state_dim)
        action = th.randn(batch_size, action_dim)

        # Reference using torch.distributions.Normal
        action_avg_ref = actor.net(actor.state_norm(state))
        std_ref = actor.action_std_log.exp()
        dist_ref = th.distributions.Normal(action_avg_ref, std_ref)
        lp_ref = dist_ref.log_prob(action).sum(1)
        ent_ref = dist_ref.entropy().sum(1)
        (lp_ref.sum() + ent_ref.sum()).backward()
        grads_ref = {n: p.grad.clone() for n, p in actor.named_parameters() if p.grad is not None}

        # Analytical implementation under test
        actor.zero_grad(set_to_none=True)
        lp_opt, ent_opt = actor.get_logprob_entropy(state, action)
        (lp_opt.sum() + ent_opt.sum()).backward()
        grads_opt = {n: p.grad.clone() for n, p in actor.named_parameters() if p.grad is not None}

        assert th.allclose(lp_opt, lp_ref, atol=1e-5, rtol=1e-5)
        assert th.allclose(ent_opt, ent_ref, atol=1e-5, rtol=1e-5)
        assert set(grads_opt.keys()) == set(grads_ref.keys())
        for name in grads_ref:
            assert th.allclose(grads_opt[name], grads_ref[name], atol=1e-4, rtol=1e-4), f"Grad mismatch for {name}"

        # Verify get_action under grad-enabled and no_grad contexts
        th.manual_seed(99)
        dist_s = th.distributions.Normal(actor.net(actor.state_norm(state)), actor.action_std_log.exp())
        expected_act = dist_s.sample()
        expected_lp = dist_s.log_prob(expected_act).sum(1)

        th.manual_seed(99)
        got_act, got_lp = actor.get_action(state)
        assert not got_act.requires_grad
        assert got_lp.requires_grad
        assert th.allclose(got_act, expected_act, atol=1e-6)
        assert th.allclose(got_lp, expected_lp, atol=1e-5)


def test_actor_discrete_ppo_analytical_ops_match_categorical_distribution():
    th.manual_seed(7)
    batch_size, state_dim, action_dim = 24, 6, 10
    actor = ActorDiscretePPO(net_dims=[32, 32], state_dim=state_dim, action_dim=action_dim)
    state = th.randn(batch_size, state_dim)
    action_1d_i32 = th.randint(0, action_dim, (batch_size,), dtype=th.int32)

    logits = actor.net(actor.state_norm(state))
    dist_ref = th.distributions.Categorical(logits=logits)
    lp_ref = dist_ref.log_prob(action_1d_i32.long())
    ent_ref = dist_ref.entropy()
    (lp_ref.sum() + ent_ref.sum()).backward()
    grads_ref = {n: p.grad.clone() for n, p in actor.named_parameters() if p.grad is not None}

    for act_input in (action_1d_i32, action_1d_i32.long(), action_1d_i32.unsqueeze(1)):
        actor.zero_grad(set_to_none=True)
        lp_opt, ent_opt = actor.get_logprob_entropy(state, act_input)
        (lp_opt.sum() + ent_opt.sum()).backward()
        grads_opt = {n: p.grad.clone() for n, p in actor.named_parameters() if p.grad is not None}

        assert lp_opt.shape == (batch_size,)
        assert ent_opt.shape == (batch_size,)
        assert th.allclose(lp_opt, lp_ref, atol=1e-5, rtol=1e-5)
        assert th.allclose(ent_opt, ent_ref, atol=1e-5, rtol=1e-5)
        assert set(grads_opt.keys()) == set(grads_ref.keys())
        for name in grads_ref:
            assert th.allclose(grads_opt[name], grads_ref[name], atol=1e-4, rtol=1e-4), f"Grad mismatch for {name}"

    # Verify get_action sampling and logprob consistency
    act_s, lp_s = actor.get_action(state)
    assert act_s.shape == (batch_size,)
    assert lp_s.shape == (batch_size,)
    assert act_s.dtype == th.int64
    expected_lp = th.log_softmax(actor.net(actor.state_norm(state)), dim=-1).gather(1, act_s.unsqueeze(1)).squeeze(1)
    assert th.allclose(lp_s, expected_lp, atol=1e-6)
