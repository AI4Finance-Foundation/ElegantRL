import math
import warnings
from unittest.mock import patch

import pytest
import torch as th

from elegantrl.agents.AgentSAC import ActorFixSAC, ActorSAC, AgentModSAC, AgentSAC, CriticEnsemble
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


def _make_sac_args(agent_cls, batch_size=8, num_ensembles=4, if_use_per=False, lambda_fit_cum_r=0.0, criterion=None):
    env_args = {
        "env_name": "DummyContinuousEnv",
        "num_envs": 1,
        "max_step": 32,
        "state_dim": 4,
        "action_dim": 3,
        "if_discrete": False,
    }
    args = Config(agent_class=agent_cls, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = batch_size
    args.num_ensembles = num_ensembles
    args.if_use_per = if_use_per
    args.lambda_fit_cum_r = lambda_fit_cum_r
    if criterion is not None:
        args.criterion = criterion
    return args


def _fill_buffer(max_size=32, steps=16, state_dim=4, action_dim=3, if_use_per=False, args=None):
    th.manual_seed(42)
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


def test_actor_fix_sac_get_action_no_grad_and_logprob_gradient_equivalence():
    th.manual_seed(0)
    actor_ref = ActorFixSAC([32, 32], state_dim=4, action_dim=3)
    actor_opt = ActorFixSAC([32, 32], state_dim=4, action_dim=3)
    actor_opt.load_state_dict(actor_ref.state_dict())
    state = th.randn(8, 4)

    # get_action must not leak autograd graph or requires_grad=True leaf noise
    assert _count_saved_tensor_bytes(lambda: actor_opt.get_action(state)) == 0
    act = actor_opt.get_action(state)
    assert not act.requires_grad and act.grad_fn is None
    assert th.is_grad_enabled()

    # get_action_logprob forward + full-parameter gradient equivalence
    th.manual_seed(101)
    a_ref, lp_ref = actor_ref.get_action_logprob(state)
    (a_ref.sum() + lp_ref.sum()).backward()

    th.manual_seed(101)
    a_opt, lp_opt = actor_opt.get_action_logprob(state)
    (a_opt.sum() + lp_opt.sum()).backward()

    assert th.allclose(a_opt, a_ref, atol=1e-6)
    assert th.allclose(lp_opt, lp_ref, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(actor_ref.named_parameters(), actor_opt.named_parameters()):
        assert n1 == n2
        assert p2.grad is not None and th.isfinite(p2.grad).all()
        assert th.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"grad mismatch in {n1}"


def test_actor_sac_logprob_tanh_jacobian_numerical_stability_large_action():
    th.manual_seed(3)
    actor = ActorSAC([16, 16], state_dim=3, action_dim=2)
    # Force large pre-tanh outputs (|action| ~ 8..20) where (-tanh^2 + 1.000001).log() loses float32 precision
    with th.no_grad():
        actor.net_a[-1].weight.mul_(40.0)
        actor.net_a[-1].bias.fill_(5.0)
    state = th.randn(16, 3)

    action_tanh, logprob = actor.get_action_logprob(state)
    assert th.isfinite(action_tanh).all() and th.isfinite(logprob).all()
    logprob.sum().backward()
    for p in actor.parameters():
        assert p.grad is not None and th.isfinite(p.grad).all()

    # Direct elementwise check across [-20, 20] against float64 ground truth log(1 - tanh(x)^2 + 1e-6)
    xs = [-20.0, -10.0, -8.0, -6.0, -3.0, 0.0, 3.0, 6.0, 8.0, 10.0, 20.0]
    x64 = th.tensor(xs, dtype=th.float64, requires_grad=True)
    gt = (1.0 - x64.tanh().pow(2) + 1e-6).log()
    gt_g = th.autograd.grad(gt.sum(), x64)[0]

    x32 = th.tensor(xs, dtype=th.float32, requires_grad=True)
    s = th.sigmoid(-2.0 * x32.abs())
    stable = (4.0 * s * (1.0 - s) + 1e-6).log()
    stable_g = th.autograd.grad(stable.sum(), x32)[0]

    assert th.allclose(stable.double(), gt, atol=1e-6)
    assert th.allclose(stable_g.double(), gt_g, atol=1e-6)


@pytest.mark.parametrize("agent_cls", [AgentSAC, AgentModSAC])
def test_sac_exploration_methods_use_no_grad(agent_cls):
    th.manual_seed(0)
    args = _make_sac_args(agent_cls)
    agent = agent_cls([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args)

    vec_state = th.randn(4, 4)
    one_state = th.randn(4)

    assert _count_saved_tensor_bytes(lambda: agent.explore_action(vec_state)) == 0
    assert _count_saved_tensor_bytes(lambda: agent._explore_one_action(one_state)) == 0
    assert _count_saved_tensor_bytes(lambda: agent._explore_vec_action(vec_state)) == 0

    a_vec = agent.explore_action(vec_state)
    a_one = agent._explore_one_action(one_state)
    a_v2 = agent._explore_vec_action(vec_state)
    for out in (a_vec, a_one, a_v2):
        assert not out.requires_grad and out.grad_fn is None
    assert a_vec.shape == (4, 3) and a_one.shape == (3,)
    assert th.is_grad_enabled()


@pytest.mark.parametrize("if_use_per", [False, True])
@pytest.mark.parametrize("lambda_fit_cum_r", [0.0, 0.2])
@pytest.mark.parametrize("criterion_factory", [lambda: th.nn.MSELoss(reduction="none"), lambda: th.nn.SmoothL1Loss(reduction="none")])
def test_agent_sac_update_objectives_matches_reference(if_use_per, lambda_fit_cum_r, criterion_factory):
    def _run_ref(agent, buf, update_t, eps_target, eps_pg):
        with th.no_grad():
            if agent.if_use_per:
                (state, action, reward, undone, unmask, next_state, is_weight, is_index) = buf.sample_for_per(agent.batch_size)
            else:
                state, action, reward, undone, unmask, next_state = buf.sample(agent.batch_size)
                is_weight, is_index = None, None
            s_enc = agent.act.net_s(next_state)
            a_avg, a_std_log = agent.act.net_a(s_enc).chunk(2, dim=1)
            a_std = a_std_log.clamp(-16, 2).exp()
            pre_tanh = a_avg + a_std * eps_target
            next_action = pre_tanh.tanh()
            s_t = th.sigmoid(-2.0 * pre_tanh.abs())
            next_logprob = (
                -a_std_log
                - 0.5 * eps_target.pow(2)
                - 0.5 * math.log(2.0 * math.pi)
                - (4.0 * s_t * (1.0 - s_t) + 1e-6).log()
            ).sum(1)
            next_q = th.min(agent.cri_target.get_q_values(next_state, next_action), dim=1)[0]
            alpha = agent.alpha_log.exp()
            q_label = reward + undone * agent.gamma * (next_q - next_logprob * alpha)

        q_values = agent.cri.get_q_values(state, action)
        q_labels = q_label.view((-1, 1)).repeat(1, q_values.shape[1])
        td_error = agent.criterion(q_values, q_labels).mean(dim=1) * unmask
        if agent.if_use_per:
            obj_critic = (td_error * is_weight).mean()
            buf.td_error_update_for_per(is_index.detach(), td_error.detach())
        else:
            obj_critic = td_error.mean()
        if agent.lambda_fit_cum_r:
            cum_reward_mean = buf.cum_rewards[buf.ids0, buf.ids1].detach().mean().repeat(q_values.shape[1])
            obj_critic = obj_critic + agent.criterion(cum_reward_mean, q_values.mean(dim=0)).mean() * agent.lambda_fit_cum_r
        agent.optimizer_backward(agent.cri_optimizer, obj_critic)
        agent.soft_update(agent.cri_target, agent.cri, agent.soft_update_tau)

        s_enc_pg = agent.act.net_s(state)
        a_avg_pg, a_std_log_pg = agent.act.net_a(s_enc_pg).chunk(2, dim=1)
        a_std_pg = a_std_log_pg.clamp(-16, 2).exp()
        pre_tanh_pg = a_avg_pg + a_std_pg * eps_pg
        action_pg = pre_tanh_pg.tanh()
        s_pg = th.sigmoid(-2.0 * pre_tanh_pg.abs())
        logprob = (
            -a_std_log_pg
            - 0.5 * eps_pg.pow(2)
            - 0.5 * math.log(2.0 * math.pi)
            - (4.0 * s_pg * (1.0 - s_pg) + 1e-6).log()
        ).sum(1)
        alpha_pg = agent.alpha_log.exp()
        obj_alpha = (alpha_pg * (agent.target_entropy - logprob).detach()).mean()
        agent.optimizer_backward(agent.alpha_optim, obj_alpha)
        with th.no_grad():
            agent.alpha_log[:] = agent.alpha_log.clamp(-16, 2)
            alpha_det = agent.alpha_log.exp()
        q_value_pg = agent.cri_target(state, action_pg).mean()
        obj_actor = (q_value_pg - logprob * alpha_det).mean()
        agent.optimizer_backward(agent.act_optimizer, -obj_actor)
        return obj_critic.item(), obj_actor.item()

    args_ref = _make_sac_args(AgentSAC, if_use_per=if_use_per, lambda_fit_cum_r=lambda_fit_cum_r, criterion=criterion_factory())
    args_opt = _make_sac_args(AgentSAC, if_use_per=if_use_per, lambda_fit_cum_r=lambda_fit_cum_r, criterion=criterion_factory())

    th.manual_seed(19)
    agent_ref = AgentSAC([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args_ref)
    agent_opt = AgentSAC([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args_opt)
    agent_opt.act.load_state_dict(agent_ref.act.state_dict())
    agent_opt.cri.load_state_dict(agent_ref.cri.state_dict())
    agent_opt.cri_target.load_state_dict(agent_ref.cri_target.state_dict())
    agent_opt.alpha_log.data.copy_(agent_ref.alpha_log.data)

    buf_ref = _fill_buffer(if_use_per=if_use_per, args=args_ref)
    buf_opt = _fill_buffer(if_use_per=if_use_per, args=args_opt)
    if lambda_fit_cum_r != 0:
        buf_opt.cum_rewards[: buf_opt.cur_size].copy_(buf_ref.cum_rewards[: buf_ref.cur_size])

    eps_target = th.randn(args_opt.batch_size, 3)
    eps_pg = th.randn(args_opt.batch_size, 3)

    th.manual_seed(555)
    with warnings.catch_warnings(record=True) as w_ref:
        warnings.simplefilter("always")
        c_ref, a_ref = _run_ref(agent_ref, buf_ref, 0, eps_target, eps_pg)

    orig_rsample = th.distributions.Normal.rsample
    eps_iter = iter([eps_target, eps_pg])

    def _patched_rsample(self, sample_shape=th.Size()):
        return self.loc + self.scale * next(eps_iter)

    th.manual_seed(555)
    with warnings.catch_warnings(record=True) as w_opt:
        warnings.simplefilter("always")
        with patch.object(th.distributions.Normal, "rsample", _patched_rsample):
            c_opt, a_opt = agent_opt.update_objectives(buf_opt, update_t=0)

    assert len(w_ref) == 0 and len(w_opt) == 0
    assert math.isclose(c_opt, c_ref, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(a_opt, a_ref, rel_tol=1e-5, abs_tol=1e-5)
    assert all(p.requires_grad for p in agent_opt.cri_target.parameters())
    for p_ref, p_opt in zip(agent_ref.cri.parameters(), agent_opt.cri.parameters()):
        assert th.allclose(p_ref, p_opt, atol=1e-5, rtol=1e-4)
    for p_ref, p_opt in zip(agent_ref.act.parameters(), agent_opt.act.parameters()):
        assert th.allclose(p_ref, p_opt, atol=1e-5, rtol=1e-4)


def test_agent_mod_sac_delayed_skipped_step_no_grad_and_state_dict_compat():
    th.manual_seed(11)
    args = _make_sac_args(AgentModSAC, num_ensembles=8)
    agent = AgentModSAC([32, 32], state_dim=4, action_dim=3, gpu_id=-1, args=args)
    buf = _fill_buffer(args=args)

    # state_dict compatibility
    assert set(agent.cri.state_dict().keys()) == set(CriticEnsemble([32, 32], 4, 3, num_ensembles=8).state_dict().keys())
    assert "decoder_q00.0.weight" in agent.cri.state_dict()
    assert "decoder_q07.0.weight" in agent.cri.state_dict()

    # With default critic_value = 1.0 -> reliable_lambda = exp(-1) ~ 0.368 -> threshold = 1/(2 - 0.368) ~ 0.6125:
    # t=0 (0/1 < 0.6125 -> update, update_a=1), t=1 (1/2 < 0.6125 -> update, update_a=2),
    # t=2 (2/3 = 0.667 >= 0.6125 -> SKIPPED!).
    c0, a0 = agent.update_objectives(buf, update_t=0)
    assert math.isfinite(c0) and math.isfinite(a0) and agent.update_a == 1
    c1, a1 = agent.update_objectives(buf, update_t=1)
    assert math.isfinite(c1) and math.isfinite(a1) and agent.update_a == 2

    # Spy on saved autograd bytes during the second act.get_action_logprob call (skipped actor step)
    call_idx = [0]
    saved_on_skip = [-1]
    orig_galp = agent.act.get_action_logprob

    def _spy_galp(state):
        call_idx[0] += 1
        if call_idx[0] == 2:
            saved_on_skip[0] = _count_saved_tensor_bytes(lambda: orig_galp(state))
        return orig_galp(state)

    with patch.object(agent.act, "get_action_logprob", side_effect=_spy_galp):
        c2, a2 = agent.update_objectives(buf, update_t=2)
    assert math.isfinite(c2) and math.isnan(a2)
    assert saved_on_skip[0] == 0
    assert all(p.requires_grad for p in agent.cri_target.parameters())
