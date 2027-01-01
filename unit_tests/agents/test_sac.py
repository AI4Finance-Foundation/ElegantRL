from unittest.mock import patch

import torch as th

from elegantrl.agents.AgentSAC import ActorSAC, AgentModSAC, AgentSAC
from elegantrl.train.config import Config
from elegantrl.train.replay_buffer import ReplayBuffer


def test_actor_sac_get_action_logprob_uses_sampled_action():
    th.manual_seed(0)
    actor = ActorSAC(net_dims=[16, 16], state_dim=3, action_dim=2)
    state = th.randn(8, 3)

    captured = {}
    orig_rsample = th.distributions.Normal.rsample

    def capture_rsample(self, sample_shape=th.Size()):
        sample = orig_rsample(self, sample_shape)
        captured["sample"] = sample.detach().clone()
        captured["dist"] = self
        return sample

    with patch.object(th.distributions.Normal, "rsample", capture_rsample):
        action_tanh, logprob = actor.get_action_logprob(state)

    sample = captured["sample"]
    dist = captured["dist"]
    assert th.allclose(action_tanh, sample.tanh())

    expected_logprob = (
        dist.log_prob(sample) - (-action_tanh.pow(2) + 1.000001).log()
    ).sum(dim=1)
    assert th.allclose(logprob, expected_logprob, atol=1e-6)

    # Verify reparameterization gradient flows from logprob through the sampled pre-tanh action:
    # for action = loc + scale * eps,
    # d(logprob) / d(eps) = -eps + d/d(action_tanh)[-log(-action_tanh**2 + 1.000001)] * (1 - action_tanh**2) * scale.
    eps = ((sample - dist.loc) / dist.scale).detach().requires_grad_(True)

    def reparam_rsample(self, sample_shape=th.Size()):
        return self.loc + self.scale * eps

    with patch.object(th.distributions.Normal, "rsample", reparam_rsample):
        action_tanh_reparam, logprob_reparam = actor.get_action_logprob(state)

    (grad_eps,) = th.autograd.grad(logprob_reparam.sum(), eps)
    jacobian_grad = (
        (2.0 * action_tanh_reparam.detach() / (-action_tanh_reparam.detach().pow(2) + 1.000001))
        * (1.0 - action_tanh_reparam.detach().pow(2))
        * dist.scale.detach()
    )
    assert th.allclose(grad_eps, -eps.detach() + jacobian_grad, atol=1e-6)


def _fill_buffer(num_seqs: int = 1) -> ReplayBuffer:
    th.manual_seed(42)
    buf = ReplayBuffer(
        max_size=32,
        state_dim=3,
        action_dim=2,
        gpu_id=-1,
        num_seqs=num_seqs,
        if_use_per=False,
        if_discrete=False,
    )
    states = th.randn(8, num_seqs, 3)
    actions = th.tanh(th.randn(8, num_seqs, 2))
    rewards = th.randn(8, num_seqs)
    undones = th.ones(8, num_seqs)
    unmasks = th.ones(8, num_seqs)
    buf.update((states, actions, rewards, undones, unmasks))
    return buf


def _alpha_grad_for_agent(agent_cls, alpha_log_value: float, entropy_gap: float):
    env_args = {
        "env_name": "DummyEnv",
        "num_envs": 1,
        "max_step": 16,
        "state_dim": 3,
        "action_dim": 2,
        "if_discrete": False,
    }
    args = Config(agent_class=agent_cls, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = 4
    args.learning_rate = 1e-2

    th.manual_seed(7)
    agent = agent_cls([16, 16], state_dim=3, action_dim=2, gpu_id=-1, args=args)
    buf = _fill_buffer(num_seqs=1)

    recorded_grad = {}
    orig_step = agent.alpha_optim.step

    def capture_step(closure=None):
        recorded_grad["grad"] = agent.alpha_log.grad.detach().clone()
        return orig_step(closure)

    agent.alpha_log.data.fill_(alpha_log_value)
    agent.target_entropy = 0.0
    fixed_logprob = th.full((args.batch_size,), -entropy_gap, dtype=th.float32)
    fixed_action = th.zeros((args.batch_size, 2), dtype=th.float32)

    with (
        patch.object(agent.act, "get_action_logprob", return_value=(fixed_action, fixed_logprob)),
        patch.object(agent.alpha_optim, "step", side_effect=capture_step),
    ):
        agent.update_objectives(buf, update_t=0)

    return recorded_grad["grad"].item()


def test_sac_alpha_objective_gradient_scales_with_alpha():
    # With target_entropy = 0 and logprob = -2.0, (target_entropy - logprob) == +2.0.
    # For J(alpha) = E[alpha * (target_entropy - logprob)] with alpha = exp(alpha_log),
    # dJ / d(alpha_log) = alpha * (target_entropy - logprob).
    alpha_log_value = -4.0
    expected_grad = float(th.exp(th.tensor(alpha_log_value)).item() * 2.0)

    for agent_cls in (AgentSAC, AgentModSAC):
        actual_grad = _alpha_grad_for_agent(agent_cls, alpha_log_value, entropy_gap=2.0)
        assert abs(actual_grad - expected_grad) < 1e-6, (
            f"{agent_cls.__name__}: expected grad {expected_grad}, got {actual_grad}"
        )
