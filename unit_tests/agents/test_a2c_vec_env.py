from unittest.mock import patch

import torch as th

from elegantrl.agents.AgentPPO import AgentA2C, AgentDiscreteA2C, AgentDiscretePPO
from elegantrl.train.config import Config


def _make_a2c_agent(agent_cls, if_discrete: bool, num_envs: int, action_dim: int = 2):
    env_args = {
        "env_name": "DummyVecEnv",
        "num_envs": num_envs,
        "max_step": 16,
        "state_dim": 4,
        "action_dim": action_dim,
        "if_discrete": if_discrete,
    }
    args = Config(agent_class=agent_cls, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = 6
    args.repeat_times = 1

    th.manual_seed(0)
    agent = agent_cls([16, 16], state_dim=4, action_dim=action_dim, gpu_id=-1, args=args)
    agent.last_state = th.randn(num_envs, 4)
    return agent


def test_a2c_update_net_supports_vectorized_envs():
    for agent_cls, if_discrete in ((AgentA2C, False), (AgentDiscreteA2C, True)):
        num_envs = 3
        horizon_len = 8
        agent = _make_a2c_agent(agent_cls, if_discrete=if_discrete, num_envs=num_envs, action_dim=2)

        states = th.randn(horizon_len, num_envs, 4)
        actions = (
            th.randint(0, 2, (horizon_len, num_envs))
            if if_discrete
            else th.tanh(th.randn(horizon_len, num_envs, 2))
        )
        logprobs = th.randn(horizon_len, num_envs)
        rewards = th.randn(horizon_len, num_envs)
        undones = th.ones(horizon_len, num_envs, dtype=th.bool)
        unmasks = th.ones(horizon_len, num_envs, dtype=th.bool)

        obj_c, obj_a, obj_e = agent.update_net((states, actions, logprobs, rewards, undones, unmasks))
        assert th.isfinite(th.tensor([obj_c, obj_a, obj_e])).all()


def test_a2c_update_objectives_samples_flat_transitions_and_masks_truncated_steps():
    for agent_cls, if_discrete in ((AgentA2C, False), (AgentDiscreteA2C, True)):
        num_envs = 2
        agent = _make_a2c_agent(agent_cls, if_discrete=if_discrete, num_envs=num_envs, action_dim=2)

        states = th.randn(6, num_envs, 4)
        actions = (
            th.randint(0, 2, (6, num_envs))
            if if_discrete
            else th.tanh(th.randn(6, num_envs, 2))
        )
        unmasks = th.zeros(6, num_envs, dtype=th.bool)
        logprobs = th.zeros(6, num_envs)
        advantages = th.ones(6, num_envs) * 5.0
        reward_sums = th.ones(6, num_envs) * 5.0

        with th.enable_grad():
            obj_critic, obj_actor = agent.update_objectives(
                (states, actions, unmasks, logprobs, advantages, reward_sums),
                update_t=0,
            )

        # AgentDiscreteA2C must remain an AgentDiscretePPO subclass while inheriting A2C updates.
        if agent_cls is AgentDiscreteA2C:
            assert isinstance(agent, AgentDiscretePPO)
            assert isinstance(agent, AgentA2C)

        # With all sampled transitions masked out (unmask == False), both objectives must be 0
        # and the actor parameters must receive zero gradient.
        assert obj_critic == 0.0
        assert obj_actor == 0.0
        for param in agent.act.parameters():
            if param.grad is not None:
                assert th.allclose(param.grad, th.zeros_like(param.grad))
