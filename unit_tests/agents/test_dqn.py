import torch as th

from elegantrl.agents.AgentDQN import AgentDQN, AgentDuelingDQN, QNetDuel
from elegantrl.train.config import Config
from elegantrl.train.replay_buffer import ReplayBuffer


def _make_discrete_buffer(state_dim: int = 4, action_dim: int = 3) -> ReplayBuffer:
    th.manual_seed(1)
    buf = ReplayBuffer(
        max_size=32,
        state_dim=state_dim,
        action_dim=1,
        gpu_id=-1,
        num_seqs=1,
        if_use_per=False,
        if_discrete=True,
    )
    buf.update(
        (
            th.randn(8, 1, state_dim),
            th.randint(0, action_dim, (8, 1)),
            th.randn(8, 1),
            th.ones(8, 1),
            th.ones(8, 1),
        )
    )
    return buf


def test_agent_dqn_update_objectives_gathers_multi_action_q_values():
    env_args = {
        "env_name": "DummyDiscreteEnv",
        "num_envs": 1,
        "max_step": 16,
        "state_dim": 4,
        "action_dim": 3,
        "if_discrete": True,
    }
    args = Config(agent_class=AgentDQN, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = 4
    args.repeat_times = 1

    th.manual_seed(2)
    agent = AgentDQN([16, 16], state_dim=4, action_dim=3, gpu_id=-1, args=args)
    buf = _make_discrete_buffer(state_dim=4, action_dim=3)

    obj_critic, obj_actor = agent.update_objectives(buf, update_t=0)
    assert isinstance(obj_critic, float) and isinstance(obj_actor, float)


def test_qnet_duel_get_q_value_includes_state_value_stream():
    th.manual_seed(0)
    qnet = QNetDuel(net_dims=[16, 16], state_dim=4, action_dim=3)
    state = th.randn(6, 4)

    with th.no_grad():
        s_enc = qnet.net_state(state)
        q_adv = qnet.net_adv(s_enc)
        q_val = qnet.net_val(s_enc)
        expected_q = q_val - q_val.mean(dim=1, keepdim=True) + q_adv

    actual_q = qnet.get_q_value(state)
    assert actual_q.shape == (6, 3)
    assert th.allclose(actual_q, expected_q, atol=1e-6)
    assert th.equal(actual_q.argmax(dim=1), qnet(state))


def test_qnet_duel_get_q_value_backpropagates_to_state_value_head():
    env_args = {
        "env_name": "DummyDiscreteEnv",
        "num_envs": 1,
        "max_step": 16,
        "state_dim": 4,
        "action_dim": 3,
        "if_discrete": True,
    }
    args = Config(agent_class=AgentDuelingDQN, env_class=object, env_args=env_args)
    args.gpu_id = -1
    args.batch_size = 4
    args.repeat_times = 1

    th.manual_seed(3)
    agent = AgentDuelingDQN([16, 16], state_dim=4, action_dim=3, gpu_id=-1, args=args)
    buf = _make_discrete_buffer(state_dim=4, action_dim=3)

    obj_critic, obj_actor = agent.update_objectives(buf, update_t=0)
    assert isinstance(obj_critic, float) and isinstance(obj_actor, float)

    # The scalar state-value stream (self.net_adv) must receive gradients during training.
    adv_grads = [p.grad for p in agent.act.net_adv.parameters()]
    assert all(g is not None and g.abs().sum().item() > 0 for g in adv_grads)
