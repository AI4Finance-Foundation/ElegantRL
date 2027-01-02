import pytest
import torch as th
from torch import nn

from elegantrl.agents.AgentEmbedDQN import (
    AgentEmbedDQN,
    AgentEnsembleDQN,
    QEmbedBase,
    QEmbedEnsemble,
    QEmbedTwin,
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


def _reference_all_q_values(net: QEmbedBase, state: th.Tensor) -> th.Tensor:
    batch_size = state.shape[0]
    device = state.device
    action_int = th.arange(net.action_dim, device=device)
    all_action_int = action_int.unsqueeze(0).repeat((batch_size, 1))
    all_action = net.action_emb(all_action_int)
    all_state = state.unsqueeze(1).repeat((1, net.action_dim, 1))
    all_state_action = th.concat((all_state, all_action), dim=2)
    if isinstance(net, QEmbedEnsemble):
        sa = net.encoder_sa(all_state_action)
        return th.concat([decoder_q(sa) for decoder_q in net.decoder_qs], dim=-1)
    return net.net(all_state_action)


def test_get_action_device_alignment_and_no_grad():
    net = QEmbedTwin(net_dims=[16, 16], state_dim=4, action_dim=7, num_ensembles=4)
    state = th.randn(5, 4)

    # Random exploration branch must preserve state.device (including non-CPU meta device).
    meta_state = th.empty((5, 4), device="meta")
    rand_action_meta = net.get_action(meta_state, explore_rate=1.0)
    assert rand_action_meta.device == meta_state.device
    assert rand_action_meta.shape == (5, 1)
    assert not rand_action_meta.requires_grad

    # Greedy and random branches under grad-enabled mode must allocate 0 autograd saved bytes.
    assert _count_saved_tensor_bytes(lambda: net.get_action(state, explore_rate=1.0)) == 0
    assert _count_saved_tensor_bytes(lambda: net.get_action(state, explore_rate=0.0)) == 0
    assert th.is_grad_enabled()

    args = Config()
    args.num_envs = 5
    args.if_discrete = True
    args.if_off_policy = True
    agent = AgentEmbedDQN(net_dims=[16, 16], state_dim=4, action_dim=7, gpu_id=-1, args=args)
    agent.explore_rate = 1.0
    assert _count_saved_tensor_bytes(lambda: agent.explore_action(state)) == 0
    act = agent.explore_action(state)
    assert act.device == state.device
    assert act.shape == (5,)
    assert not act.requires_grad

    agent.last_state = state
    rewards = th.randn(4, 5)
    undones = th.ones(4, 5)
    assert _count_saved_tensor_bytes(lambda: agent.get_cumulative_rewards(rewards, undones)) == 0
    cum_r = agent.get_cumulative_rewards(rewards, undones)
    assert not cum_r.requires_grad and cum_r.grad_fn is None
    assert cum_r.shape == (4, 5)


@pytest.mark.parametrize("net_cls", [QEmbedTwin, QEmbedEnsemble])
@pytest.mark.parametrize("batch_size,state_dim,action_dim", [(0, 8, 5), (1, 8, 5), (16, 16, 12), (32, 64, 20)])
def test_get_all_q_values_forward_and_backward_equivalence(net_cls, batch_size, state_dim, action_dim):
    th.manual_seed(101)
    net = net_cls(net_dims=[32, 32], state_dim=state_dim, action_dim=action_dim)
    state = th.randn(batch_size, state_dim)

    ref_out = _reference_all_q_values(net, state)
    opt_out = net.get_all_q_values(state)
    assert opt_out.shape == ref_out.shape
    assert th.allclose(opt_out, ref_out, atol=1e-5, rtol=1e-5)

    if batch_size == 0:
        return

    weights = th.randn_like(ref_out)
    net.zero_grad(set_to_none=True)
    (ref_out * weights).sum().backward()
    grads_ref = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    opt_out_bwd = net.get_all_q_values(state)
    (opt_out_bwd * weights).sum().backward()
    grads_opt = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    assert set(grads_opt.keys()) == set(grads_ref.keys())
    for name in grads_ref:
        assert th.allclose(grads_opt[name], grads_ref[name], atol=1e-4, rtol=1e-4), f"Grad mismatch for {name}"


def test_qembed_ensemble_state_dict_backward_compatibility():
    th.manual_seed(7)
    ens = QEmbedEnsemble(net_dims=[32, 32], state_dim=8, action_dim=6, num_ensembles=4)
    sd_keys = set(ens.state_dict().keys())

    assert "action_emb.weight" in sd_keys
    assert "encoder_sa.0.weight" in sd_keys
    assert "encoder_sa.0.bias" in sd_keys
    for idx in range(4):
        assert f"decoder_q{idx:02}.0.weight" in sd_keys
        assert f"decoder_q{idx:02}.0.bias" in sd_keys

    reloaded = QEmbedEnsemble(net_dims=[32, 32], state_dim=8, action_dim=6, num_ensembles=4)
    reloaded.load_state_dict(ens.state_dict(), strict=True)

    state = th.randn(10, 8)
    assert th.allclose(ens.get_all_q_values(state), reloaded.get_all_q_values(state))
    action_int = th.randint(0, 6, (10,))
    assert th.allclose(ens.get_q_values(state, action_int), reloaded.get_q_values(state, action_int))


def test_qembed_base_custom_net_and_no_bias_fallback():
    th.manual_seed(3)
    net = QEmbedBase(state_dim=6, action_dim=5)
    net.net = nn.Linear(in_features=6 + net.embedding_dim, out_features=4, bias=False)
    state = th.randn(8, 6)
    ref = _reference_all_q_values(net, state)
    got = net.get_all_q_values(state)
    assert th.allclose(got, ref, atol=1e-6)

    # Multi-layer Sequential with bias=False first layer
    twin_no_bias = QEmbedTwin(net_dims=[16, 16], state_dim=6, action_dim=5, num_ensembles=4)
    twin_no_bias.net[0].bias = None
    state2 = th.randn(8, 6)
    assert th.allclose(twin_no_bias.get_all_q_values(state2), _reference_all_q_values(twin_no_bias, state2), atol=1e-5)


def test_agent_embed_dqn_and_ensemble_update_objectives():
    th.manual_seed(11)
    for agent_cls in (AgentEmbedDQN, AgentEnsembleDQN):
        args = Config()
        args.num_envs = 2
        args.if_discrete = True
        args.if_off_policy = True
        args.batch_size = 4
        args.lambda_fit_cum_r = 0.1
        agent = agent_cls(net_dims=[16, 16], state_dim=4, action_dim=5, gpu_id=-1, args=args)

        class _MiniBuf:
            def __init__(self, b):
                self.cur_size = 8
                self.ids0 = th.arange(b)
                self.ids1 = th.zeros(b, dtype=th.int64)
                self.cum_rewards = th.randn(8, 2)

            def sample(self, b):
                return (
                    th.randn(b, 4),
                    th.randint(0, 5, (b,)),
                    th.randn(b),
                    th.ones(b),
                    th.ones(b),
                    th.randn(b, 4),
                )

        obj_c, obj_a = agent.update_objectives(_MiniBuf(4), update_t=0)
        assert th.isfinite(th.tensor([obj_c, obj_a])).all()
