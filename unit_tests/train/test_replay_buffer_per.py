import torch as th

from elegantrl.agents.AgentTD3 import AgentTD3
from elegantrl.train.config import Config
from elegantrl.train.replay_buffer import ReplayBuffer, SumTree


def _make_transition_batch(start, stop, num_seqs):
    values = th.arange(start, stop, dtype=th.float32)[:, None] + th.arange(num_seqs, dtype=th.float32) * 1000.0
    states = values.unsqueeze(-1)
    actions = th.zeros((stop - start, num_seqs, 1), dtype=th.float32)
    rewards = values.clone()
    undones = th.ones_like(values)
    unmasks = th.ones_like(values)
    return states, actions, rewards, undones, unmasks


def test_sum_tree_update_and_sampling_power_of_two():
    tree = SumTree(buf_len=8)

    tree.update_id(0, 4.0)
    assert th.isclose(tree.tree[0], th.tensor(4.0))

    probs = th.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    tree.update_ids(th.arange(8), probs)
    assert th.isclose(tree.tree[0], probs.sum())

    tree.update_id(3, 14.0)
    expected = probs.clone()
    expected[3] = 14.0
    assert th.isclose(tree.tree[0], expected.sum())

    leaf_id, leaf_val = tree.get_leaf_id_and_value(10.0)
    assert 7 <= leaf_id < 15
    assert leaf_val > 0.0

    th.manual_seed(0)
    indices, weights = tree.important_sampling(batch_size=16, beg=7, end=15, per_beta=0.4)
    assert indices.shape == (16,)
    assert weights.shape == (16,)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < 8
    assert th.isfinite(weights).all()
    assert (weights > 0).all()


def test_sum_tree_non_power_of_two_capacity():
    for buf_len in (3, 5, 10, 13):
        tree = SumTree(buf_len=buf_len)
        probs = th.arange(1, buf_len + 1, dtype=th.float32)
        tree.update_ids(th.arange(buf_len), probs)
        assert th.isclose(tree.tree[0], probs.sum())

        tree.update_id(buf_len - 1, float(buf_len * 2))
        expected = probs.clone()
        expected[-1] = float(buf_len * 2)
        assert th.isclose(tree.tree[0], expected.sum())

        th.manual_seed(buf_len)
        indices, weights = tree.important_sampling(
            batch_size=16,
            beg=tree.capacity - 1,
            end=tree.capacity - 1 + buf_len,
            per_beta=0.4,
        )
        assert int(indices.min()) >= 0
        assert int(indices.max()) < buf_len
        assert th.isfinite(weights).all()
        assert (weights > 0).all()


def test_replay_buffer_per_wraparound_multi_seq_and_td_update():
    max_size = 10
    num_seqs = 3
    batch_size = 12
    buf = ReplayBuffer(
        max_size=max_size,
        state_dim=1,
        action_dim=1,
        gpu_id=-1,
        num_seqs=num_seqs,
        if_use_per=True,
    )

    buf.update(_make_transition_batch(0, 6, num_seqs))
    assert buf.cur_size == 6
    for env_i in range(num_seqs):
        assert th.isclose(buf.sum_trees[env_i].tree[0], th.tensor(60.0))

    # Trigger wraparound: writes slots [6:10] and [0:2], new p = 2, cur_size = 10.
    buf.update(_make_transition_batch(6, 12, num_seqs))
    assert buf.if_full is True
    assert buf.p == 2
    assert buf.cur_size == max_size
    for env_i in range(num_seqs):
        assert th.isclose(buf.sum_trees[env_i].tree[0], th.tensor(100.0))

    th.manual_seed(42)
    states, actions, rewards, undones, unmasks, next_states, is_weights, is_indices = buf.sample_for_per(batch_size)
    assert states.shape == (batch_size, 1)
    assert actions.shape == (batch_size, 1)
    assert rewards.shape == (batch_size,)
    assert undones.shape == (batch_size,)
    assert unmasks.shape == (batch_size,)
    assert next_states.shape == (batch_size, 1)
    assert is_weights.shape == (batch_size,)
    assert is_indices.shape == (batch_size,)

    # Verify every sampled transition has its true chronological successor (state + 1)
    # and belongs to the expected sequence index without cross-env contamination.
    assert th.allclose(next_states, states + 1.0)
    expected_ids1 = th.arange(num_seqs).repeat_interleave(batch_size // num_seqs)
    assert th.equal(buf.ids1, expected_ids1)
    assert (buf.ids0 != (buf.p - 1) % buf.cur_size).all()

    # Verify td_error_update_for_per updates the exact sampled leaves in each sequence's SumTree
    # (supporting both 1D and (batch_size, 1) 2D td_errors) and keeps root equal to the leaf sum.
    td_errors = th.linspace(0.5, 2.5, batch_size).unsqueeze(1)
    buf.td_error_update_for_per(is_indices, td_errors)
    expected_probs = td_errors.reshape(-1).clamp(1e-8, 10).pow(buf.per_alpha)
    for env_i in range(num_seqs):
        tree = buf.sum_trees[env_i]
        beg = tree.capacity - 1
        sub_idx = is_indices[env_i * 4 : (env_i + 1) * 4]
        sub_prob = expected_probs[env_i * 4 : (env_i + 1) * 4]
        expected_leaves = th.full((buf.cur_size,), 10.0)
        expected_leaves[sub_idx] = sub_prob
        assert th.allclose(tree.tree[beg : beg + buf.cur_size], expected_leaves)
        assert th.isclose(tree.tree[0], expected_leaves.sum())


def test_replay_buffer_per_exact_full_and_repeated_wraparound():
    max_size = 8
    buf = ReplayBuffer(
        max_size=max_size,
        state_dim=1,
        action_dim=1,
        gpu_id=-1,
        num_seqs=2,
        if_use_per=True,
    )

    # Exact fill (p == 8, cur_size == 8), partial wrap (p == 4), then exact wrap (p == 8).
    for start, stop in [(0, 8), (8, 12), (12, 16)]:
        buf.update(_make_transition_batch(start, stop, num_seqs=2))
        th.manual_seed(start + 1)
        states, _, _, _, _, next_states, is_weights, is_indices = buf.sample_for_per(batch_size=16)
        assert states.shape == (16, 1)
        assert th.allclose(next_states, states + 1.0)
        assert th.isfinite(is_weights).all()
        assert int(is_indices.min()) >= 0
        assert int(is_indices.max()) < max_size


def test_replay_buffer_update_cum_rewards_wraparound():
    max_size = 8
    buf = ReplayBuffer(max_size=max_size, state_dim=1, action_dim=1, gpu_id=-1, num_seqs=2)
    buf.cum_rewards.fill_(-999.0)

    def fake_cum_rewards(rewards, undones):
        out = th.empty_like(rewards)
        running = th.zeros(rewards.shape[1], dtype=rewards.dtype, device=rewards.device)
        for t in range(rewards.shape[0] - 1, -1, -1):
            running = rewards[t] + 0.9 * running
            out[t] = running
        return out

    # Non-wrapped update: writes [0:4]
    buf.update(_make_transition_batch(0, 4, num_seqs=2))
    buf.update_cum_rewards(fake_cum_rewards)
    assert th.allclose(buf.cum_rewards[0:4], fake_cum_rewards(buf.rewards[0:4], buf.undones[0:4]))

    # Advance pointer to 6 (writes [4:6])
    buf.update(_make_transition_batch(4, 6, num_seqs=2))
    buf.update_cum_rewards(fake_cum_rewards)
    assert th.allclose(buf.cum_rewards[4:6], fake_cum_rewards(buf.rewards[4:6], buf.undones[4:6]))

    # Wraparound update of size 4: writes [6:8] then [0:2], new p = 2 (O(add_size) slice).
    prev_mid = buf.cum_rewards[2:6].clone()
    buf.update(_make_transition_batch(6, 10, num_seqs=2))
    buf.update_cum_rewards(fake_cum_rewards)

    chronological_r = th.cat((buf.rewards[6:8], buf.rewards[0:2]), dim=0)
    chronological_u = th.cat((buf.undones[6:8], buf.undones[0:2]), dim=0)
    expected = fake_cum_rewards(chronological_r, chronological_u)
    assert th.allclose(buf.cum_rewards[6:8], expected[:2])
    assert th.allclose(buf.cum_rewards[0:2], expected[2:])
    assert th.allclose(buf.cum_rewards[2:6], prev_mid)
    assert (buf.cum_rewards != -999.0).all()

    # Full-capacity wraparound update of size == max_size when p == 2 (wraps across [2:8] and [0:2]).
    buf.update(_make_transition_batch(10, 18, num_seqs=2))
    assert buf.p == 2
    buf.update_cum_rewards(fake_cum_rewards)
    chronological_r = th.cat((buf.rewards[2:8], buf.rewards[0:2]), dim=0)
    chronological_u = th.cat((buf.undones[2:8], buf.undones[0:2]), dim=0)
    expected_full_wrap = fake_cum_rewards(chronological_r, chronological_u)
    assert th.allclose(buf.cum_rewards[2:8], expected_full_wrap[:6])
    assert th.allclose(buf.cum_rewards[0:2], expected_full_wrap[6:])


def test_replay_buffer_per_end_to_end_with_agent_td3():
    env_args = {
        "env_name": "DummyVecEnv",
        "num_envs": 2,
        "max_step": 16,
        "state_dim": 3,
        "action_dim": 1,
        "if_discrete": False,
    }
    args = Config(agent_class=AgentTD3, env_class=None, env_args=env_args)
    args.if_use_per = True
    args.batch_size = 8
    args.buffer_init_size = 4
    args.buffer_size = 10
    args.repeat_times = 1.0
    args.net_dims = [16, 16]
    args.gpu_id = -1

    agent = AgentTD3(net_dims=args.net_dims, state_dim=3, action_dim=1, gpu_id=-1, args=args)
    agent.last_state = th.zeros((2, 3), dtype=th.float32)
    buf = ReplayBuffer(
        max_size=args.buffer_size,
        state_dim=3,
        action_dim=1,
        gpu_id=-1,
        num_seqs=2,
        if_use_per=True,
        args=args,
    )

    # Two updates: fill 6 rows, then wrap 6 rows on non-power-of-2 max_size=10.
    for step_offset in (0, 6):
        batch = _make_transition_batch(step_offset, step_offset + 6, num_seqs=2)
        states = th.randn((6, 2, 3))
        buf.update((states, batch[1], batch[2], batch[3], batch[4]))
        obj_c, obj_a = agent.update_net(buf)
        assert th.isfinite(th.tensor(obj_c))
        assert th.isfinite(th.tensor(obj_a))
        for tree in buf.sum_trees:
            beg = tree.capacity - 1
            assert th.isclose(tree.tree[0], tree.tree[beg : beg + buf.cur_size].sum())


def test_sum_tree_wraparound_low_valid_priority_and_o_add_size_cum_rewards():
    # Regression test: older valid leaves have priority 1.0 while invalid_id has priority 10.0.
    buf = ReplayBuffer(max_size=10, state_dim=2, action_dim=1, gpu_id=-1, num_seqs=1, if_use_per=True)
    buf.update(_make_transition_batch(0, 10, num_seqs=1))
    buf.update(_make_transition_batch(10, 12, num_seqs=1))  # p=2, invalid_id=1
    tree = buf.sum_trees[0]
    probs = th.ones(10, dtype=th.float32)
    probs[1] = 10.0
    tree.update_ids(th.arange(10, dtype=th.long), probs)

    invalid_id = (buf.p - 1) % buf.cur_size
    assert invalid_id == 1
    beg = tree.capacity - 1
    end = beg + buf.cur_size
    indices, weights = tree.important_sampling(2000, beg, end, per_beta=0.4, invalid_id=invalid_id)
    assert (indices != invalid_id).all()
    sampled_set = set(indices.tolist())
    expected_valid = set(range(10)) - {invalid_id}
    assert sampled_set == expected_valid
    assert th.isfinite(weights).all() and (weights > 0).all()

    # Verify update_cum_rewards only touches the O(add_size) newly written wrapped rows.
    seen_lens = []

    def tracking_cum(rewards, undones):
        seen_lens.append(rewards.shape[0])
        return rewards * 2.0

    buf.cum_rewards.fill_(-999.0)
    buf.update(_make_transition_batch(12, 15, num_seqs=1))  # non-wrapped [2:5], p=5
    buf.update(_make_transition_batch(15, 23, num_seqs=1))  # wraps 5 rows at [5:10] and 3 rows at [0:3], p=3
    assert buf.p == 3 and buf.add_size == 8
    buf.update_cum_rewards(tracking_cum)
    assert seen_lens == [8]
    assert th.allclose(buf.cum_rewards[5:10], buf.rewards[5:10] * 2.0)
    assert th.allclose(buf.cum_rewards[0:3], buf.rewards[0:3] * 2.0)
    assert (buf.cum_rewards[3:5] == -999.0).all()
