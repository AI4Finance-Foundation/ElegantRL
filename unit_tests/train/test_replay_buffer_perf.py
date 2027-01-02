import math
import warnings

import pytest
import torch as th

from elegantrl.train.replay_buffer import ReplayBuffer, SumTree


def _ref_cum_rewards(rewards: th.Tensor, undones: th.Tensor, gamma: float = 0.99) -> th.Tensor:
    out = th.empty_like(rewards)
    next_v = th.zeros(rewards.shape[1], dtype=rewards.dtype)
    for t in range(rewards.shape[0] - 1, -1, -1):
        next_v = rewards[t] + undones[t] * gamma * next_v
        out[t] = next_v
    return out


def test_update_cum_rewards_exact_across_wraparound():
    for max_size in (8, 10):
        for num_seqs in (1, 3):
            for add_size in (1, 3, 4, 5):
                buf = ReplayBuffer(max_size=max_size, state_dim=2, action_dim=1, gpu_id=-1, num_seqs=num_seqs)
                # Sentinel value in cum_rewards to catch unintended overwrites of untouched slots
                buf.cum_rewards.fill_(-999.0)
                written_history = []  # list of physical slot indices written so far

                for step in range(6):
                    base_val = step * 100.0
                    states = th.arange(add_size, dtype=th.float32).view(add_size, 1, 1).expand(add_size, num_seqs, 2).clone() + base_val
                    actions = th.zeros((add_size, num_seqs, 1))
                    rewards = th.arange(add_size, dtype=th.float32).view(add_size, 1).expand(add_size, num_seqs).clone() + base_val
                    undones = th.where((th.arange(add_size).view(add_size, 1) % 3) == 2, 0.0, 1.0).expand(add_size, num_seqs).clone()
                    unmasks = th.ones((add_size, num_seqs))

                    p_before = buf.p
                    buf.update((states, actions, rewards, undones, unmasks))

                    # Compute ground-truth slots touched by this update
                    if p_before + add_size > max_size:
                        tail_len = max_size - p_before
                        slots = list(range(p_before, max_size)) + list(range(0, add_size - tail_len))
                    else:
                        slots = list(range(p_before, p_before + add_size))
                    written_history.extend(slots)
                    recent_slots = written_history[-add_size:]

                    # Expected values on recent_slots chronologically
                    recent_r = th.stack([buf.rewards[idx] for idx in recent_slots], dim=0)
                    recent_u = th.stack([buf.undones[idx] for idx in recent_slots], dim=0)
                    expected_recent = _ref_cum_rewards(recent_r, recent_u)

                    sentinel_slots = [i for i in range(max_size) if i not in recent_slots]
                    sentinel_snapshot = buf.cum_rewards[sentinel_slots].clone() if sentinel_slots else None

                    buf.update_cum_rewards(lambda rewards, undones: _ref_cum_rewards(rewards, undones))

                    for k, slot_idx in enumerate(recent_slots):
                        assert th.allclose(buf.cum_rewards[slot_idx], expected_recent[k], atol=1e-6), (
                            f"max_size={max_size}, num_seqs={num_seqs}, add_size={add_size}, step={step}, slot={slot_idx}"
                        )
                    if sentinel_slots:
                        assert th.equal(buf.cum_rewards[sentinel_slots], sentinel_snapshot)

    # Edge case: add_size == 0 is a safe no-op
    buf0 = ReplayBuffer(max_size=4, state_dim=1, action_dim=1, gpu_id=-1, num_seqs=1)
    buf0.update((th.ones(2, 1, 1), th.ones(2, 1, 1), th.ones(2, 1), th.ones(2, 1), th.ones(2, 1)))
    buf0.add_size = 0
    called = []
    buf0.update_cum_rewards(lambda rewards, undones: called.append(1))
    assert called == []


@pytest.mark.parametrize("if_use_per", [False, True])
@pytest.mark.parametrize("if_discrete", [False, True])
@pytest.mark.parametrize("wrap", [False, True])
def test_save_or_load_history_wraparound_and_per_recovery(tmp_path, if_use_per, if_discrete, wrap):
    max_size = 10
    num_seqs = 2
    state_dim = 4
    action_dim = 3
    buf = ReplayBuffer(
        max_size=max_size,
        state_dim=state_dim,
        action_dim=1 if if_discrete else action_dim,
        gpu_id=-1,
        num_seqs=num_seqs,
        if_use_per=if_use_per,
        if_discrete=if_discrete,
    )

    total_steps = 18 if wrap else 6
    step_chunk = 3
    for start in range(0, total_steps, step_chunk):
        stop = start + step_chunk
        vals = th.arange(start, stop, dtype=th.float32)[:, None] + th.arange(num_seqs) * 100.0
        states = vals.unsqueeze(-1).expand(-1, -1, state_dim).clone()
        if if_discrete:
            actions = (th.arange(start, stop)[:, None] % action_dim).to(th.uint8)
        else:
            actions = th.full((step_chunk, num_seqs, action_dim), float(start))
        rewards = vals.clone()
        undones = th.ones_like(vals)
        unmasks = th.ones_like(vals)
        buf.update((states, actions, rewards, undones, unmasks))

    with warnings.catch_warnings(record=True) as w_save:
        warnings.simplefilter("always")
        buf.save_or_load_history(str(tmp_path), if_save=True)
    assert len(w_save) == 0

    restored = ReplayBuffer(
        max_size=max_size,
        state_dim=state_dim,
        action_dim=1 if if_discrete else action_dim,
        gpu_id=-1,
        num_seqs=num_seqs,
        if_use_per=if_use_per,
        if_discrete=if_discrete,
    )
    with warnings.catch_warnings(record=True) as w_load:
        warnings.simplefilter("always")
        restored.save_or_load_history(str(tmp_path), if_save=False)
    assert len(w_load) == 0

    assert restored.cur_size == buf.cur_size
    assert restored.p == restored.cur_size
    assert restored.if_full == buf.if_full
    if buf.cur_size == buf.p:
        exp_states = buf.states[: buf.cur_size]
        exp_actions = buf.actions[: buf.cur_size]
        exp_rewards = buf.rewards[: buf.cur_size]
        exp_undones = buf.undones[: buf.cur_size]
    else:
        exp_states = th.cat((buf.states[buf.p : buf.cur_size], buf.states[0 : buf.p]), dim=0)
        exp_actions = th.cat((buf.actions[buf.p : buf.cur_size], buf.actions[0 : buf.p]), dim=0)
        exp_rewards = th.cat((buf.rewards[buf.p : buf.cur_size], buf.rewards[0 : buf.p]), dim=0)
        exp_undones = th.cat((buf.undones[buf.p : buf.cur_size], buf.undones[0 : buf.p]), dim=0)
    assert th.equal(restored.states[: restored.cur_size], exp_states)
    assert th.equal(restored.actions[: restored.cur_size], exp_actions)
    assert th.equal(restored.rewards[: restored.cur_size], exp_rewards)
    assert th.equal(restored.undones[: restored.cur_size], exp_undones)

    if if_use_per:
        state, action, reward, _, _, next_state, is_weight, is_index = restored.sample_for_per(200)
        assert th.isfinite(is_weight).all()
        oldest = max(0, total_steps - max_size)
        expected = [seq * 100.0 + i for seq in range(num_seqs) for i in range(oldest, total_steps - 1)]
        assert sorted(state[:, 0].unique().tolist()) == expected
        assert th.allclose(next_state, state + 1.0)
        # Updating TD errors after reload works cleanly
        restored.td_error_update_for_per(is_index, th.rand(200) + 0.1)
        _, _, _, _, _, _, w2, _ = restored.sample_for_per(64)
        assert th.isfinite(w2).all()


@pytest.mark.parametrize("buf_len", [1, 2, 3, 4, 8, 10, 33])
@pytest.mark.parametrize("batch_size", [0, 1, 16, 300])
def test_sumtree_exactness_and_zero_right_subtree_protection(buf_len, batch_size):
    st = SumTree(buf_len=buf_len)
    # All-zero tree returns finite unit weights safely
    idx_empty, w_empty = st.important_sampling(batch_size, data_len=buf_len, per_beta=0.4)
    assert idx_empty.shape == (batch_size,) and w_empty.shape == (batch_size,)
    if batch_size > 0:
        assert th.equal(w_empty, th.ones(batch_size))

    # Populate all leaves except last with varied positive priorities
    if buf_len > 1:
        probs = th.arange(1, buf_len, dtype=th.float32)
        st.update_ids(th.arange(buf_len - 1), probs)
        assert math.isfinite(st._min_prob) and st._min_prob == pytest.approx(1.0)

    vals = th.rand(batch_size) * float(st.tree[0])
    leaf_ids = st.get_leaf_ids(vals)
    assert leaf_ids.shape == (batch_size,)
    if batch_size > 0 and buf_len > 1:
        assert int(leaf_ids.min()) >= buf_len - 1
        assert int(leaf_ids.max()) < buf_len - 1 + (buf_len - 1)

    # Test min_prob tracking when current min leaf increases (dirty rescan) or becomes zero
    if buf_len >= 4:
        st.update_ids([0, 1, 2], [0.25, 2.0, 5.0])
        _, w1 = st.important_sampling(32, data_len=buf_len, per_beta=0.4)
        assert th.isfinite(w1).all()
        # Raise leaf 0 above 2.0 -> triggers dirty rescan -> new min becomes 2.0
        st.update_ids([0], [3.0])
        _, w2 = st.important_sampling(32, data_len=buf_len, per_beta=0.4)
        assert th.isfinite(w2).all()
        # Verify exact IS weight formula on every leaf in [0, buf_len - 1)
        leaves = st.tree[buf_len - 1 : buf_len - 1 + buf_len]
        expected_min = leaves[: buf_len - 1].min().item()
        assert st._min_prob == pytest.approx(expected_min, rel=1e-6)
        # Zero out current min leaf 1 -> new min becomes 3.0
        st.update_ids([1], [0.0])
        _, w3 = st.important_sampling(32, data_len=buf_len, per_beta=0.4)
        assert th.isfinite(w3).all()
        assert st._min_prob == pytest.approx(3.0, rel=1e-6)


def test_replay_buffer_sample_flat_gather_matches_2d_indexing():
    for if_discrete in (False, True):
        buf = ReplayBuffer(
            max_size=12,
            state_dim=3,
            action_dim=1 if if_discrete else 2,
            gpu_id=-1,
            num_seqs=3,
            if_use_per=False,
            if_discrete=if_discrete,
        )
        states = th.arange(15 * 3 * 3, dtype=th.float32).view(15, 3, 3)
        actions = th.randint(0, 5, (15, 3)).to(th.uint8) if if_discrete else th.randn(15, 3, 2)
        rewards = th.randn(15, 3)
        undones = th.ones(15, 3)
        unmasks = th.ones(15, 3)
        buf.update((states, actions, rewards, undones, unmasks))

        s, a, r, u, m, ns = buf.sample(32)
        assert th.equal(s, buf.states[buf.ids0, buf.ids1])
        assert th.equal(ns, buf.states[(buf.ids0 + 1) % buf.cur_size, buf.ids1])
        assert th.equal(a, buf.actions[buf.ids0, buf.ids1])
        assert th.equal(r, buf.rewards[buf.ids0, buf.ids1])
        assert th.equal(u, buf.undones[buf.ids0, buf.ids1])
        assert th.equal(m, buf.unmasks[buf.ids0, buf.ids1])
