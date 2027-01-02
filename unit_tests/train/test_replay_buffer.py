import unittest
from unittest.mock import patch

import torch as th

from elegantrl.train.replay_buffer import ReplayBuffer


class TestReplayBuffer(unittest.TestCase):
    def test_uniform_sample_follows_time_across_wrap(self):
        buf = ReplayBuffer(max_size=4, state_dim=1, action_dim=1, gpu_id=-1, num_seqs=2)
        for start, stop in [(0, 4), (4, 6), (6, 8)]:
            values = th.arange(start, stop)[:, None] + th.tensor([0, 100])
            states = values.unsqueeze(-1)
            flags = th.ones_like(values)
            buf.update((states, states, values, flags, flags))

            # Visit every possible draw once, including both sequences.
            with patch.object(th, 'randint', return_value=th.arange(6)):
                state, action, reward, _, _, next_state = buf.sample(6)

            expected = [offset + i for offset in (0, 100) for i in range(stop - 4, stop - 1)]
            self.assertEqual(sorted(state.flatten().tolist()), expected)
            self.assertTrue(th.equal(next_state, state + 1))
            self.assertTrue(th.equal(action, state))
            self.assertTrue(th.equal(reward, state.flatten()))
            self.assertTrue(th.equal(state, buf.states[buf.ids0, buf.ids1]))

    def test_per_samples_valid_rows_across_wrap(self):
        # 8: all leaves of the sum tree are on one level. 10: on two levels.
        for max_size in (8, 10):
            for num_seqs in (1, 2):
                buf = ReplayBuffer(max_size=max_size, state_dim=1, action_dim=1, gpu_id=-1,
                                   num_seqs=num_seqs, if_use_per=True)
                for start in range(0, 30, 3):
                    stop = start + 3
                    values = th.arange(start, stop)[:, None] + th.arange(num_seqs) * 100
                    states = values.unsqueeze(-1)
                    flags = th.ones_like(values)
                    buf.update((states, states, values, flags, flags))

                    state, action, reward, _, _, next_state, _, is_index = buf.sample_for_per(200)

                    # every row except the newest one is drawn, in every sequence
                    oldest = max(0, stop - max_size)
                    expected = [seq * 100 + i for seq in range(num_seqs) for i in range(oldest, stop - 1)]
                    self.assertEqual(state.flatten().unique().tolist(), expected)
                    self.assertEqual(state.shape[0], 200)
                    self.assertTrue(th.equal(next_state, state + 1))
                    self.assertTrue(th.equal(action, state))
                    self.assertTrue(th.equal(reward, state.flatten()))
                    buf.td_error_update_for_per(is_index, th.ones(200))

    def test_per_follows_td_error(self):
        for num_seqs in (1, 2):
            buf = ReplayBuffer(max_size=10, state_dim=1, action_dim=1, gpu_id=-1, num_seqs=num_seqs, if_use_per=True)
            values = th.arange(7)[:, None] + th.arange(num_seqs) * 100
            states = values.unsqueeze(-1)
            flags = th.ones_like(values)
            buf.update((states, states, values, flags, flags))

            # row i has the TD error i + 1 in the first sequence and 6 - i in the second one
            *_, is_index = buf.sample_for_per(400)
            reward = buf.rewards[buf.ids0, buf.ids1]
            td_error = th.where(reward < 100, reward + 1, 106 - reward)
            buf.td_error_update_for_per(is_index, td_error)

            _, _, reward, _, _, _, is_weight, _ = buf.sample_for_per(80000)
            td_error = th.where(reward < 100, reward + 1, 106 - reward)
            probs = th.arange(1., 7.) ** buf.per_alpha
            for seq in range(num_seqs):
                is_seq = (reward >= 100) == bool(seq)
                count = th.stack([(td_error[is_seq] == i).sum() for i in range(1, 7)])
                self.assertEqual(count.sum().item(), 80000 // num_seqs)
                self.assertTrue(th.allclose(count / count.sum(), probs / probs.sum(), atol=1e-3))
            self.assertTrue(th.allclose(is_weight, (td_error ** buf.per_alpha) ** -buf.per_beta))
