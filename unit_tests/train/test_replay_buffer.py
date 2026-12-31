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
