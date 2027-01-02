import os
import math
import torch as th
from typing import Tuple

from .config import Config

TEN = th.Tensor


class ReplayBuffer:  # for off-policy
    def __init__(self,
                 max_size: int,
                 state_dim: int,
                 action_dim: int,
                 gpu_id: int = 0,
                 num_seqs: int = 1,
                 if_use_per: bool = False,
                 if_discrete: bool = False,
                 args: Config = Config()):
        self.p = 0  # pointer
        self.if_full = False
        self.cur_size = 0
        self.add_size = 0
        self.max_size = max_size
        self.num_seqs = num_seqs
        self.device = th.device(f"cuda:{gpu_id}" if (th.cuda.is_available() and (gpu_id >= 0)) else "cpu")

        """The struction of ReplayBuffer (for example, num_seqs = num_workers * num_envs == 2*4 = 8
        ReplayBuffer:
        worker0 for env0:   sequence of sub_env0.0  self.states  = TEN[s, s, ..., s, ..., s]     
                                                    self.actions = TEN[a, a, ..., a, ..., a]   
                                                    self.rewards = TEN[r, r, ..., r, ..., r]   
                                                    self.undones = TEN[d, d, ..., d, ..., d]
                                                    self.unmasks = TEN[m, m, ..., m, ..., m]
                                                                          <-----max_size----->
                                                                          <-cur_size->
                                                                                     ↑ pointer
                            sequence of sub_env0.1  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
                            sequence of sub_env0.2  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
                            sequence of sub_env0.3  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
        worker1 for env1:   sequence of sub_env1.0  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
                            sequence of sub_env1.1  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
                            sequence of sub_env1.2  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
                            sequence of sub_env1.3  s, s, ..., s    a, a, ..., a    r, r, ..., r    d, d, ..., d
        
        D: done=True
        d: done=False
        sequence of transition: s-a-r-d, s-a-r-d, s-a-r-D  s-a-r-d, s-a-r-d, s-a-r-d, s-a-r-d, s-a-r-D  s-a-r-d, ...
                                <------trajectory------->  <----------trajectory--------------------->  <-----------
        """
        assert (action_dim < 256) or (not if_discrete)  # if_discrete==True, then action_dim < 256
        self.states = th.empty((max_size, num_seqs, state_dim), dtype=th.float32, device=self.device)
        self.actions = th.empty((max_size, num_seqs, action_dim), dtype=th.float32, device=self.device) \
            if not if_discrete else th.empty((max_size, num_seqs), dtype=th.uint8, device=self.device)
        self.rewards = th.empty((max_size, num_seqs), dtype=th.float32, device=self.device)
        self.undones = th.empty((max_size, num_seqs), dtype=th.float32, device=self.device)
        self.unmasks = th.empty((max_size, num_seqs), dtype=th.float32, device=self.device)

        self.cum_rewards = th.empty_like(self.rewards)
        self.ids0 = th.tensor((), dtype=th.long, device=self.device)
        self.ids1 = th.tensor((), dtype=th.long, device=self.device)

        self.if_use_per = if_use_per
        if if_use_per:
            self.sum_trees = [SumTree(buf_len=max_size) for _ in range(num_seqs)]
            self.per_alpha = getattr(args, 'per_alpha', 0.6)  # alpha = (Uniform:0, Greedy:1)
            self.per_beta = getattr(args, 'per_beta', 0.4)  # alpha = (Uniform:0, Greedy:1)
            """PER.  Prioritized Experience Replay. Section 4
            alpha, beta = 0.7, 0.5 for rank-based variant
            alpha, beta = 0.6, 0.4 for proportional variant
            """
        else:
            self.sum_trees = None
            self.per_alpha = None
            self.per_beta = None

    def update(self, items: Tuple[TEN, ...]):
        states, actions, rewards, undones, unmasks = items
        # assert states.shape[1:] == (num_envs, state_dim)
        # assert actions.shape[1:] == (num_envs, action_dim if if_discrete else 1)
        # assert rewards.shape[1:] == (num_envs,)
        # assert undones.shape[1:] == (num_envs,)
        # assert unmasks.shape[1:] == (num_envs,)
        self.add_size = rewards.shape[0]

        beg = self.p
        p = self.p + self.add_size  # pointer
        if p > self.max_size:
            self.if_full = True
            p0 = self.p
            p1 = self.max_size
            p2 = self.max_size - self.p
            p = p - self.max_size

            self.states[p0:p1], self.states[0:p] = states[:p2], states[-p:]
            self.actions[p0:p1], self.actions[0:p] = actions[:p2], actions[-p:]
            self.rewards[p0:p1], self.rewards[0:p] = rewards[:p2], rewards[-p:]
            self.undones[p0:p1], self.undones[0:p] = undones[:p2], undones[-p:]
            self.unmasks[p0:p1], self.unmasks[0:p] = unmasks[:p2], unmasks[-p:]
        else:
            self.states[self.p:p] = states
            self.actions[self.p:p] = actions
            self.rewards[self.p:p] = rewards
            self.undones[self.p:p] = undones
            self.unmasks[self.p:p] = unmasks

        if self.if_use_per:
            '''data_ids for single env'''
            # `beg - 1` was the newest row until now, so it starts to be sampled here
            if self.add_size > 0:
                start = max(beg - 1, 0)
                end = beg + self.add_size
                max_size = self.max_size
                data_ids_list = [i % max_size for i in range(start, end)]
                pos_ids = data_ids_list[:-1]
                zero_ids = (data_ids_list[-1],)  # the newest row has no next_state yet
                self._update_sum_trees_uniform(pos_ids, zero_ids, 10.0)

        self.p = p
        self.cur_size = self.max_size if self.if_full else self.p

    def _update_sum_trees_uniform(self, pos_ids, zero_ids, prob_val: float):
        """Apply initial priority to newly samplable rows and 0.0 to the newest row in one lockstep pass."""
        trees = self.sum_trees
        if not trees:
            return
        off = trees[0].buf_len - 1
        parents = set()
        for st in trees:
            mv = st._mv
            max_written = st._max_written_len
            min_prob = st._min_prob
            min_idx = st._min_idx
            for d in pos_ids:
                i = d + off
                mv[i] = prob_val
                if d + 1 > max_written:
                    max_written = d + 1
                if prob_val < min_prob:
                    min_prob = mv[i]
                    min_idx = d
                elif d == min_idx:
                    st._min_dirty = True
                if i > 0:
                    parents.add((i - 1) >> 1)
            for d in zero_ids:
                i = d + off
                mv[i] = 0.0
                if d + 1 > max_written:
                    max_written = d + 1
                if d == min_idx:
                    st._min_dirty = True
                if i > 0:
                    parents.add((i - 1) >> 1)
            st._max_written_len = max_written
            st._min_prob = min_prob
            st._min_idx = min_idx

        if not parents:
            return
        depth = trees[0].depth
        mvs = [st._mv for st in trees]
        for _ in range(depth):
            if not parents:
                break
            next_parents = {(i - 1) >> 1 for i in parents if i > 0}
            for mv in mvs:
                for i in parents:
                    l = (i << 1) + 1
                    mv[i] = mv[l] + mv[l + 1]
            parents = next_parents

    def _gather_transitions(self, ids0: TEN, ids1: TEN, next_ids: TEN) -> Tuple[TEN, TEN, TEN, TEN, TEN, TEN]:
        flat_ids = ids0 * self.num_seqs + ids1
        next_flat = next_ids * self.num_seqs + ids1
        return (
            self.states.view(-1, self.states.shape[-1]).index_select(0, flat_ids),
            self.actions.view(-1, self.actions.shape[-1]).index_select(0, flat_ids)
            if self.actions.ndim == 3 else self.actions.view(-1).index_select(0, flat_ids),
            self.rewards.view(-1).index_select(0, flat_ids),
            self.undones.view(-1).index_select(0, flat_ids),
            self.unmasks.view(-1).index_select(0, flat_ids),
            self.states.view(-1, self.states.shape[-1]).index_select(0, next_flat),  # next_state
        )

    def sample(self, batch_size: int) -> Tuple[TEN, TEN, TEN, TEN, TEN, TEN]:
        sample_len = self.cur_size - 1

        ids = th.randint(sample_len * self.num_seqs, size=(batch_size,), requires_grad=False, device=self.device)
        ids0 = th.fmod(ids, sample_len)
        if self.p != self.cur_size:
            # After wraparound, p points to the oldest row. Only the newest lacks a successor.
            ids0 = (ids0 + self.p) % self.cur_size
            next_ids = (ids0 + 1) % self.cur_size
        else:
            next_ids = ids0 + 1
        self.ids0 = ids0
        self.ids1 = ids1 = th.div(ids, sample_len, rounding_mode='floor')  # ids // sample_len

        return self._gather_transitions(ids0, ids1, next_ids)

    def sample_for_per(self, batch_size: int) -> Tuple[TEN, TEN, TEN, TEN, TEN, TEN, TEN, TEN]:
        '''get is_indices, is_weights'''
        assert batch_size % self.num_seqs == 0
        sub_batch_size = batch_size // self.num_seqs
        if self.num_seqs == 1:
            is_indices, is_weights = self.sum_trees[0].important_sampling(sub_batch_size, self.cur_size, self.per_beta)
            is_indices = is_indices.to(self.device)
            is_weights = is_weights.to(self.device)
        else:
            is_indices_list: list = []
            is_weights_list: list = []
            cur_size = self.cur_size
            per_beta = self.per_beta
            for env_i, sum_tree in enumerate(self.sum_trees):
                _is_indices, _is_weights = sum_tree.important_sampling(sub_batch_size, cur_size, per_beta)
                is_indices_list.append(_is_indices + cur_size * env_i)
                is_weights_list.append(_is_weights)

            is_indices = th.hstack(is_indices_list).to(self.device)
            is_weights = th.hstack(is_weights_list).to(self.device)

        self.ids0 = ids0 = th.fmod(is_indices, self.cur_size)  # is_indices % cur_size
        self.ids1 = ids1 = th.div(is_indices, self.cur_size, rounding_mode='floor')  # is_indices // cur_size
        next_ids = (ids0 + 1) % self.cur_size
        return (
            *self._gather_transitions(ids0, ids1, next_ids),
            is_weights,  # important sampling weights
            is_indices,  # important sampling indices
        )

    def td_error_update_for_per(self, is_indices: TEN, td_error: TEN):  # td_error = (q-q).detach_().abs()
        prob_cpu = td_error.clamp(1e-8, 10).pow(self.per_alpha).cpu()
        data_ids_cpu = th.fmod(is_indices, self.cur_size).cpu()
        batch_size = td_error.shape[0]
        sub_batch_size = batch_size // self.num_seqs
        data_ids_list = data_ids_cpu.tolist()
        prob_list = prob_cpu.tolist()
        for env_i, sum_tree in enumerate(self.sum_trees):
            slice_i = env_i * sub_batch_size
            slice_j = slice_i + sub_batch_size
            sum_tree.update_ids(data_ids_list[slice_i:slice_j], prob_list[slice_i:slice_j])

    def save_or_load_history(self, cwd: str, if_save: bool):
        item_names = (
            (self.states, "states"),
            (self.actions, "actions"),
            (self.rewards, "rewards"),
            (self.undones, "undones"),
        )

        if if_save:
            for item, name in item_names:
                if self.cur_size == self.p:
                    buf_item = item[:self.cur_size]
                else:
                    tail = self.cur_size - self.p
                    buf_item = th.empty((self.cur_size, *item.shape[1:]), dtype=item.dtype, device=item.device)
                    buf_item[:tail].copy_(item[self.p:self.cur_size])
                    buf_item[tail:].copy_(item[0:self.p])
                file_path = f"{cwd}/replay_buffer_{name}.pth"
                print(f"| buffer.save_or_load_history(): Save {file_path}", flush=True)
                th.save(buf_item, file_path)
                del buf_item

        elif all([os.path.isfile(f"{cwd}/replay_buffer_{name}.pth") for item, name in item_names]):
            max_sizes = []
            for item, name in item_names:
                file_path = f"{cwd}/replay_buffer_{name}.pth"
                print(f"| buffer.save_or_load_history(): Load {file_path}", flush=True)
                buf_item = th.load(file_path, map_location=self.device, weights_only=True)

                max_size = buf_item.shape[0]
                assert max_size <= self.max_size
                item[:max_size] = buf_item
                max_sizes.append(max_size)
                del buf_item
            assert all([max_size == max_sizes[0] for max_size in max_sizes])
            self.cur_size = self.p = max_sizes[0]
            self.if_full = self.cur_size == self.max_size
            if self.if_use_per:
                self.sum_trees = [SumTree(buf_len=self.max_size) for _ in range(self.num_seqs)]
                if self.cur_size > 1:
                    pos_ids = list(range(self.cur_size - 1))
                    zero_ids = (self.cur_size - 1,)
                    self._update_sum_trees_uniform(pos_ids, zero_ids, 10.0)

    def update_cum_rewards(self, get_cumulative_rewards):
        if self.add_size <= 0:
            return
        if self.p == 0 or self.p >= self.add_size:
            p1 = self.max_size if self.p == 0 else self.p
            p0 = p1 - self.add_size
            cum_rewards = get_cumulative_rewards(rewards=self.rewards[p0:p1, :],
                                                 undones=self.undones[p0:p1, :])
            self.cum_rewards[p0:p1, :] = cum_rewards
        else:
            tail_len = self.add_size - self.p
            p0 = self.max_size - tail_len
            rewards = th.cat((self.rewards[p0:self.max_size, :], self.rewards[0:self.p, :]), dim=0)
            undones = th.cat((self.undones[p0:self.max_size, :], self.undones[0:self.p, :]), dim=0)
            cum_rewards = get_cumulative_rewards(rewards=rewards, undones=undones)
            self.cum_rewards[p0:self.max_size, :] = cum_rewards[:tail_len, :]
            self.cum_rewards[0:self.p, :] = cum_rewards[tail_len:, :]


class SumTree:
    """ BinarySearchTree for PER (SumTree)
    Contributor: GitHub GyChou, GitHub MissIsSipPiu
    Reference: https://github.com/kaixindelele/DRLib/tree/main/algos/pytorch/td3_sp
    Reference: https://github.com/jaromiru/AI-blog/blob/master/SumTree.py
    """

    def __init__(self, buf_len: int):
        self.buf_len = buf_len  # replay buffer len
        self.max_len = (buf_len - 1) + buf_len  # parent_nodes_num + leaf_nodes_num
        self.depth = math.ceil(math.log2(buf_len))  # steps from the root to the deepest leaf
        self.min_leaf_depth = buf_len.bit_length() - 1  # exact depth of shallowest leaf

        self.tree = th.zeros(self.max_len, dtype=th.float32)
        self._mv = memoryview(self.tree.numpy())
        self._min_prob = float('inf')
        self._min_idx = -1
        self._min_dirty = False
        self._max_written_len = 0

    def update_ids(self, data_ids: TEN, prob: TEN = 10.):  # 10 is max_prob
        ids_list = data_ids.tolist() if isinstance(data_ids, th.Tensor) else data_ids
        n = len(ids_list)
        if n == 0:
            return
        mv = self._mv
        off = self.buf_len - 1
        max_written = self._max_written_len
        min_prob = self._min_prob
        min_idx = self._min_idx
        parents = set()

        if isinstance(prob, th.Tensor):
            if prob.ndim == 0:
                p_val = float(prob.item())
                for d in set(ids_list):
                    i = d + off
                    mv[i] = p_val
                    stored = mv[i]
                    if d + 1 > max_written:
                        max_written = d + 1
                    if stored > 0.0:
                        if stored < min_prob:
                            min_prob = stored
                            min_idx = d
                        elif d == min_idx:
                            self._min_dirty = True
                    elif d == min_idx:
                        self._min_dirty = True
                    while i > 0:
                        i = (i - 1) >> 1
                        l = (i << 1) + 1
                        mv[i] = mv[l] + mv[l + 1]
                self._max_written_len = max_written
                self._min_prob = min_prob
                self._min_idx = min_idx
                return
            p_list = prob.tolist()
            if isinstance(p_list, (int, float)):
                p_list = [p_list] * n
            for d, p in zip(ids_list, p_list):
                i = d + off
                mv[i] = p
                stored = mv[i]
                if d + 1 > max_written:
                    max_written = d + 1
                if stored > 0.0:
                    if stored < min_prob:
                        min_prob = stored
                        min_idx = d
                    elif d == min_idx:
                        self._min_dirty = True
                elif d == min_idx:
                    self._min_dirty = True
                if i > 0:
                    parents.add((i - 1) >> 1)
        elif isinstance(prob, (int, float)):
            p_val = float(prob)
            if n <= 16:
                for d in set(ids_list):
                    i = d + off
                    mv[i] = p_val
                    stored = mv[i]
                    if d + 1 > max_written:
                        max_written = d + 1
                    if stored > 0.0:
                        if stored < min_prob:
                            min_prob = stored
                            min_idx = d
                        elif d == min_idx:
                            self._min_dirty = True
                    elif d == min_idx:
                        self._min_dirty = True
                    while i > 0:
                        i = (i - 1) >> 1
                        l = (i << 1) + 1
                        mv[i] = mv[l] + mv[l + 1]
                self._max_written_len = max_written
                self._min_prob = min_prob
                self._min_idx = min_idx
                return
            for d in ids_list:
                i = d + off
                mv[i] = p_val
                stored = mv[i]
                if d + 1 > max_written:
                    max_written = d + 1
                if stored > 0.0:
                    if stored < min_prob:
                        min_prob = stored
                        min_idx = d
                    elif d == min_idx:
                        self._min_dirty = True
                elif d == min_idx:
                    self._min_dirty = True
                if i > 0:
                    parents.add((i - 1) >> 1)
        else:
            for d, p in zip(ids_list, prob):
                i = d + off
                mv[i] = p
                stored = mv[i]
                if d + 1 > max_written:
                    max_written = d + 1
                if stored > 0.0:
                    if stored < min_prob:
                        min_prob = stored
                        min_idx = d
                    elif d == min_idx:
                        self._min_dirty = True
                elif d == min_idx:
                    self._min_dirty = True
                if i > 0:
                    parents.add((i - 1) >> 1)

        self._max_written_len = max_written
        self._min_prob = min_prob
        self._min_idx = min_idx
        for _ in range(self.depth):
            if not parents:
                break
            next_parents = set()
            for i in parents:
                l = (i << 1) + 1
                mv[i] = mv[l] + mv[l + 1]
                if i > 0:
                    next_parents.add((i - 1) >> 1)
            parents = next_parents

    def get_leaf_ids(self, values: TEN) -> TEN:
        """Tree structure and array storage:

        Tree index:
              0       -> storing priority sum
            |  |
          1     2
         | |   | |
        3  4  5  6    -> storing priority for transitions
        ARY type for storing: [0, 1, 2, 3, 4, 5, 6]
        """
        vals = values.tolist()
        n = len(vals)
        if n == 0:
            return th.empty(0, dtype=th.long)
        buf_m1 = self.buf_len - 1
        if n <= 256:
            mv = self._mv
            out = []
            append = out.append
            for v in vals:
                idx = 0
                while idx < buf_m1:
                    l = (idx << 1) + 1
                    l_sum = mv[l]
                    # never walk into an empty right child because of a rounding error
                    if v < l_sum or mv[l + 1] <= 0.0:
                        idx = l
                    else:
                        v -= l_sum
                        idx = l + 1
                append(idx)
            return th.tensor(out, dtype=th.long)

        tree = self.tree
        max_idx = self.max_len - 1
        ids = th.zeros(values.shape, dtype=th.long)
        for _ in range(self.min_leaf_depth):
            l_ids = (ids << 1) + 1
            l_sum = tree[l_ids]
            go_left = (values < l_sum) | (tree[l_ids + 1] <= 0)
            ids = th.where(go_left, l_ids, l_ids + 1)
            values = th.where(go_left, values, values - l_sum)
        rem = self.depth - self.min_leaf_depth
        if rem > 0:
            is_leaf = ids >= buf_m1
            active = (~is_leaf).nonzero(as_tuple=False).squeeze(1)
            for lvl in range(rem):
                if active.numel() == 0:
                    break
                a_ids = ids[active]
                a_vals = values[active]
                l_ids = (a_ids << 1) + 1
                r_ids = (l_ids + 1).clamp_max(max_idx)
                l_sum = tree[l_ids]
                go_left = (a_vals < l_sum) | (tree[r_ids] <= 0)
                ids[active] = th.where(go_left, l_ids, r_ids)
                if lvl + 1 < rem:
                    values[active] = th.where(go_left, a_vals, a_vals - l_sum)
                    active = active[ids[active] < buf_m1]
        return ids

    def important_sampling(self, batch_size: int, data_len: int, per_beta: float) -> Tuple[TEN, TEN]:
        if batch_size == 0:
            return th.empty(0, dtype=th.long), th.empty(0, dtype=th.float32)

        # get random values for searching indices with proportional prioritization
        values = (th.arange(batch_size) + th.rand(batch_size)) * (float(self._mv[0]) / batch_size)

        # get proportional prioritization
        leaf_ids = self.get_leaf_ids(values)
        indices = leaf_ids - (self.buf_len - 1)

        if self._min_dirty or data_len > self._max_written_len or self._min_idx >= data_len:
            leaves = self.tree[self.buf_len - 1:self.buf_len - 1 + data_len]
            min_prob_t = leaves.masked_fill(leaves == 0, th.inf).min()  # the newest row has prob 0 and is never sampled
            min_prob = float(min_prob_t.item())
            if math.isfinite(min_prob) and min_prob > 0.0:
                min_idx = int((leaves == min_prob_t).nonzero(as_tuple=False)[0].item())
            else:
                min_idx = -1
            self._min_prob = min_prob
            self._min_idx = min_idx
            self._min_dirty = False
            self._max_written_len = max(self._max_written_len, data_len)
        else:
            min_prob = self._min_prob

        if not math.isfinite(min_prob) or min_prob <= 0.0:
            return indices, th.ones(batch_size, dtype=th.float32)

        inv_min_prob = 1.0 / min_prob
        if leaf_ids.shape[0] <= 256:
            mv = self._mv
            probs = [mv[i] * inv_min_prob for i in leaf_ids.tolist()]
            weights = th.tensor(probs, dtype=th.float32).pow_(-per_beta)
        else:
            prob_ary = self.tree[leaf_ids] * inv_min_prob
            weights = th.pow(prob_ary, -per_beta)
        return indices, weights
