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
            p_end = self.p + self.add_size
            data_ids = th.arange(self.p, p_end, dtype=th.long, device=self.device)
            if p_end > self.max_size:
                data_ids = th.fmod(data_ids, self.max_size)

            '''apply data_ids for vectorized env'''
            for sum_tree in self.sum_trees:
                sum_tree.update_ids(data_ids=data_ids.cpu(), prob=10.)

        self.p = p
        self.cur_size = self.max_size if self.if_full else self.p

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

        return (
            self.states[ids0, ids1],
            self.actions[ids0, ids1],
            self.rewards[ids0, ids1],
            self.undones[ids0, ids1],
            self.unmasks[ids0, ids1],
            self.states[next_ids, ids1],  # next_state
        )

    def sample_for_per(self, batch_size: int) -> Tuple[TEN, TEN, TEN, TEN, TEN, TEN, TEN, TEN]:
        beg = self.sum_trees[0].capacity - 1
        end = beg + self.cur_size
        invalid_id = (self.p - 1) % self.cur_size

        '''get is_indices, is_weights'''
        is_indices: list = []
        is_weights: list = []

        assert batch_size % self.num_seqs == 0
        sub_batch_size = batch_size // self.num_seqs
        for env_i in range(self.num_seqs):
            sum_tree = self.sum_trees[env_i]
            _is_indices, _is_weights = sum_tree.important_sampling(
                sub_batch_size, beg, end, self.per_beta, invalid_id=invalid_id
            )
            is_indices.append(_is_indices)
            is_weights.append(_is_weights)

        is_indices: TEN = th.hstack(is_indices).to(self.device)
        is_weights: TEN = th.hstack(is_weights).to(self.device)

        self.ids0 = ids0 = is_indices
        self.ids1 = ids1 = th.arange(self.num_seqs, device=self.device).repeat_interleave(sub_batch_size)
        next_ids = (ids0 + 1) % self.cur_size if self.p != self.cur_size else ids0 + 1
        return (
            self.states[ids0, ids1],
            self.actions[ids0, ids1],
            self.rewards[ids0, ids1],
            self.undones[ids0, ids1],
            self.unmasks[ids0, ids1],
            self.states[next_ids, ids1],  # next_state
            is_weights,  # important sampling weights
            is_indices,  # important sampling indices
        )

    def td_error_update_for_per(self, is_indices: TEN, td_error: TEN):  # td_error = (q-q).detach_().abs()
        td_error = td_error.reshape(-1)
        prob = td_error.clamp(1e-8, 10).pow(self.per_alpha)

        # self.sum_tree.update_ids(is_indices.cpu(), prob.cpu())
        batch_size = td_error.shape[0]
        sub_batch_size = batch_size // self.num_seqs
        for env_i in range(self.num_seqs):
            sum_tree = self.sum_trees[env_i]
            slice_i = env_i * sub_batch_size
            slice_j = slice_i + sub_batch_size

            sum_tree.update_ids(is_indices[slice_i:slice_j].cpu(), prob[slice_i:slice_j].cpu())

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
                    buf_item = th.vstack((item[self.p:self.cur_size], item[0:self.p]))
                file_path = f"{cwd}/replay_buffer_{name}.pth"
                print(f"| buffer.save_or_load_history(): Save {file_path}", flush=True)
                th.save(buf_item, file_path)

        elif all([os.path.isfile(f"{cwd}/replay_buffer_{name}.pth") for item, name in item_names]):
            max_sizes = []
            for item, name in item_names:
                file_path = f"{cwd}/replay_buffer_{name}.pth"
                print(f"| buffer.save_or_load_history(): Load {file_path}", flush=True)
                buf_item = th.load(file_path)

                max_size = buf_item.shape[0]
                item[:max_size] = buf_item
                max_sizes.append(max_size)
            assert all([max_size == max_sizes[0] for max_size in max_sizes])
            self.cur_size = self.p = max_sizes[0]
            self.if_full = self.cur_size == self.max_size

    def update_cum_rewards(self, get_cumulative_rewards):
        if self.add_size <= 0:
            return
        if self.p >= self.add_size:
            p1 = self.p
            p0 = self.p - self.add_size
            cum_rewards = get_cumulative_rewards(rewards=self.rewards[p0:p1, :],
                                                 undones=self.undones[p0:p1, :])
            self.cum_rewards[p0:p1, :] = cum_rewards
        elif self.add_size < self.max_size:
            tail_len = self.add_size - self.p
            tail_start = self.max_size - tail_len
            rewards = th.cat((self.rewards[tail_start:self.max_size, :], self.rewards[0:self.p, :]), dim=0)
            undones = th.cat((self.undones[tail_start:self.max_size, :], self.undones[0:self.p, :]), dim=0)
            cum_rewards = get_cumulative_rewards(rewards=rewards, undones=undones)
            self.cum_rewards[tail_start:self.max_size, :] = cum_rewards[:tail_len]
            self.cum_rewards[0:self.p, :] = cum_rewards[tail_len:]
        else:
            p2 = self.max_size - self.p
            rewards = th.cat((self.rewards[self.p:self.max_size, :], self.rewards[0:self.p, :]), dim=0)
            undones = th.cat((self.undones[self.p:self.max_size, :], self.undones[0:self.p, :]), dim=0)
            cum_rewards = get_cumulative_rewards(rewards=rewards, undones=undones)
            self.cum_rewards[self.p:self.max_size, :] = cum_rewards[:p2]
            self.cum_rewards[0:self.p, :] = cum_rewards[p2:]


class SumTree:
    """ BinarySearchTree for PER (SumTree)
    Contributor: GitHub GyChou, GitHub MissIsSipPiu
    Reference: https://github.com/kaixindelele/DRLib/tree/main/algos/pytorch/td3_sp
    Reference: https://github.com/jaromiru/AI-blog/blob/master/SumTree.py
    """

    def __init__(self, buf_len: int):
        self.buf_len = buf_len  # replay buffer len
        self.capacity = 1 << max(0, (buf_len - 1).bit_length())
        self.max_len = 2 * self.capacity - 1  # parent_nodes_num + leaf_nodes_num
        self.depth = self.capacity.bit_length()

        self.tree = th.zeros(self.max_len, dtype=th.float32)

    def _prefix_sum(self, tree_id: int) -> float:
        total = 0.0
        node = tree_id
        while node > 0:
            parent = (node - 1) // 2
            if node == 2 * parent + 2:
                total += float(self.tree[2 * parent + 1])
            node = parent
        return total

    def update_id(self, data_id: int, prob=10):  # 10 is max_prob
        tree_id = data_id + self.capacity - 1

        delta = prob - self.tree[tree_id]
        self.tree[tree_id] = prob
        tree_id = (tree_id - 1) // 2

        while tree_id >= 0:  # propagate the change through tree
            self.tree[tree_id] += delta
            tree_id = (tree_id - 1) // 2

    def update_ids(self, data_ids: TEN, prob: TEN = 10.):  # 10 is max_prob
        l_ids = data_ids + self.capacity - 1

        self.tree[l_ids] = prob
        l_ids = th.div(l_ids - 1, 2, rounding_mode='floor').unique()  # parent indices
        while (l_ids >= 0).any():  # propagate the change through tree
            p_ids = l_ids[l_ids >= 0]
            c_l_ids = p_ids * 2 + 1  # left children indices
            c_r_ids = c_l_ids + 1  # right children indices
            self.tree[p_ids] = self.tree[c_l_ids] + self.tree[c_r_ids]

            l_ids = th.div(p_ids - 1, 2, rounding_mode='floor').unique()

    def get_leaf_id_and_value(self, v) -> Tuple[int, float]:
        """Tree structure and array storage:
        Tree index:
              0       -> storing priority sum
            |  |
          1     2
         | |   | |
        3  4  5  6    -> storing priority for transitions
        ARY type for storing: [0, 1, 2, 3, 4, 5, 6]
        """
        p_id = 0  # the leaf's parent node

        for depth in range(self.depth - 1):  # propagate the change through tree
            l_id = 2 * p_id + 1  # the leaf's left node
            r_id = l_id + 1  # the leaf's right node
            if self.tree[r_id] == 0.0 or v < self.tree[l_id]:
                p_id = l_id
            else:
                v -= self.tree[l_id]
                p_id = r_id
        return p_id, float(self.tree[p_id])  # leaf_id and leaf_value

    def important_sampling(
        self,
        batch_size: int,
        beg: int,
        end: int,
        per_beta: float,
        invalid_id: int = None,
    ) -> Tuple[TEN, TEN]:
        if beg < 0:
            cur_size = self.buf_len if end == -1 else max(0, end - beg)
            beg = self.capacity - 1
            end = beg + cur_size

        # get random values for searching indices with proportional prioritization
        inv_leaf = (self.capacity - 1 + invalid_id) if invalid_id is not None else -1
        inv_prob = float(self.tree[inv_leaf]) if 0 <= inv_leaf < self.max_len else 0.0
        valid_total = max(0.0, float(self.tree[0]) - inv_prob)
        if valid_total <= 0.0:
            values = th.zeros(batch_size, dtype=th.float32)
        else:
            values = (th.arange(batch_size, dtype=th.float32) + th.rand(batch_size)) * (valid_total / batch_size)
            max_v = max(0.0, valid_total * (1.0 - 1e-6))
            if invalid_id is not None:
                left_mass = self._prefix_sum(inv_leaf)
                right_mass = max(0.0, valid_total - left_mass)
                if right_mass <= 0.0:
                    # All valid mass lies left of inv_leaf: keep strictly below left_mass so
                    # float32 rounding cannot spill into inv_leaf, while get_leaf_id_and_value
                    # skips any zero-priority subtrees.
                    values = th.clamp(values, min=0.0, max=max(0.0, min(max_v, left_mass * (1.0 - 1e-6))))
                else:
                    # Clamp stratified targets to [0, valid_total) BEFORE shifting past inv_leaf,
                    # so shifted targets stay in [0, left_mass) U [left_mass + inv_prob, tree[0]).
                    values = th.clamp(values, min=0.0, max=max_v)
                    values = th.where(values >= left_mass, values + inv_prob, values)
            else:
                values = th.clamp(values, min=0.0, max=max_v)

        # get proportional prioritization
        leaf_ids, leaf_values = list(zip(*[self.get_leaf_id_and_value(float(v)) for v in values]))
        leaf_ids = th.tensor(leaf_ids, dtype=th.long)
        leaf_values = th.tensor(leaf_values, dtype=th.float32)

        indices = leaf_ids - (self.capacity - 1)
        assert 0 <= indices.min()
        assert indices.max() < self.buf_len

        if invalid_id is not None and beg <= inv_leaf < end:
            left_min = float(self.tree[beg:inv_leaf].min()) if inv_leaf > beg else float('inf')
            right_min = float(self.tree[inv_leaf + 1:end].min()) if inv_leaf + 1 < end else float('inf')
            min_prob = min(left_min, right_min)
        else:
            min_prob = float(self.tree[beg:end].min())
        min_prob = max(min_prob, 1e-8)

        prob_ary = leaf_values / min_prob
        weights = th.pow(prob_ary, -per_beta)
        return indices, weights
