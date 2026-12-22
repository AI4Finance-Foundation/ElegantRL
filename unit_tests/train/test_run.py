import numpy as np
import torch as th

from elegantrl.agents.AgentPPO import AgentDiscretePPO, AgentPPO
from elegantrl.agents.AgentTD3 import AgentDDPG
from elegantrl.train.config import Config
from elegantrl.train.run import train_agent_single_process


class _ConstantRewardEnv:
    """Minimal single-instance environment returning a fixed step reward."""

    def __init__(self, state_dim: int = 3, action_dim: int = 1, if_discrete: bool = False, reward_value: float = 7.5):
        self.env_name = "ConstantRewardEnv"
        self.num_envs = 1
        self.max_step = 8
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.if_discrete = if_discrete
        self.reward_value = reward_value
        self.device = th.device("cpu")
        self._step = 0

    def reset(self):
        self._step = 0
        return np.zeros(self.state_dim, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        done = self._step >= self.max_step
        return np.zeros(self.state_dim, dtype=np.float32), self.reward_value, done, False, {}


class _ConstantRewardVecEnv:
    """Minimal vectorized environment returning a fixed step reward."""

    def __init__(self, num_envs: int = 2, state_dim: int = 3, action_dim: int = 1, reward_value: float = 7.5):
        self.env_name = "ConstantRewardVecEnv"
        self.num_envs = num_envs
        self.max_step = 8
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.if_discrete = False
        self.reward_value = reward_value
        self.device = th.device("cpu")
        self._step = 0

    def reset(self):
        self._step = 0
        return th.zeros((self.num_envs, self.state_dim), dtype=th.float32), {}

    def step(self, action):
        self._step += 1
        done = th.full((self.num_envs,), self._step >= self.max_step, dtype=th.bool)
        truncate = th.zeros(self.num_envs, dtype=th.bool)
        state = th.zeros((self.num_envs, self.state_dim), dtype=th.float32)
        reward = th.full((self.num_envs,), self.reward_value, dtype=th.float32)
        return state, reward, done, truncate, {}


class _PPOWithExploreRate(AgentPPO):
    explore_rate = 0.0


class _DiscretePPOWithExploreRate(AgentDiscretePPO):
    explore_rate = 0.0


class _DDPGWithExploreRate(AgentDDPG):
    explore_rate = 0.0


def _run_single_process_and_get_exp_r(tmp_path, agent_class, env_class, env_args):
    args = Config(agent_class=agent_class, env_class=env_class, env_args=env_args.copy())
    args.cwd = str(tmp_path)
    args.if_remove = False
    args.gpu_id = -1
    args.net_dims = [16, 16]
    args.horizon_len = 8
    args.batch_size = 4
    args.buffer_init_size = 4
    args.buffer_size = 64
    args.repeat_times = 1
    args.break_step = 8
    args.eval_per_step = 1
    args.eval_times = 2
    args.num_workers = 1
    args.if_keep_save = False
    train_agent_single_process(args)
    recorder = np.load(tmp_path / "recorder.npy")
    return recorder[:, 3]


def test_single_process_exp_r_on_policy_continuous(tmp_path):
    reward_value = 7.5
    env_args = {
        "env_name": "ConstantRewardEnv",
        "num_envs": 1,
        "max_step": 8,
        "state_dim": 3,
        "action_dim": 1,
        "if_discrete": False,
        "reward_value": reward_value,
    }
    exp_rs = _run_single_process_and_get_exp_r(tmp_path, _PPOWithExploreRate, _ConstantRewardEnv, env_args)
    assert np.allclose(exp_rs, reward_value)


def test_single_process_exp_r_on_policy_discrete(tmp_path):
    reward_value = 5.25
    env_args = {
        "env_name": "ConstantRewardDiscreteEnv",
        "num_envs": 1,
        "max_step": 8,
        "state_dim": 4,
        "action_dim": 2,
        "if_discrete": True,
        "reward_value": reward_value,
    }
    exp_rs = _run_single_process_and_get_exp_r(tmp_path, _DiscretePPOWithExploreRate, _ConstantRewardEnv, env_args)
    assert np.allclose(exp_rs, reward_value)


def test_single_process_exp_r_on_policy_vec_env(tmp_path):
    reward_value = 6.0
    env_args = {
        "env_name": "ConstantRewardVecEnv",
        "num_envs": 2,
        "max_step": 8,
        "state_dim": 3,
        "action_dim": 1,
        "if_discrete": False,
        "reward_value": reward_value,
    }
    exp_rs = _run_single_process_and_get_exp_r(tmp_path, _PPOWithExploreRate, _ConstantRewardVecEnv, env_args)
    assert np.allclose(exp_rs, reward_value)


def test_single_process_exp_r_off_policy(tmp_path):
    reward_value = 7.5
    env_args = {
        "env_name": "ConstantRewardEnv",
        "num_envs": 1,
        "max_step": 8,
        "state_dim": 3,
        "action_dim": 1,
        "if_discrete": False,
        "reward_value": reward_value,
    }
    exp_rs = _run_single_process_and_get_exp_r(tmp_path, _DDPGWithExploreRate, _ConstantRewardEnv, env_args)
    assert np.allclose(exp_rs, reward_value)
