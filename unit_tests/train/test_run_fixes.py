from multiprocessing import Pipe

import numpy as np
import pytest
import torch as th

from elegantrl.agents.AgentDQN import AgentDQN
from elegantrl.agents.AgentPPO import AgentDiscretePPO, AgentPPO
from elegantrl.agents.AgentSAC import AgentSAC
from elegantrl.agents.AgentTD3 import AgentDDPG, AgentTD3
from elegantrl.train.config import Config
from elegantrl.train.run import Learner, train_agent, train_agent_multiprocessing, train_agent_single_process


class _DummySingleEnv:
    """Picklable single-instance environment for run.py regression tests."""

    def __init__(self, state_dim: int = 3, action_dim: int = 1, if_discrete: bool = False, max_step: int = 4):
        self.env_name = "DummySingleEnv"
        self.num_envs = 1
        self.max_step = max_step
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.if_discrete = if_discrete
        self._step = 0

    def reset(self):
        self._step = 0
        return np.zeros(self.state_dim, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        done = self._step >= self.max_step
        return np.zeros(self.state_dim, dtype=np.float32), 1.0, done, False, {}

    def close(self):
        pass


def _make_args(tmp_path, agent_class, if_discrete=False, action_dim=1, explore_rate=None):
    env_args = {
        "env_name": "DummySingleEnv",
        "num_envs": 1,
        "max_step": 4,
        "state_dim": 3,
        "action_dim": action_dim,
        "if_discrete": if_discrete,
    }
    args = Config(agent_class=agent_class, env_class=_DummySingleEnv, env_args=env_args)
    args.cwd = str(tmp_path)
    args.if_remove = False
    args.gpu_id = -1
    args.net_dims = [16, 16]
    args.horizon_len = 8
    args.batch_size = 4
    args.buffer_init_size = 4
    args.buffer_size = 64
    args.repeat_times = 1.0
    args.break_step = 8
    args.eval_per_step = 8
    args.eval_times = 2
    args.num_workers = 1
    args.if_keep_save = False
    if explore_rate is not None:
        args.explore_rate = explore_rate
    return args


@pytest.mark.parametrize(
    "agent_class,if_discrete,action_dim,expected_cols",
    [
        (AgentPPO, False, 1, 8),
        (AgentDiscretePPO, True, 2, 8),
        (AgentSAC, False, 1, 7),
        (AgentTD3, False, 1, 7),
        (AgentDDPG, False, 1, 7),
    ],
)
def test_single_process_runs_agents_without_explore_rate(
    tmp_path, agent_class, if_discrete, action_dim, expected_cols
):
    args = _make_args(tmp_path, agent_class, if_discrete=if_discrete, action_dim=action_dim)
    train_agent_single_process(args)

    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.ndim == 2 and recorder.shape[0] >= 1
    assert recorder.shape[1] == expected_cols
    assert np.isfinite(recorder).all()


class _StubDQN(AgentDQN):
    def update_objectives(self, buffer, update_t):
        return 0.1, 0.2


def test_single_process_preserves_dqn_explore_rate(tmp_path):
    args = _make_args(tmp_path, _StubDQN, if_discrete=True, action_dim=2, explore_rate=0.35)
    train_agent_single_process(args)

    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.shape[0] >= 1
    assert np.allclose(recorder[:, 6], 0.35)


def test_train_agent_raises_value_error_for_invalid_learner_gpu_ids(tmp_path, monkeypatch):
    import elegantrl.train.run as run_mod

    monkeypatch.setattr(run_mod, "train_agent_multiprocessing_multi_gpu", lambda a: None)
    args = _make_args(tmp_path, AgentPPO)
    args.learner_gpu_ids = (-1,)
    with pytest.raises(ValueError, match="learner_gpu_ids"):
        train_agent(args, if_single_process=False)


def test_learner_raises_value_error_for_single_learner_gpu_id(tmp_path):
    args = _make_args(tmp_path, AgentPPO)
    args.learner_gpu_ids = (0,)
    args.gpu_id = 0
    learner_pipe = Pipe(duplex=False)
    evaluator_pipe = Pipe(duplex=True)
    learner = Learner(
        learner_pipe=learner_pipe,
        worker_pipes=[],
        evaluator_pipe=evaluator_pipe,
        args=args,
    )
    learner_pipe[1].close()
    with pytest.raises(ValueError, match="learner_gpu_ids"):
        learner.run()


def test_multiprocessing_evaluates_on_first_round_and_single_round_stop(tmp_path):
    args = _make_args(tmp_path, AgentPPO)
    args.horizon_len = 8
    args.num_workers = 1
    args.eval_per_step = 8
    args.break_step = 4  # Stop right after round 1 (total_step = 8 > break_step = 4)
    train_agent_multiprocessing(args)

    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.ndim == 2 and recorder.shape[0] == 1
    assert recorder[0, 0] == 8.0
    assert np.isfinite(recorder).all()
    assert (tmp_path / "LearningCurve.jpg").is_file()


def test_multiprocessing_evaluates_first_round_for_off_policy_agent(tmp_path):
    args = _make_args(tmp_path, AgentTD3)
    args.horizon_len = 8
    args.num_workers = 1
    args.eval_per_step = 8
    args.break_step = 4  # Single round: step 8 must be evaluated before stopping.
    train_agent_multiprocessing(args)

    recorder = np.load(tmp_path / "recorder.npy")
    assert recorder.ndim == 2 and recorder.shape[0] == 1
    assert recorder[0, 0] == 8.0
    assert np.isfinite(recorder).all()
    assert (tmp_path / "LearningCurve.jpg").is_file()
