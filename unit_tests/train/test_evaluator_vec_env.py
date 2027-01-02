import numpy as np
import torch as th

from elegantrl.train.config import Config
from elegantrl.train.evaluator import (
    Evaluator,
    get_cumulative_rewards_and_step_from_vec_env,
    get_rewards_and_steps,
)


class _ContinuingVecEnv:
    """Vectorized environment whose sub-environments never terminate within max_step."""

    def __init__(self, num_envs: int = 2, max_step: int = 5, rewards=(2.0, 4.0), done_steps=None):
        self.env_name = "ContinuingVecEnv"
        self.num_envs = num_envs
        self.max_step = max_step
        self.state_dim = 3
        self.action_dim = 1
        self.if_discrete = False
        self.device = th.device("cpu")
        self._rewards = rewards
        self._done_steps = done_steps or {}
        self._t = 0

    def reset(self):
        self._t = 0
        return th.zeros((self.num_envs, self.state_dim), dtype=th.float32), {}

    def step(self, action):
        self._t += 1
        next_state = th.zeros((self.num_envs, self.state_dim), dtype=th.float32)
        reward = th.tensor(self._rewards, dtype=th.float32)
        terminal = th.tensor(
            [self._t == self._done_steps.get(i, -1) for i in range(self.num_envs)],
            dtype=th.bool,
        )
        truncate = th.zeros(self.num_envs, dtype=th.bool)
        return next_state, reward, terminal, truncate, {}

    def close(self):
        pass


class _GradCheckingActor(th.nn.Module):
    def __init__(self, action_dim: int = 1):
        super().__init__()
        self.net = th.nn.Linear(3, action_dim)
        self.saw_grad_enabled = []
        self.output_required_grad = []

    def forward(self, state):
        self.saw_grad_enabled.append(th.is_grad_enabled())
        out = self.net(state).tanh()
        self.output_required_grad.append(out.requires_grad)
        return out


class _SingleNoGradEnv:
    def __init__(self, max_step: int = 4):
        self.max_step = max_step
        self._t = 0

    def reset(self):
        self._t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self._t += 1
        return np.zeros(3, dtype=np.float32), 1.5, self._t >= self.max_step, False, {}


def _make_evaluator(tmp_path, env, eval_times=2):
    env_args = {
        "env_name": env.env_name,
        "num_envs": env.num_envs,
        "max_step": env.max_step,
        "state_dim": env.state_dim,
        "action_dim": env.action_dim,
        "if_discrete": env.if_discrete,
    }
    args = Config(agent_class=None, env_class=None, env_args=env_args)
    args.eval_times = eval_times
    args.eval_per_step = 1
    args.if_keep_save = False
    return Evaluator(cwd=str(tmp_path), env=env, args=args, if_tensorboard=False)


def test_vec_env_eval_zero_completed_episodes_does_not_crash(tmp_path):
    env = _ContinuingVecEnv(num_envs=2, max_step=5, rewards=(2.0, 4.0))
    evaluator = _make_evaluator(tmp_path, env, eval_times=2)
    actor = _GradCheckingActor(action_dim=1)

    evaluator.evaluate_and_save(actor=actor, steps=10, exp_r=3.0, logging_tuple=(0.5, 1.0, 0.0, ""))

    assert len(evaluator.recorder) == 1
    total_step, avg_r, std_r, exp_r, *_ = evaluator.recorder[0]
    assert total_step == 10
    assert np.isclose(avg_r, 15.0)
    assert np.isclose(std_r, th.tensor([10.0, 20.0]).std().item())
    assert np.isfinite(std_r)


def test_vec_env_eval_single_completed_episode_returns_zero_std(tmp_path):
    env = _ContinuingVecEnv(num_envs=2, max_step=5, rewards=(2.0, 4.0), done_steps={0: 3})
    evaluator = _make_evaluator(tmp_path, env, eval_times=2)
    actor = _GradCheckingActor(action_dim=1)

    evaluator.evaluate_and_save(actor=actor, steps=10, exp_r=3.0, logging_tuple=(0.5, 1.0, 0.0, ""))

    assert len(evaluator.recorder) == 1
    _, avg_r, std_r, _, *_ = evaluator.recorder[0]
    assert np.isclose(avg_r, 6.0)
    assert std_r == 0.0


def test_evaluators_disable_grad_and_handle_numpy_states():
    th.set_grad_enabled(True)
    try:
        actor = _GradCheckingActor(action_dim=1)
        vec_env = _ContinuingVecEnv(num_envs=2, max_step=4, rewards=(1.0, 2.0))
        results = get_cumulative_rewards_and_step_from_vec_env(vec_env, actor)

        assert results == [(4.0, 4), (8.0, 4)]
        assert len(actor.saw_grad_enabled) == 4
        assert not any(actor.saw_grad_enabled)
        assert not any(actor.output_required_grad)

        actor.saw_grad_enabled.clear()
        actor.output_required_grad.clear()
        ret, steps = get_rewards_and_steps(_SingleNoGradEnv(max_step=4), actor)
        assert np.isclose(ret, 6.0)
        assert steps == 4
        assert len(actor.saw_grad_enabled) == 4
        assert not any(actor.saw_grad_enabled)
        assert not any(actor.output_required_grad)
    finally:
        th.set_grad_enabled(True)


def test_vec_env_eval_handles_cumulative_returns_attribute():
    class _GpuStyleVecEnv(_ContinuingVecEnv):
        def reset(self):
            super().reset()
            self.cumulative_returns = th.tensor([12.5, 22.5], dtype=th.float32)
            return th.zeros((self.num_envs, self.state_dim), dtype=th.float32), {}

    env = _GpuStyleVecEnv(num_envs=2, max_step=3)
    actor = _GradCheckingActor(action_dim=1)
    results = get_cumulative_rewards_and_step_from_vec_env(env, actor)
    assert results == [(12.5, 3), (22.5, 3)]
    assert all(isinstance(r, float) and isinstance(s, int) for r, s in results)


def test_vec_env_eval_aligns_actor_and_env_devices_with_numpy_states():
    class _NumpyStateVecEnv(_ContinuingVecEnv):
        def __init__(self):
            super().__init__(num_envs=2, max_step=3, rewards=(1.0, 3.0))
            self.received_action_devices = []

        def reset(self):
            self._t = 0
            return np.zeros((self.num_envs, self.state_dim), dtype=np.float32), {}

        def step(self, action):
            self.received_action_devices.append(action.device)
            next_state = np.zeros((self.num_envs, self.state_dim), dtype=np.float32)
            reward = np.array(self._rewards, dtype=np.float32)
            terminal = np.zeros(self.num_envs, dtype=bool)
            truncate = np.zeros(self.num_envs, dtype=bool)
            return next_state, reward, terminal, truncate, {}

    class _DeviceAssertActor(_GradCheckingActor):
        def forward(self, state):
            assert state.device == next(self.parameters()).device
            return super().forward(state)

    env = _NumpyStateVecEnv()
    actor = _DeviceAssertActor(action_dim=1)
    results = get_cumulative_rewards_and_step_from_vec_env(env, actor)
    assert results == [(3.0, 3), (9.0, 3)]
    assert env.received_action_devices == [env.device] * 3
