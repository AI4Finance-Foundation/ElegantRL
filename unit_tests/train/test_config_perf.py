import functools
import os
import time
from multiprocessing import Pipe

import gymnasium as gym
import numpy as np
import pytest
import torch as th

from elegantrl.envs.CustomGymEnv import PendulumEnv
from elegantrl.envs.PointChasingEnv import PointChasingEnv
from elegantrl.train.config import (
    Config,
    SubEnv,
    VecEnv,
    _PIPE_CLOSE,
    build_env,
    get_gym_env_args,
    kwargs_filter,
)


@pytest.fixture(autouse=True)
def _restore_grad_mode():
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


def test_config_default_env_args_not_none_and_does_not_mutate_input():
    cfg_default = Config()
    assert isinstance(cfg_default.env_args, dict)
    assert cfg_default.env_args["num_envs"] == 1
    assert cfg_default.env_args["max_step"] == 12345

    caller_args = {"env_name": "CartPole-v1", "state_dim": 4, "action_dim": 2, "if_discrete": True}
    snapshot = caller_args.copy()
    cfg = Config(env_args=caller_args)
    assert caller_args == snapshot
    assert cfg.env_args is not caller_args
    assert cfg.num_envs == 1
    assert cfg.max_step == 12345


def test_kwargs_filter_fixed_and_var_keyword_and_caching():
    class _FixedEnv:
        def __init__(self, alpha=1):
            self.alpha = alpha

    class _VarKwEnv(gym.Env):
        def __init__(self, env_config=None, **kwargs):
            self.env_config = env_config
            self.extra = kwargs

    fixed_kw = kwargs_filter(_FixedEnv.__init__, {"alpha": 7, "unused": 99})
    assert fixed_kw == {"alpha": 7}

    var_kw = kwargs_filter(_VarKwEnv.__init__, {"env_config": {"k": 1}, "render_mode": "rgb_array"})
    assert var_kw == {"env_config": {"k": 1}, "render_mode": "rgb_array"}

    # Unhashable callable still works cleanly without raising
    class _UnhashableCallable:
        __hash__ = None

        def __init__(self, beta=2):
            self.beta = beta

    assert kwargs_filter(_UnhashableCallable.__init__, {"beta": 5, "x": 1}) == {"beta": 5}


def test_build_env_does_not_mutate_and_forwards_gym_and_custom_kwargs():
    class _CustomGymEnv(gym.Env):
        def __init__(self, env_config=None):
            super().__init__()
            self.env_config = env_config
            self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(3, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(3, dtype=np.float32), 0.0, False, False, {}

    # Custom gym.Env subclass (Issue #358) + non-mutation
    caller_args = {
        "env_name": "CustomGym-v0",
        "state_dim": 3,
        "action_dim": 2,
        "if_discrete": True,
        "env_config": {"flag": 42},
    }
    snapshot = caller_args.copy()
    env = build_env(env_class=_CustomGymEnv, env_args=caller_args, gpu_id=-1)
    assert caller_args == snapshot
    assert "gpu_id" not in caller_args
    assert env.env_config == {"flag": 42}
    assert env.num_envs == 1

    # gym.make with extra kwargs (max_episode_steps) and functools.partial
    gym_args = {
        "env_name": "CartPole-v1",
        "state_dim": 4,
        "action_dim": 2,
        "if_discrete": True,
        "max_episode_steps": 77,
    }
    gym_snap = gym_args.copy()
    gym_env = build_env(env_class=gym.make, env_args=gym_args, gpu_id=-1)
    assert gym_args == gym_snap
    assert gym_env.spec.max_episode_steps == 77
    gym_env.close()

    partial_env = build_env(env_class=functools.partial(gym.make, "CartPole-v1"), env_args=gym_args, gpu_id=-1)
    assert partial_env.spec.id == "CartPole-v1"
    assert partial_env.spec.max_episode_steps == 77
    partial_env.close()

    with pytest.raises(ValueError):
        build_env(env_class=None, env_args=gym_args)


def test_get_gym_env_args_handles_unregistered_env_spec_and_multidiscrete():
    # Directly instantiated CartPoleEnv has unwrapped.spec is None
    raw_env = gym.envs.classic_control.cartpole.CartPoleEnv()
    info = get_gym_env_args(raw_env, if_print=False)
    assert isinstance(info["env_name"], str) and len(info["env_name"]) > 0
    assert info["state_dim"] == 4
    assert info["action_dim"] == 2
    assert info["if_discrete"] is True
    raw_env.close()

    # MultiDiscrete must NOT be misidentified as Discrete
    class _MultiDiscreteEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
            self.action_space = gym.spaces.MultiDiscrete([2, 3])

    with pytest.raises(RuntimeError):
        get_gym_env_args(_MultiDiscreteEnv(), if_print=False)

    # Standard Box env with PendulumEnv
    pend = PendulumEnv()
    p_info = get_gym_env_args(pend, if_print=False)
    assert p_info["env_name"] == "Pendulum-v1"
    assert p_info["state_dim"] == 3
    assert p_info["action_dim"] == 1
    assert p_info["if_discrete"] is False
    pend.close()


def test_sub_env_standalone_wire_protocol_and_clean_eof():
    sub_pipe0, sub_pipe1 = Pipe(duplex=False)
    vec_pipe0, vec_pipe1 = Pipe(duplex=False)
    env_args = {"env_name": "CartPole-v1", "state_dim": 4, "action_dim": 2, "if_discrete": True}
    proc = SubEnv(sub_pipe0, vec_pipe1, gym.make, env_args, env_id=2)
    proc.start()
    sub_pipe0.close()
    vec_pipe1.close()
    try:
        sub_pipe1.send(None)
        env_id, state = vec_pipe0.recv()
        assert env_id == 2
        assert isinstance(state, np.ndarray) and state.shape == (4,)

        sub_pipe1.send(1)
        env_id, state, reward, terminal, truncate = vec_pipe0.recv()
        assert env_id == 2
        assert isinstance(state, np.ndarray) and state.shape == (4,)
        assert isinstance(reward, float)
        assert isinstance(terminal, bool)
        assert isinstance(truncate, bool)

        # Graceful shutdown sentinel exits cleanly with exitcode == 0
        sub_pipe1.send(_PIPE_CLOSE)
    finally:
        if not sub_pipe1.closed:
            sub_pipe1.close()
        proc.join(timeout=3.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=1.0)
        vec_pipe0.close()
    assert not proc.is_alive()
    assert proc.exitcode == 0


def test_vec_env_preserves_grad_mode_zero_autograd_no_aliasing_and_clean_close():
    env_args = {
        "env_name": "CartPole-v1",
        "max_step": 500,
        "state_dim": 4,
        "action_dim": 2,
        "if_discrete": True,
    }
    assert th.is_grad_enabled()
    with VecEnv(env_class=gym.make, env_args=env_args, num_envs=4, gpu_id=-1) as env:
        assert _count_saved_tensor_bytes(lambda: env.reset()) == 0
        assert th.is_grad_enabled(), "VecEnv.reset() must not globally disable grad"

        s0, info0 = env.reset()
        assert isinstance(info0, dict)
        assert s0.shape == (4, 4) and s0.dtype == th.float32 and not s0.requires_grad

        # Both 1D (num_envs,) and 2D (num_envs, 1) discrete action shapes must succeed
        act_1d = th.randint(0, 2, (4,))
        assert _count_saved_tensor_bytes(lambda: env.step(act_1d)) == 0
        assert th.is_grad_enabled()
        s1, r1, tm1, tr1, info1 = env.step(act_1d)
        assert s1.shape == (4, 4) and r1.shape == (4,) and tm1.shape == (4,) and tr1.shape == (4,)
        assert isinstance(info1, dict)

        act_2d = th.randint(0, 2, (4, 1))
        s2, r2, tm2, tr2, _ = env.step(act_2d)
        assert s2.shape == (4, 4) and r2.shape == (4,) and tm2.shape == (4,) and tr2.shape == (4,)

        # No aliasing across consecutive steps
        s1_copy = s1.clone()
        r1_copy = r1.clone()
        s3, r3, _, _, _ = env.step(th.zeros(4, dtype=th.long))
        assert th.equal(s1, s1_copy)
        assert th.equal(r1, r1_copy)
        assert not th.equal(s1, s3)

        procs = list(env.sub_envs)
        pipes = list(env.sub_pipe1s) + list(env._res_pipe0s)

    # All workers joined cleanly (no zombies) and all pipes closed
    assert all(not p.is_alive() for p in procs)
    assert all(pipe.closed for pipe in pipes)
    # Idempotent second close
    env.close()


def test_vec_env_propagates_worker_error_without_deadlock():
    class _BoomEnv:
        def __init__(self):
            self.closed = False

        def reset(self):
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            raise ValueError("intentional step boom")

        def close(self):
            self.closed = True

    env_args = {
        "env_name": "BoomEnv",
        "max_step": 10,
        "state_dim": 4,
        "action_dim": 2,
        "if_discrete": False,
    }
    env = VecEnv(env_class=_BoomEnv, env_args=env_args, num_envs=2, gpu_id=-1)
    try:
        env.reset()
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="intentional step boom"):
            env.step(th.zeros((2, 2), dtype=th.float32))
        assert time.monotonic() - t0 < 5.0
    finally:
        env.close()


def test_vec_env_pipe_fallback_for_non_int_state_dim():
    class _ImageEnv:
        def __init__(self):
            self.closed = False

        def reset(self):
            return np.zeros((2, 3), dtype=np.float32), {}

        def step(self, action):
            return np.full((2, 3), float(action[0]), dtype=np.float32), 1.0, False, False, {}

        def close(self):
            self.closed = True

    env_args = {
        "env_name": "ImageEnv",
        "max_step": 10,
        "state_dim": [2, 3],
        "action_dim": 1,
        "if_discrete": False,
    }
    env = VecEnv(env_class=_ImageEnv, env_args=env_args, num_envs=2, gpu_id=-1)
    try:
        assert env._use_shm is False
        assert th.is_grad_enabled()
        s0, _ = env.reset()
        assert th.is_grad_enabled()
        assert s0.shape == (2, 2, 3)
        s1, r1, tm1, tr1, _ = env.step(th.tensor([[0.5], [1.5]], dtype=th.float32))
        assert s1.shape == (2, 2, 3)
        assert th.allclose(s1[0], th.full((2, 3), 0.5))
        assert th.allclose(s1[1], th.full((2, 3), 1.5))
        assert th.allclose(r1, th.ones(2))
        assert not tm1.any() and not tr1.any()
    finally:
        env.close()


def test_vec_env_invalid_num_envs_rejected():
    env_args = {"env_name": "CartPole-v1", "max_step": 500, "state_dim": 4, "action_dim": 2, "if_discrete": True}
    with pytest.raises(AssertionError):
        VecEnv(env_class=gym.make, env_args=env_args, num_envs=0, gpu_id=-1)
