import functools
import inspect
import os
import struct
import warnings
import weakref
from multiprocessing import Pipe, Process
from multiprocessing.shared_memory import SharedMemory
from typing import Optional, Tuple

import numpy as np
import torch as th

TEN = th.Tensor

_CMD_RESET = b"R"
_CMD_STEP = b"S"
_CMD_CLOSE = b"C"


class _SubEnvClose:
    pass


_PIPE_CLOSE = _SubEnvClose()
_ACK_OK = b"\x01"
_ERR_PREFIX = b"\xff"
_GYM_REG_MODULES = frozenset({"gymnasium.envs.registration", "gym.envs.registration"})
_ERL_ENV_META_KEYS = frozenset({
    "env_name",
    "num_envs",
    "max_step",
    "state_dim",
    "action_dim",
    "if_discrete",
    "if_build_vec_env",
    "gpu_id",
    "id",
})
_SIG_PARAMS_CACHE = {}
_GYM_WARNINGS_FILTERED = False


def _filter_gym_wrapper_warning():
    global _GYM_WARNINGS_FILTERED
    if not _GYM_WARNINGS_FILTERED:
        warnings.filterwarnings("ignore", message=".*get variables from other wrappers is deprecated.*")
        _GYM_WARNINGS_FILTERED = True


def _get_func_param_spec(function) -> Tuple[frozenset, bool]:
    try:
        spec = _SIG_PARAMS_CACHE.get(function)
    except TypeError:
        spec = None
    if spec is not None:
        return spec

    sign = inspect.signature(function)
    named = set()
    has_var_keyword = False
    for val in sign.parameters.values():
        if val.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
        elif val.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            named.add(val.name)

    spec = (frozenset(named), has_var_keyword)
    try:
        _SIG_PARAMS_CACHE[function] = spec
    except TypeError:
        pass
    return spec


def _is_gym_make(env_class) -> bool:
    target = env_class.func if isinstance(env_class, functools.partial) else env_class
    return getattr(target, "__module__", "") in _GYM_REG_MODULES and getattr(target, "__name__", "") != "make_vec"


def _build_gym_env(env_class, env_args: dict):
    env_id = env_args.get("id")
    if env_id is None:
        env_id = env_args["env_name"]
    extra_kwargs = {
        key: val for key, val in env_args.items() if key not in _ERL_ENV_META_KEYS
    }
    if isinstance(env_class, functools.partial):
        if "id" in env_class.keywords or env_class.args or env_id is None:
            return env_class(**extra_kwargs)
        return functools.partial(env_class, id=env_id)(**extra_kwargs)
    return env_class(id=env_id, **extra_kwargs)


def _build_sub_env(env_class, env_args: dict):
    if _is_gym_make(env_class):
        return _build_gym_env(env_class, env_args)
    return env_class(**kwargs_filter(env_class.__init__, env_args))


def _unpack_step_result(step_out):
    if len(step_out) == 5:
        state, reward, terminal, truncate, _ = step_out
        return state, reward, bool(terminal), bool(truncate)
    state, reward, done, _ = step_out
    return state, reward, bool(done), False


class Config:
    def __init__(self, agent_class=None, env_class=None, env_args=None):
        self.num_envs = None  # `num_envs==1` in a single environment. `num_envs > 1` in a vectorized environment.
        self.agent_class = agent_class  # agent = agent_class(...)
        self.if_off_policy = self.get_if_off_policy()  # whether off-policy or on-policy of DRL algorithm

        '''Argument of environment'''
        self.env_class = env_class  # env = env_class(**env_args)
        if env_args is None:  # dummy env_args
            env_args = {'env_name': None,
                        'num_envs': 1,
                        'max_step': 12345,
                        'state_dim': None,
                        'action_dim': None,
                        'if_discrete': None, }
        else:
            env_args = env_args.copy()
        env_args.setdefault('num_envs', 1)  # `num_envs=1` in default in single env.
        env_args.setdefault('max_step', 12345)  # `max_step=12345` in default, which is a large enough value.
        self.env_args = env_args  # env = env_class(**env_args)
        self.env_name = env_args['env_name']  # the name of environment. Be used to set 'cwd'.
        self.num_envs = env_args['num_envs']  # the number of sub envs in vectorized env. `num_envs=1` in single env.
        self.max_step = env_args['max_step']  # the max step number of an episode. set as 12345 in default.
        self.state_dim = env_args['state_dim']  # vector dimension (feature number) of state
        self.action_dim = env_args['action_dim']  # vector dimension (feature number) of action
        self.if_discrete = env_args['if_discrete']  # discrete or continuous action space

        '''Arguments for reward shaping'''
        self.gamma = 0.99  # discount factor of future rewards
        self.reward_scale = 2 ** 0  # an approximate target reward usually be closed to 256

        '''Arguments for training'''
        self.net_dims = [128, 128]  # the middle layer dimension of MLP (MultiLayer Perceptron)
        self.learning_rate = 6e-5  # the learning rate for network updating
        self.clip_grad_norm = 3.0  # 0.1 ~ 4.0, clip the gradient after normalization
        self.state_value_tau = 0  # the tau of normalize for value and state `std = (1-std)*std + tau*std`
        self.soft_update_tau = 5e-3  # 2 ** -8 ~= 5e-3. the tau of soft target update `net = (1-tau)*net + tau*net1`
        self.continue_train = False  # continue train use last train saved models
        if self.if_off_policy:  # off-policy
            self.batch_size = int(64)  # num of transitions sampled from replay buffer.
            self.horizon_len = int(512)  # collect horizon_len step while exploring, then update networks
            self.buffer_size = int(1e6)  # ReplayBuffer size. First in first out for off-policy.
            self.repeat_times = 1.0  # repeatedly update network using ReplayBuffer to keep critic's loss small
            self.if_use_per = False  # use PER (Prioritized Experience Replay) for sparse reward
            self.lambda_fit_cum_r = 0.0  # critic fits the mean of a batch cumulative rewards
            self.buffer_init_size = int(self.batch_size * 8)  # train after samples over buffer_init_size for off-policy
        else:  # on-policy
            self.batch_size = int(128)  # num of transitions sampled from replay buffer.
            self.horizon_len = int(2048)  # collect horizon_len step while exploring, then update network
            self.buffer_size = None  # ReplayBuffer size. Empty the ReplayBuffer for on-policy.
            self.repeat_times = 8.0  # repeatedly update network using ReplayBuffer to keep critic's loss small
            self.if_use_vtrace = True  # use V-trace + GAE (Generalized Advantage Estimation) for sparse reward
            self.buffer_init_size = None  # train after samples over buffer_init_size for off-policy

        '''Arguments for device'''
        self.gpu_id = int(0)  # `int` means the ID of single GPU, -1 means CPU
        self.num_workers = 2  # rollout workers number pre GPU (adjust it to get high GPU usage)
        self.num_threads = 8  # cpu_num for pytorch, `th.set_num_threads(self.num_threads)`
        self.random_seed = None  # initialize random seed in self.init_before_training(), None means set GPU_ID as seed
        self.learner_gpu_ids = ()  # multiple gpu id Tuple[int, ...] for learners. () means single GPU or CPU.

        '''Arguments for evaluate'''
        self.cwd = None  # current working directory to save model. None means set automatically
        self.if_remove = True  # remove the cwd folder? (True, False, None:ask me)
        self.break_step = np.inf  # break training if 'total_step > break_step'
        self.break_score = np.inf  # break training if `cumulative_rewards > break_score`
        self.if_keep_save = True  # keeping save the checkpoint. False means save until stop training.
        self.if_over_write = False  # overwrite the best policy network. `self.cwd/actor.pth`
        self.if_save_buffer = False  # if save the replay buffer for continuous training after stop training

        self.save_gap = int(8)  # save actor f"{cwd}/actor_*.pth" for learning curve.
        self.eval_times = int(3)  # number of times that get the average episodic cumulative return
        self.eval_per_step = int(2e4)  # evaluate the agent per training steps
        self.eval_env_class = None  # eval_env = eval_env_class(*eval_env_args)
        self.eval_env_args = None  # eval_env = eval_env_class(*eval_env_args)
        self.eval_record_step = 0  # evaluator start recording after the exploration reaches this step.

    def init_before_training(self):
        if self.random_seed is None:
            self.random_seed = max(0, self.gpu_id)
        np.random.seed(self.random_seed)
        th.manual_seed(self.random_seed)
        th.set_num_threads(self.num_threads)
        th.set_default_dtype(th.float32)

        '''set cwd (current working directory) for saving model'''
        if self.cwd is None:  # set cwd (current working directory) for saving model
            self.cwd = f'./{self.env_name}_{self.agent_class.__name__[5:]}_{self.random_seed}'

        '''remove history'''
        if self.if_remove is None:
            self.if_remove = bool(input(f"| Arguments PRESS 'y' to REMOVE: {self.cwd}? ") == 'y')
        if self.if_remove:
            import shutil
            shutil.rmtree(self.cwd, ignore_errors=True)
            print(f"| Arguments Remove cwd: {self.cwd}", flush=True)
        else:
            print(f"| Arguments Keep cwd: {self.cwd}", flush=True)
        os.makedirs(self.cwd, exist_ok=True)

    def get_if_off_policy(self) -> bool:
        agent_name = self.agent_class.__name__ if self.agent_class else ''
        on_policy_names = ('SARSA', 'VPG', 'A2C', 'A3C', 'TRPO', 'PPO', 'MPO', 'GRPO')
        return not any(s in agent_name for s in on_policy_names)

    def print_config(self):
        from pprint import pformat
        print(pformat(vars(self)), flush=True)  # prints out args in a neat, readable format


def build_env(env_class=None, env_args: dict = None, gpu_id: int = -1):
    if env_class is None:
        raise ValueError("env_class must not be None")
    _filter_gym_wrapper_warning()
    env_args = {} if env_args is None else env_args.copy()
    env_args['gpu_id'] = gpu_id  # set gpu_id for vectorized env before build it
    env_args.setdefault('num_envs', 1)
    env_args.setdefault('max_step', 12345)

    if env_args.get('if_build_vec_env'):
        num_envs = env_args['num_envs']
        env = VecEnv(env_class=env_class, env_args=env_args, num_envs=num_envs, gpu_id=gpu_id)
    elif _is_gym_make(env_class):
        env = _build_gym_env(env_class, env_args)
    else:
        env = env_class(**kwargs_filter(env_class.__init__, env_args))

    for attr_str in ('env_name', 'num_envs', 'max_step', 'state_dim', 'action_dim', 'if_discrete'):
        setattr(env, attr_str, env_args[attr_str])
    return env


def kwargs_filter(function, kwargs: dict) -> dict:
    named, has_var_keyword = _get_func_param_spec(function)
    if has_var_keyword:
        return dict(kwargs)
    return {key: kwargs[key] for key in named.intersection(kwargs.keys())}  # filtered kwargs


def get_gym_env_args(env, if_print: bool) -> dict:
    """get a dict about a standard OpenAI gym env information.

    param env: a standard OpenAI gym env
    param if_print: [bool] print the dict about env information.
    return: env_args [dict]

    env_args = {
        'env_name': env_name,       # [str] the environment name, such as XxxXxx-v0
        'num_envs': num_envs.       # [int] the number of sub envs in vectorized env. `num_envs=1` in single env.
        'max_step': max_step,       # [int] the max step number of an episode.
        'state_dim': state_dim,     # [int] the dimension of state
        'action_dim': action_dim,   # [int] the dimension of action or the number of discrete action
        'if_discrete': if_discrete, # [bool] action space is discrete or continuous
    }
    """
    _filter_gym_wrapper_warning()

    if_gym_standard_env = all(
        hasattr(env, attr) for attr in ('unwrapped', 'observation_space', 'action_space', 'spec')
    )

    if if_gym_standard_env and (not hasattr(env, 'num_envs')):  # isinstance(env, gym.Env):
        spec = getattr(env.unwrapped, 'spec', None)
        env_name = spec.id if spec is not None else getattr(env, 'env_name', type(env.unwrapped).__name__)
        num_envs = getattr(env, 'num_envs', 1)
        max_step = getattr(env, '_max_episode_steps', None)
        if max_step is None and spec is not None:
            max_step = getattr(spec, 'max_episode_steps', None)
        if max_step is None:
            max_step = 12345

        state_shape = env.observation_space.shape
        state_dim = state_shape[0] if len(state_shape) == 1 else list(state_shape)  # sometimes state_dim is a list

        act_space = env.action_space
        act_space_name = type(act_space).__name__
        if_discrete = act_space_name == 'Discrete'
        if if_discrete:  # make sure it is discrete action space
            action_dim = int(act_space.n)
        elif act_space_name == 'Box':  # make sure it is continuous action space
            action_dim = act_space.shape[0]
            if act_space.high is not None and np.any(act_space.high != 1):
                print(f'| WARNING: env.action_space.high {act_space.high}', flush=True)
            if act_space.low is not None and np.any(act_space.low != -1):
                print(f'| WARNING: env.action_space.low {act_space.low}', flush=True)
        else:
            raise RuntimeError('\n| Error in get_gym_env_info(). Please set these value manually:'
                               '\n  `state_dim=int; action_dim=int; if_discrete=bool;`'
                               '\n  And keep action_space in range (-1, 1).')
    else:
        env_name = getattr(env, 'env_name', 'env')
        num_envs = getattr(env, 'num_envs', 1)
        max_step = getattr(env, 'max_step', 12345)
        state_dim = env.state_dim
        action_dim = env.action_dim
        if_discrete = env.if_discrete

    env_args = {'env_name': env_name,
                'num_envs': num_envs,
                'max_step': max_step,
                'state_dim': state_dim,
                'action_dim': action_dim,
                'if_discrete': if_discrete, }
    if if_print:
        env_args_str = repr(env_args).replace(',', f",\n{'':11}")
        print(f"env_args = {env_args_str}", flush=True)
    return env_args


"""vectorized env"""


class SubEnv(Process):
    def __init__(
        self,
        sub_pipe0: Pipe,
        vec_pipe1: Pipe,
        env_class,
        env_args: dict,
        env_id: int = 0,
        *,
        shm_name: Optional[str] = None,
        shm_layout: Optional[Tuple[int, int, int, int, int]] = None,
    ):
        super().__init__()
        self.sub_pipe0 = sub_pipe0
        self.vec_pipe1 = vec_pipe1

        self.env_class = env_class
        self.env_args = env_args.copy()
        self.env_id = env_id
        self.shm_name = shm_name
        self.shm_layout = shm_layout

    def run(self):
        th.set_grad_enabled(False)

        env = None
        shm = None
        try:
            env = _build_sub_env(self.env_class, self.env_args)
            random_seed = self.env_id
            np.random.seed(random_seed)
            th.manual_seed(random_seed)

            if self.shm_name is not None:
                shm = SharedMemory(name=self.shm_name)
                self._run_shm_loop(env, shm)
            else:
                self._run_pipe_loop(env)
        except (EOFError, BrokenPipeError, KeyboardInterrupt):
            pass
        finally:
            if env is not None and hasattr(env, 'close'):
                try:
                    env.close()
                except Exception:
                    pass
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass

    def _run_pipe_loop(self, env):
        recv = self.sub_pipe0.recv
        send = self.vec_pipe1.send
        env_id = self.env_id
        while True:
            action = recv()
            if action is None:
                state = env.reset()[0]
                send((env_id, state))
            elif isinstance(action, _SubEnvClose):
                return
            else:
                state, reward, terminal, truncate = _unpack_step_result(env.step(action))
                if terminal or truncate:
                    state = env.reset()[0]
                send((env_id, state, reward, terminal, truncate))

    def _run_shm_loop(self, env, shm: SharedMemory):
        off_r, off_tm, off_tr, off_act, num_envs = self.shm_layout
        env_id = self.env_id
        state_dim = int(self.env_args['state_dim'])
        action_dim = int(self.env_args['action_dim'])
        if_discrete = bool(self.env_args['if_discrete'])

        buf = shm.buf
        states_arr = np.ndarray((num_envs, state_dim), dtype=np.float32, buffer=buf, offset=0)
        rewards_arr = np.ndarray((num_envs,), dtype=np.float32, buffer=buf, offset=off_r)
        term_arr = np.ndarray((num_envs,), dtype=np.bool_, buffer=buf, offset=off_tm)
        trunc_arr = np.ndarray((num_envs,), dtype=np.bool_, buffer=buf, offset=off_tr)
        act_arr = np.ndarray(
            (num_envs,) if if_discrete else (num_envs, action_dim),
            dtype=np.int64 if if_discrete else np.float32,
            buffer=buf,
            offset=off_act,
        )

        recv_bytes = self.sub_pipe0.recv_bytes
        send_bytes = self.vec_pipe1.send_bytes
        try:
            while True:
                cmd = recv_bytes()
                if cmd == _CMD_CLOSE:
                    return
                if cmd == _CMD_RESET:
                    state = env.reset()[0]
                    states_arr[env_id] = state
                    send_bytes(_ACK_OK)
                else:
                    if if_discrete:
                        action_in = int(act_arr[env_id])
                    else:
                        action_in = act_arr[env_id].copy()
                    state, reward, terminal, truncate = _unpack_step_result(env.step(action_in))
                    if terminal or truncate:
                        state = env.reset()[0]
                    states_arr[env_id] = state
                    rewards_arr[env_id] = reward
                    term_arr[env_id] = terminal
                    trunc_arr[env_id] = truncate
                    send_bytes(_ACK_OK)
        except (EOFError, BrokenPipeError, KeyboardInterrupt):
            return
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")
            try:
                send_bytes(_ERR_PREFIX + struct.pack("<I", len(err_msg)) + err_msg)
            except Exception:
                pass
            raise


def _cleanup_vec_env(sub_pipe1s, res_pipes, sub_envs, shm):
    for pipe in sub_pipe1s:
        try:
            if not pipe.closed:
                pipe.send_bytes(_CMD_CLOSE)
        except Exception:
            pass
    for proc in sub_envs:
        try:
            if proc.is_alive():
                proc.join(timeout=0.5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=0.5)
        except Exception:
            pass
    for pipe in (*sub_pipe1s, *res_pipes):
        try:
            if not pipe.closed:
                pipe.close()
        except Exception:
            pass
    if shm is not None:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


class VecEnv:
    def __init__(self, env_class: object, env_args: dict, num_envs: int, gpu_id: int = -1):
        self.device = th.device(f"cuda:{gpu_id}" if (th.cuda.is_available() and (gpu_id >= 0)) else "cpu")
        self.num_envs = num_envs  # the number of sub env in vectorized env.

        '''the necessary env information when you design a custom env'''
        env_args = env_args.copy()
        self.env_name = env_args['env_name']  # the name of this env.
        self.max_step = env_args['max_step']  # the max step number in an episode for evaluation
        self.state_dim = env_args['state_dim']  # feature number of state
        self.action_dim = env_args['action_dim']  # feature number of action
        self.if_discrete = env_args['if_discrete']  # discrete action or continuous action

        '''speed up with multiprocessing: Process, Pipe, SharedMemory'''
        assert 1 <= self.num_envs <= 64
        self._closed = False
        self._finalizer = None
        self._shm = None
        self._states_arr = None
        self._rewards_arr = None
        self._term_arr = None
        self._trunc_arr = None
        self._act_arr = None

        use_shm = (
            isinstance(self.state_dim, (int, np.integer))
            and not isinstance(self.state_dim, bool)
            and int(self.state_dim) > 0
            and isinstance(self.action_dim, (int, np.integer))
            and not isinstance(self.action_dim, bool)
            and int(self.action_dim) > 0
        )

        if use_shm:
            self._use_shm = True
            state_dim = int(self.state_dim)
            action_dim = int(self.action_dim)
            s_bytes = self.num_envs * state_dim * 4
            off_r = s_bytes
            off_tm = off_r + self.num_envs * 4
            off_tr = off_tm + self.num_envs
            off_act = ((off_tr + self.num_envs + 7) // 8) * 8
            act_itemsize = 8 if self.if_discrete else 4
            act_elems = self.num_envs if self.if_discrete else self.num_envs * action_dim
            total_bytes = off_act + act_elems * act_itemsize

            self._shm = SharedMemory(create=True, size=max(total_bytes, 1))
            buf = self._shm.buf
            self._states_arr = np.ndarray((self.num_envs, state_dim), dtype=np.float32, buffer=buf, offset=0)
            self._rewards_arr = np.ndarray((self.num_envs,), dtype=np.float32, buffer=buf, offset=off_r)
            self._term_arr = np.ndarray((self.num_envs,), dtype=np.bool_, buffer=buf, offset=off_tm)
            self._trunc_arr = np.ndarray((self.num_envs,), dtype=np.bool_, buffer=buf, offset=off_tr)
            self._act_arr = np.ndarray(
                (self.num_envs,) if self.if_discrete else (self.num_envs, action_dim),
                dtype=np.int64 if self.if_discrete else np.float32,
                buffer=buf,
                offset=off_act,
            )
            shm_layout = (off_r, off_tm, off_tr, off_act, self.num_envs)
            shm_name = self._shm.name

            sub_pipe0s, sub_pipe1s = list(zip(*[Pipe(duplex=False) for _ in range(self.num_envs)]))
            res_pipe0s, res_pipe1s = list(zip(*[Pipe(duplex=False) for _ in range(self.num_envs)]))
            self.sub_pipe1s = sub_pipe1s
            self._res_pipe0s = res_pipe0s
            self.vec_pipe0 = None

            self.sub_envs = [
                SubEnv(
                    sub_pipe0=sub_pipe0,
                    vec_pipe1=res_pipe1,
                    env_class=env_class,
                    env_args=env_args,
                    env_id=env_id,
                    shm_name=shm_name,
                    shm_layout=shm_layout,
                )
                for env_id, (sub_pipe0, res_pipe1) in enumerate(zip(sub_pipe0s, res_pipe1s))
            ]
            try:
                for proc in self.sub_envs:
                    proc.daemon = True
                    proc.start()
            except Exception:
                self.close()
                raise
            for pipe in (*sub_pipe0s, *res_pipe1s):
                pipe.close()
        else:
            self._use_shm = False
            self.res_list = [[] for _ in range(self.num_envs)]
            self._states_buf = None

            sub_pipe0s, sub_pipe1s = list(zip(*[Pipe(duplex=False) for _ in range(self.num_envs)]))
            self.sub_pipe1s = sub_pipe1s

            vec_pipe0, vec_pipe1 = Pipe(duplex=False)  # recv, send
            self.vec_pipe0 = vec_pipe0
            self._res_pipe0s = None

            self.sub_envs = [
                SubEnv(sub_pipe0=sub_pipe0, vec_pipe1=vec_pipe1,
                       env_class=env_class, env_args=env_args, env_id=env_id)
                for env_id, sub_pipe0 in enumerate(sub_pipe0s)
            ]

            try:
                for proc in self.sub_envs:
                    proc.daemon = True
                    proc.start()
            except Exception:
                self.close()
                raise
            for pipe in (*sub_pipe0s, vec_pipe1):
                pipe.close()

        res_pipes = self._res_pipe0s if self._use_shm else (self.vec_pipe0,)
        self._finalizer = weakref.finalize(
            self, _cleanup_vec_env, self.sub_pipe1s, res_pipes, self.sub_envs, self._shm
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def _check_ack_bytes(self, ack: bytes):
        if ack == _ACK_OK:
            return
        if ack.startswith(_ERR_PREFIX) and len(ack) >= 5:
            msg_len = struct.unpack("<I", ack[1:5])[0]
            msg = ack[5:5 + msg_len].decode("utf-8", errors="replace")
            raise RuntimeError(f"SubEnv worker failed: {msg}")
        raise RuntimeError(f"SubEnv worker terminated unexpectedly (ack={ack!r})")

    @th.no_grad()
    def reset(self) -> Tuple[TEN, dict]:  # reset the agent in env
        if self._use_shm:
            send_bytes = _CMD_RESET
            for pipe in self.sub_pipe1s:
                pipe.send_bytes(send_bytes)
            for rp0 in self._res_pipe0s:
                self._check_ack_bytes(rp0.recv_bytes())
            states = th.from_numpy(self._states_arr.copy()).to(device=self.device)
            return states, {}

        for pipe in self.sub_pipe1s:
            pipe.send(None)
        states, = self.get_orderly_zip_list_return()
        if (
            isinstance(self.state_dim, (int, np.integer))
            and not isinstance(self.state_dim, bool)
            and int(self.state_dim) > 0
        ):
            states_arr = np.asarray(states, dtype=np.float32)
            states = th.from_numpy(states_arr).to(device=self.device)
        else:
            states = th.tensor(np.stack(states), dtype=th.float32, device=self.device)
        info_dicts = dict()
        return states, info_dicts

    @th.no_grad()
    def step(self, action: TEN) -> Tuple[TEN, TEN, TEN, TEN, dict]:  # agent interacts in env
        action_np = action.detach().cpu().numpy() if isinstance(action, th.Tensor) else np.asarray(action)
        if self._use_shm:
            if self.if_discrete:
                self._act_arr[:] = action_np.reshape(self.num_envs)
            elif action_np.dtype == np.float32 and action_np.flags.c_contiguous:
                np.copyto(self._act_arr, action_np)
            else:
                self._act_arr[:] = action_np

            send_bytes = _CMD_STEP
            for pipe in self.sub_pipe1s:
                pipe.send_bytes(send_bytes)
            for rp0 in self._res_pipe0s:
                self._check_ack_bytes(rp0.recv_bytes())

            states = th.from_numpy(self._states_arr.copy()).to(device=self.device)
            rewards = th.from_numpy(self._rewards_arr.copy()).to(device=self.device)
            terminal = th.from_numpy(self._term_arr.copy()).to(device=self.device)
            truncate = th.from_numpy(self._trunc_arr.copy()).to(device=self.device)
            return states, rewards, terminal, truncate, {}

        if self.if_discrete:
            action_np = action_np.reshape(self.num_envs)
        for pipe, a in zip(self.sub_pipe1s, action_np):
            pipe.send(a)

        states, rewards, terminal, truncate = self.get_orderly_zip_list_return()
        states = th.from_numpy(np.asarray(states, dtype=np.float32)).to(device=self.device)
        rewards = th.from_numpy(np.asarray(rewards, dtype=np.float32)).to(device=self.device)
        terminal = th.from_numpy(np.asarray(terminal, dtype=np.bool_)).to(device=self.device)
        truncate = th.from_numpy(np.asarray(truncate, dtype=np.bool_)).to(device=self.device)
        info_dicts = dict()
        return states, rewards, terminal, truncate, info_dicts

    def close(self):
        if self._closed:
            return
        self._closed = True

        if self._use_shm:
            for pipe in self.sub_pipe1s:
                try:
                    if not pipe.closed:
                        pipe.send_bytes(_CMD_CLOSE)
                except Exception:
                    pass
        else:
            for pipe in self.sub_pipe1s:
                try:
                    if not pipe.closed:
                        pipe.send(_PIPE_CLOSE)
                except Exception:
                    pass
                try:
                    if not pipe.closed:
                        pipe.close()
                except Exception:
                    pass

        for process in self.sub_envs:
            if process.is_alive():
                process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)

        for pipe in self.sub_pipe1s:
            try:
                pipe.close()
            except Exception:
                pass

        if self._use_shm:
            for pipe in self._res_pipe0s:
                try:
                    pipe.close()
                except Exception:
                    pass
            self._states_arr = None
            self._rewards_arr = None
            self._term_arr = None
            self._trunc_arr = None
            self._act_arr = None
            if self._shm is not None:
                try:
                    self._shm.close()
                except Exception:
                    pass
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
                self._shm = None
        else:
            if self.vec_pipe0 is not None:
                try:
                    self.vec_pipe0.close()
                except Exception:
                    pass

        if self._finalizer is not None:
            self._finalizer.detach()

    def get_orderly_zip_list_return(self):
        res_list = self.res_list
        for _ in range(self.num_envs):
            res = self.vec_pipe0.recv()
            res_list[res[0]] = res[1:]
        return list(zip(*res_list))


def check_vec_env():
    import gymnasium as gym
    num_envs = 3
    gpu_id = 0

    env_class = gym.make  # run a custom env: PendulumEnv, which based on OpenAI pendulum
    env_args = {'env_name': 'CartPole-v1',
                'max_step': 500,
                'state_dim': 4,
                'action_dim': 2,
                'if_discrete': True, }

    env = VecEnv(env_class=env_class, env_args=env_args, num_envs=num_envs, gpu_id=gpu_id)

    device = th.device(f"cuda:{gpu_id}" if (th.cuda.is_available() and (gpu_id >= 0)) else "cpu")
    state, info_dict = env.reset()
    print(f"| num_envs {num_envs}  state.shape {state.shape}", flush=True)

    for i in range(4):
        if env.if_discrete:  # state -> action
            action = th.randint(0, env.action_dim, size=(num_envs,), device=device)
        else:
            action = th.zeros(size=(num_envs,), dtype=th.float32, device=device)
        state, reward, terminal, truncate, info_dict = env.step(action)

        print(f"| num_envs {num_envs}  {[t.shape for t in (state, reward, terminal, truncate)]}", flush=True)
    env.close() if hasattr(env, 'close') else None


if __name__ == '__main__':
    check_vec_env()
