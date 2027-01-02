import math
import numpy as np
import torch as th
from copy import deepcopy
from typing import Optional, Tuple, List

from .AgentBase import AgentBase
from .AgentBase import ActorBase, CriticBase
from .AgentBase import build_mlp, layer_init_with_orthogonal
from ..train import Config
from ..train import ReplayBuffer

TEN = th.Tensor


class AgentTD3(AgentBase):
    """Twin Delayed DDPG algorithm.
    Addressing Function Approximation Error in Actor-Critic Methods. 2018.
    """

    def __init__(self, net_dims: [int], state_dim: int, action_dim: int, gpu_id: int = 0, args: Config = Config()):
        super().__init__(net_dims, state_dim, action_dim, gpu_id, args)
        self.update_freq = getattr(args, 'update_freq', 2)  # delayed policy update frequency
        self.num_ensembles = getattr(args, 'num_ensembles', 8)  # the number of critic networks
        self.policy_noise_std = getattr(args, 'policy_noise_std', 0.10)  # std of target policy smoothing noise
        self.policy_noise_clip = getattr(args, 'policy_noise_clip', 0.50)  # clip range of target policy smoothing noise
        if hasattr(args, 'explore_noise_std'):
            self.explore_noise_std = args.explore_noise_std
        else:
            self.explore_noise_std = getattr(args, 'explore_noise', 0.05)  # standard deviation of exploration noise

        self.act = Actor(net_dims, state_dim, action_dim).to(self.device)
        self.cri = CriticTwin(net_dims, state_dim, action_dim, num_ensembles=self.num_ensembles).to(self.device)
        self.act_target = deepcopy(self.act)
        self.cri_target = deepcopy(self.cri)
        self.act_optimizer = th.optim.Adam(self.act.parameters(), self.learning_rate)
        self.cri_optimizer = th.optim.Adam(self.cri.parameters(), self.learning_rate)

    def update_objectives(self, buffer: ReplayBuffer, update_t: int) -> Tuple[float, float]:
        assert isinstance(update_t, int)
        with th.no_grad():
            if self.if_use_per:
                (state, action, reward, undone, unmask, next_state,
                 is_weight, is_index) = buffer.sample_for_per(self.batch_size)
            else:
                state, action, reward, undone, unmask, next_state = buffer.sample(self.batch_size)
                is_weight, is_index = None, None

            next_action = self.act.get_action(
                next_state,
                action_std=self.policy_noise_std,
                noise_clip=self.policy_noise_clip,
            )  # target policy smoothing
            next_q = self.cri_target.get_q_values(next_state, next_action).amin(dim=1)

            q_label = reward + undone * self.gamma * next_q

        q_values = self.cri.get_q_values(state, action)
        q_labels = q_label.view((-1, 1)).expand(-1, q_values.shape[1])
        td_error = self.criterion(q_values, q_labels).mean(dim=1) * unmask
        if self.if_use_per:
            obj_critic = (td_error * is_weight).mean()
            buffer.td_error_update_for_per(is_index.detach(), td_error.detach())
        else:
            obj_critic = td_error.mean()
        if self.lambda_fit_cum_r != 0:
            cum_reward_mean = buffer.cum_rewards[buffer.ids0, buffer.ids1].detach().mean().expand(q_values.shape[1])
            obj_critic = obj_critic + self.criterion(cum_reward_mean, q_values.mean(dim=0)).mean() * self.lambda_fit_cum_r
        self.optimizer_backward(self.cri_optimizer, obj_critic)
        self.soft_update(self.cri_target, self.cri, self.soft_update_tau)

        if update_t % self.update_freq == 0:  # delay update
            cri_params = [p for p in self.cri.parameters() if p.requires_grad]
            for p in cri_params:
                p.requires_grad_(False)
            try:
                action_pg = self.act(state)  # action to policy gradient
                obj_actor = self.cri(state, action_pg).mean()
                self.optimizer_backward(self.act_optimizer, -obj_actor)
            finally:
                for p in cri_params:
                    p.requires_grad_(True)
            self.soft_update(self.act_target, self.act, self.soft_update_tau)
            return obj_critic.item(), obj_actor.item()
        return obj_critic.item(), float('nan')


class AgentDDPG(AgentBase):
    """DDPG(Deep Deterministic Policy Gradient)
    Continuous control with deep reinforcement learning. 2015.
    """

    def __init__(self, net_dims: [int], state_dim: int, action_dim: int, gpu_id: int = 0, args: Config = Config()):
        super().__init__(net_dims=net_dims, state_dim=state_dim, action_dim=action_dim, gpu_id=gpu_id, args=args)
        if hasattr(args, 'explore_noise_std'):
            self.explore_noise_std = args.explore_noise_std
        else:
            self.explore_noise_std = getattr(args, 'explore_noise', self.explore_noise_std)

        self.act = Actor(net_dims=net_dims, state_dim=state_dim, action_dim=action_dim).to(self.device)
        self.cri = Critic(net_dims=net_dims, state_dim=state_dim, action_dim=action_dim).to(self.device)
        self.act_target = deepcopy(self.act)
        self.cri_target = deepcopy(self.cri)
        self.act_optimizer = th.optim.Adam(self.act.parameters(), self.learning_rate)
        self.cri_optimizer = th.optim.Adam(self.cri.parameters(), self.learning_rate)


class OrnsteinUhlenbeckNoise:
    def __init__(self, size: int, theta=0.15, sigma=0.3, ou_noise=0.0, dt=1e-2, mu=0.0):
        """
        The noise of Ornstein-Uhlenbeck Process: dx = theta * (mu - x) * dt + sigma * dW

        Source: https://github.com/slowbull/DDPG/blob/master/src/explorationnoise.py
        It makes Zero-mean Gaussian Noise more stable.
        It helps agent explore better in an inertial system.
        Don't abuse OU Process. OU process has too many hyperparameters and over fine-tuning make no sense.

        int size: the size of noise, shape = (-1, action_dim)
        float theta: mean-reversion rate of OU-noise
        float sigma: volatility scale of OU-noise
        float ou_noise: initialize OU-noise
        float dt: time step
        float mu: long-run mean of OU-noise
        """
        self._theta = theta
        self._sigma = sigma
        self._dt = dt
        self._mu = mu
        self._decay = 1.0 - theta * dt
        self._noise_scale = sigma * math.sqrt(dt)
        self._drift = theta * mu * dt
        self._has_drift = bool(np.any(self._drift))
        self.ou_noise = ou_noise
        self.size = size

    @property
    def theta(self):
        return self._theta

    @theta.setter
    def theta(self, value):
        self._theta = value
        self._decay = 1.0 - self._theta * self._dt
        self._drift = self._theta * self._mu * self._dt
        self._has_drift = bool(np.any(self._drift))

    @property
    def sigma(self):
        return self._sigma

    @sigma.setter
    def sigma(self, value):
        self._sigma = value
        self._noise_scale = self._sigma * math.sqrt(self._dt)

    @property
    def dt(self):
        return self._dt

    @dt.setter
    def dt(self, value):
        self._dt = value
        self._decay = 1.0 - self._theta * self._dt
        self._noise_scale = self._sigma * math.sqrt(self._dt)
        self._drift = self._theta * self._mu * self._dt
        self._has_drift = bool(np.any(self._drift))

    @property
    def mu(self):
        return self._mu

    @mu.setter
    def mu(self, value):
        self._mu = value
        self._drift = self._theta * self._mu * self._dt
        self._has_drift = bool(np.any(self._drift))

    def __call__(self) -> float:
        """
        output a OU-noise

        return array ou_noise: a noise generated by Ornstein-Uhlenbeck Process
        """
        noise = np.random.normal(scale=self._noise_scale, size=self.size)
        if self._has_drift:
            self.ou_noise = self._decay * self.ou_noise + self._drift + noise
        else:
            self.ou_noise = self._decay * self.ou_noise + noise
        return self.ou_noise


'''network'''


class Actor(ActorBase):
    def __init__(self, net_dims: List[int], state_dim: int, action_dim: int):
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.net = build_mlp(dims=[state_dim, *net_dims, action_dim])
        layer_init_with_orthogonal(self.net[-1], std=0.1)

    @th.no_grad()
    def get_action(self, state: TEN, action_std: float, noise_clip: Optional[float] = None) -> TEN:  # for exploration & target smoothing
        action = self.net(state).tanh()
        if noise_clip is not None and noise_clip <= 0.0:
            return action.clamp_(-1.0, 1.0)
        if isinstance(action_std, (int, float)):
            if action_std <= 0.0:
                return action.clamp_(-1.0, 1.0)
            if noise_clip is not None:
                noise = th.empty_like(action).normal_().mul_(action_std).clamp_(-noise_clip, noise_clip)
                return action.add_(noise).clamp_(-1.0, 1.0)
            return th.normal(action, action_std).clamp_(-1.0, 1.0)
        noise = th.empty_like(action).normal_().mul_(action_std)
        if noise_clip is not None:
            noise.clamp_(-noise_clip, noise_clip)
        return action.add_(noise).clamp_(-1.0, 1.0)


class Critic(CriticBase):
    def __init__(self, net_dims: List[int], state_dim: int, action_dim: int):
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.net = build_mlp(dims=[state_dim + action_dim, *net_dims, 1])
        layer_init_with_orthogonal(self.net[-1], std=0.5)


class CriticTwin(CriticBase):  # shared parameter
    def __init__(self, net_dims: List[int], state_dim: int, action_dim: int, num_ensembles: int = 2):
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.net = build_mlp(dims=[state_dim + action_dim, *net_dims, num_ensembles])
        layer_init_with_orthogonal(self.net[-1], std=0.5)
