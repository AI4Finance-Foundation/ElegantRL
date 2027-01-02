import os
from copy import deepcopy
from typing import List, Optional, Sequence, Tuple, Union

import torch as th

from ..train import Config
from .AgentBase import AgentBase
from .AgentTD3 import Actor, AgentDDPG, Critic

TEN = th.Tensor


def _load_checkpoint(file_path: str, device: th.device):
    try:
        return th.load(file_path, map_location=device, weights_only=False)
    except TypeError:
        return th.load(file_path, map_location=device)


def _unpack_reset(reset_out):
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        return reset_out[0]
    return reset_out


class AgentMADDPG(AgentBase):
    """
    Bases: ``AgentBase``

    Multi-Agent DDPG algorithm. “Multi-Agent Actor-Critic for Mixed Cooperative-Competitive”. R Lowe. et al.. 2017.

    :param net_dim[int]: the dimension of networks (the width of neural networks)
    :param state_dim[int]: the dimension of state (the number of state vector)
    :param action_dim[int]: the dimension of action (the number of continuous actions)
    :param learning_rate[float]: learning rate of optimizer
    :param gamma[float]: discount factor of future rewards
    :param n_agents[int]: number of agents
    :param if_use_per[bool]: PER (off-policy) or GAE (on-policy) for sparse reward
    :param env_num[int]: the env number of VectorEnv. env_num == 1 means don't use VectorEnv
    :param agent_id[int]: if the visible_gpu is '1,9,3,4', agent_id=1 means (1,9,4,3)[agent_id] == 9
    """

    def __init__(
        self,
        net_dims: Optional[Sequence[int]] = None,
        state_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        gpu_id: int = -1,
        args: Optional[Config] = None,
    ):
        init_net_dims = list(net_dims) if net_dims is not None else [64, 64]
        init_state_dim = int(state_dim) if state_dim is not None else 1
        init_action_dim = int(action_dim) if action_dim is not None else 1
        init_args = args if args is not None else Config()
        init_args.gpu_id = gpu_id
        super().__init__(
            net_dims=init_net_dims,
            state_dim=init_state_dim,
            action_dim=init_action_dim,
            gpu_id=gpu_id,
            args=init_args,
        )
        self.ClassAct = Actor
        self.ClassCri = Critic
        self.if_use_cri_target = True
        self.if_use_act_target = True
        self.agents: List[AgentDDPG] = []
        self.n_agents = 1
        self.n_states = init_state_dim
        self.n_actions = init_action_dim
        self.states = None
        self.explore_env = self._explore_one_env
        self.if_off_policy = True

    def init(
        self,
        net_dim: Union[int, Sequence[int]],
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-4,
        gamma: float = 0.95,
        n_agents: int = 1,
        if_use_per: bool = False,
        env_num: int = 1,
        agent_id: int = 0,
    ):
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")

        self.device = th.device(
            f"cuda:{agent_id}"
            if (th.cuda.is_available() and (agent_id >= 0))
            else "cpu"
        )
        net_dims = [net_dim, net_dim] if isinstance(net_dim, int) else list(net_dim)

        agent_args = Config(
            agent_class=AgentDDPG,
            env_args={
                "env_name": "MADDPGEnv",
                "num_envs": env_num,
                "max_step": 100,
                "state_dim": state_dim * n_agents,
                "action_dim": action_dim * n_agents,
                "if_discrete": False,
            },
        )
        agent_args.gpu_id = agent_id
        agent_args.learning_rate = learning_rate
        agent_args.gamma = gamma
        agent_args.if_use_per = if_use_per
        agent_args.if_discrete = False

        joint_state_dim = state_dim * n_agents
        joint_action_dim = action_dim * n_agents

        self.agents = []
        for _ in range(n_agents):
            agent = AgentDDPG(
                net_dims=net_dims,
                state_dim=joint_state_dim,
                action_dim=joint_action_dim,
                gpu_id=agent_id,
                args=agent_args,
            )
            agent.act = Actor(
                net_dims=net_dims, state_dim=state_dim, action_dim=action_dim
            ).to(self.device)
            agent.act_target = deepcopy(agent.act)
            agent.act_optimizer = th.optim.Adam(
                agent.act.parameters(), lr=learning_rate
            )
            self.agents.append(agent)

        self.explore_env = self._explore_one_env
        self.if_off_policy = True
        self.n_agents = n_agents
        self.n_states = state_dim
        self.n_actions = action_dim
        self.batch_size = net_dims[0]
        self.gamma = gamma
        self.update_tau = 5e-3
        self.if_use_per = if_use_per
        self.num_envs = env_num
        self.states = None

    def _prepare_batch_tensors(
        self,
        rewards: TEN,
        dones: TEN,
        actions: TEN,
        observations: TEN,
        next_obs: TEN,
        is_undone: bool = False,
    ) -> Tuple[TEN, TEN, TEN, TEN, TEN, TEN]:
        if observations.ndim == 3:
            batch_size = observations.shape[0]
            obs_per_agent = observations
            next_obs_per_agent = next_obs
            actions_per_agent = actions
            obs_flat = observations.reshape(batch_size, -1)
            next_obs_flat = next_obs.reshape(batch_size, -1)
            actions_flat = actions.reshape(batch_size, -1)
        else:
            batch_size = observations.shape[0]
            obs_flat = observations
            next_obs_flat = next_obs
            actions_flat = actions
            obs_per_agent = observations.reshape(batch_size, self.n_agents, self.n_states)
            next_obs_per_agent = next_obs.reshape(batch_size, self.n_agents, self.n_states)
            actions_per_agent = actions.reshape(batch_size, self.n_agents, self.n_actions)

        if obs_flat.device != self.device:
            obs_flat = obs_flat.to(self.device)
            obs_per_agent = obs_per_agent.to(self.device)
        if next_obs_flat.device != self.device:
            next_obs_flat = next_obs_flat.to(self.device)
            next_obs_per_agent = next_obs_per_agent.to(self.device)
        if actions_flat.device != self.device:
            actions_flat = actions_flat.to(self.device)
            actions_per_agent = actions_per_agent.to(self.device)
        if rewards.device != self.device:
            rewards = rewards.to(self.device)
        if dones.device != self.device:
            dones = dones.to(self.device)

        not_done = dones.to(dtype=rewards.dtype) if is_undone else (1.0 - dones.to(dtype=rewards.dtype))
        return rewards, not_done, actions_flat, actions_per_agent, obs_flat, obs_per_agent, next_obs_flat, next_obs_per_agent

    def update_agent(
        self,
        rewards: TEN,
        dones: TEN,
        actions: TEN,
        observations: TEN,
        next_obs: TEN,
        index: int,
        *,
        _prepared: Optional[Tuple[TEN, TEN, TEN, TEN, TEN, TEN, TEN, TEN]] = None,
        _target_actions: Optional[Tuple[TEN, ...]] = None,
    ):
        """
        Update the single agent neural networks, called by update_net.

        :param rewards: reward tensor of the sampled batch, shape (B,) or (B, n_agents)
        :param dones: done (or undone when passed from update_net) tensor, shape (B,) or (B, n_agents)
        :param actions: action tensor of the sampled batch, shape (B, n_agents * action_dim) or (B, n_agents, action_dim)
        :param observations: observation tensor of the sampled batch, shape (B, n_agents * state_dim) or (B, n_agents, state_dim)
        :param next_obs: next_observation tensor of the sampled batch
        :param index: ID of the agent
        """
        curr_agent = self.agents[index]

        if _prepared is None:
            (
                rewards,
                not_done,
                actions_flat,
                actions_per_agent,
                obs_flat,
                obs_per_agent,
                next_obs_flat,
                next_obs_per_agent,
            ) = self._prepare_batch_tensors(
                rewards, dones, actions, observations, next_obs, is_undone=False
            )
        else:
            (
                rewards,
                not_done,
                actions_flat,
                actions_per_agent,
                obs_flat,
                obs_per_agent,
                next_obs_flat,
                next_obs_per_agent,
            ) = _prepared

        with th.no_grad():
            if _target_actions is None:
                action_target_all = th.cat(
                    [
                        self.agents[i].act_target(next_obs_per_agent[:, i])
                        for i in range(self.n_agents)
                    ],
                    dim=1,
                )
            else:
                action_target_all = th.cat(_target_actions, dim=1)

            next_q = curr_agent.cri_target(next_obs_flat, action_target_all).squeeze(dim=1)
            rewards_i = rewards if rewards.ndim == 1 else rewards[:, index]
            not_done_i = not_done if not_done.ndim == 1 else not_done[:, index]
            target_value = rewards_i + self.gamma * not_done_i * next_q

        # Critic update first so policy gradient evaluates the updated critic without
        # accumulating wasted critic weight gradients during actor backward.
        actual_value = curr_agent.cri(obs_flat, actions_flat).squeeze(dim=1)
        vf_loss = curr_agent.criterion(actual_value, target_value).mean()
        curr_agent.cri_optimizer.zero_grad(set_to_none=True)
        vf_loss.backward()
        curr_agent.cri_optimizer.step()

        # Actor update with centralized critic weights frozen to skip dQ/dW_critic GEMMs.
        curr_pol_out = curr_agent.act(obs_per_agent[:, index])
        all_pol_acs = [
            curr_pol_out if i == index else actions_per_agent[:, i]
            for i in range(self.n_agents)
        ]
        pol_actions_flat = th.cat(all_pol_acs, dim=1)

        cri_params = list(curr_agent.cri.parameters())
        for param in cri_params:
            param.requires_grad_(False)
        try:
            pol_loss = -curr_agent.cri(obs_flat, pol_actions_flat).mean()
            curr_agent.act_optimizer.zero_grad(set_to_none=True)
            pol_loss.backward()
            curr_agent.act_optimizer.step()
        finally:
            for param in cri_params:
                param.requires_grad_(True)

    def update_net(self, buffer, batch_size: int, repeat_times: float, soft_update_tau: float):
        """
        Update the neural networks by sampling batch data from ``ReplayBuffer``.

        :param buffer: the ReplayBuffer instance (supports standard ElegantRL ``ReplayBuffer.sample``
            and legacy ``sample_batch`` buffers).
        :param batch_size: the size of batch data for Stochastic Gradient Descent (SGD).
        :param repeat_times: the number of gradient update iterations per call.
        :param soft_update_tau: the soft update parameter.
        """
        if repeat_times <= 0:
            return

        has_update_now_len = hasattr(buffer, "update_now_len")
        use_erl_buffer = hasattr(buffer, "sample")
        n_updates = max(1, int(repeat_times))

        self.batch_size = batch_size
        self.update_tau = soft_update_tau

        prev_grad_enabled = th.is_grad_enabled()
        th.set_grad_enabled(True)
        try:
            for _ in range(n_updates):
                if has_update_now_len:
                    buffer.update_now_len()
                if use_erl_buffer:
                    obs_flat, actions_flat, rewards, undone, _unmask, next_obs_flat = buffer.sample(
                        self.batch_size
                    )
                    dones_or_undone = undone
                    is_undone = True
                else:
                    rewards, dones_or_undone, actions_flat, obs_flat, next_obs_flat = buffer.sample_batch(
                        self.batch_size
                    )
                    is_undone = False

                prepared = self._prepare_batch_tensors(
                    rewards,
                    dones_or_undone,
                    actions_flat,
                    obs_flat,
                    next_obs_flat,
                    is_undone=is_undone,
                )
                next_obs_per_agent = prepared[7]
                with th.no_grad():
                    target_actions = tuple(
                        agent.act_target(next_obs_per_agent[:, i])
                        for i, agent in enumerate(self.agents)
                    )

                for index in range(self.n_agents):
                    self.update_agent(
                        rewards,
                        dones_or_undone,
                        actions_flat,
                        obs_flat,
                        next_obs_flat,
                        index,
                        _prepared=prepared,
                        _target_actions=target_actions,
                    )

            for agent in self.agents:
                self.soft_update(agent.cri_target, agent.cri, self.update_tau)
                self.soft_update(agent.act_target, agent.act, self.update_tau)
        finally:
            th.set_grad_enabled(prev_grad_enabled)

    @th.no_grad()
    def _explore_one_env(self, env, target_step: int) -> list:
        """
        Exploring the environment for target_step.
        :param env: the Environment instance to be explored.
        :param target_step: target steps to explore.
        """
        traj_temp = []
        k = 0
        state = self.states
        if state is None:
            state = _unpack_reset(env.reset())

        for _ in range(target_step):
            k += 1
            actions = self.select_actions(state)
            step_out = env.step(actions)
            if len(step_out) == 5:
                next_s, reward, done, truncate, _ = step_out
                global_done = all(bool(d) for d in done) or all(bool(t) for t in truncate)
            else:
                next_s, reward, done, _ = step_out
                global_done = all(bool(d) for d in done)
            traj_temp.append((state, reward, done, actions))
            if global_done or k > 100:
                state = _unpack_reset(env.reset())
                k = 0
            else:
                state = next_s
        self.states = state
        return traj_temp

    @th.no_grad()
    def select_actions(self, states) -> List[TEN]:
        """
        Select continuous actions for exploration.

        :param states: states.shape == (n_agents, state_dim) or (n_agents, batch_size, state_dim)
            or sequence of per-agent state tensors.
        :return: list of per-agent action tensors, -1 < action < +1
        """
        if isinstance(states, TEN):
            if states.device != self.device:
                states = states.to(self.device)
            is_2d = states.ndim == 2
        else:
            is_2d = False

        actions = []
        for i in range(self.n_agents):
            agent = self.agents[i]
            state_i = states[i]
            if not isinstance(state_i, TEN):
                state_i = th.as_tensor(state_i, dtype=th.float32, device=self.device)
            elif state_i.device != self.device:
                state_i = state_i.to(self.device)
            if state_i.ndim == 1:
                state_i = state_i.unsqueeze(0)
            if hasattr(agent, "select_actions"):
                action = agent.select_actions(state_i)
            elif getattr(agent, "explore_noise_std", None) is not None and hasattr(agent.act, "net"):
                action_avg = agent.act.net(state_i).tanh()
                action = th.normal(action_avg, agent.explore_noise_std).clip_(-1.0, 1.0)
                if is_2d and action.shape[0] == 1:
                    action = action.squeeze(0)
            else:
                action = agent.explore_action(state_i)
            actions.append(action)
        return actions

    def save_or_load_agent(self, cwd: str, if_save: bool):
        """
        Save or load training files for each agent in subdirectories under ``cwd``.

        :param cwd: Current Working Directory. ElegantRL saves training files in CWD.
        :param if_save: True: save files. False: load files.
        """
        save_attr_names = ("act", "act_target", "act_optimizer", "cri", "cri_target", "cri_optimizer")
        for i in range(self.n_agents):
            agent_dir = os.path.join(cwd, str(i))
            agent = self.agents[i]
            if if_save:
                os.makedirs(agent_dir, exist_ok=True)
                for attr_name in save_attr_names:
                    obj = getattr(agent, attr_name, None)
                    if obj is not None:
                        th.save(obj, os.path.join(agent_dir, f"{attr_name}.pth"))
            elif os.path.isdir(agent_dir):
                for attr_name in save_attr_names:
                    file_path = os.path.join(agent_dir, f"{attr_name}.pth")
                    if getattr(agent, attr_name, None) is not None and os.path.isfile(file_path):
                        setattr(agent, attr_name, _load_checkpoint(file_path, self.device))
