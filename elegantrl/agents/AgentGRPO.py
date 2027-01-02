"""Critic-free Group Relative Policy Optimization (GRPO, arXiv:2402.03300).

Group trajectories in completion order. For R_i = sum_k gamma**k * r_ik,
every step of trajectory i receives A_i = (R_i - mean_g) / (std_g + eps)
using the population standard deviation. Set std_normalize=False for the
Dr. GRPO variant (arXiv:2503.20783), A_i = R_i - mean_g. In "rtg" mode
normalize discounted rewards-to-go over all steps of the group instead.

With r = exp(log pi - log pi_old), maximize the valid-step mean of
min(r*A, clip(r, 1-low, 1+high)*A) + lambda_entropy*H - kl_beta*k3,
where d = log pi_ref - log pi and Schulman's k3 = max(expm1(d) - d, 0).
Both log ratios are bounded before exponentiation. Omitting the critic
saves its parameters, gradients and optimizer state. Only a positive KL
weight needs a frozen reference actor.

Example:
    from elegantrl.agents import AgentDiscreteGRPO
    from elegantrl.train import Config
    args = Config(agent_class=AgentDiscreteGRPO)
    args.group_size = 4
    agent = AgentDiscreteGRPO([64, 64], 4, 2, gpu_id=-1, args=args)
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from copy import deepcopy
from numbers import Real
from typing import Optional

import torch as th
from torch import nn

from ..train import Config
from .AgentBase import TEN, AgentBase
from .AgentPPO import ActorDiscretePPO, ActorPPO


@contextmanager
def _temporary_eval_mode(module: nn.Module):
    """Disable dropout and running-stat updates, preserving mixed training modes."""
    modes = {sub: sub.training for sub in module.modules()}
    try:
        module.eval()
        yield
    finally:
        # train() recurses, so restore parents before their children.
        for sub, was_training in modes.items():
            sub.train(was_training)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite_real(name, value):
    # bool is a subclass of int. Reject it before any conversion to float.
    try:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    return float(value)


def _positive_float(name, value):
    if _finite_real(name, value) <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _validate_advantage_args(group_size, gamma, adv_eps, adv_clip, advantage_mode):
    _positive_int("group_size", group_size)
    if not 0 <= _finite_real("gamma", gamma) <= 1:
        raise ValueError("gamma must be in [0, 1]")
    _positive_float("adv_eps", adv_eps)
    if adv_clip is not None:
        _positive_float("adv_clip", adv_clip)
    if advantage_mode not in ("episode", "rtg"):
        raise ValueError("advantage_mode must be 'episode' or 'rtg'")


def compute_k3_kl(ref_logprob: TEN, new_logprob: TEN, clamp_val: float = 20.0) -> TEN:
    """Nonnegative sample KL. Return at least float32 since exp(20) exceeds fp16."""
    _positive_float("clamp_val", clamp_val)
    # The residual after subtracting delta is O(delta**2) near zero.
    delta = ref_logprob.double() - new_logprob.double()
    dtype = th.promote_types(th.float32, th.promote_types(ref_logprob.dtype, new_logprob.dtype))
    limit = th.finfo(dtype).max
    delta = delta.clamp(-clamp_val, min(clamp_val, math.log(limit)))
    return (th.expm1(delta) - delta).clamp(0.0, limit).to(dtype)


def _discounted_returns(rewards: TEN, continues: TEN, gamma: float) -> TEN:
    """Reverse scan in parallel over environments with zero bootstrap."""
    returns = th.empty_like(rewards)
    running = rewards.new_zeros(rewards.shape[1:])
    discounts = continues.to(rewards.dtype) * gamma
    for t in reversed(range(len(rewards))):
        running = rewards[t] + discounts[t] * running
        returns[t] = running
    return returns


def _normalize_groups(values, groups, num_groups, std_normalize, adv_eps):
    """Reduce variable-size groups on device without padding or per-group synchronization."""
    zeros = values.new_zeros(num_groups)
    low = zeros.scatter_reduce(0, groups, values, "amin", include_self=False)
    high = zeros.scatter_reduce(0, groups, values, "amax", include_self=False)
    mean = zeros.scatter_reduce(0, groups, values, "mean", include_self=False)
    centered = values - mean[groups]
    if std_normalize:
        variance = zeros.scatter_reduce(0, groups, centered.square(), "mean", include_self=False)
        centered = centered / (variance.sqrt()[groups] + adv_eps)
    return centered.masked_fill((high - low)[groups] <= 1e-12, 0.0)


@th.no_grad()
def compute_group_relative_advantages(
    rewards: TEN,
    undones: TEN,
    unmasks: TEN,
    group_size: int = 8,
    gamma: float = 0.99,
    std_normalize: bool = True,
    adv_eps: float = 1e-8,
    adv_clip: Optional[float] = None,
    advantage_mode: str = "episode",
    include_incomplete_episodes: bool = False,
) -> tuple[TEN, TEN, dict]:
    """Return advantages, a valid-step mask and trajectory counts for a (time, env) rollout.

    Time limits complete trajectories. Append unfinished tails in environment
    order only when requested or when no environment finished an episode.
    Accumulate in float64 and return at least float32, including for integer rewards.
    """
    _validate_advantage_args(group_size, gamma, adv_eps, adv_clip, advantage_mode)
    if not all(isinstance(x, TEN) and x.ndim == 2 for x in (rewards, undones, unmasks)):
        raise ValueError("rewards, undones and unmasks must be 2D tensors")
    if rewards.shape != undones.shape or rewards.shape != unmasks.shape:
        raise ValueError("rewards, undones and unmasks must have identical shapes")
    if rewards.is_complex() or not th.isfinite(rewards).all():
        raise ValueError("rewards must be real and finite")

    dtype = th.promote_types(rewards.dtype, th.float32)
    undones = undones.to(rewards.device)
    unmasks = unmasks.to(rewards.device)
    ends = ~((undones > 0.5) & (unmasks > 0.5))
    completed = int(ends.sum().item())
    incomplete = int((~ends[-1]).sum().item()) if len(ends) else 0
    num_trajs = completed + (incomplete if include_incomplete_episodes or not completed else 0)
    num_groups = (num_trajs + group_size - 1) // group_size
    stats = {
        "num_trajectories": num_trajs,
        "num_completed_trajectories": completed,
        "num_incomplete_trajectories": incomplete,
        "num_groups": num_groups,
        "valid_steps": 0,
        "total_steps": rewards.numel(),
        "used_incomplete_fallback": completed == 0 and num_trajs > 0,
    }
    if not num_trajs:
        return th.zeros_like(rewards, dtype=dtype), th.zeros_like(ends), stats

    # Row-major numbering gives exactly (end time, env id) order. Propagate
    # each end's ID backwards to its own steps via a suffix minimum.
    ids = ends.flatten().cumsum(0).view_as(ends) - 1
    ids.masked_fill_(~ends, completed + incomplete)
    tail = ~ends[-1]
    ids[-1] = th.where(tail, completed + tail.cumsum(0) - 1, ids[-1])
    ids = ids.flip(0).cummin(0).values.flip(0)
    valid = ids < num_trajs
    stats["valid_steps"] = int(valid.sum().item())

    returns = _discounted_returns(rewards.double(), ~ends, gamma)
    advantages = th.zeros_like(returns)
    if advantage_mode == "episode":
        # Only the first RTG of each trajectory contributes to its group.
        starts = th.ones_like(ends)
        starts[1:] = ends[:-1]
        starts &= valid
        values = returns.new_empty(num_trajs)
        values[ids[starts]] = returns[starts]
        groups = th.arange(num_trajs, device=rewards.device) // group_size
        normalized = _normalize_groups(values, groups, num_groups, std_normalize, adv_eps)
        advantages[valid] = normalized[ids[valid]]
    else:
        groups = ids[valid] // group_size
        advantages[valid] = _normalize_groups(returns[valid], groups, num_groups, std_normalize, adv_eps)

    if adv_clip is not None:
        advantages.clamp_(-adv_clip, adv_clip)
    # Unnormalized sums of finite bfloat16 or float32 rewards can exceed float32.
    if not std_normalize and dtype == th.float32 and advantages.abs().amax() > th.finfo(dtype).max:
        return advantages, valid, stats
    return advantages.to(dtype), valid, stats


class AgentGRPO(AgentBase):
    """On-policy GRPO for continuous actions, using PPO's Gaussian actor."""

    def __init__(self, net_dims: list[int], state_dim: int, action_dim: int,
                 gpu_id: int = 0, args: Optional[Config] = None):
        if args is None:
            args = Config(agent_class=type(self))
        _positive_int("num_envs", args.num_envs)
        super().__init__(net_dims, state_dim, action_dim, gpu_id, args)

        def float_arg(name, default):
            return _finite_real(name, getattr(args, name, default))

        self.if_off_policy = False
        self.group_size = getattr(args, "group_size", 8)
        self.std_normalize = bool(getattr(args, "std_normalize", True))
        self.advantage_mode = getattr(args, "advantage_mode", "episode")
        self.include_incomplete_episodes = bool(getattr(args, "include_incomplete_episodes", False))
        self.adv_eps = float_arg("adv_eps", 1e-8)
        self.adv_clip = getattr(args, "adv_clip", None)
        self.ratio_clip = float_arg("ratio_clip", 0.2)
        self.ratio_clip_low = float_arg("ratio_clip_low", self.ratio_clip)
        self.ratio_clip_high = float_arg("ratio_clip_high", self.ratio_clip)
        self.kl_beta = float_arg("kl_beta", 0.0)
        self.kl_log_ratio_clamp = float_arg("kl_log_ratio_clamp", 20.0)
        self.ref_update_interval = getattr(args, "ref_update_interval", None)
        self.lambda_entropy = float_arg("lambda_entropy", 0.01)
        self.target_kl = getattr(args, "target_kl", None)
        self._validate_hyperparameters()

        self.act = self._build_actor(net_dims, state_dim, action_dim).to(self.device)
        discrete_actor = isinstance(self.act, ActorDiscretePPO)
        if self.if_discrete is not None and self.if_discrete != discrete_actor:
            raise ValueError("if_discrete must match the GRPO actor's action space")
        self.if_discrete = discrete_actor
        self.act_target = self.act
        self.act_optimizer = th.optim.Adam(self.act.parameters(), self.learning_rate)
        self.cri = self.cri_target = self.cri_optimizer = None
        self.save_attr_names = {"act", "act_target", "act_optimizer", "ref_act"}
        self.ref_act = None
        if self.kl_beta > 0:
            self.sync_ref_policy()
        self._update_step = 0
        self.last_update_stats = {}

    def _validate_hyperparameters(self):
        _validate_advantage_args(self.group_size, self.gamma, self.adv_eps, self.adv_clip, self.advantage_mode)
        _positive_int("batch_size", self.batch_size)
        _positive_float("repeat_times", self.repeat_times)
        _finite_real("reward_scale", self.reward_scale)
        if not 0 <= _finite_real("state_value_tau", self.state_value_tau) <= 1:
            raise ValueError("state_value_tau must be in [0, 1]")
        for name in ("ratio_clip", "ratio_clip_low"):
            if not 0 < _finite_real(name, getattr(self, name)) < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        _positive_float("ratio_clip_high", self.ratio_clip_high)
        _positive_float("kl_log_ratio_clamp", self.kl_log_ratio_clamp)
        for name in ("kl_beta", "lambda_entropy", "learning_rate", "clip_grad_norm"):
            if _finite_real(name, getattr(self, name)) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.target_kl is not None:
            _positive_float("target_kl", self.target_kl)
        if self.ref_update_interval is not None:
            _positive_int("ref_update_interval", self.ref_update_interval)

    def _build_actor(self, net_dims, state_dim, action_dim):
        return ActorPPO(net_dims=net_dims, state_dim=state_dim, action_dim=action_dim)

    @th.no_grad()
    def sync_ref_policy(self) -> None:
        """Freeze a snapshot of the current policy, including normalization buffers."""
        if type(self.ref_act) is type(self.act):
            self.ref_act.load_state_dict(self.act.state_dict())
        else:
            self.ref_act = deepcopy(self.act)
        self.ref_act.to(self.device).requires_grad_(False).eval()

    @th.no_grad()
    def explore_action(self, state: TEN) -> tuple[TEN, TEN]:
        with _temporary_eval_mode(self.act):
            return self.act.get_action(state)

    @th.no_grad()
    def _explore_one_env(self, env, horizon_len: int, if_random: bool = False):
        with _temporary_eval_mode(self.act):
            return self._collect_rollout(env, horizon_len, num_envs=1)

    @th.no_grad()
    def _explore_vec_env(self, env, horizon_len: int, if_random: bool = False):
        with _temporary_eval_mode(self.act):
            return self._collect_rollout(env, horizon_len, num_envs=self.num_envs)

    def _collect_rollout(self, env, horizon_len: int, num_envs: int) -> tuple[TEN, TEN, TEN, TEN, TEN, TEN]:
        """Keep raw sampled actions for learning, converting only the environment input."""
        if self.last_state is None:
            raise ValueError("agent.last_state must be initialized before calling explore_env")
        if isinstance(horizon_len, bool) or not isinstance(horizon_len, int) or horizon_len < 0:
            raise ValueError("horizon_len must be a nonnegative integer")
        shape = (horizon_len, num_envs)
        states = th.empty((*shape, self.state_dim), dtype=th.float32, device=self.device)
        actions = (th.empty(shape, dtype=th.int32, device=self.device) if self.if_discrete
                   else states.new_empty((*shape, self.action_dim)))
        logprobs = states.new_empty(shape)
        rewards = states.new_empty(shape)
        terminals = th.empty(shape, dtype=th.bool, device=self.device)
        truncates = th.empty_like(terminals)

        state = th.as_tensor(self.last_state, dtype=th.float32, device=self.device).reshape(num_envs, self.state_dim)
        for t in range(horizon_len):
            action, logprob = self.act.get_action(state)
            states[t], actions[t], logprobs[t] = state, action, logprob
            env_action = self.act.convert_action_for_env(action)
            if num_envs == 1:
                env_action = int(env_action.item()) if self.if_discrete else env_action.cpu().numpy()[0]
                obs, reward, terminal, truncate, _ = env.step(env_action)
                # Tensor item assignment does not accept all NumPy scalar types.
                reward, terminal, truncate = float(reward), bool(terminal), bool(truncate)
                if terminal or truncate:
                    obs, _ = env.reset()
            else:
                env_device = getattr(env, "device", self.device)
                if env_device != self.device:
                    env_action = env_action.to(env_device)
                obs, reward, terminal, truncate, _ = env.step(env_action)
                reward = th.as_tensor(reward, dtype=th.float32, device=self.device).reshape(num_envs)
                terminal = th.as_tensor(terminal, dtype=th.bool, device=self.device).reshape(num_envs)
                truncate = th.as_tensor(truncate, dtype=th.bool, device=self.device).reshape(num_envs)
            state = th.as_tensor(obs, dtype=th.float32, device=self.device).reshape(num_envs, self.state_dim)
            rewards[t], terminals[t], truncates[t] = reward, terminal, truncate

        self.last_state = state
        rewards.mul_(self.reward_scale)
        return states, actions, logprobs, rewards, ~terminals, ~truncates

    def get_advantages(self, rewards: TEN, undones: TEN, unmasks: TEN) -> tuple[TEN, TEN, dict]:
        return compute_group_relative_advantages(
            rewards, undones, unmasks, group_size=self.group_size, gamma=self.gamma,
            std_normalize=self.std_normalize, adv_eps=self.adv_eps, adv_clip=self.adv_clip,
            advantage_mode=self.advantage_mode, include_incomplete_episodes=self.include_incomplete_episodes,
        )

    @th.no_grad()
    def get_cumulative_rewards(self, rewards: TEN, undones: TEN) -> TEN:
        dtype = th.promote_types(rewards.dtype, th.float32)
        return _discounted_returns(rewards.to(dtype), undones.to(rewards.device), self.gamma)

    @th.no_grad()
    def update_avg_std_for_normalization(self, states: TEN):
        tau = self.state_value_tau
        if not tau or not states.numel():
            return
        states = states.reshape(-1, self.state_dim)
        self.act.state_avg.lerp_(states.mean(dim=0), tau)
        if len(states) > 1:
            self.act.state_std.lerp_(states.std(dim=0), tau).clamp_min_(1e-4)
        if self.act_target is not None and self.act_target is not self.act:
            self.act_target.state_avg.copy_(self.act.state_avg)
            self.act_target.state_std.copy_(self.act.state_std)

    @th.no_grad()
    def _reference_logprobs(self, states: TEN, actions: TEN) -> TEN:
        if self.ref_act is None:
            self.sync_ref_policy()
        with _temporary_eval_mode(self.ref_act):
            return th.cat([self.ref_act.get_logprob_entropy(s, a)[0]
                           for s, a in zip(states.split(1024), actions.split(1024))])

    def update_net(self, buffer) -> tuple[float, float, float]:
        """Visit every valid transition once per epoch unless target KL stops training."""
        with th.no_grad():
            states, actions, logprobs, rewards, undones, unmasks = (x.to(self.device) for x in buffer)
            advantages, valid_mask, stats = self.get_advantages(rewards, undones, unmasks)
            valid_indices = th.nonzero(valid_mask.reshape(-1), as_tuple=False).squeeze(-1)
            num_valid = valid_indices.numel()
            if not num_valid:
                self.last_update_stats = dict(stats, num_updates=0, early_stopped=False, mean_approx_kl=0.0,
                                              mean_ref_kl=0.0, mean_clip_fraction=0.0, update_step=self._update_step)
                return 0.0, 0.0, 0.0
            if states.shape != (*rewards.shape, self.state_dim) or logprobs.shape != rewards.shape:
                raise ValueError("expected states (time, env, state_dim) and logprobs (time, env)")
            if self.if_discrete and actions.shape == (*rewards.shape, 1):
                actions = actions.squeeze(-1)
            action_shape = rewards.shape if self.if_discrete else (*rewards.shape, self.action_dim)
            if actions.shape != action_shape:
                raise ValueError(f"expected actions with shape {tuple(action_shape)}")
            states, actions, logprobs, advantages = (
                x.flatten(0, 1)[valid_indices] for x in (states, actions, logprobs, advantages)
            )
            states = states.to(self.act.state_avg.dtype)
            ref_logprobs = self._reference_logprobs(states, actions) if self.kl_beta > 0 else None

        totals = [0.0] * 5
        samples = num_updates = 0
        early_stopped = False
        # Match the behavior policy's dropout and batch-norm modes while retaining gradients.
        with th.enable_grad(), _temporary_eval_mode(self.act):
            for _ in range(max(1, round(self.repeat_times))):
                perm = th.randperm(num_valid, device=self.device)
                for ids in perm.split(min(self.batch_size, num_valid)):
                    result = self.update_objectives(
                        states[ids], actions[ids], logprobs[ids], advantages[ids],
                        ref_logprobs[ids] if ref_logprobs is not None else None,
                    )
                    samples += len(ids)
                    for i, value in enumerate(result):
                        totals[i] += len(ids) * value
                    if self.target_kl is not None and result[3] > self.target_kl:
                        early_stopped = True
                        break
                    num_updates += 1
                if early_stopped:
                    break

        if num_updates:
            # Keep normalization fixed across all epochs on the same rollout.
            self.update_avg_std_for_normalization(states)
            self._update_step += 1
            if (self.ref_update_interval is not None and self.kl_beta > 0
                    and self._update_step % self.ref_update_interval == 0):
                self.sync_ref_policy()

        kl, surrogate, entropy, approx_kl, clip_fraction = (total / samples for total in totals)
        self.last_update_stats = dict(stats, num_updates=num_updates, early_stopped=early_stopped,
                                      mean_approx_kl=approx_kl, mean_ref_kl=kl,
                                      mean_clip_fraction=clip_fraction, update_step=self._update_step)
        return kl, surrogate, entropy

    def update_objectives(self, state: TEN, action: TEN, old_logprob: TEN, advantage: TEN,
                          ref_logprob: Optional[TEN] = None) -> tuple[float, float, float, float, float]:
        new_logprob, entropy = self.act.get_logprob_entropy(state, action)
        log_ratio = new_logprob - old_logprob.detach()
        # Leave headroom for products, reductions and the squared gradient norm.
        ratio_limit = min(self.kl_log_ratio_clamp, 0.5 * math.log(th.finfo(log_ratio.dtype).max))
        log_ratio = log_ratio.clamp(-ratio_limit, ratio_limit)
        ratio = log_ratio.exp()
        low, high = 1.0 - self.ratio_clip_low, 1.0 + self.ratio_clip_high
        surrogate = th.minimum(advantage * ratio, advantage * ratio.clamp(low, high)).mean()
        entropy = entropy.mean()
        # Actions came from pi_old, so KL(old || new) uses exp(log pi_new - log pi_old).
        approx_kl = compute_k3_kl(new_logprob.detach(), old_logprob.detach(), self.kl_log_ratio_clamp)
        approx_kl = approx_kl.mean(dtype=th.float64).item()
        if self.kl_beta > 0 and ref_logprob is not None:
            kl = compute_k3_kl(ref_logprob.detach(), new_logprob, self.kl_log_ratio_clamp).mean(dtype=th.float64)
        else:
            kl = surrogate.new_zeros(())
        loss = -surrogate + self.kl_beta * kl - self.lambda_entropy * entropy
        if not math.isfinite(approx_kl) or not th.isfinite(loss):
            raise ValueError("nonfinite GRPO loss or KL divergence")
        if self.target_kl is None or approx_kl <= self.target_kl:
            self.optimizer_backward(self.act_optimizer, loss)
        clipped = ((ratio > high) & (advantage > 0)) | ((ratio < low) & (advantage < 0))
        return kl.item(), surrogate.item(), entropy.item(), approx_kl, clipped.float().mean().item()

    def save_or_load_agent(self, cwd: str, if_save: bool):
        """Save or resume a trusted ElegantRL checkpoint with Adam bound to the live actor."""
        assert self.save_attr_names.issuperset({"act", "act_optimizer"})
        if if_save:
            os.makedirs(cwd, exist_ok=True)
            # Preserve the reference refresh schedule without adding another checkpoint file.
            self.act_optimizer.param_groups[0]["grpo_update_step"] = self._update_step
            for name in self.save_attr_names:
                obj = getattr(self, name)
                if obj is not None:
                    th.save(obj, os.path.join(cwd, name + ".pth"))
            return

        def load(name):
            path = os.path.join(cwd, name + ".pth")
            if not os.path.isfile(path):
                return None
            try:
                return th.load(path, map_location="cpu", weights_only=False)
            except TypeError:  # PyTorch versions predating weights_only
                return th.load(path, map_location="cpu")

        actor = load("act")
        if actor is not None:
            if isinstance(actor, ActorDiscretePPO) != self.if_discrete:
                raise ValueError("checkpoint actor does not match if_discrete")
            self.act = actor.to(self.device)
        self.act_target = self.act
        optimizer = load("act_optimizer")
        if actor is not None or optimizer is not None:
            self.act_optimizer = th.optim.Adam(self.act.parameters(), self.learning_rate)
            self._update_step = 0
            self.last_update_stats = {}
        if optimizer is not None:
            # Deserialize on CPU. Adam.load_state_dict moves moments to each parameter's
            # device and only moves the scalar step for capturable or fused groups.
            if self.device.type == "cpu":
                for group in optimizer.param_groups:
                    group["capturable"] = False
            self.act_optimizer.load_state_dict(optimizer.state_dict())
            self._update_step = self.act_optimizer.param_groups[0].get("grpo_update_step", 0)

        ref = load("ref_act") if self.kl_beta > 0 else None
        if ref is not None:
            self.ref_act = ref.to(self.device).requires_grad_(False).eval()
        elif actor is not None and self.kl_beta > 0:
            self.ref_act = None
            self.sync_ref_policy()


class AgentDiscreteGRPO(AgentGRPO):
    """GRPO for discrete actions, using PPO's categorical actor."""

    def _build_actor(self, net_dims, state_dim, action_dim):
        return ActorDiscretePPO(net_dims=net_dims, state_dim=state_dim, action_dim=action_dim)
