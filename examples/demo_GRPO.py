"""Train GRPO with Gymnasium from the repository root.

python examples/demo_GRPO.py --env cartpole --gpu -1
python examples/demo_GRPO.py --env pendulum --gpu -1
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

import gymnasium as gym

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elegantrl import Config, train_agent
from elegantrl.agents import AgentDiscreteGRPO, AgentGRPO
from elegantrl.envs.CustomGymEnv import PendulumEnv


def train_grpo(env: str, gpu_id: int, steps: int):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if env == "cartpole":
        env_args = {"env_name": "CartPole-v1", "max_step": 500, "state_dim": 4, "action_dim": 2, "if_discrete": True}
        args = Config(AgentDiscreteGRPO, gym.make, env_args)
        args.horizon_len = 2048
        args.gamma = 1.0
    elif env == "pendulum":
        # ElegantRL's wrapper maps tanh actions to the Pendulum torque range.
        env_args = {"env_name": "Pendulum-v1", "max_step": 200, "state_dim": 3, "action_dim": 1, "if_discrete": False}
        args = Config(AgentGRPO, PendulumEnv, env_args)
        args.horizon_len = 8 * args.max_step
        args.advantage_mode = "rtg"
    else:
        raise ValueError("env must be 'cartpole' or 'pendulum'")

    args.gpu_id = gpu_id
    args.num_threads = 1
    args.group_size = 8
    args.net_dims = [64, 64]
    args.learning_rate = 3e-4
    args.repeat_times = 4
    args.break_step = steps - 1  # The runner stops when total_step > break_step.
    args.eval_per_step = args.horizon_len * 4
    train_agent(args=args, if_single_process=True)


if __name__ == "__main__":
    parser = ArgumentParser(description="Train a critic-free GRPO policy")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID, or -1 for CPU")
    parser.add_argument("--env", choices=("cartpole", "pendulum"), default="cartpole")
    parser.add_argument("--steps", type=int, default=100_000, help="Training steps, rounded up to full rollouts")
    options = parser.parse_args()
    if options.steps <= 0:
        parser.error("--steps must be a positive integer")
    train_grpo(options.env, options.gpu, options.steps)
