"""Training wrapper around PufferLib for Streamlit integration."""

import signal
import threading
import time

import numpy as np
import torch
from dataclasses import dataclass, field

# PufferLib registers a SIGINT handler at module scope (pufferl.py line 46).
# Streamlit runs pages in worker threads where signal.signal() is forbidden.
# Patch it so the call silently succeeds outside the main thread.
_original_signal = signal.signal


def _safe_signal(signalnum, handler):
    if threading.current_thread() is not threading.main_thread():
        return signal.getsignal(signalnum)
    return _original_signal(signalnum, handler)


signal.signal = _safe_signal

from pufferlib import pufferl  # noqa: E402
from pufferlib.ocean import env_creator  # noqa: E402

# Restore original after import
signal.signal = _original_signal


@dataclass
class TrainMetrics:
    """Collected metrics from a training run."""
    epoch_rewards: list = field(default_factory=list)
    epoch_lengths: list = field(default_factory=list)
    epoch_policy_loss: list = field(default_factory=list)
    epoch_value_loss: list = field(default_factory=list)
    epoch_entropy: list = field(default_factory=list)
    epoch_sps: list = field(default_factory=list)
    global_steps: list = field(default_factory=list)
    total_time: float = 0.0


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def make_train_config(env_name, overrides=None):
    """Load default config for an env and apply overrides for quick Streamlit training."""
    args = pufferl.load_config(env_name)

    # Sane defaults for interactive learning (fast CPU/MPS training)
    args["train"]["device"] = get_device()
    args["train"]["total_timesteps"] = 200_000
    args["train"]["compile"] = False
    args["vec"]["num_envs"] = 1
    args["vec"]["backend"] = "Serial"

    # Scale down env count for fast iteration
    num_envs = min(args["env"].get("num_envs", 64), 64)
    if "num_envs" in args["env"]:
        args["env"]["num_envs"] = num_envs

    # Scale batch/minibatch sizes to match small env count
    # auto batch_size = total_agents * bptt_horizon, must be >= minibatch_size
    bptt = min(args["train"].get("bptt_horizon", 16), 16)
    args["train"]["bptt_horizon"] = bptt
    effective_batch = num_envs * bptt  # approximate auto batch_size
    mb_size = min(1024, effective_batch)
    # Ensure minibatch_size divides evenly into bptt_horizon
    mb_size = max(bptt, (mb_size // bptt) * bptt)
    args["train"]["minibatch_size"] = mb_size
    args["train"]["max_minibatch_size"] = mb_size
    args["train"]["batch_size"] = "auto"

    # Apply user overrides
    if overrides:
        for section, params in overrides.items():
            if section in args and isinstance(args[section], dict):
                args[section].update(params)
            else:
                args[section] = params

    return args


def run_training(env_name, args, progress_callback=None):
    """Run training with periodic callbacks for UI updates.

    Args:
        env_name: PufferLib environment name (e.g. 'puffer_cartpole')
        args: Config dict from make_train_config
        progress_callback: Called with (metrics, epoch, done) at each epoch
    Returns:
        TrainMetrics
    """
    metrics = TrainMetrics()
    start_time = time.time()

    vecenv = pufferl.load_env(env_name, args)
    policy = pufferl.load_policy(args, vecenv)

    train_config = dict(**args["train"], env=env_name)
    trainer = pufferl.PuffeRL(train_config, vecenv, policy)

    # Suppress PufferLib's rich dashboard (terminal escape codes break Streamlit)
    trainer.print_dashboard = lambda: None

    total_steps = train_config["total_timesteps"]
    epoch = 0

    while trainer.global_step < total_steps:
        stats = trainer.evaluate()
        logs = trainer.train()

        epoch += 1
        metrics.global_steps.append(trainer.global_step)

        if logs:
            metrics.epoch_rewards.append(logs.get("environment/score", logs.get("environment/episode_return", 0)))
            metrics.epoch_lengths.append(logs.get("environment/episode_length", 0))
            metrics.epoch_policy_loss.append(logs.get("losses/policy_loss", 0))
            metrics.epoch_value_loss.append(logs.get("losses/value_loss", 0))
            metrics.epoch_entropy.append(logs.get("losses/entropy", 0))
            metrics.epoch_sps.append(logs.get("SPS", 0))

        if progress_callback:
            progress_callback(metrics, epoch, False)

    metrics.total_time = time.time() - start_time

    trainer.close()

    if progress_callback:
        progress_callback(metrics, epoch, True)

    return metrics


def run_random_episodes(env_name, num_episodes=5, max_steps=500, env_kwargs=None):
    """Run episodes with random actions and collect observations/rewards."""
    env_kwargs = env_kwargs or {}
    cls = env_creator(env_name)
    env = cls(**env_kwargs)

    episodes = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        episode = {"observations": [obs.copy()], "rewards": [], "actions": []}

        for step in range(max_steps):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            episode["observations"].append(obs.copy())
            episode["rewards"].append(float(reward.sum()) if hasattr(reward, "sum") else float(reward))
            episode["actions"].append(int(action.flatten()[0]) if hasattr(action, "flatten") else int(action))

            if done.any() if hasattr(done, "any") else done:
                break

        episode["total_reward"] = sum(episode["rewards"])
        episode["length"] = len(episode["rewards"])
        episodes.append(episode)

    return episodes


def get_env_info(env_name, env_kwargs=None):
    """Get observation/action space info for an environment."""
    env_kwargs = env_kwargs or {}
    cls = env_creator(env_name)
    env = cls(**env_kwargs)
    return {
        "obs_space": str(env.single_observation_space),
        "obs_shape": env.single_observation_space.shape,
        "act_space": str(env.single_action_space),
        "num_agents": env.num_agents,
    }
