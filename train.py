"""
Training script for Tetheria Aero Hand.

Supported algorithms:
  --algo ppo   (on-policy,  good baseline)
  --algo sac   (off-policy, sample-efficient, continuous actions)
  --algo td3   (off-policy, deterministic, low-variance)
  --algo tqc   (off-policy, distributional SAC, requires sb3-contrib)

Usage examples:
  python train.py --algo sac --timesteps 500000
  python train.py --algo sac --timesteps 500000 --reward grasp --tag v2
  python train.py --algo sac --timesteps 300000 --resume models/sac_spin_xxx/ckpt_200000.zip

Server (no display):
  MUJOCO_GL=egl   python train.py --algo sac   # GPU
  MUJOCO_GL=osmesa python train.py --algo sac  # CPU-only

Results are saved to:
  models/<run_name>/best_model.zip      ← best eval checkpoint
  models/<run_name>/ckpt_<step>.zip     ← periodic checkpoints (every 50k)
  models/<run_name>/final_model.zip     ← end of training
  training.log                          ← plain-text training log (this dir)
"""

import argparse
import json
import logging
import os
import time

import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from hand_env import AeroHandEnv


# ---------------------------------------------------------------------------
# File logger
# ---------------------------------------------------------------------------

def setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


class TrainingLogger(BaseCallback):
    """Write one log line every `log_freq` environment steps."""

    def __init__(self, logger: logging.Logger, log_freq: int = 5000):
        super().__init__()
        self._logger   = logger
        self._log_freq = log_freq
        self._t_start  = time.time()
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int]   = []

    def _on_step(self) -> bool:
        # Collect finished episode stats from Monitor wrapper
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])

        if self.num_timesteps % self._log_freq == 0:
            elapsed = time.time() - self._t_start
            sps     = self.num_timesteps / max(elapsed, 1)

            if self._ep_rewards:
                mean_r  = float(np.mean(self._ep_rewards[-20:]))
                mean_l  = float(np.mean(self._ep_lengths[-20:]))
                n_eps   = len(self._ep_rewards)
            else:
                mean_r = mean_l = float("nan")
                n_eps  = 0

            self._logger.info(
                f"step={self.num_timesteps:>8d} | "
                f"ep_reward={mean_r:>8.2f} | "
                f"ep_len={mean_l:>6.1f} | "
                f"episodes={n_eps:>5d} | "
                f"elapsed={elapsed:>7.1f}s | "
                f"sps={sps:>6.0f}"
            )
        return True


# ---------------------------------------------------------------------------
# Env factory
# ---------------------------------------------------------------------------

def make_env(reward_type="spin"):
    def _init():
        env = AeroHandEnv(reward_type=reward_type)
        return Monitor(env)
    return _init


# ---------------------------------------------------------------------------
# Algorithm factory
# ---------------------------------------------------------------------------

def build_model(name, env, log_dir):
    kw = dict(policy="MlpPolicy", env=env, tensorboard_log=log_dir, verbose=0)
    if name == "ppo":
        return PPO(**kw, n_steps=2048, batch_size=256, n_epochs=10,
                   learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                   clip_range=0.2, ent_coef=0.01)
    if name == "sac":
        return SAC(**kw, learning_rate=3e-4, buffer_size=500_000,
                   batch_size=256, tau=0.005, gamma=0.99,
                   train_freq=1, gradient_steps=1, ent_coef="auto")
    if name == "td3":
        return TD3(**kw, learning_rate=3e-4, buffer_size=500_000,
                   batch_size=256, tau=0.005, gamma=0.99,
                   train_freq=(1, "episode"), gradient_steps=-1)
    if name == "tqc":
        try:
            from sb3_contrib import TQC
        except ImportError:
            raise ImportError("pip install sb3-contrib")
        return TQC(**kw, learning_rate=3e-4, buffer_size=500_000,
                   batch_size=256, tau=0.005, gamma=0.99,
                   top_quantiles_to_drop_per_net=2)
    raise ValueError(f"Unknown algo: {name}")


def load_model(name, path, env, log_dir):
    kw = dict(env=env, tensorboard_log=log_dir, verbose=0)
    if name == "ppo":
        from stable_baselines3 import PPO; return PPO.load(path, **kw)
    if name == "sac":
        from stable_baselines3 import SAC; return SAC.load(path, **kw)
    if name == "td3":
        from stable_baselines3 import TD3; return TD3.load(path, **kw)
    if name == "tqc":
        from sb3_contrib import TQC;       return TQC.load(path, **kw)
    raise ValueError(f"Unknown algo: {name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo",      default="sac",     choices=["ppo","sac","td3","tqc"])
    parser.add_argument("--timesteps", default=500_000,   type=int)
    parser.add_argument("--reward",    default="spin",    choices=["spin","grasp"])
    parser.add_argument("--n_envs",    default=4,         type=int, help="parallel envs (PPO only)")
    parser.add_argument("--tag",       default="",        help="extra label")
    parser.add_argument("--eval_freq", default=10_000,    type=int)
    parser.add_argument("--log_freq",  default=5_000,     type=int, help="steps between log lines")
    parser.add_argument("--resume",    default="",        help="path to .zip checkpoint to resume from")
    args = parser.parse_args()

    # Run name: reuse from checkpoint dir when resuming
    if args.resume:
        # e.g. models/sac_spin_1234/ckpt_200000.zip → sac_spin_1234
        run_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        run_name = f"{args.algo}_{args.reward}_{int(time.time())}"
        if args.tag:
            run_name = f"{run_name}_{args.tag}"

    log_dir   = os.path.join("logs",   run_name)
    model_dir = os.path.join("models", run_name)
    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    logger = setup_logger(os.path.join(log_dir, "train.log"))

    logger.info("=" * 70)
    logger.info(f"RUN       {run_name}")
    logger.info(f"algo={args.algo}  reward={args.reward}  "
                f"total_steps={args.timesteps}  resume={args.resume or 'no'}")
    logger.info(f"models → {model_dir}")
    logger.info(f"logs   → {log_dir}")
    logger.info("=" * 70)

    # Save run config for reference
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"run_name": run_name}, f, indent=2)

    # Environments
    n_envs = args.n_envs if args.algo == "ppo" else 1
    env      = make_vec_env(make_env(args.reward), n_envs=n_envs)
    eval_env = Monitor(AeroHandEnv(reward_type=args.reward))

    # Model
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        model = load_model(args.algo, args.resume, env, log_dir)
    else:
        model = build_model(args.algo, env, log_dir)

    # Callbacks
    callbacks = CallbackList([
        TrainingLogger(logger, log_freq=args.log_freq),
        EvalCallback(
            eval_env,
            best_model_save_path=model_dir,
            log_path=log_dir,
            eval_freq=max(args.eval_freq // n_envs, 1),
            n_eval_episodes=5,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=max(50_000 // n_envs, 1),
            save_path=model_dir,
            name_prefix="ckpt",
        ),
    ])

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        reset_num_timesteps=not bool(args.resume),
        progress_bar=True,
    )

    final_path = os.path.join(model_dir, "final_model")
    model.save(final_path)
    logger.info(f"Training done. Final model → {final_path}.zip")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
