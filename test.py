"""
Testing / evaluation script for Tetheria Aero Hand.

Usage:
  # Evaluate with rendering (opens MuJoCo viewer)
  python test.py --model models/<run>/best_model.zip --algo sac --render

  # Headless evaluation, print stats
  python test.py --model models/<run>/best_model.zip --algo sac --episodes 20

  # Save a video (MP4) of one episode
  python test.py --model models/<run>/best_model.zip --algo sac --save_video out.mp4
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from hand_env import AeroHandEnv


def load_model(algo: str, path: str):
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO.load(path)
    elif algo == "sac":
        from stable_baselines3 import SAC
        return SAC.load(path)
    elif algo == "td3":
        from stable_baselines3 import TD3
        return TD3.load(path)
    elif algo == "tqc":
        from sb3_contrib import TQC
        return TQC.load(path)
    raise ValueError(f"Unknown algo: {algo}")


def run_episode(env, model, deterministic=True, render=False, delay=0.02):
    obs, _ = env.reset()
    ep_reward = 0.0
    ep_len    = 0
    rewards   = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_reward += reward
        ep_len    += 1
        rewards.append(reward)
        done = terminated or truncated

        if render:
            env.render()
            time.sleep(delay)

    return ep_reward, ep_len, rewards


def save_video(env, model, path: str, fps: int = 50):
    try:
        import cv2
    except ImportError:
        print("Install opencv-python to save videos:  pip install opencv-python")
        return

    env_rgb = AeroHandEnv(render_mode="rgb_array")
    obs, _ = env_rgb.reset()
    frames = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env_rgb.step(action)
        frame = env_rgb.render()
        if frame is not None:
            frames.append(frame[:, :, ::-1])   # RGB → BGR for cv2
        done = terminated or truncated

    env_rgb.close()

    if not frames:
        print("No frames captured.")
        return

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"[test] Video saved → {path}  ({len(frames)} frames)")


def plot_rewards(reward_list: list[float], save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(reward_list, alpha=0.7)
    plt.xlabel("Step")
    plt.ylabel("Reward")
    plt.title("Step-wise Reward (single episode)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[test] Reward plot saved → {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      required=True, help="path to .zip model file")
    parser.add_argument("--algo",       default="sac",  choices=["ppo","sac","td3","tqc"])
    parser.add_argument("--reward",     default="spin", choices=["spin","grasp"])
    parser.add_argument("--episodes",   default=10,     type=int)
    parser.add_argument("--render",     action="store_true", help="open MuJoCo viewer")
    parser.add_argument("--save_video", default="",     help="save an MP4 video")
    parser.add_argument("--plot",       action="store_true", help="plot step rewards")
    parser.add_argument("--deterministic", default=True,  type=lambda x: x.lower()!="false")
    args = parser.parse_args()

    print(f"[test] Loading {args.algo} model from {args.model}")
    model = load_model(args.algo, args.model)

    render_mode = "human" if args.render else None
    env = AeroHandEnv(render_mode=render_mode, reward_type=args.reward)

    if args.save_video:
        save_video(env, model, args.save_video)
        env.close()
        return

    all_rewards = []
    all_lengths = []
    last_step_rewards = []

    for ep in range(args.episodes):
        ep_reward, ep_len, step_rewards = run_episode(
            env, model,
            deterministic=args.deterministic,
            render=args.render,
        )
        all_rewards.append(ep_reward)
        all_lengths.append(ep_len)
        last_step_rewards = step_rewards
        print(f"  Episode {ep+1:3d} | reward={ep_reward:8.2f} | length={ep_len}")

    env.close()

    print("\n--- Summary ---")
    print(f"  Mean reward : {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  Max  reward : {np.max(all_rewards):.2f}")
    print(f"  Mean length : {np.mean(all_lengths):.1f}")

    if args.plot:
        plot_rewards(last_step_rewards, save_path="reward_plot.png")


if __name__ == "__main__":
    main()
