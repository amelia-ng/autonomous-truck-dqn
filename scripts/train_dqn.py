from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl import make_env  # noqa: E402

TRAIN_SCENARIOS = ("cruise", "dense", "far_hazard")  # double_hazard is held out for testing


class ScenarioMix(gym.Wrapper):
    """Sample a training scenario at every reset (weights: cruise, dense, far_hazard)."""

    def __init__(self, env, weights=(0.4, 0.2, 0.4)):
        super().__init__(env)
        self.weights = np.array(weights) / np.sum(weights)
        self.rng = np.random.default_rng()

    def reset(self, **kwargs):
        if kwargs.get("seed") is not None:
            self.rng = np.random.default_rng(kwargs["seed"])
        self.env.unwrapped.config["scenario"] = str(self.rng.choice(TRAIN_SCENARIOS, p=self.weights))
        return self.env.reset(**kwargs)


def env_fn(perception: str, sensing_range: float, noise_scale: float):
    def _f():
        return ScenarioMix(make_env("cruise", perception, sensing_range, noise_scale))
    return _f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", default="calibrated", choices=["perfect", "calibrated", "pessimistic"])
    ap.add_argument("--range", type=float, default=400.0)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    from stable_baselines3 import DQN
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    name = f"dqn_{args.perception}_R{int(args.range)}_ns{args.noise_scale}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else None
    venv = make_vec_env(env_fn(args.perception, args.range, args.noise_scale), n_envs=args.n_envs,
                        seed=args.seed, vec_env_cls=vec_cls)
    try:
        import tensorboard  # noqa: F401
        tb_dir = str(out / "tb")
    except ImportError:
        tb_dir = None  # pip install tensorboard to get learning curves
    model = DQN(
        "MlpPolicy", venv, seed=args.seed, verbose=1, tensorboard_log=tb_dir,
        policy_kwargs={"net_arch": [256, 256]},
        learning_rate=5e-4, buffer_size=200_000, learning_starts=5_000, batch_size=64,
        gamma=0.99, train_freq=(1, "step"), gradient_steps=max(1, args.n_envs // 4),
        target_update_interval=1_000, exploration_fraction=0.3, exploration_final_eps=0.05,
    )
    model.learn(total_timesteps=args.steps, progress_bar=False)
    model.save(out / "model")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"saved {out/'model.zip'}")


if __name__ == "__main__":
    main()
