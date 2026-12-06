from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dqn import ScenarioMix  # noqa: E402

from truckrl import make_env  # noqa: E402
from truckrl.ensemble import NEG, EnsembleConfig, EnsembleDQN, action_mask  # noqa: E402


def env_fn(perception, sensing_range, noise_scale, unc_feats):
    def _f():
        return ScenarioMix(make_env("cruise", perception, sensing_range, noise_scale,
                                    uncertainty_features=unc_feats))
    return _f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", default="calibrated", choices=["perfect", "calibrated", "pessimistic"])
    ap.add_argument("--range", type=float, default=400.0)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--no-uncertainty-features", action="store_true")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--prior-scale", type=float, default=3.0)
    ap.add_argument("--learning-starts", type=int, default=5_000)
    ap.add_argument("--eps-start", type=float, default=0.5)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--exploration-fraction", type=float, default=0.2)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--prefix", default=None, help="run-name prefix (default: dqn if k=1 else ens)")
    args = ap.parse_args()

    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    unc = not args.no_uncertainty_features
    prefix = args.prefix or ("dqn" if args.k == 1 else "ens")
    name = f"{prefix}_{args.perception}_R{int(args.range)}_{'feat' if unc else 'nofeat'}_ns{args.noise_scale}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    venv = make_vec_env(env_fn(args.perception, args.range, args.noise_scale, unc), n_envs=args.n_envs,
                        seed=args.seed, vec_env_cls=SubprocVecEnv if args.n_envs > 1 else DummyVecEnv)
    obs = venv.reset()
    cfg = EnsembleConfig(obs_dim=obs.shape[1], k=args.k, prior_scale=args.prior_scale,
                         uncertainty_features=unc)
    agent = EnsembleDQN(cfg, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    n = args.n_envs
    members = rng.integers(cfg.k, size=n)          # member followed by each env this episode
    ep_ret, ep_ret_hist, crash_hist = np.zeros(n), deque(maxlen=50), deque(maxlen=50)
    grad_steps = max(1, n // 4)
    next_target, next_log, losses = cfg.target_update, 5_000, deque(maxlen=200)
    t, t0 = 0, time.time()

    log_f = (out / "progress.csv").open("w", newline="")
    log = csv.writer(log_f)
    log.writerow(["steps", "episodes", "mean_return_50", "crash_rate_50", "epsilon", "loss", "sps"])
    episodes = 0

    while t < args.steps:
        frac = min(1.0, t / (args.exploration_fraction * args.steps))
        eps = args.eps_start + frac * (args.eps_end - args.eps_start)
        q = agent.q_values(obs)                                   # (K, n, A)
        allowed = action_mask(obs)                                # (n, A) lane changes masked
        actions = np.where(allowed, q[members, np.arange(n)], NEG).argmax(axis=1)
        for i in np.where(rng.uniform(size=n) < eps)[0]:          # epsilon: random ALLOWED action
            actions[i] = rng.choice(np.flatnonzero(allowed[i]))

        next_obs, rew, dones, infos = venv.step(actions)
        for i in range(n):
            real_next = infos[i]["terminal_observation"] if dones[i] else next_obs[i]
            terminated = bool(dones[i]) and not infos[i].get("TimeLimit.truncated", False)
            agent.buffer.add(obs[i], actions[i], rew[i], real_next, float(terminated))
            ep_ret[i] += rew[i]
            if dones[i]:
                ep_ret_hist.append(ep_ret[i])
                crash_hist.append(float(infos[i].get("crashed", False) or infos[i].get("offroad", False)))
                ep_ret[i], episodes = 0.0, episodes + 1
                members[i] = rng.integers(cfg.k)              # new member for the next episode
        obs = next_obs
        t += n

        if t >= args.learning_starts:
            for _ in range(grad_steps):
                losses.append(agent.train_step())
        if t >= next_target:
            agent.update_target()
            next_target += cfg.target_update
        if t >= next_log:
            sps = t / (time.time() - t0)
            row = [t, episodes, np.mean(ep_ret_hist) if ep_ret_hist else np.nan,
                   np.mean(crash_hist) if crash_hist else np.nan, round(eps, 3),
                   np.mean(losses) if losses else np.nan, round(sps, 1)]
            log.writerow(row)
            log_f.flush()
            print(f"steps {t:>8d} | eps {episodes:>5d} | return50 {row[2]:7.2f} | crash50 {row[3]:.2f} "
                  f"| epsilon {eps:.2f} | loss {row[5]:.3f} | {sps:.0f} steps/s", flush=True)
            next_log += 5_000
            agent.save(out)

    agent.save(out)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_f.close()
    venv.close()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
