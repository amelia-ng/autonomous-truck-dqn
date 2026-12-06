from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl import make_env  # noqa: E402
from truckrl.policies import CautiousPolicy, IDMMobilPolicy, RandomPolicy, SB3Policy  # noqa: E402

TEST_SEED_BASE = 100_000
FIELDS = ["policy", "train_mode", "run_seed", "test_mode", "range_m", "noise_scale", "scenario",
          "episode_seed", "steps", "return", "distance_km", "collided", "offroad", "min_ttc_s",
          "near_miss", "hard_brakes", "lane_changes", "mean_speed_mps", "reaction_distance_m",
          "hazard_scenario", "fallback_steps", "near_hazard_steps", "fallback_near_hazard_steps"]

_POLICY_CACHE = {}


def load_sb3(path: str):
    if path not in _POLICY_CACHE:
        from stable_baselines3 import DQN, PPO
        try:
            _POLICY_CACHE[path] = DQN.load(path, device="cpu")
        except Exception:  # noqa: BLE001
            _POLICY_CACHE[path] = PPO.load(path, device="cpu")
    return _POLICY_CACHE[path]


def uses_uncertainty_features(spec: str) -> bool:
    """Ensemble ablation trained without sigma/age features must be evaluated the same way."""
    if spec.split(":", 1)[0] in ("ens", "ensnofb", "qnet"):
        import json
        cfg = json.loads((Path(spec.split(":", 1)[1]) / "config.json").read_text())
        return not cfg.get("no_uncertainty_features", False)
    return True


def load_policy(spec: str, seed: int):
    kind, _, arg = spec.partition(":")
    if kind == "ens":          # ensemble with cautious fallback (threshold from threshold.json)
        from truckrl.ensemble import EnsemblePolicy
        return EnsemblePolicy(arg, fallback=True, name="ensemble")
    if kind == "qnet":         # plain Double DQN trained by train_ensemble.py --k 1 (no fallback)
        from truckrl.ensemble import EnsemblePolicy
        return EnsemblePolicy(arg, fallback=False, name="dqn")
    if kind == "ensnofb":      # ablation: ensemble mean, no fallback
        from truckrl.ensemble import EnsemblePolicy
        return EnsemblePolicy(arg, fallback=False, name="ensemble_nofb")
    if kind == "cautious":     # heuristic "slow when uncertain" around a trained Q-net dir or SB3 zip
        if arg.endswith(".zip"):
            return CautiousPolicy(SB3Policy(load_sb3(arg)))
        from truckrl.ensemble import EnsemblePolicy
        return CautiousPolicy(EnsemblePolicy(arg, fallback=False, name="dqn"))
    if spec == "random":
        return RandomPolicy(seed)
    if spec == "idm":
        return IDMMobilPolicy()
    if spec.startswith("sb3:"):
        return SB3Policy(load_sb3(spec[4:]), name=Path(spec[4:]).parent.name)
    raise ValueError(spec)


def run_episode(job: dict) -> dict:
    env = make_env(job["scenario"], job["test_mode"], job["range_m"], job["noise_scale"],
                   uncertainty_features=uses_uncertainty_features(job["policy_spec"]))
    policy = load_policy(job["policy_spec"], job["episode_seed"])
    if hasattr(policy, "reset"):
        policy.reset()
    obs, _ = env.reset(seed=job["episode_seed"])
    x0 = float(env.unwrapped.vehicle.position[0])
    done, steps, ret = False, 0, 0.0
    min_ttc, hard, lc, speeds = np.inf, 0, 0, []
    fb, near_hz, fb_near_hz = 0, 0, 0
    info = {"hazard_dist": np.inf}
    while not done:
        hazard_near = np.isfinite(info["hazard_dist"]) and 0 < info["hazard_dist"] <= job["range_m"]
        action = policy.act(obs, env)
        fell_back = bool(getattr(policy, "last_fallback", False))
        fb += fell_back
        near_hz += hazard_near
        fb_near_hz += fell_back and hazard_near
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc
        steps += 1
        ret += r
        min_ttc = min(min_ttc, info["ttc"])
        hard += int(info["hard_brake"])
        lc += int(info["lane_change"])
        speeds.append(info["speed"])
    env.close()
    rd = info.get("reaction_distance")
    return {
        "policy": job["policy_name"], "train_mode": job["train_mode"], "run_seed": job["run_seed"],
        "test_mode": job["test_mode"], "range_m": job["range_m"], "noise_scale": job["noise_scale"],
        "scenario": job["scenario"], "episode_seed": job["episode_seed"], "steps": steps,
        "return": round(ret, 3), "distance_km": round((info["x"] - x0) / 1000.0, 4),
        "collided": int(info["crashed"] or info["offroad"]), "offroad": int(info["offroad"]),
        "min_ttc_s": round(min_ttc, 3) if np.isfinite(min_ttc) else "", "near_miss": int(min_ttc < 1.5),
        "hard_brakes": hard, "lane_changes": lc, "mean_speed_mps": round(float(np.mean(speeds)), 3),
        "reaction_distance_m": "" if rd is None else round(rd, 2),
        "hazard_scenario": int(job["scenario"] in ("far_hazard", "double_hazard")),
        "fallback_steps": fb, "near_hazard_steps": near_hz, "fallback_near_hazard_steps": fb_near_hz,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True,
                    help="random | idm | qnet:<dir> | ens:<dir> | ensnofb:<dir> | cautious:<dir or zip> | sb3:<zip>")
    ap.add_argument("--name", default=None, help="label for the policy in the CSV")
    ap.add_argument("--train-mode", default="none", help="perception mode used in training (for labels)")
    ap.add_argument("--run-seed", type=int, default=0, help="training seed (for labels / CIs)")
    ap.add_argument("--perception", nargs="+", default=["calibrated"],
                    help="test perception mode(s): perfect calibrated pessimistic")
    ap.add_argument("--range", type=float, nargs="+", default=[400.0])
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--scenarios", nargs="+", default=["cruise", "dense", "far_hazard"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/episodes.csv")
    args = ap.parse_args()

    name = args.name or args.policy.split(":", 1)[0]
    jobs = [{"policy_spec": args.policy, "policy_name": name, "train_mode": args.train_mode,
             "run_seed": args.run_seed, "test_mode": m, "range_m": r, "noise_scale": args.noise_scale,
             "scenario": s, "episode_seed": TEST_SEED_BASE + i}
            for m in args.perception for r in args.range for s in args.scenarios
            for i in range(args.episodes)]
    with Pool(args.workers) as pool:
        rows = pool.map(run_episode, jobs, chunksize=4)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} episodes to {out}")


if __name__ == "__main__":
    main()
