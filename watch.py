# watch.py — open a live window of the truck simulation
import argparse
import gymnasium as gym
import truckrl                                   # registers truck-highway-v0
from truckrl.perception import PerceptionWrapper
from truckrl.policies import IDMMobilPolicy, RandomPolicy

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default="idm")       # idm | random | qnet:DIR | ens:DIR | ensnofb:DIR
ap.add_argument("--scenario", default="far_hazard")  # cruise | dense | far_hazard | double_hazard
ap.add_argument("--perception", default="calibrated")  # perfect | calibrated | pessimistic
ap.add_argument("--range", type=float, default=400)
ap.add_argument("--seed", type=int, default=100000)
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--no-uncertainty-features", action="store_true")
args = ap.parse_args()

def load(spec):
    if spec == "idm":
        return IDMMobilPolicy()
    if spec == "random":
        return RandomPolicy(0)
    kind, _, d = spec.partition(":")
    from truckrl.ensemble import EnsemblePolicy
    return EnsemblePolicy(d, fallback=(kind == "ens"), name=kind)

config = {"scenario": args.scenario, "sensing_range": args.range,
          "screen_width": 1400, "screen_height": 220, "scaling": 3.0,  # wider view of the road
          "real_time_rendering": True}
env = gym.make("truck-highway-v0", config=config, render_mode="human")
env = PerceptionWrapper(env, mode=args.perception, sensing_range=args.range,
                        uncertainty_features=not args.no_uncertainty_features)
policy = load(args.policy)

for ep in range(args.episodes):
    obs, _ = env.reset(seed=args.seed + ep)
    done, ret = False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(policy.act(obs, env))
        env.render()
        ret += r
        done = term or trunc
    print(f"episode {ep}: return {ret:.1f}, crashed={info.get('crashed')}")
env.close()