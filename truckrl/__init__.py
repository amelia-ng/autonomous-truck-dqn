"""Truck RL: range-aware RL agents for autonomous highway trucking (CIS 579 project)."""
from __future__ import annotations

import gymnasium as gym

from truckrl.env import SCENARIOS, TruckHighwayEnv  # noqa: F401
from truckrl.perception import PerceptionWrapper

if "truck-highway-v0" not in gym.registry:
    gym.register(id="truck-highway-v0", entry_point="truckrl.env:TruckHighwayEnv")


def make_env(scenario: str = "cruise", perception: str = "calibrated", sensing_range: float = 400.0,
             noise_scale: float = 1.0, render: bool = False, uncertainty_features: bool = True,
             lane_change_shield: bool = True, **config_overrides) -> gym.Env:
    """Build the full stack: truck highway env -> perception wrapper."""
    config = {"scenario": scenario, "sensing_range": float(sensing_range), **config_overrides}
    env = gym.make("truck-highway-v0", config=config, render_mode="rgb_array" if render else None)
    return PerceptionWrapper(env, mode=perception, sensing_range=sensing_range, noise_scale=noise_scale,
                             uncertainty_features=uncertainty_features, lane_change_shield=lane_change_shield)
