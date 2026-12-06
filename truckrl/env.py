from __future__ import annotations

import numpy as np
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

from truckrl.vehicles import TRUCK_TARGET_SPEEDS, TruckIDMVehicle, TruckVehicle

LANE_WIDTH = 4.0

SCENARIOS = {
    # name: (vehicles_density, vehicles_count, number of far hazards)
    "cruise": (1.0, 50, 0),
    "dense": (1.5, 70, 0),
    "far_hazard": (1.0, 50, 1),
    "double_hazard": (1.0, 50, 2),   # out-of-distribution test for RQ3 (never used in training)
}


class FastStraightRoad(Road):
    """Road with a vectorised neighbour search, valid for highway-env's straight road network.

    highway-env's Road.neighbour_vehicles() projects every vehicle on the lane in pure Python,
    which dominates run time (each IDM vehicle calls it several times per sub-step). On a straight
    road along x the projection is trivial, so we cache positions once per sub-step and use numpy.
    Semantics match the original: a vehicle is on the lane if |lateral offset| <= width/2 + 1 m.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tick, self._cache_tick, self._cache = 0, -1, None

    def step(self, dt: float) -> None:
        super().step(dt)
        self._tick += 1

    def _arrays(self):
        key = (self._tick, len(self.vehicles), len(self.objects))
        if self._cache_tick != key:
            objs = self.vehicles + self.objects
            pos = np.array([o.position for o in objs], dtype=float).reshape(-1, 2)
            self._cache = (objs, pos[:, 0], pos[:, 1])
            self._cache_tick = key
        return self._cache

    def neighbour_vehicles(self, vehicle, lane_index=None):
        lane_index = lane_index or vehicle.lane_index
        if not lane_index:
            return None, None
        lane = self.network.get_lane(lane_index)
        objs, xs, ys = self._arrays()
        s = float(vehicle.position[0] - lane.start[0])
        on_lane = np.abs(ys - lane.start[1]) <= lane.width_at(s) / 2 + 1.0
        v_front = v_rear = None
        sv = xs - lane.start[0]
        front_idx = np.where(on_lane & (sv >= s))[0]
        rear_idx = np.where(on_lane & (sv < s))[0]
        if front_idx.size:
            order = front_idx[np.argsort(sv[front_idx])]
            for i in order:
                if objs[i] is not vehicle:
                    v_front = objs[i]
                    break
        if rear_idx.size:
            order = rear_idx[np.argsort(-sv[rear_idx])]
            for i in order:
                if objs[i] is not vehicle:
                    v_rear = objs[i]
                    break
        return v_front, v_rear


class HazardObstacle(Obstacle):
    """A stopped vehicle / lost cargo blocking one lane."""

    LENGTH = 4.5
    WIDTH = 2.0


class TruckHighwayEnv(HighwayEnv):
    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        cfg.update({
            "observation": {"type": "Kinematics"},  # replaced by PerceptionWrapper
            "action": {"type": "DiscreteMetaAction", "target_speeds": TRUCK_TARGET_SPEEDS.tolist()},
            "lanes_count": 3,
            "vehicles_count": 50,
            "vehicles_density": 1.0,
            "truck_share": 0.15,
            "other_vehicles_type": "truckrl.vehicles.TrafficCarIDM",
            "ego_initial_speed": 22.0,
            "duration": 120,                 # [s]
            "simulation_frequency": 6,       # [Hz] -> 3 physics sub-steps per decision
            "policy_frequency": 2,           # [Hz] -> 240 decisions per episode
            "offroad_terminal": True,
            "cull_behind_m": 150.0,          # remove traffic this far behind the ego (cannot interact)
            "scenario": "cruise",
            "sensing_range": 400.0,          # set by make_env; hazard reactions only count inside it
            "hazard_min_m": 250.0,
            "hazard_max_m": 450.0,
            # CaRL-style reward penalty factors (multiplied with progress)
            "ttc_threshold_s": 2.0, "p_ttc": 0.5,
            "hard_brake_mps2": -3.0, "p_hard_brake": 0.7,
            "p_lane_change": 0.9,
            # Terminal penalty on collision / leaving the road. CaRL uses termination alone, but that relies
            # on hundreds of millions of samples; with a course-sized budget (~0.3M steps) an explicit
            # penalty is needed for the agent to learn to avoid collisions. Set to 0 for the pure CaRL reward.
            "collision_penalty": 10.0,
            "reward_v_max": float(TRUCK_TARGET_SPEEDS[-1]),
        })
        return cfg

    # ------------------------------------------------------------------ scenario setup
    def _create_road(self) -> None:
        self.road = FastStraightRoad(
            network=RoadNetwork.straight_road_network(self.config["lanes_count"], speed_limit=30),
            np_random=self.np_random, record_history=self.config["show_trajectories"])

    def _create_vehicles(self) -> None:
        density, count, n_hazards = SCENARIOS[self.config["scenario"]]
        density = self.config.get("vehicles_density_override") or density
        road, rng = self.road, self.np_random

        start = Vehicle.create_random(road, speed=self.config["ego_initial_speed"],
                                      lane_id=self.config["initial_lane_id"],
                                      spacing=self.config["ego_spacing"])
        ego = TruckVehicle(road, start.position, start.heading, start.speed,
                           target_speeds=self.config["action"]["target_speeds"])
        self.controlled_vehicles = [ego]
        road.vehicles.append(ego)

        for _ in range(count):
            cls = TruckIDMVehicle if rng.uniform() < self.config["truck_share"] else \
                self._other_class()
            v = cls.create_random(road, spacing=1.0 / density)
            v.randomize_behavior()
            v.check_collisions = False   # like highway-fast: only the ego checks collisions
            road.vehicles.append(v)

        self.hazards = []
        lanes = list(range(self.config["lanes_count"]))
        ego_lane = ego.lane_index[2]
        for k in range(n_hazards):
            lane_id = ego_lane if k == 0 else int(rng.choice([l for l in lanes if l != ego_lane]))
            lane = road.network.get_lane((ego.lane_index[0], ego.lane_index[1], lane_id))
            s_ego = lane.local_coordinates(ego.position)[0]
            s = s_ego + rng.uniform(self.config["hazard_min_m"], self.config["hazard_max_m"])
            hz = HazardObstacle(road, lane.position(s, 0.0), heading=lane.heading_at(s))
            hz.lane_id = lane_id
            road.objects.append(hz)
            self.hazards.append(hz)

    def _other_class(self):
        from highway_env import utils
        return utils.class_from_path(self.config["other_vehicles_type"])

    # ------------------------------------------------------------------ episode bookkeeping
    def _reset(self) -> None:
        super()._reset()
        ego = self.vehicle
        self._prev_x = float(ego.position[0])
        self._prev_speed = float(ego.speed)
        self._prev_target_speed = float(ego.target_speed)
        self._prev_target_lane = ego.target_lane_index
        self.reaction_distance = None

    def _reward(self, action) -> float:  # real reward is computed in step()
        return 0.0

    def _rewards(self, action) -> dict:
        return {}

    def _lead_gap_and_ttc(self):
        ego = self.vehicle
        front, _ = self.road.neighbour_vehicles(ego, ego.lane_index)
        if front is None:
            return np.inf, np.inf
        gap = (front.position[0] - ego.position[0]) - 0.5 * (front.LENGTH + ego.LENGTH)
        closing = ego.speed - getattr(front, "speed", 0.0)
        ttc = gap / closing if closing > 1e-3 else np.inf
        return gap, max(ttc, 0.0)

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        cfg, ego = self.config, self.vehicle
        cull_x = ego.position[0] - cfg["cull_behind_m"]
        self.road.vehicles = [v for v in self.road.vehicles if v is ego or v.position[0] > cull_x]
        dt = 1.0 / cfg["policy_frequency"]

        x = float(ego.position[0])
        progress = np.clip((x - self._prev_x) / (cfg["reward_v_max"] * dt), 0.0, 1.0)
        accel = (ego.speed - self._prev_speed) / dt
        gap, ttc = self._lead_gap_and_ttc()
        lane_change = ego.target_lane_index != self._prev_target_lane
        hard_brake = accel < cfg["hard_brake_mps2"]

        factor = 1.0
        if ttc < cfg["ttc_threshold_s"]:
            factor *= cfg["p_ttc"]
        if hard_brake:
            factor *= cfg["p_hard_brake"]
        if lane_change:
            factor *= cfg["p_lane_change"]
        crashed = bool(ego.crashed)
        offroad = not ego.on_road
        reward = -float(cfg["collision_penalty"]) if (crashed or offroad) else float(progress * factor)

        # hazard reaction distance: true distance to the hazard at the first slow-down or lane change made
        # while the hazard is ahead in the ego lane AND inside the sensing range (reactions to the queue
        # that forms behind the hazard count too, since that queue is part of the hazard situation)
        hz_dist = np.inf
        for hz in getattr(self, "hazards", []):
            d = (hz.position[0] - x) - 0.5 * (hz.LENGTH + ego.LENGTH)
            if d > -5 and hz.lane_id == ego.lane_index[2]:
                hz_dist = min(hz_dist, d)
        reacted = (ego.target_speed < self._prev_target_speed) or lane_change
        in_range = np.isfinite(hz_dist) and 0 < hz_dist <= cfg["sensing_range"]
        if self.reaction_distance is None and in_range and reacted:
            self.reaction_distance = float(hz_dist)

        info.update({
            "x": x, "speed": float(ego.speed), "accel": float(accel), "ttc": float(ttc),
            "gap": float(gap), "lane_change": bool(lane_change), "hard_brake": bool(hard_brake),
            "crashed": crashed, "offroad": offroad, "hazard_dist": float(hz_dist),
            "reaction_distance": self.reaction_distance, "progress": float(progress),
        })
        self._prev_x, self._prev_speed = x, float(ego.speed)
        self._prev_target_speed, self._prev_target_lane = float(ego.target_speed), ego.target_lane_index
        return obs, reward, terminated, truncated, info
