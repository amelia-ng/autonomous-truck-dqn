from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

DEFAULT_CALIBRATION = Path(__file__).resolve().parents[1] / "calibration" / "calibration.json"
LANE_WIDTH = 4.0
BEHIND_M = 100.0
N_AHEAD, N_BEHIND = 6, 2
N_FEAT = 8
UNC_FEATS = slice(6, 8)  # sigma_x and track age (zeroed in the RQ3 ablation)


# --------------------------------------------------------------------------- error model
@dataclass
class ErrorModel:
    """Detection probability and noise as functions of distance, from calibration.json."""

    mode: str = "calibrated"              # "perfect" | "calibrated" | "pessimistic"
    calibration_path: str | Path = DEFAULT_CALIBRATION
    noise_scale: float = 1.0              # sensitivity knob: multiplies all noise std
    det_d: np.ndarray = field(init=False, default=None)
    det_p: np.ndarray = field(init=False, default=None)
    sig_d: np.ndarray = field(init=False, default=None)
    sig_s: np.ndarray = field(init=False, default=None)
    lat_angle: float = field(init=False, default=0.0)
    vel_a: float = field(init=False, default=0.0)
    vel_b: float = field(init=False, default=0.0)
    max_age: float = field(init=False, default=1.5)

    def __post_init__(self):
        if self.mode == "perfect":
            self.max_age = 0.0
            return
        cal = json.loads(Path(self.calibration_path).read_text())
        prof = cal["profiles"][self.mode]
        self.det_d, self.det_p = np.array(prof["detection"]["d_m"]), np.array(prof["detection"]["p"])
        self.sig_d, self.sig_s = np.array(prof["sigma_long"]["d_m"]), np.array(prof["sigma_long"]["sigma_m"])
        self.lat_angle = prof["lat_angle_std_rad"]
        self.vel_a, self.vel_b = prof["vel_std"]["a"], prof["vel_std"]["b"]
        self.max_age = cal["tracker_max_age_s"]

    @property
    def perfect(self) -> bool:
        return self.mode == "perfect"

    def p_det(self, d: float) -> float:
        return 1.0 if self.perfect else float(np.interp(d, self.det_d, self.det_p))

    def sigmas(self, d: float) -> tuple[float, float, float]:
        """(sigma_x, sigma_y, sigma_v) at distance d."""
        if self.perfect:
            return 0.0, 0.0, 0.0
        k = self.noise_scale
        return (k * float(np.interp(d, self.sig_d, self.sig_s)),
                k * d * self.lat_angle,
                k * (self.vel_a + self.vel_b * d))


# --------------------------------------------------------------------------- tracker
@dataclass
class Track:
    dx: float
    y: float          # absolute lateral position [m]
    dvx: float        # relative longitudinal speed (other - ego)
    vy: float
    sigma_x: float
    age: float = 0.0
    kind: str = "vehicle"


class Tracker:
    """Keeps tracks keyed by object identity; constant-velocity prediction when missed."""

    def __init__(self, max_age: float, alpha: float = 0.6):
        self.max_age, self.alpha = max_age, alpha
        self.tracks: dict[int, Track] = {}

    def reset(self):
        self.tracks.clear()

    def predict(self, dt: float, ego_dx: float):
        """Advance all tracks by dt; ego_dx = ego displacement (tracks are ego-relative)."""
        for t in self.tracks.values():
            t.dx += t.dvx * dt
            t.y += t.vy * dt
            t.age += dt
        del ego_dx  # relative frame already accounts for ego motion through dvx

    def update(self, key: int, meas: Track):
        t = self.tracks.get(key)
        if t is None or self.max_age == 0.0:
            self.tracks[key] = meas
            return
        a = self.alpha
        t.dx = a * meas.dx + (1 - a) * t.dx
        t.y = a * meas.y + (1 - a) * t.y
        t.dvx = a * meas.dvx + (1 - a) * t.dvx
        t.vy = a * meas.vy + (1 - a) * t.vy
        t.sigma_x, t.age, t.kind = meas.sigma_x, 0.0, meas.kind

    def prune(self, seen: set[int]):
        for k in list(self.tracks):
            if k not in seen and self.tracks[k].age > self.max_age:
                del self.tracks[k]


# --------------------------------------------------------------------------- wrapper
class PerceptionWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, mode: str = "calibrated", sensing_range: float = 400.0,
                 calibration_path: str | Path = DEFAULT_CALIBRATION, noise_scale: float = 1.0,
                 uncertainty_features: bool = True, lane_change_shield: bool = True):
        super().__init__(env)
        self.lane_change_shield = lane_change_shield
        self.uncertainty_features = uncertainty_features  # False: zero sigma_x and track age (RQ3 ablation)
        self.model = ErrorModel(mode, calibration_path, noise_scale)
        self.R = float(sensing_range)
        self.tracker = Tracker(self.model.max_age)
        self.lanes = env.unwrapped.config["lanes_count"]
        self.slots = N_AHEAD + N_BEHIND
        self.rel_lanes = 2 * self.lanes - 1  # lane blocks relative to the ego lane: -(n-1) .. +(n-1)
        dim = 2 + self.lanes + self.rel_lanes * self.slots * N_FEAT + 2  # last 2: lane-change allowed (L, R)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.rng = np.random.default_rng()
        self.last_tracks: list[Track] = []

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        self.rng = np.random.default_rng(None if seed is None else seed + 10_000)
        self.tracker.reset()
        self._last_ego_x = None
        return super().reset(**kwargs)

    # -- lane-change safety shield (applies to every agent, uses PERCEIVED tracks) -------------
    def lane_change_allowed(self, action: int) -> bool:
        """LANE_LEFT (0) / LANE_RIGHT (2) is allowed unless a lane change is already in progress, the
        target lane does not exist, or the PERCEIVED target lane is not clear alongside the 21 m truck
        (+8 m margins, more for faster followers). Same rule as the IDM+MOBIL baseline."""
        ego = self.env.unwrapped.vehicle
        lane = ego.lane_index[2]
        target = lane - 1 if action == 0 else lane + 1
        if not 0 <= target < self.lanes:
            return False
        if not self.lane_change_shield:
            return True
        if ego.target_lane_index[2] != lane:
            return False
        L = ego.LENGTH
        for t in self.last_tracks:
            if self.lane_of(t.y) == target and -(0.5 * L + 8.0 + max(t.dvx, 0.0) * 2.0) < t.dx < 0.5 * L + 8.0:
                return False
        return True

    def shield(self, action: int) -> tuple[int, bool]:
        """Safety net: a disallowed lane change is executed as IDLE (1). Agents that read the action
        mask (last two observation features) never trigger it."""
        if not self.lane_change_shield or action not in (0, 2) or self.lane_change_allowed(action):
            return action, False
        return 1, True

    def step(self, action):
        action, shielded = self.shield(int(action))
        obs, reward, terminated, truncated, info = super().step(action)
        info["shielded"] = shielded
        info["executed_action"] = action
        return obs, reward, terminated, truncated, info

    # -- main hook ------------------------------------------------------------
    def observation(self, _obs):
        env = self.env.unwrapped
        ego, road = env.vehicle, env.road
        dt = 1.0 / env.config["policy_frequency"]
        ego_x, ego_y, ego_v = float(ego.position[0]), float(ego.position[1]), float(ego.speed)

        if self._last_ego_x is not None:
            self.tracker.predict(dt, ego_x - self._last_ego_x)
        self._last_ego_x = ego_x

        seen: set[int] = set()
        for obj in list(road.vehicles) + list(road.objects):
            if obj is ego:
                continue
            dx = float(obj.position[0]) - ego_x
            if dx < -BEHIND_M or dx > self.R:
                continue
            d = abs(dx)
            if self.rng.uniform() > self.model.p_det(d):
                continue  # missed detection this step
            sx, sy, sv = self.model.sigmas(d)
            vx = float(getattr(obj, "speed", 0.0) * np.cos(getattr(obj, "heading", 0.0)))
            vy = float(getattr(obj, "speed", 0.0) * np.sin(getattr(obj, "heading", 0.0)))
            meas = Track(
                dx=dx + self.rng.normal(0, sx) if sx else dx,
                y=float(obj.position[1]) + (self.rng.normal(0, sy) if sy else 0.0),
                dvx=(vx - ego_v) + (self.rng.normal(0, sv) if sv else 0.0),
                vy=vy, sigma_x=sx,
                kind="hazard" if not hasattr(obj, "target_speed") else "vehicle")
            key = id(obj)
            self.tracker.update(key, meas)
            seen.add(key)
        if self.model.perfect:  # perfect mode: only objects seen now
            self.tracker.tracks = {k: v for k, v in self.tracker.tracks.items() if k in seen}
        self.tracker.prune(seen)
        # drop tracks that drifted outside the sensing window
        self.tracker.tracks = {k: t for k, t in self.tracker.tracks.items()
                               if -BEHIND_M <= t.dx <= self.R}
        self.last_tracks = list(self.tracker.tracks.values())
        return self._encode(ego_y, ego_v, ego)

    # -- encoding ---------------------------------------------------------------
    def lane_of(self, y: float) -> int:
        return int(np.clip(np.round(y / LANE_WIDTH), 0, self.lanes - 1))

    def _encode(self, ego_y, ego_v, ego):
        lane_onehot = np.zeros(self.lanes)
        lane_onehot[ego.lane_index[2]] = 1.0
        ego_feat = [ego_v / 30.0, float(ego.target_speed) / 30.0]
        # Blocks are indexed RELATIVE to the ego lane (centre block = own lane), so "the car in my lane"
        # is always in the same input positions; absolute lane order made this hard for an MLP to learn.
        ego_lane = ego.lane_index[2]
        lanes = [[] for _ in range(self.rel_lanes)]
        for t in self.last_tracks:
            lanes[self.lane_of(t.y) - ego_lane + self.lanes - 1].append(t)
        block = np.zeros((self.rel_lanes, self.slots, N_FEAT), np.float32)
        for li, ts in enumerate(lanes):
            ahead = sorted([t for t in ts if t.dx >= 0], key=lambda t: t.dx)[:N_AHEAD]
            behind = sorted([t for t in ts if t.dx < 0], key=lambda t: -t.dx)[:N_BEHIND]
            for si, t in enumerate(ahead + [None] * (N_AHEAD - len(ahead)) + behind):
                if t is None or si >= self.slots:
                    continue
                block[li, si] = [1.0, t.dx / 100.0, 20.0 / (20.0 + abs(t.dx)),
                                 (t.y - ego_y) / (self.lanes * LANE_WIDTH), t.dvx / 10.0, t.vy / 5.0,
                                 t.sigma_x / 50.0, t.age / max(self.model.max_age, 1e-6)]
        if not self.uncertainty_features:
            block[:, :, UNC_FEATS] = 0.0
        mask = [float(self.lane_change_allowed(0)), float(self.lane_change_allowed(2))]
        return np.concatenate([ego_feat, lane_onehot, block.ravel(), mask]).astype(np.float32)
