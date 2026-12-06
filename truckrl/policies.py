"""Policies with a common interface: act(obs, wrapper_env) -> discrete action index. 
highway-env DiscreteMetaAction indices: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER.
"""
from __future__ import annotations

import numpy as np

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env) -> int:
        return int(self.rng.integers(5))


class SB3Policy:
    """Wraps a trained Stable-Baselines3 model (DQN, PPO, ...)."""

    def __init__(self, model, name: str = "dqn"):
        self.model, self.name = model, name

    def act(self, obs, env) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


class IDMMobilPolicy:
    """Baseline B0: IDM car-following + MOBIL lane changes, computed on the PERCEIVED object list.

    It sees exactly what the RL agents see (wrapper.last_tracks), and outputs the same 5 actions,
    so the only difference to the RL agents is the decision logic.
    Parameters are truck values; MOBIL politeness is 0 (selfish but safe lane changes).
    """

    name = "idm_mobil"

    def __init__(self, v0: float = 28.0, T: float = 2.0, s0: float = 10.0, a_max: float = 0.8,
                 b: float = 2.0, delta: float = 4.0, b_safe: float = 2.0, a_th: float = 0.2,
                 lane_change_cooldown_s: float = 4.0):
        self.v0, self.T, self.s0, self.a_max, self.b, self.delta = v0, T, s0, a_max, b, delta
        self.b_safe, self.a_th, self.cooldown = b_safe, a_th, lane_change_cooldown_s
        self._since_lc = 1e9

    def _idm(self, v: float, gap: float | None, dv: float) -> float:
        """IDM acceleration. dv = v_ego - v_leader (closing speed)."""
        free = 1.0 - (v / self.v0) ** self.delta
        if gap is None:
            return self.a_max * free
        s_star = self.s0 + v * self.T + v * dv / (2.0 * np.sqrt(self.a_max * self.b))
        return self.a_max * (free - (max(s_star, 0.0) / max(gap, 0.1)) ** 2)

    @staticmethod
    def _leader_follower(tracks, lane, lane_of, ego_len=21.0):
        ahead = [t for t in tracks if lane_of(t.y) == lane and t.dx > 0]
        behind = [t for t in tracks if lane_of(t.y) == lane and t.dx <= 0]
        lead = min(ahead, key=lambda t: t.dx, default=None)
        foll = max(behind, key=lambda t: t.dx, default=None)
        return lead, foll

    def act(self, obs, env) -> int:
        wrapper = env  # the PerceptionWrapper
        base = wrapper.unwrapped
        ego = base.vehicle
        v, lane = float(ego.speed), ego.lane_index[2]
        L = ego.LENGTH
        tracks, lane_of = wrapper.last_tracks, wrapper.lane_of
        dt = 1.0 / base.config["policy_frequency"]
        self._since_lc += dt

        def acc_in(l):
            lead, foll = self._leader_follower(tracks, l, lane_of)
            if lead is None:
                return self._idm(v, None, 0.0), foll
            gap = lead.dx - 0.5 * L - 2.5  # assume other length ~5 m
            return self._idm(v, gap, -lead.dvx), foll

        a_cur, _ = acc_in(lane)

        # MOBIL (politeness 0): safe for the new follower + own acceleration gain
        if self._since_lc > self.cooldown and lane == ego.target_lane_index[2]:
            best, best_gain = None, self.a_th
            for nl, act in ((lane - 1, LANE_LEFT), (lane + 1, LANE_RIGHT)):
                if not 0 <= nl < wrapper.lanes:
                    continue
                a_new, foll = acc_in(nl)
                # the 21 m truck needs the target lane clear alongside its whole body, plus margins
                alongside = [t for t in tracks if lane_of(t.y) == nl
                             and -(0.5 * L + 8.0 + max(t.dvx, 0.0) * 2.0) < t.dx < 0.5 * L + 8.0]
                if alongside:
                    continue
                if foll is not None:
                    v_f = v + foll.dvx
                    gap_f = -foll.dx - 0.5 * L - 2.5
                    a_foll = self._idm(v_f, gap_f, v_f - v)
                    if a_foll < -self.b_safe or gap_f < 5.0:
                        continue
                if a_new - a_cur > best_gain:
                    best, best_gain = act, a_new - a_cur
            if best is not None:
                self._since_lc = 0.0
                return best

        if a_cur < -0.3:
            return SLOWER
        if a_cur > 0.2 and ego.target_speed < self.v0 - 1e-6:
            return FASTER
        return IDLE

    def reset(self):
        self._since_lc = 1e9


class CautiousPolicy:
    """Heuristic baseline for RQ3: "slow down when uncertain", wrapped around another policy.

    If the nearest perceived object ahead in the ego lane is closer than the comfortable stopping
    distance (v*1.5 s + v^2/(2*2 m/s^2)) and the object is uncertain (missed this step, i.e. track
    age > 0, or position std > 20% of its distance), take SLOWER; otherwise follow the base policy.
    It answers: does the learned ensemble beat a cheap hand-written uncertainty rule?
    """

    def __init__(self, base, name: str = "cautious_dqn", rel_sigma: float = 0.2):
        self.base, self.name, self.rel_sigma = base, name, rel_sigma
        self.last_fallback = False

    def act(self, obs, env) -> int:
        ego = env.unwrapped.vehicle
        v, lane = float(ego.speed), ego.lane_index[2]
        d_comfort = v * 1.5 + v * v / (2 * 2.0)
        ahead = [t for t in env.last_tracks if env.lane_of(t.y) == lane and t.dx > 0]
        lead = min(ahead, key=lambda t: t.dx, default=None)
        self.last_fallback = bool(lead is not None and lead.dx < d_comfort
                                  and (lead.age > 0 or lead.sigma_x > self.rel_sigma * lead.dx))
        return SLOWER if self.last_fallback else self.base.act(obs, env)

    def reset(self):
        self.last_fallback = False
        if hasattr(self.base, "reset"):
            self.base.reset()
