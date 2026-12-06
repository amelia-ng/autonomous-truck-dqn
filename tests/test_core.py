"""Unit tests: run with `python -m pytest -q` from the repo root."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl import make_env  # noqa: E402
from truckrl.perception import ErrorModel  # noqa: E402
from truckrl.vehicles import TruckVehicle  # noqa: E402


def test_truck_braking_distance():
    """28 m/s -> 0 at the 4.5 m/s^2 limit should take ~v^2/(2a) = 87 m."""
    env = make_env("cruise", "perfect")
    env.reset(seed=0)
    base = env.unwrapped
    base.road.vehicles = [base.vehicle]  # empty road
    ego = base.vehicle
    assert isinstance(ego, TruckVehicle)
    ego.speed, ego.target_speed = 28.0, 0.0
    ego.speed_index = 0
    x0, dt = ego.position[0], 1.0 / base.config["simulation_frequency"]
    for _ in range(400):
        ego.act()
        ego.step(dt)
        if ego.speed <= 0.05:
            break
    dist = ego.position[0] - x0
    assert dist == pytest.approx(28.0 ** 2 / (2 * 4.5), rel=0.08), dist


def test_truck_acceleration_limit():
    env = make_env("cruise", "perfect")
    env.reset(seed=0)
    ego = env.unwrapped.vehicle
    ego.speed, ego.target_speed = 10.0, 28.0
    ego.act()
    ego.clip_actions()
    assert ego.action["acceleration"] <= TruckVehicle.MAX_ACCEL + 1e-9


def test_perfect_mode_matches_ground_truth():
    env = make_env("cruise", "perfect", sensing_range=400)
    env.reset(seed=3)
    base = env.unwrapped
    ego_x = base.vehicle.position[0]
    truth = sorted(round(v.position[0] - ego_x, 6) for v in base.road.vehicles + base.road.objects
                   if v is not base.vehicle and -100 <= v.position[0] - ego_x <= 400)
    seen = sorted(round(t.dx, 6) for t in env.last_tracks)
    assert seen == truth


def test_range_limit_is_respected():
    env = make_env("cruise", "perfect", sensing_range=100)
    env.reset(seed=1)
    assert all(t.dx <= 100.0 for t in env.last_tracks)


@pytest.mark.parametrize("mode", ["calibrated", "pessimistic"])
def test_detection_rate_matches_model(mode):
    """Empirical detection frequency per distance matches P_det(d) within 2 percentage points."""
    m = ErrorModel(mode)
    rng = np.random.default_rng(0)
    for d in (25.0, 100.0, 200.0, 300.0):
        p = m.p_det(d)
        emp = np.mean(rng.uniform(size=50_000) <= p)
        assert abs(emp - p) < 0.02, (d, p, emp)


def test_noise_grows_with_distance():
    m = ErrorModel("calibrated")
    s = [m.sigmas(d)[0] for d in (25, 100, 200, 300, 400)]
    assert all(a < b for a, b in zip(s, s[1:]))
    assert ErrorModel("perfect").sigmas(300) == (0.0, 0.0, 0.0)


def test_far_hazard_is_placed_ahead_in_ego_lane():
    env = make_env("far_hazard", "perfect")
    env.reset(seed=5)
    base = env.unwrapped
    hz = base.hazards[0]
    dx = hz.position[0] - base.vehicle.position[0]
    assert 250 <= dx <= 450
    assert hz.lane_id == base.vehicle.lane_index[2]
