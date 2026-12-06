"""Truck vehicle models for highway-env.
TruckVehicle: the ego truck, controlled by the agent through 5 discrete meta-actions.
TruckIDMVehicle: other trucks in traffic (IDM car-following + MOBIL lane changes).
"""
from __future__ import annotations

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import MDPVehicle

# Uniformly spaced target speeds are required by highway-env's speed_to_index().
# 0..28 m/s in steps of 4 lets the truck stop for a stopped hazard.
TRUCK_TARGET_SPEEDS = np.linspace(0.0, 28.0, 8)


class TruckVehicle(MDPVehicle):
    """Ego tractor-semitrailer (US 53 ft trailer), modelled as one rigid body."""

    LENGTH = 21.0          # [m]
    WIDTH = 2.6            # [m]
    MAX_SPEED = 29.0       # [m/s] (~105 km/h)
    MAX_ACCEL = 0.8        # [m/s^2] loaded truck
    MAX_DECEL = 4.5        # [m/s^2] emergency braking
    DEFAULT_TARGET_SPEEDS = TRUCK_TARGET_SPEEDS

    def __init__(self, road, position, heading=0.0, speed=0.0, target_lane_index=None,
                 target_speed=None, target_speeds=None, route=None):
        super().__init__(road, position, heading, speed, target_lane_index, target_speed,
                         target_speeds if target_speeds is not None else TRUCK_TARGET_SPEEDS, route)

    def clip_actions(self) -> None:
        super().clip_actions()
        if not self.crashed:
            self.action["acceleration"] = float(
                np.clip(self.action["acceleration"], -self.MAX_DECEL, self.MAX_ACCEL))


class TrafficCarIDM(IDMVehicle):
    """Passenger car in traffic. MOBIL's safety check assumes the follower brakes like a car; to stop
    cars cutting in too tightly in front of the truck, only lane changes that impose <= 1 m/s^2 of
    braking on the new follower are allowed (highway-env default: 2 m/s^2)."""

    LANE_CHANGE_MAX_BRAKING_IMPOSED = 1.0


class TruckIDMVehicle(TrafficCarIDM):
    """A truck in surrounding traffic: longer, slower to accelerate, keeps larger gaps."""

    LENGTH = 16.5
    WIDTH = 2.5
    ACC_MAX = 1.0
    COMFORT_ACC_MAX = 0.8
    COMFORT_ACC_MIN = -2.0
    TIME_WANTED = 2.0
    DISTANCE_WANTED = 8.0
