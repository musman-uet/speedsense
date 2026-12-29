"""Synthetic traffic with exactly known speeds, for testing the measurement maths.

Vehicles drive along the road in world coordinates; their road-contact point is projected into the
image with the camera homography, boxes get pixel noise like a real detector, and a fake detector
replays them frame by frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration
from .detector import Track


@dataclass
class SimVehicle:
    id: int
    lane_x: float          # metres across the road (calibration X)
    y0: float              # start position along the road (calibration Y)
    kmh: float             # true speed; negative = driving towards smaller Y
    t0: float = 0.0
    length_m: float = 4.5
    width_m: float = 1.8
    cls: str = "car"


class FakeDetector:
    """Callable like YoloTracker, but returns projected ground-truth boxes (+ noise)."""

    def __init__(self, cal: Calibration, vehicles: list[SimVehicle], fps: float, noise_px: float = 1.5, seed: int = 0,
                 frame_size: tuple[int, int] = (1920, 1080)):
        self.cal, self.vs, self.fps, self.noise = cal, vehicles, fps, noise_px
        self.rng = np.random.default_rng(seed)
        self.i = 0
        self.W, self.H = frame_size

    def boxes_at(self, t: float) -> list[Track]:
        out = []
        for v in self.vs:
            if t < v.t0:
                continue
            Y = v.y0 + v.kmh / 3.6 * (t - v.t0)
            base = self.cal.to_image([[v.lane_x, Y]])[0]                # bottom-centre on the road
            left = self.cal.to_image([[v.lane_x - v.width_m / 2, Y]])[0]
            px_per_m = max(2.0, 2 * abs(base[0] - left[0]) / v.width_m)
            w = v.width_m * px_per_m
            h = 0.9 * w
            x1, y1, x2, y2 = base[0] - w / 2, base[1] - h, base[0] + w / 2, base[1]
            if x2 < 0 or y2 < 0 or x1 > self.W or y1 > self.H:
                continue
            n = self.rng.normal(0, self.noise, 4) if self.noise else np.zeros(4)
            out.append(Track(v.id, v.cls, 0.9, (x1 + n[0], y1 + n[1], x2 + n[2], y2 + n[3])))
        return out

    def __call__(self, frame=None) -> list[Track]:
        t = self.i / self.fps
        self.i += 1
        return self.boxes_at(t)
