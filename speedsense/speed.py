"""Speed from tracks: image point → metres (homography) → least-squares velocity over a sliding window.

Why a regression window instead of frame-to-frame differences: box edges jitter by a few pixels per
frame; dividing that by 1/30 s turns 2 px of noise into tens of km/h. Fitting a line through ~1 s of
positions averages the jitter out while still reacting to real speed changes.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration
from .detector import Track


@dataclass
class Reading:
    id: int
    cls: str
    box: tuple
    world: tuple[float, float]
    inside: bool
    speed_kmh: float | None     # smoothed live speed (None until enough history)


@dataclass
class Vehicle:
    id: int
    cls: str
    first_t: float
    last_t: float
    samples: list[tuple[float, float]] = field(default_factory=list)   # (t, km/h) while inside the zone
    path: list[tuple[float, float, float]] = field(default_factory=list)  # (t, X, Y) metres
    best_frame: int | None = None    # frame index where the vehicle was fastest (for snapshots)
    best_box: tuple | None = None
    segment: int = 0                 # >0 when the tracker re-used this ID for what is clearly another vehicle
    img_y: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.id}" if not self.segment else f"{self.id}-{self.segment}"

    @property
    def speed_kmh(self) -> float | None:
        """Representative speed: median of the live readings (robust to a few bad frames)."""
        if len(self.samples) < 3:
            return None
        return float(np.median([s for _, s in self.samples]))

    @property
    def max_kmh(self) -> float | None:
        return float(max(s for _, s in self.samples)) if self.samples else None

    @property
    def direction(self) -> str:
        """Moving down the image = coming towards the camera (true for any camera looking down at a road)."""
        if len(self.img_y) < 2:
            return "?"
        return "towards" if self.img_y[-1] > self.img_y[0] else "away"

    @property
    def distance_m(self) -> float:
        if len(self.path) < 2:
            return 0.0
        a, b = np.array(self.path[0][1:]), np.array(self.path[-1][1:])
        return float(np.linalg.norm(b - a))


class SpeedEstimator:
    def __init__(self, cal: Calibration, window_s: float = 1.0, min_span_s: float = 0.4, max_kmh: float = 250.0,
                 smooth: float = 0.35, anchor: str = "bottom", margin_m: float = 0.0,
                 frame_size: tuple[int, int] | None = None, edge_px: int = 4, min_track_m: float = 8.0):
        self.cal = cal
        self.frame_size = frame_size or (tuple(cal.frame_size) if cal.frame_size else None)
        self.edge_px, self.min_track_m = edge_px, min_track_m
        self.seg: dict[int, int] = defaultdict(int)
        self.window_s, self.min_span_s, self.max_kmh = window_s, min_span_s, max_kmh
        self.smooth, self.anchor, self.margin_m = smooth, anchor, margin_m
        self.hist: dict[int, deque] = defaultdict(deque)
        self.live: dict[int, float] = {}
        self.vehicles: dict[tuple[int, int], Vehicle] = {}

    @staticmethod
    def fit_speed(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
        """Least-squares slope of X(t) and Y(t) → speed in m/s."""
        tc = ts - ts.mean()
        den = float((tc ** 2).sum())
        if den <= 0:
            return 0.0
        vx = float((tc * (xs - xs.mean())).sum() / den)
        vy = float((tc * (ys - ys.mean())).sum() / den)
        return float(np.hypot(vx, vy))

    def _truncated(self, box) -> bool:
        """Box cut by the frame edge: its bottom/centre no longer follows the vehicle, so don't measure it."""
        if not self.frame_size:
            return False
        W, H = self.frame_size
        x1, y1, x2, y2 = box
        e = self.edge_px
        return x1 <= e or y1 <= e or x2 >= W - e or y2 >= H - e

    def update(self, t: float, tracks: list[Track], frame_idx: int | None = None) -> list[Reading]:
        out: list[Reading] = []
        for tr in tracks:
            px = tr.anchor(self.anchor)
            X, Y = self.cal.to_world([px])[0]
            inside = self.cal.contains(px, self.margin_m) and not self._truncated(tr.box)
            h = self.hist[tr.id]
            # ID switch guard: a jump no real vehicle could make means the tracker gave this ID to someone else
            if h and inside:
                lt, lx, ly = h[-1]
                dt = t - lt
                if dt > 0 and (np.hypot(X - lx, Y - ly) / dt * 3.6 > 1.5 * self.max_kmh or dt > 1.5):
                    h.clear()
                    self.live.pop(tr.id, None)
                    self.seg[tr.id] += 1
            key = (tr.id, self.seg[tr.id])
            v = self.vehicles.get(key)
            if v is None:
                v = self.vehicles[key] = Vehicle(tr.id, tr.cls, t, t, segment=self.seg[tr.id])
            v.last_t = t
            speed = None
            if inside:
                v.img_y.append(float(px[1]))
                h.append((t, float(X), float(Y)))
                v.path.append((t, float(X), float(Y)))
                while h and t - h[0][0] > self.window_s:
                    h.popleft()
                if len(h) >= 3 and h[-1][0] - h[0][0] >= self.min_span_s:
                    a = np.array(h)
                    raw = self.fit_speed(a[:, 0], a[:, 1], a[:, 2]) * 3.6
                    if raw <= self.max_kmh:
                        prev = self.live.get(tr.id)
                        speed = raw if prev is None else prev + self.smooth * (raw - prev)
                        self.live[tr.id] = speed
                        v.samples.append((t, speed))
                        if frame_idx is not None and speed >= (v.max_kmh or 0):
                            v.best_frame, v.best_box = frame_idx, tr.box
            else:
                h.clear()            # leaving the zone: never fit across a gap
                speed = self.live.get(tr.id)
            out.append(Reading(tr.id, tr.cls, tr.box, (float(X), float(Y)), inside, speed))
        return out

    def results(self, min_samples: int = 5) -> list[Vehicle]:
        """Vehicles with a trustworthy measurement: enough readings over enough road."""
        ok = [v for v in self.vehicles.values() if len(v.samples) >= min_samples and v.distance_m >= self.min_track_m]
        return sorted(ok, key=lambda v: v.first_t)
