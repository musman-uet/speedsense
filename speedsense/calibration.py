"""Camera calibration: map image pixels on the road plane to metres (a 4-point homography).

Pick four points on the road that form a rectangle in the real world, e.g. two lane lines
(width = lane width) over a stretch of known length (lane dashes, poles, a measured distance).
Order: P1 → P2 is the WIDTH edge, P2 → P3 is the LENGTH edge (go round the quadrilateral).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Calibration:
    image_points: list[list[float]]   # 4 × [x, y] in pixels of the original video
    width_m: float                    # real distance P1–P2 (and P4–P3)
    length_m: float                   # real distance P2–P3 (and P1–P4)
    frame_size: list[int] | None = None   # [w, h] the points were picked on
    zone: list[list[float]] | None = None  # optional measuring polygon (pixels); default = the calibration rectangle

    def __post_init__(self):
        pts = np.asarray(self.image_points, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError("image_points must be four [x, y] pairs")
        if self.width_m <= 0 or self.length_m <= 0:
            raise ValueError("width_m and length_m must be positive")
        if abs(cv2.contourArea(pts)) < 50:
            raise ValueError("the four points are (almost) on one line; pick a real quadrilateral")
        self.image_points = pts.tolist()
        if self.zone is not None:
            z = np.asarray(self.zone, dtype=np.float32)
            if z.ndim != 2 or z.shape[1] != 2 or len(z) < 3:
                raise ValueError("zone must be a polygon of at least three [x, y] points")
            self.zone = z.tolist()

    # ------------------------------------------------------------------ geometry
    @property
    def world_points(self) -> np.ndarray:
        w, l = self.width_m, self.length_m
        return np.array([[0, 0], [w, 0], [w, l], [0, l]], dtype=np.float32)

    @property
    def H(self) -> np.ndarray:
        return cv2.getPerspectiveTransform(np.asarray(self.image_points, np.float32), self.world_points)

    def scaled(self, width: int, height: int) -> "Calibration":
        """Same calibration for a resized video."""
        if not self.frame_size:
            return self
        sx, sy = width / self.frame_size[0], height / self.frame_size[1]
        pts = [[x * sx, y * sy] for x, y in self.image_points]
        zone = [[x * sx, y * sy] for x, y in self.zone] if self.zone else None
        return Calibration(pts, self.width_m, self.length_m, [width, height], zone)

    def to_world(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def to_image(self, world_pts) -> np.ndarray:
        p = np.asarray(world_pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, np.linalg.inv(self.H)).reshape(-1, 2)

    def contains(self, pt, margin_m: float = 0.0) -> bool:
        """Is an image point inside the measuring zone?

        With a custom `zone` polygon that polygon is used (the homography is valid for the whole road plane,
        so one calibrated lane can measure every lane). Otherwise: the calibration rectangle, grown by
        margin_m along the road.
        """
        if self.zone:
            return cv2.pointPolygonTest(np.asarray(self.zone, np.float32), (float(pt[0]), float(pt[1])), False) >= 0
        X, Y = self.to_world([pt])[0]
        m = margin_m
        return -0.25 * self.width_m <= X <= 1.25 * self.width_m and -m <= Y <= self.length_m + m

    def polygon(self) -> np.ndarray:
        return np.asarray(self.image_points, np.int32)

    def zone_polygon(self) -> np.ndarray:
        return np.asarray(self.zone if self.zone else self.image_points, np.int32)

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        data = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in data.items() if not k.startswith("_")})   # "_notes" etc. are comments

    @classmethod
    def from_string(cls, points: str, width_m: float, length_m: float, frame_size=None) -> "Calibration":
        """'x1,y1;x2,y2;x3,y3;x4,y4' → Calibration."""
        pts = [[float(v) for v in p.split(",")] for p in points.replace(" ", "").split(";") if p]
        return cls(pts, width_m, length_m, frame_size)


def draw_calibration(frame: np.ndarray, cal: Calibration, grid_m: float = 5.0) -> np.ndarray:
    """Overlay the rectangle, metre grid and labels so a user can check the calibration by eye."""
    out = frame.copy()
    over = out.copy()
    if cal.zone:
        cv2.fillPoly(over, [cal.zone_polygon()], (0, 255, 120))
    cv2.fillPoly(over, [cal.polygon()], (0, 200, 255))
    out = cv2.addWeighted(over, 0.18, out, 0.82, 0)
    w, l = cal.width_m, cal.length_m
    for y in np.arange(0, l + 1e-6, grid_m):
        a, b = cal.to_image([[0, y], [w, y]])
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"{y:.0f} m", (int(b[0]) + 4, int(b[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.polylines(out, [cal.polygon()], True, (0, 200, 255), 2, cv2.LINE_AA)
    if cal.zone:
        cv2.polylines(out, [cal.zone_polygon()], True, (0, 255, 120), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(cal.image_points):
        cv2.circle(out, (int(x), int(y)), 5, (0, 0, 255), -1)
        cv2.putText(out, f"P{i + 1}", (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return out
