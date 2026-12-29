"""Drawing: boxes with live speed, trails, a stats panel and a bird's-eye mini-map."""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np

from .calibration import Calibration
from .speed import Reading

GREEN, RED, GREY, AMBER, WHITE, DARK = (80, 220, 100), (60, 60, 255), (170, 170, 170), (0, 190, 255), (255, 255, 255), (20, 20, 24)
FONT = cv2.FONT_HERSHEY_DUPLEX


def _label(img, text, x, y, color, scale=0.6):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    x = int(max(0, min(x, img.shape[1] - tw - 8)))
    y = int(max(th + 8, y))
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 4, y - 4), FONT, scale, DARK, 1, cv2.LINE_AA)


class Annotator:
    def __init__(self, cal: Calibration, limit_kmh: float | None, scale: float, inset: bool = True):
        self.cal, self.limit, self.s, self.inset = cal, limit_kmh, scale, inset
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=25))
        zone_w = cal.to_world(cal.zone_polygon().astype(np.float32))
        self.wmin, self.wmax = zone_w.min(axis=0), zone_w.max(axis=0)

    def color(self, kmh: float | None) -> tuple:
        if kmh is None:
            return GREY
        if self.limit and kmh > self.limit:
            return RED
        if self.limit and kmh > 0.9 * self.limit:
            return AMBER
        return GREEN

    def draw(self, frame: np.ndarray, readings: list[Reading], stats: dict, t: float) -> np.ndarray:
        s = self.s
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else frame.copy()
        cv2.polylines(img, [(self.cal.zone_polygon() * s).astype(np.int32)], True, (0, 255, 160), 1, cv2.LINE_AA)
        for r in readings:
            x1, y1, x2, y2 = (np.array(r.box) * s).astype(int)
            col = self.color(r.speed_kmh) if r.inside or r.speed_kmh is not None else GREY
            tr = self.trails[r.id]
            pt = (int((x1 + x2) / 2), int(y2))
            if tr and np.hypot(pt[0] - tr[-1][0], pt[1] - tr[-1][1]) > 0.08 * img.shape[1]:
                tr.clear()   # ID re-used by the tracker: don't draw a line across the road
            tr.append(pt)
            pts = list(tr)
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, col, 2, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            txt = f"{r.cls} {r.speed_kmh:.0f} km/h" if r.speed_kmh is not None else f"{r.cls} #{r.id}"
            _label(img, txt, x1, y1 - 2, col, 0.5 if (x2 - x1) < 90 else 0.6)
        self._panel(img, stats, t)
        if self.inset:
            self._minimap(img, readings)
        return img

    def _panel(self, img, st: dict, t: float):
        h = 150
        over = img.copy()
        cv2.rectangle(over, (12, 12), (330, 12 + h), DARK, -1)
        cv2.addWeighted(over, 0.72, img, 0.28, 0, dst=img)
        cv2.putText(img, "SpeedSense", (24, 44), FONT, 0.85, (0, 200, 255), 1, cv2.LINE_AA)
        rows = [f"Measured: {st['count']}", f"Average: {st['avg']:.0f} km/h" if st["count"] else "Average: -",
                f"Over limit: {st['over']}" + (f"  (limit {self.limit:.0f})" if self.limit else ""),
                f"t = {t:5.1f} s"]
        for i, row in enumerate(rows):
            cv2.putText(img, row, (24, 76 + i * 24), FONT, 0.58, WHITE, 1, cv2.LINE_AA)

    def _minimap(self, img, readings: list[Reading]):
        H, W = img.shape[:2]
        mw, mh = int(W * 0.16), int(H * 0.42)
        x0, y0 = W - mw - 14, 14
        over = img.copy()
        cv2.rectangle(over, (x0, y0), (x0 + mw, y0 + mh), DARK, -1)
        cv2.addWeighted(over, 0.75, img, 0.25, 0, dst=img)
        span = np.maximum(self.wmax - self.wmin, 1e-3)
        sc = min((mw - 20) / span[0], (mh - 34) / span[1])

        def P(X, Y):  # world → minimap pixel (far end of the road at the top)
            return int(x0 + 10 + (X - self.wmin[0]) * sc), int(y0 + 24 + (Y - self.wmin[1]) * sc)

        poly = self.cal.to_world(self.cal.zone_polygon().astype(np.float32))
        cv2.polylines(img, [np.array([P(*p) for p in poly], np.int32)], True, (0, 255, 160), 1, cv2.LINE_AA)
        cal_w = self.cal.to_world(np.asarray(self.cal.image_points, np.float32))
        cv2.polylines(img, [np.array([P(*p) for p in cal_w], np.int32)], True, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "bird's-eye (m)", (x0 + 8, y0 + 16), FONT, 0.42, WHITE, 1, cv2.LINE_AA)
        for r in readings:
            if not r.inside:
                continue
            cv2.circle(img, P(*r.world), 4, self.color(r.speed_kmh), -1, cv2.LINE_AA)
