"""Vehicle detection + tracking: Ultralytics YOLO (COCO weights) with ByteTrack."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# COCO class ids that are road vehicles
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Track:
    id: int
    cls: str
    conf: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 (pixels)

    def anchor(self, mode: str = "bottom") -> tuple[float, float]:
        """Point that touches the road. 'bottom' (bottom-centre) suits angled cameras; 'center' suits top-down ones."""
        x1, y1, x2, y2 = self.box
        if mode == "center":
            return (x1 + x2) / 2, (y1 + y2) / 2
        return (x1 + x2) / 2, y2


class YoloTracker:
    """Callable: frame (BGR) → list[Track]. Keeps tracker state between calls (one instance per video)."""

    def __init__(self, model: str = "yolo11n.pt", conf: float = 0.25, imgsz: int = 640, device: str | None = None,
                 tracker: str = "bytetrack.yaml", classes: dict[int, str] | None = None):
        from ultralytics import YOLO  # heavy import, keep it lazy

        self.model = YOLO(model)
        self.conf, self.imgsz, self.device, self.tracker = conf, imgsz, device, tracker
        self.classes = classes or VEHICLES

    def __call__(self, frame: np.ndarray) -> list[Track]:
        r = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz, classes=list(self.classes),
                             tracker=self.tracker, device=self.device, verbose=False)[0]
        b = r.boxes
        if b is None or b.id is None:
            return []
        ids = b.id.int().tolist()
        cls = b.cls.int().tolist()
        conf = b.conf.tolist()
        xyxy = b.xyxy.tolist()
        return [Track(i, self.classes.get(c, str(c)), cf, tuple(bx)) for i, c, cf, bx in zip(ids, cls, conf, xyxy)]
