"""Video in → annotated video, per-vehicle speeds, violation snapshots, summary and HTML report."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .annotate import Annotator
from .calibration import Calibration, draw_calibration
from .speed import SpeedEstimator, Vehicle

Progress = Callable[[float, str], None]


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # pip install imageio-ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class RunResult:
    vehicles: list[Vehicle]
    summary: dict
    out_dir: Path
    video: Path | None
    report: Path | None


def summarize(vehicles: list[Vehicle], limit: float | None, duration: float) -> dict:
    sp = np.array([v.speed_kmh for v in vehicles if v.speed_kmh is not None])
    by_cls: dict[str, int] = {}
    for v in vehicles:
        by_cls[v.cls] = by_cls.get(v.cls, 0) + 1
    dirs: dict[str, int] = {}
    for v in vehicles:
        dirs[v.direction] = dirs.get(v.direction, 0) + 1
    r = lambda x: None if x is None else round(float(x), 1)  # noqa: E731
    return {
        "vehicles": int(len(sp)), "by_class": by_cls, "by_direction": dirs,
        "mean_kmh": r(sp.mean()) if len(sp) else None, "median_kmh": r(np.median(sp)) if len(sp) else None,
        # the 85th-percentile speed is what traffic engineers use to judge/set speed limits
        "p85_kmh": r(np.percentile(sp, 85)) if len(sp) else None,
        "max_kmh": r(sp.max()) if len(sp) else None, "min_kmh": r(sp.min()) if len(sp) else None,
        "limit_kmh": limit, "over_limit": int((sp > limit).sum()) if limit and len(sp) else 0,
        "over_limit_pct": r(100 * (sp > limit).mean()) if limit and len(sp) else None,
        "flow_per_min": r(len(sp) / max(duration, 1e-6) * 60), "duration_s": r(duration),
    }


def run(video: str | Path, cal: Calibration, out_dir: str | Path, limit_kmh: float | None = None,
        detector=None, model: str = "yolo11n.pt", conf: float = 0.25, imgsz: int = 640, stride: int = 1,
        anchor: str = "bottom", out_width: int = 1280, max_seconds: float | None = None, write_video: bool = True,
        progress: Progress | None = None) -> RunResult:
    video, out = Path(video), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "violations").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_seconds:
        total = min(total or 10 ** 9, int(max_seconds * fps))
    cal = cal.scaled(W, H)
    if detector is None:
        from .detector import YoloTracker

        detector = YoloTracker(model, conf=conf, imgsz=imgsz)
    est = SpeedEstimator(cal, anchor=anchor, frame_size=(W, H))
    scale = min(1.0, out_width / W)
    ann = Annotator(cal, limit_kmh, scale)
    ow, oh = int(round(W * scale / 2) * 2), int(round(H * scale / 2) * 2)
    writer = None
    tmp_video = out / "annotated.part.mp4"
    if write_video:
        writer = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
                                   "-r", f"{fps / stride:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                   "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_video)],
                                  stdin=subprocess.PIPE)
    snaps: dict[int, tuple[float, bytes]] = {}
    t0 = time.time()
    i = 0
    first_frame = None
    while True:
        ok, frame = cap.read()
        if not ok or (total and i >= total):
            break
        if first_frame is None:
            first_frame = frame.copy()
        if i % stride:
            i += 1
            continue
        t = i / fps
        tracks = detector(frame)
        readings = est.update(t, tracks, i)
        done = [v for v in est.vehicles.values() if v.speed_kmh is not None]
        stats = {"count": len(done), "avg": float(np.mean([v.speed_kmh for v in done])) if done else 0.0,
                 "over": sum(v.speed_kmh > limit_kmh for v in done) if limit_kmh else 0}
        img = ann.draw(frame, readings, stats, t) if (writer or limit_kmh) else None
        if writer:
            writer.stdin.write(cv2.resize(img, (ow, oh)).tobytes())
        if limit_kmh:  # keep the frame where each speeding vehicle was fastest (clean frame, only that vehicle boxed)
            raw = None
            for r in readings:
                key = (r.id, est.seg[r.id])
                if r.speed_kmh is not None and r.speed_kmh > limit_kmh and r.speed_kmh > snaps.get(key, (0, b""))[0]:
                    if raw is None:
                        raw = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                    x1, y1, x2, y2 = (np.array(r.box) * scale).astype(int)
                    pad = int(max(x2 - x1, y2 - y1) * 0.8)
                    shot = raw.copy()
                    cv2.rectangle(shot, (x1, y1), (x2, y2), (60, 60, 255), 2, cv2.LINE_AA)
                    cv2.putText(shot, f"{r.speed_kmh:.0f} km/h", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_DUPLEX, 0.6,
                                (60, 60, 255), 2, cv2.LINE_AA)
                    cv2.putText(shot, f"t={t:.1f}s", (max(0, x1 - pad) + 4, min(oh, y2 + pad) - 6),
                                cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    crop = shot[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                    if crop.size:
                        snaps[key] = (r.speed_kmh, cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        if progress and (i // stride) % 10 == 0:
            progress(min(0.97, i / max(total, 1)), f"Frame {i}/{total} · {len(done)} vehicles measured")
        i += 1
    cap.release()
    if writer:
        writer.stdin.close()
        if writer.wait() == 0:
            tmp_video.replace(out / "annotated.mp4")
    duration = i / fps
    vehicles = est.results()
    summary = summarize(vehicles, limit_kmh, duration)
    summary["processing_s"] = round(time.time() - t0, 1)
    summary["frames"] = i
    summary["fps"] = round(fps, 2)
    summary["realtime_factor"] = round(duration / max(summary["processing_s"], 1e-6), 2)

    with open(out / "vehicles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class", "direction", "first_seen_s", "last_seen_s", "speed_kmh", "max_kmh", "samples",
                    "distance_m", "over_limit"])
        for v in vehicles:
            over = bool(limit_kmh and v.speed_kmh and v.speed_kmh > limit_kmh)
            w.writerow([v.label, v.cls, v.direction, round(v.first_t, 2), round(v.last_t, 2), round(v.speed_kmh, 1),
                        round(v.max_kmh, 1), len(v.samples), round(v.distance_m, 1), over])
            if over and (v.id, v.segment) in snaps:
                (out / "violations" / f"vehicle_{v.label}_{v.speed_kmh:.0f}kmh.jpg").write_bytes(snaps[(v.id, v.segment)][1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if first_frame is not None:
        cv2.imwrite(str(out / "calibration.jpg"), cv2.resize(draw_calibration(first_frame, cal), (ow, oh)))
    from .report import render

    rep = render(out, vehicles, summary, cal)
    if progress:
        progress(1.0, "Done")
    return RunResult(vehicles, summary, out, (out / "annotated.mp4") if write_video else None, rep)
