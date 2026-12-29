"""speedsense command line.

    speedsense calibrate road.mp4                                   # saves a frame with a pixel grid to pick points on
    speedsense calibrate road.mp4 --points "x,y;x,y;x,y;x,y" --width 3.5 --length 24 --out calib.json
    speedsense run road.mp4 --calib calib.json --limit 60           # annotated video + CSV + report
    speedsense ui                                                   # web app with click-to-calibrate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .calibration import Calibration, draw_calibration


def _frame(video: str, at: float):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read a frame from {video}")
    return f


def grid(frame, step: int = 50):
    g = frame.copy()
    h, w = g.shape[:2]
    for x in range(0, w, step):
        cv2.line(g, (x, 0), (x, h), (0, 0, 255) if x % (2 * step) == 0 else (0, 200, 255), 1)
        if x % (2 * step) == 0:
            cv2.putText(g, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for y in range(0, h, step):
        cv2.line(g, (0, y), (w, y), (0, 0, 255) if y % (2 * step) == 0 else (0, 200, 255), 1)
        if y % (2 * step) == 0:
            cv2.putText(g, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return g


def cmd_calibrate(a) -> int:
    f = _frame(a.video, a.at)
    h, w = f.shape[:2]
    if not a.points:
        out = Path(a.out or "calibration_grid.png").with_suffix(".png")
        cv2.imwrite(str(out), grid(f))
        print(f"Saved {out} ({w}x{h}). Pick 4 road points forming a real rectangle (P1→P2 = width, P2→P3 = length),\n"
              f"then run: speedsense calibrate {a.video} --points \"x1,y1;x2,y2;x3,y3;x4,y4\" --width W --length L")
        return 0
    if not (a.width and a.length):
        raise SystemExit("--width and --length (metres) are required with --points")
    cal = Calibration.from_string(a.points, a.width, a.length, [w, h])
    if a.zone:
        zone = [[float(v) for v in p.split(",")] for p in a.zone.replace(" ", "").split(";") if p]
        cal = Calibration(cal.image_points, cal.width_m, cal.length_m, cal.frame_size, zone)
    out = Path(a.out or "calibration.json")
    cal.save(out)
    prev = out.with_suffix(".png")
    cv2.imwrite(str(prev), draw_calibration(f, cal))
    print(f"Saved {out} and preview {prev}. Check that the metre grid lines up with the road.")
    return 0


def cmd_run(a) -> int:
    from .pipeline import run

    cal = Calibration.load(a.calib)

    def prog(p, msg):
        sys.stderr.write(f"\r[{'█' * int(p * 24):<24}] {int(p * 100):3d}%  {msg[:50]:<50}")
        if p >= 1:
            sys.stderr.write("\n")

    out = a.out or str(Path(a.video).with_suffix("")) + "_speedsense"
    r = run(a.video, cal, out, a.limit, model=a.model, conf=a.conf, imgsz=a.imgsz, stride=a.stride, anchor=a.anchor,
            max_seconds=a.max_seconds, write_video=not a.no_video, progress=prog)
    s = r.summary
    print(f"\nVehicles: {s['vehicles']}  mean {s['mean_kmh']} km/h  85th pct {s['p85_kmh']}  max {s['max_kmh']}"
          + (f"  over {s['limit_kmh']}: {s['over_limit']}" if s["limit_kmh"] else ""))
    print(f"Report: {r.report}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="speedsense", description="Vehicle speed estimation from traffic video (YOLO).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate", help="create a calibration (or a grid image to pick points on)")
    p.add_argument("video")
    p.add_argument("--at", type=float, default=0.0, help="second of the video to use")
    p.add_argument("--points", help='"x1,y1;x2,y2;x3,y3;x4,y4" – P1→P2 width edge, P2→P3 length edge')
    p.add_argument("--width", type=float, help="real distance P1–P2 in metres (e.g. lane width)")
    p.add_argument("--length", type=float, help="real distance P2–P3 in metres")
    p.add_argument("--zone", help='optional measuring polygon "x,y;x,y;..." (default: the rectangle)')
    p.add_argument("--out")
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("run", help="measure speeds")
    p.add_argument("video")
    p.add_argument("--calib", required=True)
    p.add_argument("--limit", type=float, help="speed limit in km/h (flags and photographs vehicles above it)")
    p.add_argument("--out")
    p.add_argument("--model", default="yolo11n.pt", help="any Ultralytics detection model (yolo11n/s/m.pt …)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame (faster, slightly less precise)")
    p.add_argument("--anchor", choices=["bottom", "center"], default="bottom",
                   help="road contact point: bottom for angled cameras, center for top-down")
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--no-video", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("ui", help="web app")
    p.add_argument("--port", type=int, default=7861)
    p.set_defaults(fn=lambda a: __import__("speedsense.ui", fromlist=["launch"]).launch(a.port) or 0)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
