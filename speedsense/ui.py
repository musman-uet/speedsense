"""Web app: upload a video, click 4 points on the road, type the real distances, get speeds."""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import tempfile  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .calibration import Calibration, draw_calibration  # noqa: E402

HELP = """**How to calibrate (30 seconds):** click **4 points on the road** that form a rectangle in real life, going round it:
P1 → P2 across the road (e.g. one lane width), P2 → P3 along the road (a distance you know: lane dashes, poles, a measured
stretch). Type those two distances. Optional: switch to *Measuring zone* and click a polygon around every lane you want measured."""


def first_frame(video):
    if not video:
        return None, None
    cap = cv2.VideoCapture(video)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None, None
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    return rgb, rgb


def preview(base, pts, zone, width, length):
    if base is None:
        return None
    img = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    if len(pts) == 4 and width and length:
        try:
            cal = Calibration(pts, float(width), float(length), [img.shape[1], img.shape[0]], zone if len(zone) >= 3 else None)
            img = draw_calibration(img, cal)
        except ValueError:
            pass
    else:
        for i, (x, y) in enumerate(pts):
            cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(img, f"P{i + 1}", (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 200, 255), 2)
    if zone:
        cv2.polylines(img, [np.array(zone, np.int32)], len(zone) >= 3, (0, 255, 120), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def analyse(video, pts, zone, width, length, limit, anchor, model, stride, progress=None):
    import gradio as gr

    from .pipeline import run

    if not video:
        raise gr.Error("Upload a video first.")
    if len(pts) != 4 or not width or not length:
        raise gr.Error("Click 4 calibration points and enter both distances.")
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cal = Calibration(pts, float(width), float(length), [W, H], zone if len(zone) >= 3 else None)
    out = tempfile.mkdtemp(prefix="speedsense_")
    cal.save(f"{out}/calibration.json")
    prog = progress or (lambda *a, **k: None)
    r = run(video, cal, out, float(limit) if limit else None, model=model, anchor=anchor, stride=int(stride),
            progress=lambda p, m: prog(p, desc=m))
    s = r.summary
    md = (f"### {s['vehicles']} vehicles measured\n| | |\n|---|---|\n| Average | **{s['mean_kmh']} km/h** |\n"
          f"| 85th percentile | **{s['p85_kmh']} km/h** |\n| Fastest | **{s['max_kmh']} km/h** |\n"
          f"| Flow | {s['flow_per_min']} vehicles/min |\n" +
          (f"| Over {s['limit_kmh']:.0f} km/h | **{s['over_limit']}** ({s['over_limit_pct']}%) |\n" if s["limit_kmh"] else "") +
          f"| Processing | {s['processing_s']} s ({s['realtime_factor']}× real time) |")
    shots = sorted(str(p) for p in (r.out_dir / "violations").glob("*.jpg"))
    return (str(r.video) if r.video else None, md, shots, str(r.out_dir / "vehicles.csv"), str(r.report),
            f"{out}/calibration.json")


def build():
    import gradio as gr

    with gr.Blocks(title="SpeedSense") as demo:
        gr.Markdown("# 🚦 SpeedSense: vehicle speed estimation (YOLO + ByteTrack)\n" + HELP)
        base = gr.State(None)
        pts = gr.State([])
        zone = gr.State([])
        with gr.Row():
            with gr.Column(scale=3):
                video = gr.Video(label="Traffic video", sources=["upload"])
                img = gr.Image(label="Click on the road", interactive=False)
                mode = gr.Radio(["Calibration rectangle (4 points)", "Measuring zone (optional polygon)"],
                                value="Calibration rectangle (4 points)", label="Clicks add points to")
                with gr.Row():
                    undo = gr.Button("Undo last point")
                    clear = gr.Button("Clear all")
            with gr.Column(scale=2):
                width = gr.Number(label="P1 → P2 distance (m), e.g. lane width 3.5", value=3.5)
                length = gr.Number(label="P2 → P3 distance (m)", value=None)
                limit = gr.Number(label="Speed limit (km/h, optional)", value=None)
                anchor = gr.Radio(["bottom", "center"], value="bottom", label="Road contact point",
                                  info="bottom = angled camera, center = straight-down camera")
                with gr.Accordion("Advanced", open=False):
                    model = gr.Dropdown(["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"], value="yolo11n.pt", label="YOLO model",
                                        info="n = fastest, m = most accurate (needs a better CPU/GPU)")
                    stride = gr.Slider(1, 4, value=1, step=1, label="Process every Nth frame")
                go = gr.Button("Measure speeds", variant="primary")
                stats = gr.Markdown()
        with gr.Row():
            out_video = gr.Video(label="Annotated video")
            gallery = gr.Gallery(label="Over the limit", columns=3, height=360)
        with gr.Row():
            csv_f = gr.File(label="vehicles.csv")
            rep_f = gr.File(label="report.html")
            cal_f = gr.File(label="calibration.json (reuse with the CLI)")

        def on_video(v):
            frame, b = first_frame(v)
            return frame, b, [], []

        video.change(on_video, video, [img, base, pts, zone])

        def on_click(b, p, z, m, w, l, evt: gr.SelectData):
            x, y = evt.index
            if m.startswith("Calibration"):
                p = (p + [[float(x), float(y)]])[-4:]
            else:
                z = z + [[float(x), float(y)]]
            return preview(b, p, z, w, l), p, z

        img.select(on_click, [base, pts, zone, mode, width, length], [img, pts, zone])

        def on_undo(b, p, z, m, w, l):
            if m.startswith("Calibration"):
                p = p[:-1]
            else:
                z = z[:-1]
            return preview(b, p, z, w, l), p, z

        undo.click(on_undo, [base, pts, zone, mode, width, length], [img, pts, zone])
        clear.click(lambda b: (b, [], []), base, [img, pts, zone])
        for comp in (width, length):
            comp.change(preview, [base, pts, zone, width, length], img)

        def _go(v, p, z, w, l, lim, a, mdl, st, progress=gr.Progress()):
            return analyse(v, p, z, w, l, lim, a, mdl, st, progress)

        go.click(_go, [video, pts, zone, width, length, limit, anchor, model, stride],
                 [out_video, stats, gallery, csv_f, rep_f, cal_f])
    return demo


def launch(port: int = 7861) -> None:
    build().queue().launch(server_name="127.0.0.1", server_port=port, show_error=True,
                           inbrowser=os.getenv("SPEEDSENSE_NO_BROWSER") is None)
