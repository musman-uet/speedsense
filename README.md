# 🚦 SpeedSense

**Vehicle speed estimation from an ordinary traffic video: YOLO11 detection, ByteTrack tracking and a
4-point road calibration. No radar, no special camera.**

<img src="docs/img/annotated_frame.jpg" alt="Annotated Autobahn frame with live speeds" width="900">

Give it a video from a bridge, pole or window and click four points on the road. You get:

* an **annotated video** with live km/h on every vehicle, colour-coded against the limit, plus a bird's-eye mini-map;
* **`vehicles.csv`**: one row per vehicle (class, direction, speed, max, distance tracked);
* **snapshots of every vehicle over the limit**;
* an **HTML traffic report** with average, **85th-percentile speed** (the number traffic engineers use to set limits),
  flow (vehicles/min), speed distribution and a speeds-over-time chart.

<img src="docs/img/report.png" alt="Traffic report" width="700">

## How it works

```
frame ─► YOLO11 (COCO: car, motorcycle, bus, truck) ─► ByteTrack IDs
              │
              ▼
   road-contact point of each box (bottom-centre, or centre for top-down cameras)
              │   homography from 4 clicked points + 2 real distances
              ▼
   position in METRES on the road  ─►  least-squares line fit over the last 1 s  ─►  km/h
                                                                                   │
           guards: ignore boxes cut by the frame edge · split tracks on impossible jumps (ID switches)
           · only measure inside the zone · report the median of each vehicle's readings
```

Why fit a line instead of "distance between two frames ÷ 1/25 s"? A detector's box edge wobbles by 1–3 px per
frame, and at 25 fps that turns into ±20 km/h of noise. A 1-second least-squares fit averages it away.

## Accuracy

**1. The speed maths, with known ground truth** (`python eval/accuracy.py`). Vehicles are driven at exact speeds
through the real camera geometry, and Gaussian jitter is added to every box edge like a real detector:

| true speed | σ = 1 px | σ = 2 px | σ = 4 px |
|---|---|---|---|
| 30 km/h | 0.19 % | 0.37 % | 1.9 % |
| 100 km/h | 0.24 % | 0.49 % | 1.6 % |
| 200 km/h | 0.32 % | 0.56 % | 1.4 % |

**2. The calibration, checked on the real video.** The demo clip is a German Autobahn, where lane dashes repeat
every 18 m (6 m line + 12 m gap). The calibration was made from one dash line; other, independent dashes then land
at 17.7 m and 35.7 m (expected 18 and 36, within 2 %) on that carriageway. On the opposite carriageway, which
was not used for calibrating, the period comes out at 18.6–18.9 m (≈ 4 % high).

**3. Plausibility on real traffic** (42 s, 1080p, YOLO11n on a 2-core CPU): 57 vehicles measured. Speeds are
consistent along each vehicle's 60–70 m path and, in a per-lane check of the first 12 s, follow lane discipline: middle lanes ~105–125 km/h,
fast lanes ~135–190 km/h, which is realistic for a section without a general speed limit.

**What decides real-world accuracy:**
* **Your calibration distances.** If the length you type is 5 % off, every speed is about 5 % off. Use painted
  markings with a known standard length, or measure on site.
* **A flat road.** The homography assumes one plane. Calibrate on the carriageway you care about (see point 2 above).
* **Detection.** COCO-trained YOLO works well for angled street and highway cameras. Steep top-down, very low-res
  or night footage may need a bigger model (`--model yolo11s.pt`/`yolo11m.pt`) or a fine-tuned one.

SpeedSense is a traffic-analysis tool, **not a certified speed-enforcement device**.

## Install

```bash
git clone https://github.com/<you>/speedsense && cd speedsense
pip install -e ".[ui]"        # pulls ultralytics + PyTorch; the YOLO weights download on first run
```
FFmpeg must be on PATH (or `pip install imageio-ffmpeg`).

## Use

### Web app: click to calibrate
```bash
speedsense ui
```
Upload a video, click P1 → P2 across the road (e.g. one lane, 3.5 m) and P2 → P3 along it (a length you know),
type the two distances and an optional speed limit, then press **Measure speeds**. Optionally click a polygon
around all the lanes you want measured: the homography covers the whole road plane, so one calibrated lane can
measure every lane.

### Command line
```bash
speedsense calibrate road.mp4                         # writes calibration_grid.png with pixel coordinates
speedsense calibrate road.mp4 --points "812,420;1010,425;1290,880;640,870" --width 3.5 --length 30 \
                              --zone "500,380;1400,380;1900,1000;0,1000" --out calib.json   # + calib.png preview
speedsense run road.mp4 --calib calib.json --limit 60
```
Options: `--model yolo11s.pt` (more accurate), `--stride 2` (2× faster), `--anchor center` (top-down cameras),
`--max-seconds 30`, `--no-video`.

### Try the demo calibration
`examples/autobahn_calibration.json` is the calibration for the public clip `highway.mp4` from
[AarohiSingla/Speed-detection-of-vehicles](https://github.com/AarohiSingla/Speed-detection-of-vehicles). Its
`_notes` field explains how the points were derived.

```bash
speedsense run highway.mp4 --calib examples/autobahn_calibration.json --limit 130
```

## Performance

YOLO11n on a 2-vCPU cloud machine runs at ~0.25× real time on 1080p (≈ 6 fps), including tracking, drawing and
H.264 encoding. On a laptop GPU it runs faster than real time. Use `--stride 2` or `--model yolo11n.pt` with
`--imgsz 480` for speed.

## Tests

```bash
pytest -q                 # 16 tests: calibration, speed maths (known speeds), ID-switch guard, edge cut-off,
                          # p85 summary, full pipeline with a simulated detector, CLI, web app
python eval/accuracy.py   # accuracy table above
```

## Project layout

```
speedsense/
  calibration.py  4-point homography, zone, preview drawing      detector.py  YOLO11 + ByteTrack wrapper
  speed.py        metres + 1 s least-squares speed, guards        pipeline.py  video → outputs
  annotate.py     boxes, trails, panel, bird's-eye map            report.py    HTML report (p85, charts)
  synthetic.py    known-speed simulator for tests                 cli.py · ui.py
examples/autobahn_calibration.json · eval/accuracy.py · tests/
```

## License

AGPL-3.0, because SpeedSense builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
If you use it in a closed-source product or service, you need an Ultralytics Enterprise license, or you can swap in
a differently licensed detector through the `detector=` hook in `pipeline.run`.
