import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from speedsense.calibration import Calibration
from speedsense.detector import Track
from speedsense.pipeline import run, summarize
from speedsense.speed import SpeedEstimator, Vehicle
from speedsense.synthetic import FakeDetector, SimVehicle

ROOT = Path(__file__).resolve().parents[1]
CAL = Calibration.load(ROOT / "examples" / "autobahn_calibration.json")


# ------------------------------------------------------------------ calibration
def test_homography_maps_the_four_points():
    w = CAL.to_world(CAL.image_points)
    assert np.allclose(w, [[0, 0], [3.75, 0], [3.75, 54], [0, 54]], atol=1e-3)


def test_dash_crosscheck_on_real_frame():
    # far ends of other lane dashes in the real clip must sit at multiples of the 18 m dash period
    ys = [CAL.to_world([p])[0][1] for p in [(1152, 466), (1262, 608), (1372, 749)]]
    assert np.allclose(ys, [-18, 18, 36], atol=0.6)


def test_roundtrip_and_scaling():
    pts = [[100, 200], [300, 210], [500, 400], [80, 390]]
    c = Calibration(pts, 3.5, 20, [1000, 500])
    back = c.to_image(c.to_world(pts))
    assert np.allclose(back, pts, atol=1e-2)
    half = c.scaled(500, 250)
    assert np.allclose(half.to_world([[150, 105]]), c.to_world([[300, 210]]), atol=1e-3)


def test_zone_and_validation(tmp_path):
    c = Calibration([[0, 0], [10, 0], [10, 10], [0, 10]], 1, 1, zone=[[0, 0], [100, 0], [100, 100]])
    assert c.contains((80, 10)) and not c.contains((10, 80))
    with pytest.raises(ValueError):
        Calibration([[0, 0], [1, 1], [2, 2], [3, 3]], 3, 3)
    with pytest.raises(ValueError):
        Calibration([[0, 0], [10, 0], [10, 10], [0, 10]], 0, 3)
    p = tmp_path / "c.json"
    CAL.save(p)
    d = json.loads(p.read_text())
    d["_comment"] = "ignored"
    p.write_text(json.dumps(d))
    assert Calibration.load(p).length_m == 54


def test_from_string():
    c = Calibration.from_string("1,2; 30,2; 30,40; 1,40", 3, 10)
    assert c.image_points[2] == [30, 40]


# ------------------------------------------------------------------ speed maths
def test_fit_speed_exact():
    t = np.linspace(0, 1, 26)
    assert SpeedEstimator.fit_speed(t, 0 * t, 25 * t) == pytest.approx(25)


@pytest.mark.parametrize("kmh", [40, 90, 140])
def test_known_speed_both_directions(kmh):
    fps = 25
    vs = [SimVehicle(1, 1.9, -10, kmh), SimVehicle(2, -12, 70, -kmh)]
    det = FakeDetector(CAL, vs, fps, noise_px=1.5, seed=3)
    est = SpeedEstimator(CAL, frame_size=(1920, 1080))
    for i in range(int(80 / (kmh / 3.6) * fps)):
        est.update(i / fps, det(None), i)
    res = {v.id: v for v in est.results()}
    assert abs(res[1].speed_kmh - kmh) / kmh < 0.03 and res[1].direction == "towards"
    assert abs(res[2].speed_kmh - kmh) / kmh < 0.03 and res[2].direction == "away"


def test_id_switch_starts_a_new_vehicle():
    est = SpeedEstimator(CAL, frame_size=(1920, 1080))
    a = CAL.to_image([[1.9, 10]])[0]
    b = CAL.to_image([[1.9, 50]])[0]
    for i in range(10):                       # parked-ish car near 10 m
        est.update(i / 25, [Track(7, "car", .9, (a[0] - 20, a[1] - 30, a[0] + 20, a[1]))])
    est.update(10 / 25, [Track(7, "car", .9, (b[0] - 20, b[1] - 30, b[0] + 20, b[1]))])  # 40 m in 0.04 s
    assert est.seg[7] == 1 and (7, 1) in est.vehicles


def test_truncated_boxes_are_not_measured():
    est = SpeedEstimator(CAL, frame_size=(1920, 1080))
    r = est.update(0.0, [Track(1, "truck", .9, (1500, 600, 1920, 900))])
    assert not r[0].inside


def test_summary_p85():
    vs = []
    for i, s in enumerate([50, 60, 70, 80, 90, 100, 110, 120, 130, 140]):
        v = Vehicle(i, "car", 0, 1, samples=[(0, s)] * 5, path=[(0, 0, 0), (1, 0, 20)])
        vs.append(v)
    s = summarize(vs, 100, 60)
    assert s["vehicles"] == 10 and s["over_limit"] == 4 and s["p85_kmh"] == pytest.approx(126.5)
    assert s["flow_per_min"] == 10


# ------------------------------------------------------------------ end to end (fake detector, real files)
@pytest.fixture(scope="module")
def blank_video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "blank.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=1920x1080:r=25:d=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


def test_pipeline_outputs(blank_video, tmp_path):
    vs = [SimVehicle(1, 1.9, -5, 100), SimVehicle(2, -1.9, 0, 150, t0=0.5), SimVehicle(3, -12, 60, -60)]
    det = FakeDetector(CAL, vs, 25, noise_px=1.0)
    r = run(blank_video, CAL, tmp_path / "out", limit_kmh=120, detector=det)
    got = {v.id: v.speed_kmh for v in r.vehicles}
    assert abs(got[1] - 100) < 3 and abs(got[2] - 150) < 4 and abs(got[3] - 60) < 2
    assert r.summary["over_limit"] == 1
    out = tmp_path / "out"
    for f in ("annotated.mp4", "vehicles.csv", "summary.json", "report.html", "calibration.jpg"):
        assert (out / f).exists(), f
    assert len(list((out / "violations").glob("vehicle_2_*kmh.jpg"))) == 1
    assert "85th percentile" in (out / "report.html").read_text()


def test_cli_calibrate(blank_video, tmp_path):
    out = tmp_path / "cal.json"
    subprocess.run(["python", "-m", "speedsense.cli", "calibrate", str(blank_video), "--points",
                    "100,500;400,500;600,1000;50,1000", "--width", "7", "--length", "30", "--out", str(out)],
                   check=True, cwd=ROOT)
    assert Calibration.load(out).length_m == 30 and out.with_suffix(".png").exists()


def test_ui_builds():
    pytest.importorskip("gradio")
    from speedsense.ui import build, preview

    assert build() is not None
    base = np.zeros((1080, 1920, 3), np.uint8)
    img = preview(base, CAL.image_points, [], 3.75, 54)
    assert img.shape == base.shape and img.any()


@pytest.mark.skipif(not Path("/home/claude/ext/sdv/highway.mp4").exists() and not __import__("os").getenv("SPEEDSENSE_REAL"),
                    reason="real clip not available")
def test_real_yolo_on_autobahn(tmp_path):
    import os

    clip = os.getenv("SPEEDSENSE_REAL", "/home/claude/ext/sdv/highway.mp4")
    model = os.getenv("SPEEDSENSE_MODEL", "/home/claude/assets/yolo11n.pt")
    r = run(clip, CAL, tmp_path, 130, model=model, max_seconds=6, write_video=False)
    sp = [v.speed_kmh for v in r.vehicles]
    assert len(sp) >= 5 and 80 < np.median(sp) < 180   # Autobahn traffic
