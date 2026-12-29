"""How accurate is the speed maths? Known speeds → projected boxes with detector-like jitter → SpeedSense.

    python eval/accuracy.py            # writes eval/accuracy.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speedsense.calibration import Calibration  # noqa: E402
from speedsense.speed import SpeedEstimator  # noqa: E402
from speedsense.synthetic import FakeDetector, SimVehicle  # noqa: E402

CAL = Calibration.load(Path(__file__).resolve().parents[1] / "examples" / "autobahn_calibration.json")
FPS = 25.0


def trial(kmh: float, noise: float, seed: int, lane_x: float = 1.9) -> float | None:
    # drive through the whole 54 m calibrated stretch (plus run-in), towards the camera
    v = SimVehicle(1, lane_x, -10.0, kmh)
    det = FakeDetector(CAL, [v], FPS, noise, seed)
    est = SpeedEstimator(CAL, frame_size=(1920, 1080))
    dur = (54 + 20) / (kmh / 3.6)
    for i in range(int(dur * FPS)):
        est.update(i / FPS, det(None), i)
    res = est.results()
    return res[0].speed_kmh if res else None


def main() -> None:
    speeds = [30, 50, 80, 100, 130, 160, 200]
    noises = [0.0, 1.0, 2.0, 4.0]
    rows = ["| true km/h | " + " | ".join(f"σ={n:g}px" for n in noises) + " |", "|---|" + "---|" * len(noises)]
    worst = 0.0
    for s in speeds:
        cells = []
        for n in noises:
            errs = []
            for seed in range(10):
                m = trial(s, n, seed)
                errs.append(abs(m - s) / s * 100 if m else 100)
            worst = max(worst, float(np.mean(errs)))
            cells.append(f"{np.mean(errs):.2f}% (max {np.max(errs):.1f})")
        rows.append(f"| {s} | " + " | ".join(cells) + " |")
    md = ("# Speed-measurement accuracy (synthetic, known ground truth)\n\nMean absolute error over 10 runs per cell; "
          "σ = Gaussian jitter added to every box edge, like a real detector.\nCamera = the Autobahn calibration in "
          "`examples/`, 25 fps, vehicle crossing the 54 m calibrated stretch.\n\n" + "\n".join(rows) +
          f"\n\nWorst cell mean error: **{worst:.2f}%**. This isolates the tracking and speed maths; real-world error "
          "also includes calibration error (≈ the % error in the distances you enter) and detector failures.\n")
    out = Path(__file__).with_name("accuracy.md")
    out.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
