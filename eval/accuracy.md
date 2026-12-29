# Speed-measurement accuracy (synthetic, known ground truth)

Mean absolute error over 10 runs per cell; σ = Gaussian jitter added to every box edge, like a real detector.
Camera = the Autobahn calibration in `examples/`, 25 fps, vehicle crossing the 54 m calibrated stretch.

| true km/h | σ=0px | σ=1px | σ=2px | σ=4px |
|---|---|---|---|---|
| 30 | 0.00% (max 0.0) | 0.19% (max 0.5) | 0.37% (max 0.9) | 1.93% (max 13.1) |
| 50 | 0.00% (max 0.0) | 0.22% (max 0.6) | 0.45% (max 1.1) | 1.85% (max 7.6) |
| 80 | 0.00% (max 0.0) | 0.28% (max 0.5) | 0.55% (max 0.9) | 2.24% (max 9.8) |
| 100 | 0.00% (max 0.0) | 0.24% (max 0.5) | 0.49% (max 1.0) | 1.58% (max 7.9) |
| 130 | 0.00% (max 0.0) | 0.31% (max 0.5) | 0.62% (max 1.0) | 1.50% (max 6.1) |
| 160 | 0.00% (max 0.0) | 0.31% (max 0.5) | 0.63% (max 1.1) | 1.61% (max 4.9) |
| 200 | 0.00% (max 0.0) | 0.32% (max 0.6) | 0.56% (max 1.2) | 1.42% (max 2.4) |

Worst cell mean error: **2.24%**. This isolates the tracking and speed maths; real-world error also includes calibration error (≈ the % error in the distances you enter) and detector failures.
