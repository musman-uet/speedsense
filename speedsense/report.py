"""HTML traffic report: headline numbers, speed distribution, timeline, violations, per-vehicle table."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from .speed import Vehicle

CSS = """
:root{--bg:#0e1116;--card:#161b23;--line:#27303d;--t:#e8edf3;--m:#8e99a9;--a:#00c2ff;--r:#ff5a5a;--g:#4ade80}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
.w{max-width:1120px;margin:0 auto;padding:28px 20px 60px}h1{margin:0;font-size:28px}h1 b{color:var(--a)}
.sub{color:var(--m);margin:4px 0 22px}h2{font-size:14px;letter-spacing:1.2px;text-transform:uppercase;color:var(--a);margin:30px 0 12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}.tile b{display:block;font-size:26px}
.tile span{color:var(--m);font-size:12px;text-transform:uppercase;letter-spacing:.5px}.tile.r b{color:var(--r)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
video,img.full{width:100%;border-radius:10px;display:block}.g2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:820px){.g2{grid-template-columns:1fr}}svg{width:100%;height:auto}svg text{fill:var(--m);font-size:11px}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}.gal figure{margin:0}
.gal img{width:100%;border-radius:8px;border:2px solid var(--r)}.gal figcaption{font-size:13px;color:var(--m)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--m);font-weight:500;font-size:12px;text-transform:uppercase}tr.over td{color:var(--r)}.note{color:var(--m);font-size:13px}
"""


def hist_svg(speeds: list[float], limit: float | None, p85: float | None, w: int = 560, h: int = 220) -> str:
    if not speeds:
        return "<p class=note>No vehicles measured.</p>"
    lo = max(0, (min(speeds) // 10) * 10 - 10)
    hi = (max(speeds + [limit or 0]) // 10 + 2) * 10
    bins = np.arange(lo, hi + 10, 10)
    counts, _ = np.histogram(speeds, bins)
    pl, pr, pt, pb = 30, 10, 12, 28
    X = lambda v: pl + (w - pl - pr) * (v - lo) / (hi - lo)  # noqa: E731
    Y = lambda c: pt + (h - pt - pb) * (1 - c / max(counts.max(), 1))  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}">']
    for c, a, b in zip(counts, bins[:-1], bins[1:]):
        col = "#ff5a5a" if limit and a >= limit else "#00c2ff"
        out.append(f'<rect x="{X(a) + 1:.1f}" y="{Y(c):.1f}" width="{X(b) - X(a) - 2:.1f}" height="{h - pb - Y(c):.1f}" '
                   f'rx="3" fill="{col}" opacity=".85"><title>{a:.0f}–{b:.0f} km/h: {c}</title></rect>')
        if c:
            out.append(f'<text x="{(X(a) + X(b)) / 2:.1f}" y="{Y(c) - 3:.1f}" text-anchor="middle">{c}</text>')
    for v in bins[::2]:
        out.append(f'<text x="{X(v):.1f}" y="{h - 8}" text-anchor="middle">{v:.0f}</text>')
    for val, label, col in ((limit, "limit", "#ff5a5a"), (p85, "85th %", "#facc15")):
        if val:
            out.append(f'<line x1="{X(val):.1f}" x2="{X(val):.1f}" y1="{pt}" y2="{h - pb}" stroke="{col}" stroke-width="2" '
                       f'stroke-dasharray="5 4"/><text x="{X(val) + 4:.1f}" y="{pt + 10}" style="fill:{col}">{label} '
                       f'{val:.0f}</text>')
    out.append(f'<text x="{w - pr}" y="{h - 8}" text-anchor="end">km/h</text></svg>')
    return "".join(out)


def timeline_svg(vehicles: list[Vehicle], limit: float | None, duration: float, w: int = 560, h: int = 220) -> str:
    sp = [v.speed_kmh for v in vehicles]
    if not sp:
        return ""
    hi = (max(sp + [limit or 0]) // 20 + 1) * 20
    pl, pr, pt, pb = 34, 10, 12, 28
    X = lambda t: pl + (w - pl - pr) * t / max(duration, 1e-6)  # noqa: E731
    Y = lambda s: pt + (h - pt - pb) * (1 - s / hi)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}">']
    for s in range(0, int(hi) + 1, 40):
        out.append(f'<line x1="{pl}" x2="{w - pr}" y1="{Y(s):.1f}" y2="{Y(s):.1f}" stroke="#fff" stroke-opacity=".07"/>'
                   f'<text x="{pl - 5}" y="{Y(s) + 4:.1f}" text-anchor="end">{s}</text>')
    if limit:
        out.append(f'<line x1="{pl}" x2="{w - pr}" y1="{Y(limit):.1f}" y2="{Y(limit):.1f}" stroke="#ff5a5a" '
                   f'stroke-dasharray="5 4"/>')
    for v in vehicles:
        col = "#ff5a5a" if limit and v.speed_kmh > limit else ("#4ade80" if v.direction == "towards" else "#00c2ff")
        out.append(f'<circle cx="{X((v.first_t + v.last_t) / 2):.1f}" cy="{Y(v.speed_kmh):.1f}" r="5" fill="{col}" '
                   f'opacity=".85"><title>#{v.label} {v.cls} {v.speed_kmh:.0f} km/h ({v.direction})</title></circle>')
    out.append(f'<text x="{w - pr}" y="{h - 8}" text-anchor="end">time (s) → {duration:.0f}</text></svg>')
    return "".join(out)


def render(out_dir: Path, vehicles: list[Vehicle], summary: dict, cal) -> Path:
    e = html.escape
    s = summary
    lim = s.get("limit_kmh")
    tiles = [("Vehicles measured", s["vehicles"], ""), ("Average speed", f'{s["mean_kmh"]} km/h' if s["mean_kmh"] else "—", ""),
             ("85th percentile", f'{s["p85_kmh"]} km/h' if s["p85_kmh"] else "—", ""),
             ("Fastest", f'{s["max_kmh"]} km/h' if s["max_kmh"] else "—", ""),
             ("Flow", f'{s["flow_per_min"]} veh/min', "")]
    if lim:
        tiles.append(("Over the limit", f'{s["over_limit"]} ({s["over_limit_pct"]}%)', "r" if s["over_limit"] else ""))
    tiles_h = "".join(f"<div class='tile {c}'><b>{e(str(v))}</b><span>{e(k)}</span></div>" for k, v, c in tiles)
    shots = sorted((out_dir / "violations").glob("*.jpg"))
    gal = "".join(f"<figure><img src='violations/{p.name}' loading=lazy><figcaption>{e(p.stem.replace('_', ' '))}"
                  f"</figcaption></figure>" for p in shots)
    rows = "".join(
        f"<tr class='{'over' if lim and v.speed_kmh > lim else ''}'><td>#{v.label}</td><td>{e(v.cls)}</td><td>{v.direction}</td>"
        f"<td>{v.first_t:.1f}–{v.last_t:.1f}s</td><td><b>{v.speed_kmh:.0f}</b></td><td>{v.max_kmh:.0f}</td>"
        f"<td>{v.distance_m:.0f} m</td></tr>" for v in vehicles)
    vid = "<video controls preload=metadata src='annotated.mp4'></video>" if (out_dir / "annotated.mp4").exists() else ""
    doc = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>SpeedSense report</title><style>{CSS}</style></head><body><div class=w>
<h1>🚦 Speed<b>Sense</b> traffic report</h1>
<div class=sub>{s['duration_s']} s of video · {s['frames']} frames · processed in {s['processing_s']} s
({s['realtime_factor']}× real time){' · limit ' + str(lim) + ' km/h' if lim else ''}</div>
<div class=tiles>{tiles_h}</div>
<h2>Annotated video</h2><div class=card>{vid}</div>
<div class=g2><div><h2>Speed distribution</h2><div class=card>{hist_svg([v.speed_kmh for v in vehicles], lim, s['p85_kmh'])}</div></div>
<div><h2>Speeds over time</h2><div class=card>{timeline_svg(vehicles, lim, s['duration_s'])}
<p class=note>green = towards camera · blue = away · red = over the limit</p></div></div></div>
{'<h2>Over the limit</h2><div class="card gal">' + gal + '</div>' if gal else ''}
<h2>Calibration</h2><div class=card><img class=full src='calibration.jpg' alt='calibration'>
<p class=note>Orange rectangle = {cal.width_m} m × {cal.length_m} m on the road used to convert pixels to metres;
green = measuring zone. Speeds are only measured inside the zone.</p></div>
<h2>Every vehicle</h2><div class=card><table><tr><th>ID</th><th>Class</th><th>Direction</th><th>Seen</th><th>Speed km/h</th>
<th>Max</th><th>Tracked</th></tr>{rows}</table></div>
<p class=note style="margin-top:30px">Speed = median of a 1 s least-squares fit of the vehicle's road position (homography from the
calibration). Accuracy depends on the calibration: an error of X % in the measured length gives about X % error in speed.
Not a certified enforcement device.</p></div></body></html>"""
    p = out_dir / "report.html"
    p.write_text(doc, encoding="utf-8")
    return p
