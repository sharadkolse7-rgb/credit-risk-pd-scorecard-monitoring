"""Render results/calibration_oot.csv as docs/assets/calibration_oot.svg.

Pure standard library on purpose: the chart must be reproducible from a
clean checkout without adding a plotting dependency for one image.
The chart shows mean predicted PD (x) against observed bad rate (y) by
equal-frequency band, with 95% Wilson interval whiskers on the observed
rate. The dashed diagonal is perfect calibration. A band whose whiskers
do not cross the diagonal is flagged in red.

This is a generated chart from committed data, not a dashboard
screenshot; the live dashboard plots the same CSV interactively.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "calibration_oot.csv"
DST = ROOT / "docs" / "assets" / "calibration_oot.svg"

W, H = 760, 520
LEFT, RIGHT, TOP, BOTTOM = 80, 30, 46, 70
PLOT_W, PLOT_H = W - LEFT - RIGHT, H - TOP - BOTTOM
INK, MUTED, GRID, ACCENT, ALERT = "#1d1d1f", "#6e6e73", "#e5e5ea", "#0071e3", "#d70015"


def main():
    with SRC.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "bad_rate_ci_low" not in rows[0]:
        raise SystemExit("calibration_oot.csv has no CI columns; run the pipeline first")
    pts = [(float(r["mean_pd"]) * 100, float(r["bad_rate"]) * 100,
            float(r["bad_rate_ci_low"]) * 100, float(r["bad_rate_ci_high"]) * 100,
            r["mean_pd_in_ci"] == "True") for r in rows]
    top = max(max(p[0], p[3]) for p in pts) * 1.08
    step = 5 if top > 15 else 2
    ticks = list(range(0, int(top) + 1, step))

    def x(v):
        return LEFT + v / top * PLOT_W

    def y(v):
        return TOP + PLOT_H - v / top * PLOT_H

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="-apple-system, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{LEFT}" y="28" font-size="17" font-weight="600" fill="{INK}">'
           'Calibration, out-of-time booked accounts (synthetic data)</text>']
    for t in ticks:
        out.append(f'<line x1="{x(t):.1f}" y1="{TOP}" x2="{x(t):.1f}" y2="{TOP + PLOT_H}" stroke="{GRID}"/>')
        out.append(f'<line x1="{LEFT}" y1="{y(t):.1f}" x2="{LEFT + PLOT_W}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{x(t):.1f}" y="{TOP + PLOT_H + 20}" font-size="12" fill="{MUTED}" text-anchor="middle">{t}%</text>')
        out.append(f'<text x="{LEFT - 10}" y="{y(t) + 4:.1f}" font-size="12" fill="{MUTED}" text-anchor="end">{t}%</text>')
    out.append(f'<line x1="{x(0):.1f}" y1="{y(0):.1f}" x2="{x(top):.1f}" y2="{y(top):.1f}" '
               f'stroke="{MUTED}" stroke-dasharray="5 4"/>')
    out.append(f'<text x="{x(top * 0.97):.1f}" y="{y(top * 0.97) + 18:.1f}" font-size="12" '
               f'fill="{MUTED}" text-anchor="end">perfect calibration</text>')
    # 8% approve cutoff: the flagged band sits just below it.
    out.append(f'<line x1="{x(8):.1f}" y1="{TOP}" x2="{x(8):.1f}" y2="{TOP + PLOT_H}" '
               f'stroke="{ALERT}" stroke-opacity="0.35" stroke-dasharray="2 4"/>')
    out.append(f'<text x="{x(8) + 5:.1f}" y="{TOP + 14}" font-size="12" fill="{ALERT}">8% approve cutoff</text>')
    for mean_pd, bad, low, high, in_ci in pts:
        colour = ACCENT if in_ci else ALERT
        out.append(f'<line x1="{x(mean_pd):.1f}" y1="{y(low):.1f}" x2="{x(mean_pd):.1f}" '
                   f'y2="{y(high):.1f}" stroke="{colour}" stroke-width="2"/>')
        for cap in (low, high):
            out.append(f'<line x1="{x(mean_pd) - 5:.1f}" y1="{y(cap):.1f}" x2="{x(mean_pd) + 5:.1f}" '
                       f'y2="{y(cap):.1f}" stroke="{colour}" stroke-width="2"/>')
        out.append(f'<circle cx="{x(mean_pd):.1f}" cy="{y(bad):.1f}" r="5" fill="{colour}"/>')
    out.append(f'<text x="{LEFT + PLOT_W / 2:.0f}" y="{H - 18}" font-size="13" fill="{INK}" '
               'text-anchor="middle">Mean predicted PD by band</text>')
    out.append(f'<text x="22" y="{TOP + PLOT_H / 2:.0f}" font-size="13" fill="{INK}" text-anchor="middle" '
               f'transform="rotate(-90 22 {TOP + PLOT_H / 2:.0f})">Observed bad rate (95% Wilson interval)</text>')
    out.append('</svg>')
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {DST} from {len(rows)} bands")


if __name__ == "__main__":
    main()
