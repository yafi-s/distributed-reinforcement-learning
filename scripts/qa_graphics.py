"""Vector diagrams drawn from the numerical QA evidence, reused in print and on GitHub."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from hedge.qa import archive, report
from hedge.wire import check, read

from .protocol import GRID, INK, MUTED, RUST, TEAL, WASH
from .results import DATA, IMAGES, PAPER

WIDTH = 516
MONO = "QAMono"
BOLD = "QASansBold"
FONT = "QASans"
SERIF = "QAReading"
BLUE = "#30699B"


def fonts():
    root = Path(get_data_path()) / "fonts/ttf"
    for name, font in [
        (MONO, "DejaVuSansMono"),
        (BOLD, "DejaVuSans-Bold"),
        (FONT, "DejaVuSans"),
        (SERIF, "DejaVuSerif"),
        ("QAReadingBold", "DejaVuSerif-Bold"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(root / (font + ".ttf"))))
    pdfmetrics.registerFontFamily(SERIF, normal=SERIF, bold="QAReadingBold")
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD)


class Pen:
    """Coordinates are points relative to the upper left corner."""

    def __init__(self, canvas, x=0, y=0):
        self.c, self.x, self.y = canvas, x, y

    def at(self, x=0, y=0):
        return Pen(self.c, self.x + x, self.y - y)

    def text(self, x, y, t, size=9, color=INK, font=FONT, align="left", width=None):
        if width is not None:
            check(pdfmetrics.stringWidth(t, font, size) <= width + 0.05, "Label too wide: " + t)
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        {
            "left": self.c.drawString,
            "right": self.c.drawRightString,
            "center": self.c.drawCentredString,
        }[align](self.x + x, self.y - y, t)

    def line(self, x, y, x2, y2, color=GRID, w=0.6, dash=False):
        self.c.saveState()
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        if dash:
            self.c.setDash(2, 2)
        self.c.line(self.x + x, self.y - y, self.x + x2, self.y - y2)
        self.c.restoreState()

    def rect(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(self.x + x, self.y - y - height, width, height, stroke=0, fill=1)

    def dot(self, x, y, r, color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(self.x + x, self.y - y, r, fill=1, stroke=0)


def selected():
    root = DATA / "qa/check/train"
    u, r = [archive.arrays(root / f"671-{arm}.npz") for arm in ("uniform", "race")]
    row = (0, 1)
    x = u["lengths"][row]
    y = u["flags"][row] & 1
    check(
        x.tolist() == [5, 10, 5, 10, 3, 10, 6, 2] and y.tolist() == [0, 1, 0, 1, 0, 1, 0, 0],
        "QA case changed",
    )
    _, joint = report.replay_pools({k: u[k][row] for k in ("flags", "lengths")})
    check(abs(joint[0] - 65 / 70) < 1e-9, "Case frequency changed")

    def result(rec):
        mask = np.unpackbits(np.array([rec["observed"][row]]), bitorder="little").astype(bool)
        hits = int(y[mask].sum())
        return dict(
            hits=f"{hits} of 4",
            barrier=int(rec["barrier"][row]),
            work=int(rec["work"][row]),
            active=bool(rec["coefficients"][row].any()),
            mask=mask,
        )

    return x, y, result(u), result(r)


def case(p):
    """516 x 208 points. All counts are from the frozen rehearsal."""
    length, reward, u, r = selected()
    p.text(1, 13, "What affects biodiversity?", 11.3, INK, BOLD)
    p.text(321, 13, "What the learner sees", 11.3, INK, BOLD)
    p.line(306, 2, 306, 204)
    p.text(10, 34, "ID", 8, MUTED, BOLD, "center")
    p.text(27, 34, "Answer", 8, MUTED, BOLD)
    origin, stride = 118, 17.1
    p.text(origin + 2.5 * stride, 34, "Paid by Race", 8, RUST, BOLD, "center")
    p.text(origin + 7.5 * stride, 34, "Canceled", 8, MUTED, BOLD, "center")
    p.line(1, 40, 292, 40, INK, 0.8)
    p.line(origin + 5 * stride, 42, origin + 5 * stride, 175, RUST, 0.9, True)
    for row, k in enumerate(np.argsort(length, kind="stable")):
        yy = 52 + 16.4 * row
        ok = bool(reward[k])
        tone = TEAL if ok else INK
        label = "Climate + area" if ok else "Partial match" if k == 6 else "Climate only"
        chosen = bool(u["mask"][k])
        if chosen:
            p.rect(3.4, yy - 6.5, 13.2, 13, INK)
        p.text(10, yy + 3, str(k + 1), 8.7, "#ffffff" if chosen else MUTED, MONO, "center")
        p.text(27, yy + 3, label, 8.7, tone, BOLD if ok else FONT)
        for t in range(length[k]):
            color = RUST if r["mask"][k] else "#778F9E" if t < 5 else "#CBE8E2" if ok else GRID
            p.rect(origin + t * stride + 1.2, yy - 4.9, stride - 2.4, 9.8, color)
        if ok:
            p.dot(origin + (length[k] - 0.5) * stride, yy, 2.4, TEAL)
    p.line(1, 178, 292, 178)
    for i in range(10):
        p.text(origin + (i + 0.5) * stride, 189, str(i + 1), 7.3, MUTED, MONO, "center")
    p.text(1, 189, "Token position", 8, MUTED)
    p.text(1, 204, "Boxed IDs were preselected. Each square is one token.", 8.1, MUTED)
    for x, t, c in [(424, "Preselect", INK), (492, "Race", RUST)]:
        p.text(x, 34, t, 8.7, c, BOLD, "center")
    p.line(321, 40, 515, 40, INK, 0.8)
    for j, (label, key) in enumerate(
        (
            ("Correct", "hits"),
            ("Last finish", "barrier"),
            ("Tokens spent", "work"),
            ("Score weights", "active"),
        )
    ):
        y = 56 + j * 22
        p.text(321, y, label, 8.6, INK, FONT)
        for x, a in ((424, u), (492, r)):
            text = ("Nonzero" if a[key] else "Zero") if key == "active" else str(a[key])
            p.text(
                x,
                y,
                text,
                8.7,
                TEAL if j == 3 and a[key] else RUST if j == 3 else INK,
                BOLD if j == 3 else MONO,
                "center",
            )
        p.line(321, y + 6, 515, y + 6)
    waste = r["work"] - int(length[r["mask"]].sum())
    p.rect(321, 140, 194, 64, WASH)
    p.text(331, 155, f"{waste} tokens on discarded answers", 8.5, INK, BOLD, width=176)
    p.text(331, 170, "Race stops after five ticks. It pays for", 8.3, MUTED, width=175)
    p.text(331, 182, "five tokens on each of four unfinished", 8.3, MUTED, width=175)
    p.text(331, 194, "answers in addition to the winners.", 8.3, MUTED, width=175)


def signed(value, places=2):
    if abs(value) < 0.5 * 10 ** (-places):
        return f"{0:.{places}f}"
    return f"{value:+.{places}f}".replace("-", "−")


def interval_text(row):
    return f"{signed(row['mean'])}  [{signed(row['low'])}, {signed(row['high'])}]"


def _spread(xs):
    """Greedy, deterministic vertical placement. Preserve every x coordinate."""
    positions = []
    for x in sorted(xs):
        crowded = [y for x0, y in positions if x - x0 < 3.5]
        slots = (0.0, -3.2, 3.2, -6.4, 6.4)
        y = min(slots, key=lambda s: crowded.count(s))
        positions.append((x, y))
    return positions


def effects(p, rows, labels=None):
    """516 x 276 points. A shared horizontal scale for both stopping rules."""
    names = {"uniform": "Preselect", "race": "Race", "audit": "Audit"}
    check(
        len(rows) == 6 and all(len(x["differences"]) == 20 for x in rows), "Need 6 x 20 contrasts"
    )
    data = [
        abs(q)
        for row in rows
        for q in (*row["differences"], row["paired"]["low"], row["paired"]["high"])
    ]
    peak = max(max(data), 0.01)
    unit = 10 ** np.floor(np.log10(peak / 2))
    step = next(s * unit for s in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 2 * s * unit >= peak)
    start, end = 121, 367

    def project(x):
        return (start + end) / 2 + (end - start) * x / (4 * step)

    p.text(0, 11, "Sampled exact match", 9.1, INK, BOLD)
    p.text((start + end) / 2, 11, "Difference in percentage points", 8.6, MUTED, BOLD, "center")
    p.text(515, 11, "Mean and 95% interval", 8.6, MUTED, BOLD, "right")
    p.line(0, 19, 516, 19, INK, 0.75)
    for offset, label, budget in ((0, "192 UPDATES", "steps"), (116, "23,700 TOKENS", "work")):
        p.text(0, 34 + offset, label, 8.2, TEAL, BOLD)
        subset = [row for row in rows if row["budget"] == budget]
        check(len(subset) == 3, "Wrong contrast family")
        for i, row in enumerate(subset):
            y = 54 + offset + 31 * i
            if i == 1:
                p.rect(0, y - 15, 516, 30, WASH)
            for t in (-2, -1, 0, 1, 2):
                pos = project(t * step)
                p.line(
                    pos, y - 15.5, pos, y + 15.5, MUTED if t == 0 else GRID, 0.7 if t == 0 else 0.48
                )
            color = (RUST, TEAL, BLUE)[i]
            label = (
                labels[row["contrast"]]
                if labels
                else names[row["arm"]] + " − " + names[row["reference"]]
            )
            p.text(1, y + 3, label, 9, INK, FONT, width=116)
            for x, dy in _spread([project(v) for v in row["differences"]]):
                p.dot(x, y - 4 + dy, 1.35, color)
            f = row["paired"]
            a, m, b = map(project, (f["low"], f["mean"], f["high"]))
            p.line(a, y + 6.5, b, y + 6.5, INK, 1.8)
            for side in (a, b):
                p.line(side, y + 3.7, side, y + 9.3, INK, 1.05)
            p.dot(m, y + 6.5, 3.3, INK)
            p.dot(m, y + 6.5, 1.45, "#ffffff")
            p.text(515, y + 3, interval_text(f), 9.3, INK, MONO, "right", width=140)
        if not offset:
            p.line(0, 134, 516, 134, GRID)
    p.line(0, 248, 516, 248, INK, 0.75)
    for t in (-2, -1, 0, 1, 2):
        value = f"{abs(t * step):g}"
        label = ("−" if t < 0 else "+" if t > 0 else "") + value
        p.text(project(t * step), 260, label, 8.0, MUTED, MONO, "center")
    p.text(
        0,
        274,
        "Figure 2. One dot per paired seed. Intervals adjust for all six comparisons. Center line at zero.",
        8.3,
        MUTED,
        width=515,
    )


def curves(p, runs):
    """Descriptive block means. Always use all eight potential draws per question."""
    names = (("uniform", "Preselect", INK), ("race", "Race", RUST), ("audit", "Audit", TEAL))
    for j, (metric, title) in enumerate(
        (("mean_em", "Unscreened exact match (%)"), ("length", "Tokens per answer"))
    ):
        z = p.at(j * 266, 0)
        z.text(0, 11, title, 9.6, INK, BOLD)
        x0, width, top, height = 37, 203, 24, 94
        series = np.array([[r[metric] for r in runs[arm]] for arm, _, _ in names])
        minimum, maximum = float(series.min()), float(series.max())
        step = max(maximum - minimum, 0.01) / 4
        exponent = 10 ** np.floor(np.log10(step))
        tick = next(
            t * exponent for t in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if t * exponent >= step
        )
        bottom, high = (np.floor(minimum / tick) * tick, np.ceil(maximum / tick) * tick)
        if bottom == high:
            high = bottom + tick

        def coord(value, bottom=bottom, high=high, top=top, height=height):
            return top + height * (high - value) / (high - bottom)

        for n in range(int(round((high - bottom) / tick)) + 1):
            v = bottom + n * tick
            y = coord(v)
            z.line(x0, y, x0 + width, y, GRID)
            z.text(x0 - 5, y + 2.7, f"{v:g}", 7.7, MUTED, MONO, "right", width=30)
        xx = np.linspace(x0, x0 + width, series.shape[1])
        for (arm, _name, color), values in zip(names, series, strict=True):
            yy = coord(values)
            for i in range(1, len(xx)):
                z.line(xx[i - 1], yy[i - 1], xx[i], yy[i], color, 1.3, arm == "audit")
            for x, y in zip(xx, yy, strict=True):
                if arm == "race":
                    z.rect(x - 1.8, y - 1.8, 3.6, 3.6, color)
                else:
                    z.dot(x, y, 2.1, color)
                    if arm == "audit":
                        z.dot(x, y, 1.0, "#ffffff")
        for i in (0, 3, 5, 8, 11):
            z.text(xx[i], 131, str(runs["uniform"][i]["end"]), 7.8, MUTED, MONO, "center")
    p.text(0, 153, "Update at end of each 16-step block", 8.4, MUTED)
    for i, (arm, name, color) in enumerate(names):
        x = 291 + i * 82
        p.line(x, 150, x + 15, 150, color, 1.5, arm == "audit")
        p.text(x + 20, 153, name, 8.2, color, BOLD)


def export(name, height, draw):
    fonts()
    pdf = PAPER / "figures" / f"{name}.pdf"
    c = Canvas(str(pdf), pagesize=(WIDTH + 8, height + 8), invariant=True)
    c.setTitle("Hedged Rollouts | QA evidence")
    c.setAuthor("Hedged Rollouts contributors")
    draw(Pen(c, 4, height + 4))
    c.showPage()
    c.save()
    subprocess.run(
        ["pdftoppm", "-r", "226", "-png", "-singlefile", str(pdf), str(IMAGES / name)], check=True
    )


if __name__ == "__main__":
    export("qa-case", 208, case)
    summary = read(DATA / "qa/summary.json")
    export("qa-primary", 276, lambda p: effects(p, summary["primary"]))
    export("qa-training", 157, lambda p: curves(p, summary["training"]["curves"]))
