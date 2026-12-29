"""Draw a recorded eight-response group and its actual learner weights."""

from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from hedge.estimator import Rule, Selection, decide
from hedge.wire import check

from .pools import pools
from .protocol import GRID, INK, MUTED, RUST, TEAL, WASH


def example():
    x = pools()["grid"][2]
    entry = Selection(
        np.isin(np.arange(8), x["early"])[None],
        np.isin(np.arange(8), x["plan"])[None],
        np.array([x["coin"]]),
    )
    rules = {
        k: decide(np.asarray([x["rewards"]]), np.asarray([x["lengths"]]), entry, Rule(k))
        for k in ("race", "uniform", "audit", "census")
    }
    check(
        x["row"] == 2050 and x["coin"] and not rules["race"].weights.any(),
        "Example changed",
    )
    return x, rules


def draw(path: Path):
    x, rules = example()
    font = Path(get_data_path()) / "fonts/ttf"
    for name, suffix in [("body", ""), ("strong", "-Bold"), ("number", "Mono")]:
        pdfmetrics.registerFont(TTFont(name, str(font / f"DejaVuSans{suffix}.ttf")))
    c = Canvas(str(path), pagesize=(784, 342), invariant=True)
    c.setTitle("Eight observed routes and the gradient weights for four learning rules")
    c.setAuthor("Hedged Rollouts contributors")
    white = "#ffffff"

    def label(x, y, text, size=13, color=INK, style="body", align="left"):
        c.setFont(style, size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](
            x, y, text
        )

    def line(a, b, u, v, color, width=1):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(a, b, u, v)

    def rect(a, b, w, h, color, rounding=0):
        c.setFillColor(HexColor(color))
        c.roundRect(a, b, w, h, rounding, stroke=0, fill=1)

    def circle(a, b, r, color):
        c.setFillColor(HexColor(color))
        c.circle(a, b, r, stroke=0, fill=1)

    def center(i):
        return 41 + (i % 4) * 53, 262 - (i // 4) * 53

    rect(0, 0, 784, 342, white)
    label(15, 313, "One maze, eight samples", 16, style="strong")
    label(278, 313, "Weight on each answer", 16, style="strong")
    label(774, 314, "Grid   /   Seed 101   /   Row 2,050", 12, MUTED, align="right")
    line(253, 12, 253, 329, GRID)
    for j, value in enumerate(x["prompt"]):
        a, b = center(j)
        color = [WASH, "#334F60", "#D9EEE9", "#D9EEE9"][value]
        rect(a - 25, b - 25, 50, 50, color, 4)
    start, goal = map(x["prompt"].index, (2, 3))
    # Trace each distinct path, with a slight offset where the last failure
    # follows the second success before running off the right edge.
    for answer in dict.fromkeys(x["answers"]):
        a, b = center(start)
        win = bool(x["rewards"][x["answers"].index(answer)])
        color = TEAL if win else RUST
        shift = -6 if answer == "SEEEE" else 3 if answer == "SEEEN" else 0
        a += shift
        b += shift
        for letter in answer:
            dx, dy = dict(N=(0, 53), E=(53, 0), S=(0, -53), W=(-53, 0))[letter]
            u, v = a + dx, b + dy
            u = min(u, 235)
            line(a, b, u, v, color, 3.2 if win else 2.5)
            circle(a, b, 1.6, color)
            a, b = u, v
        if not win:
            circle(a, b, 10, white)
            circle(a, b, 8.5, RUST)
            for sign in (1, -1):
                line(a - 3.5, b + 3.5 * sign, a + 3.5, b - 3.5 * sign, white, 1.9)
    for index, char in ((start, "S"), (goal, "G")):
        a, b = center(index)
        circle(a, b, 14, INK if index == start else TEAL)
        label(a, b - 5.5, char, 15, white, "strong", "center")
    label(15, 58, "S  Start", 12.5, INK, "strong")
    label(107, 58, "G  Goal", 12.5, TEAL, "strong")
    label(15, 34, "Four immediate collisions.", 12.5, RUST)
    label(15, 14, "Three successes in five moves.", 12.5, TEAL)

    cols = [514, 604, 685, 773]
    label(280, 280, "ID", 12.5, MUTED, "strong")
    label(312, 280, "Path", 12.5, MUTED, "strong")
    label(389, 280, "Result", 12.5, MUTED, "strong")
    for j, name in enumerate(["Race", "Preselect", "Audit", "Census"]):
        label(cols[j], 280, name, 12.5, [RUST, INK, TEAL, INK][j], "strong", "right")
    line(278, 272, 774, 272, INK)
    order = sorted(range(8), key=lambda i: x["lengths"][i])
    for j, i in enumerate(order):
        y = 254 - 23 * j
        if j < 4:
            rect(278, y - 6, 496, 22, "#FDF3EF")
        label(282, y, str(i), 13, MUTED, "number")
        label(312, y, x["answers"][i], 13, INK, "number")
        win = x["rewards"][i]
        label(389, y, "Goal" if win else "Fail", 12.8, TEAL if win else RUST)
        for column, item in zip(cols, rules.values(), strict=True):
            used = item.observed[0, i]
            weight = item.weights[0, i]
            val = f"{weight:+.3f}".replace("-", "−") if abs(weight) > 1e-10 else "0.000"
            label(column, y, val if used else "—", 12.3, INK if used else MUTED, "number", "right")
    line(278, 86, 774, 86, INK)
    for row, key, title in [(65, "barrier", "Steps to finish"), (43, "work", "Tokens charged")]:
        label(280, row, title, 12.7, INK, "strong")
        for column, item in zip(cols, rules.values(), strict=True):
            label(column, row, str(getattr(item, key)[0]), 13, INK, "number", "right")
    line(278, 34, 774, 34, GRID)
    label(280, 14, "Tinted rows finish first. A dash marks an unused answer.", 12.6, MUTED)
    c.showPage()
    c.save()


if __name__ == "__main__":
    draw(Path("paper/figures/example.pdf"))
