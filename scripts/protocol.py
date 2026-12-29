"""Draw the finite launch in the methods figure. All paths and text are vector."""

from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#152E40"
RUST = "#AC4228"
TEAL = "#006F64"
MUTED = "#465E70"
GRID = "#D5DEE3"
WASH = "#F2F6F7"


def draw(path: Path):
    root = Path(get_data_path()) / "fonts/ttf"
    for name, suffix in [("body", ""), ("strong", "-Bold"), ("number", "Mono")]:
        pdfmetrics.registerFont(TTFont(name, str(root / f"DejaVuSans{suffix}.ttf")))
    c = Canvas(str(path), pagesize=(752, 305), invariant=True)
    c.setTitle("Which completions reach the learner?")
    c.setAuthor("Hedged Rollouts contributors")

    def label(x, y, text, size=13, color=INK, style="body", align="left"):
        c.setFont(style, size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](
            x, y, text
        )

    def line(x, y, u, v, color, width=1, dash=None):
        c.saveState()
        if dash:
            c.setDash(*dash)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, y, u, v)
        c.restoreState()

    def dot(x, y, r, color):
        c.setFillColor(HexColor(color))
        c.circle(x, y, r, stroke=0, fill=1)

    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, 752, 305, fill=1, stroke=0)
    label(7, 281, "Eight independent samples", 17, style="strong")
    label(420, 281, "Three ways to finish", 17, style="strong")
    line(401, 9, 401, 295, GRID)
    origin, scale = 60, 34
    for i in range(10):
        x = origin + i * scale
        line(x, 50, x, 235, GRID, 0.65)
        label(x, 32, str(i), 12, MUTED, "number", "center")
    selected = (0, 2, 4, 6)
    for i, L in enumerate(range(2, 10)):
        y = 225 - 24 * i
        mark = "ABCDEFGH"[i]
        label(31, y - 4.5, mark, 13, INK, "strong", "center")
        if i in selected:
            c.setStrokeColor(HexColor(INK))
            c.setLineWidth(1.2)
            c.rect(20.5, y - 9, 21, 18, fill=0, stroke=1)
        end = origin + scale * L
        cutoff = origin + scale * 5
        if L <= 5:
            line(origin, y, end, y, RUST, 5.2)
            dot(end, y, 4.4, RUST)
        else:
            line(origin, y, cutoff, y, "#9BAFBC", 4.5)
            if i in selected:
                line(cutoff, y, end, y, TEAL, 5.2)
                dot(end, y, 4.4, TEAL)
            else:
                line(cutoff, y, end, y, "#96A8B5", 1.8, (4, 4))
                dot(end, y, 2.4, "#96A8B5")
    line(cutoff, 45, cutoff, 242, INK, 1.3, (4, 3))
    label(origin + scale * 2.5, 249, "First four", 13, RUST, "strong", "center")
    label(origin + scale * 7.2, 249, "If audited", 13, TEAL, "strong", "center")
    label(216, 8, "Generation steps", 12, MUTED, "body", "center")
    label(422, 245, "Rule", 12, MUTED, "strong")
    label(533, 245, "Kept", 12, MUTED, "strong")
    label(678, 245, "Steps", 12, MUTED, "strong", "right")
    label(741, 245, "Tokens", 12, MUTED, "strong", "right")
    line(420, 236, 745, 236, INK, 1)
    for j, (name, ids, span, work, color) in enumerate(
        [
            ("Preselect", "A C E G", 8, 20, INK),
            ("Race", "A B C D", 5, 34, RUST),
            ("Continue", "A B C D E G", 8, 38, TEAL),
        ]
    ):
        y = 210 - j * 33
        label(422, y, name, 13.5, color, "strong")
        label(533, y, ids, 13.5, INK, "number")
        label(678, y, str(span), 14, INK, "number", "right")
        label(740, y, str(work), 14, INK, "number", "right")
        line(420, y - 10, 745, y - 10, GRID)
    label(422, 105, "Boxes mark the preselected samples.", 13.1, INK)
    label(422, 83, "On an audit, finish E and G. Average", 13.1, INK)
    label(422, 61, "all six groups containing E, G and any", 13.1, INK)
    label(422, 39, "two of A–D. Charge the gray prefixes", 13.1, INK)
    label(422, 17, "even when their answers are discarded.", 13.1, INK)
    c.showPage()
    c.save()


if __name__ == "__main__":
    draw(Path("paper/figures/protocol.pdf"))
