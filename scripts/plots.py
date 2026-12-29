"""Vector figures with numerical inputs read from the experiment records."""

from __future__ import annotations

import subprocess

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import case, protocol
from .results import (
    DATA,
    EXTRA,
    IMAGES,
    LABEL,
    LIVE,
    MODELS,
    PAPER,
    SCENARIOS,
    TASKS,
    attempts,
    distributed,
    geometry,
    index,
    live_example,
    scores,
    table,
)

INK, TEAL, RUST, MUTED, GRID, WASH = (
    protocol.INK,
    protocol.TEAL,
    protocol.RUST,
    protocol.MUTED,
    protocol.GRID,
    protocol.WASH,
)
BLUE = "#336AA2"
VIOLET = "#765696"
AMBER = "#996419"
COLOR = dict(
    uniform=INK,
    race=RUST,
    audit=TEAL,
    census=BLUE,
    permuted=VIOLET,
    replica=BLUE,
    lottery=RUST,
    nested=BLUE,
    allocation=TEAL,
)
MARK = {"uniform": "s", "replica": "s", "race": "o", "audit": "D", "permuted": "^", "census": "v"}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "grid.alpha": 0.95,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.65,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "path.simplify": False,
    }
)


def _save(fig, name, folder=PAPER / "figures", web=True):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        folder / f"{name}.pdf",
        metadata={"CreationDate": None, "Author": "Hedged Rollouts contributors"},
    )
    if web:
        IMAGES.mkdir(parents=True, exist_ok=True)
        fig.savefig(IMAGES / f"{name}.png", dpi=245, metadata={"Software": "Hedged Rollouts"})
    plt.close(fig)


def schematic():
    for name, module in (("protocol", protocol), ("example", case)):
        path = PAPER / "figures" / f"{name}.pdf"
        module.draw(path)
        subprocess.run(
            ["pdftoppm", "-png", "-singlefile", "-r", "170", str(path), str(IMAGES / name)],
            check=True,
        )


def line(ax, x, y, name, style="-", markersize=4):
    return ax.plot(
        x,
        y,
        style,
        color=COLOR[name],
        marker=MARK[name],
        ms=markersize,
        markeredgewidth=0.45,
        markeredgecolor="white",
        label=LABEL[name],
    )[0]


def _width(ax):
    ax.set_xticks([8, 12, 16, 20, 24, 32])
    ax.set_xlim(7, 33)
    ax.set_xlabel("Answers launched")
    ax.grid(axis="y")
    ax.axvline(16, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=-1)


def public():
    data = table("replay/sweep.json")
    x = np.array([row["launch"] for row in data])
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.64))
    fig.subplots_adjust(left=0.074, bottom=0.203, right=0.974, top=0.83, wspace=0.28)
    a, b = axes
    a.set_title("A    Cost relative to launching eight")
    b.set_title("B    Change among the eight kept")
    for ax in axes:
        _width(ax)
    for key, col, label in (("work", TEAL, "Tokens"), ("barrier", RUST, "Steps")):
        y = [r[key]["race"] / r[key]["uniform"] for r in data]
        a.plot(x, y, "o-", c=col, ms=3.5)
        a.text(
            31,
            y[-1] + (0.135 if key == "barrier" else 0.13),
            label,
            color=col,
            weight="bold",
            size=9,
            ha="right",
        )
    a.set_ylim(0.13, 2.78)
    a.set_yticks([0.5, 1, 1.5, 2, 2.5])
    a.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:g}×"))
    a.axhline(1, color=MUTED, lw=0.7)
    for key, col, label in (("correct", TEAL, "Correct answers"), ("mixed", RUST, "Mixed groups")):
        diff = np.asarray([r[key]["delta"] for r in data]) * 100
        ci = np.asarray([r[key]["paired_95pct"] for r in data]) * 100
        b.fill_between(x, *ci.T, color=col, alpha=0.14, lw=0)
        b.plot(x, diff, "o-", color=col, ms=3.5)
        b.text(10, 1.14 if key == "correct" else -3.03, label, color=col, weight="bold", size=9)
    b.set_ylim(-3.29, 1.65)
    b.set_yticks([-2, -1, 0, 1])
    b.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g} pp".replace("-", "−")))
    b.axhline(0, color=MUTED, lw=0.7)
    _save(fig, "width")


def trace():
    row = live_example()
    records = attempts(row)
    fig, ax = plt.subplots(figsize=(7.3, 2.26))
    fig.subplots_adjust(left=0.133, right=0.962, bottom=0.235, top=0.835)
    ax.set_title("One prompt during worker loss", pad=11)
    ax.set_ylim(3.58, -0.58)
    ax.set_yticks(range(4), [f"Worker {k}" for k in range(4)])
    ax.set_xlim(0, 179)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160])
    ax.grid(axis="x")
    ax.set_xlabel("Controller time from dispatch (ms)")
    for a in records:
        i, w = a["slot"], a["worker"]
        t, b = a["start"], a["end"]
        color = TEAL if a["attempt"] else RUST if a["status"] == "failed" else INK
        if a["delay"]:
            ax.barh(
                w, a["delay"], left=t, height=0.51, color="#E7EDF0", linewidth=0.7, edgecolor=GRID
            )
            ax.text(65, w, "160 ms injected pause", va="center", color=MUTED, size=9)
            t += a["delay"]
        ax.barh(w, b - t, left=t, height=0.51, color=color)
        label = f"{i}′" if a["attempt"] else str(i)
        ax.text(
            (t + b) / 2, w, label, ha="center", va="center", color="white", weight="bold", size=9
        )
        if a["attempt"]:
            ax.text(
                b + 3,
                w,
                f"Slot {i} accepted at {b:.1f} ms",
                va="center",
                size=9,
                color=color,
                weight="bold",
            )
        if a["status"] == "failed":
            ax.text(b + 3, w, f"Disconnect at {b:.1f} ms", va="center", size=9, color=color)
    ax.text(
        0.999,
        1.095,
        "Grid   /   Seed 101   /   Step 7",
        transform=ax.transAxes,
        ha="right",
        size=8.5,
        color=MUTED,
    )
    _save(fig, "transfer-trace")


def _pp(x):
    return f"{x:+.2f}".replace("-", "−")


def _axis(ax, lv=0):
    ax.grid(axis="x")
    ax.axvline(lv, color=INK, lw=0.9, zorder=0)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.set_yticks([])


def _point(ax, y, center, lo, hi, color, mark="D", size=5.1):
    ax.plot([lo, hi], [y, y], color=color, lw=1.65, solid_capstyle="round", zorder=3)
    ax.plot([lo, hi], [y, y], linestyle="none", color=color, marker="|", ms=6, mew=1.1)
    ax.plot(
        center, y, marker=mark, color=color, ms=size, markeredgecolor="white", mew=0.65, zorder=4
    )


def primary():
    spec = table("study/study.json")
    stats = table("study/summary.json")
    data = {
        (r["task"], r["seed"], r["arm"]): r["sampled"] for r in scores() if r["endpoint"] == "steps"
    }
    contrast = index(stats["contrasts_pp"], "task", "endpoint", "pair")
    pairs = ["race-uniform", "audit-race", "audit-uniform"]
    fig, ax = plt.subplots(figsize=(7.42, 3.34))
    fig.subplots_adjust(left=0.255, bottom=0.141, top=0.88, right=0.718)
    rows = [(t, p) for t in TASKS for p in pairs]
    _axis(ax)
    shift = 5.8
    for j, (task, pair) in enumerate(rows):
        y = shift - j - (0.8 if j >= 3 else 0)
        a, b = pair.split("-")
        color = COLOR[a]
        v = 100 * np.array([data[task, s, a] - data[task, s, b] for s in spec["seeds"]])
        stat = contrast[task, "steps", pair]
        xsort = np.sort(v)
        # Same sequence of offsets within each row, applied by increasing effect.
        offsets = np.array([0.16, 0.32, 0.215, 0.385, 0.27] * 4)
        ax.scatter(
            xsort,
            y + offsets,
            s=10,
            c=color,
            alpha=0.52,
            edgecolors="white",
            linewidths=0.2,
            zorder=2,
        )
        _point(ax, y, stat["mean"], stat["lower"], stat["upper"], color, MARK[a])
        xform = ax.get_yaxis_transform()
        ax.text(
            -0.033,
            y + 0.09,
            LABEL[a] + " − " + LABEL[b],
            ha="right",
            va="center",
            transform=xform,
            size=8.8,
            color=INK,
        )
        ax.text(
            1.045,
            y + 0.09,
            _pp(stat["mean"]),
            ha="left",
            va="center",
            fontsize=9.15,
            weight="bold",
            color=color,
            fontfamily="DejaVu Sans Mono",
            transform=xform,
        )
        ax.text(
            1.23,
            y + 0.09,
            "[" + _pp(stat["lower"]) + ", " + _pp(stat["upper"]) + "]",
            ha="left",
            va="center",
            fontsize=8.55,
            color=INK,
            fontfamily="DejaVu Sans Mono",
            transform=xform,
        )
        if j in (0, 3):
            ax.text(
                -0.50,
                y + 0.8,
                LABEL[task],
                color=INK,
                weight="bold",
                fontsize=10,
                transform=xform,
                va="center",
            )
        if j == 0:
            ax.text(
                1.045,
                y + 0.8,
                "Mean",
                fontsize=8.4,
                transform=xform,
                weight="bold",
                color=MUTED,
                va="center",
            )
            ax.text(
                1.23,
                y + 0.8,
                "95% interval",
                fontsize=8.4,
                transform=xform,
                weight="bold",
                color=MUTED,
                va="center",
            )
    ax.set_ylim(-0.35, 6.43)
    ax.margins(x=0.06)
    ax.set_xlabel("Sampled success difference (pp)", labelpad=3)
    _save(fig, "primary")


def curves():
    vals = table("study/breakdown.json")["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(7.36, 2.75))
    fig.subplots_adjust(left=0.067, bottom=0.32, right=0.981, top=0.855, wspace=0.22)
    for ax, task in zip(axes, TASKS, strict=True):
        ax.set_title(LABEL[task])
        ax.grid(axis="y")
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlabel("Online updates")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        for name, ls in [
            ("census", "--"),
            ("permuted", ":"),
            ("uniform", "-"),
            ("audit", "-"),
            ("race", "-"),
        ]:
            r = sorted(
                [p for p in vals if p["task"] == task and p["arm"] == name], key=lambda p: p["step"]
            )
            line(ax, [pt["step"] for pt in r], [100 * pt["sampled"]["mean"] for pt in r], name, ls)
    artists, labels = axes[0].get_legend_handles_labels()
    order = [2, 4, 3, 1, 0]
    fig.legend(
        [artists[j] for j in order],
        [labels[j] for j in order],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=5,
        columnspacing=1.75,
        handlelength=2.3,
        handletextpad=0.5,
    )
    _save(fig, "curves")


def cost():
    data = index(table("study/summary.json")["contrasts_pp"], "task", "endpoint", "pair")
    caps = ["steps", "work", "barrier"]
    pairs = ["race-uniform", "audit-uniform"]
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.48), sharex=True)
    fig.subplots_adjust(left=0.165, bottom=0.33, right=0.98, top=0.83, wspace=0.16)
    for j, (ax, task) in enumerate(zip(axes, TASKS, strict=True)):
        ax.set_title(LABEL[task])
        _axis(ax)
        for i, key in enumerate(caps):
            for pair, dy in zip(pairs, (0.14, -0.14), strict=True):
                stat = data[task, key, pair]
                a = pair.split("-")[0]
                _point(
                    ax, 2 - i + dy, stat["mean"], stat["lower"], stat["upper"], COLOR[a], MARK[a]
                )
        ax.set_ylim(-0.4, 2.4)
        if not j:
            ax.set_yticks([2, 1, 0], ["400 updates", "Token cap", "Barrier cap"])
    for key in ("race", "audit"):
        axes[0].plot(
            [],
            [],
            lw=1.7,
            marker=MARK[key],
            ms=4.5,
            c=COLOR[key],
            label=LABEL[key] + " − Preselect",
        )
    fig.text(0.572, 0.153, "Difference in sampled success (pp)", ha="center", size=9, color=MUTED)
    fig.legend(loc="lower center", bbox_to_anchor=(0.57, -0.027), ncol=2, columnspacing=2)
    _save(fig, "caps")


def geometry_curve():
    records = geometry()
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.53), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.079, bottom=0.32, right=0.975, top=0.826, wspace=0.15)
    for ax, task in zip(axes, MODELS, strict=True):
        totals = records[task]["totals"]
        residual = totals["target"] - totals["inner"] + 0.25 * totals["fast_sq"]
        p = np.linspace(0.15, 1, 250)
        for i, (name, color, field) in enumerate([("Paired", RUST, "V"), ("Audit", TEAL, "D")]):
            v = totals[field]

            def curve(u, v=v, residual=residual, denom=totals["V"]):
                return (v / u + (1 / u - 1) * residual) / denom

            ax.plot(p, curve(p), color=color, label=name, ls="--" if not i else "-")
            ax.plot(
                0.5,
                curve(0.5),
                marker="s" if not i else "D",
                color=color,
                ms=4.5,
                mec="white",
                mew=0.5,
            )
        ax.set_title(LABEL[task] + ("   ·   RMSNorm" if task == "qwen" else ""), fontsize=9.6)
        ax.set_yscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 0.75, 1], [".25", ".50", ".75", "1"])
        ax.set_yticks([0.5, 1, 2, 4, 8], ["½×", "1×", "2×", "4×", "8×"])
        ax.grid(axis="y")
        ax.axhline(1, c=INK, lw=1, label="Preselect")
        ax.axvline(0.5, c=GRID, lw=0.8, zorder=-1)
    fig.text(
        0.5,
        0.147,
        "Probability of continuing the planned group",
        fontsize=9,
        ha="center",
        color=MUTED,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.029),
    )
    _save(fig, "variance")


def nested():
    report = table("extension/summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.36, 2.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.134, bottom=0.246, right=0.98, top=0.818, wspace=0.175)
    for ax, task in zip(axes, MODELS, strict=True):
        _axis(ax, lv=1)
        ax.set_title(LABEL[task], fontsize=10)
        for i, method in enumerate(EXTRA):
            metric = report[task]["methods"][method]["error_over_audit"]
            _point(
                ax,
                2 - i,
                metric["mean"],
                *metric["paired_95pct"],
                COLOR[method],
                ["o", "s", "D"][i],
            )
        ax.set_ylim(-0.53, 2.53)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.2f}"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].set_yticks([2, 1, 0], [LABEL[x] for x in EXTRA])
    fig.text(
        0.56, 0.061, "Held-out squared error relative to Audit", ha="center", color=MUTED, size=9
    )
    _save(fig, "nested")


def latency():
    rows = index(table("latency/summary.json"), "task", "scenario", "arm")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.95), sharex=True)
    fig.subplots_adjust(left=0.157, bottom=0.302, right=0.978, top=0.85, wspace=0.13)
    for j, (ax, t) in enumerate(zip(axes, TASKS, strict=True)):
        _axis(ax)
        ax.set_title(LABEL[t])
        for i, sc in enumerate(SCENARIOS):
            for arm, offset in zip(LIVE[1:], (0.235, 0, -0.235), strict=True):
                r = rows[t, sc, arm]["p95_change_pct"]
                _point(
                    ax, 2 - i + offset, r["estimate"], r["lower"], r["upper"], COLOR[arm], MARK[arm]
                )
        ax.set_ylim(-0.48, 2.48)
        if j == 0:
            ax.set_yticks([2, 1, 0], ["Healthy", "First attempt", "Shared"])
    for arm in LIVE[1:]:
        axes[0].plot([], [], color=COLOR[arm], marker=MARK[arm], ms=4.5, label=LABEL[arm])
    fig.text(
        0.57,
        0.15,
        "Change in p95 collection latency from Preselect (%)",
        size=9,
        color=MUTED,
        ha="center",
    )
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.567, -0.015), handlelength=1.7)
    _save(fig, "latency")


def rank_error():
    data = distributed()
    fig, axes = plt.subplots(1, 2, figsize=(7.36, 2.53))
    fig.subplots_adjust(left=0.116, right=0.977, bottom=0.223, top=0.835, wspace=0.34)
    a, b = axes
    a.set_title("A    Difference in rank counts")
    a.set_yticks(range(4), [LABEL[k] for k in LIVE])
    a.set_xticks([-30, -15, 0, 15, 30])
    a.set_xlim(-33, 33)
    a.set_ylim(3.55, -0.5)
    a.set_xlabel("Accepted on rank 0 minus rank 1")
    a.grid(axis="x")
    b.set_title("B    Error from a local mean")
    b.set_xlim(0, 100)
    b.set_ylim(-4, 184)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_yticks([0, 50, 100, 150])
    b.grid(axis="y")
    b.axhline(100, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    fmt = FuncFormatter(lambda x, pos: f"{x:g}%")
    b.yaxis.set_major_formatter(fmt)
    b.xaxis.set_major_formatter(fmt)
    b.set_xlabel("Absolute count difference / total")
    rng = np.random.default_rng(322)
    for i, arm in enumerate(LIVE):
        q = data[arm]
        gap = np.array([r["counts"][0] - r["counts"][1] for r in q])
        a.scatter(
            gap,
            i + rng.uniform(-0.225, 0.225, size=len(q)),
            color=COLOR[arm],
            alpha=0.55,
            s=8,
            linewidth=0.2,
            edgecolors="white",
            marker=MARK[arm],
        )
        rows = [r for r in q if r["norm"] and r["counts"][0] != r["counts"][1]]
        split = [100 * abs(r["counts"][0] - r["counts"][1]) / sum(r["counts"]) for r in rows]
        rel = [100 * r["control"] / r["norm"] for r in rows]
        b.scatter(
            split,
            rel,
            color=COLOR[arm],
            alpha=0.55,
            s=10,
            linewidth=0.25,
            edgecolors="white",
            marker=MARK[arm],
        )
    _save(fig, "ranks")


def population():
    """Each dot compares two expectations at one identical parameter vector."""
    fig, axes = plt.subplots(1, 2, figsize=(7.36, 2.82), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, bottom=0.282, right=0.976, top=0.853, wspace=0.14)
    for ax, task in zip(axes, TASKS, strict=True):
        ax.set_title(LABEL[task])
        for arm in ("warm", "uniform", "race", "audit"):
            points = []
            for seed in (101, 111):
                with np.load(
                    DATA / "population" / f"{task}-{seed}-{arm}.npz", allow_pickle=False
                ) as f:
                    p = f["joint"][:, :, 1].sum(1)
                    g = f["gram"]
                valid = (g[:, 0, 0] > 1e-20) & (g[:, 1, 1] > 1e-20)
                cosine = g[valid, 0, 1] / np.sqrt(g[valid, 0, 0] * g[valid, 1, 1])
                points.append(np.stack([p[valid], cosine], 1))
            xy = np.concatenate(points)
            color = VIOLET if arm == "warm" else COLOR[arm]
            marker = "^" if arm == "warm" else MARK[arm]
            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                s=10,
                c=color,
                alpha=0.56,
                marker=marker,
                edgecolors="white",
                linewidth=0.2,
                label=LABEL[arm],
            )
        ax.set_xlim(-0.015, 1.015)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.grid(axis="y")
        ax.axhline(0, c=INK, lw=0.8, ls="--")
    axes[0].set_ylabel("Cosine of expected gradients")
    fig.text(0.54, 0.12, "Success probability of one draw", ha="center", size=9, color=MUTED)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.54, -0.04),
        markerscale=1.6,
        columnspacing=1.5,
    )
    _save(fig, "population")


def reversal():
    """Local success surface, measured by a fresh pass over every route at each point."""
    from matplotlib.patches import Rectangle

    row = table("reversals/summary.json")["example"]
    board = table("reversal.json")["board"]
    fig = plt.figure(figsize=(7.75, 2.42))
    left = fig.add_axes([0.015, 0.142, 0.225, 0.72])
    left.set(xlim=(0, 4), ylim=(4, 0), aspect="equal")
    left.axis("off")
    left.set_title("Grid 2098")
    for i, tile in enumerate(board):
        y, x = divmod(i, 4)
        color = (WASH, INK, TEAL, TEAL)[tile]
        left.add_patch(Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", lw=1.65))
        if tile in (2, 3):
            left.text(
                x + 0.5,
                y + 0.5,
                "S" if tile == 2 else "G",
                color="white",
                ha="center",
                va="center",
                fontsize=12,
                weight="bold",
            )
    left.annotate("", (3.01, 0.5), (1.99, 0.5), arrowprops=dict(arrowstyle="-|>", lw=2, color=TEAL))
    ax = fig.add_axes([0.365, 0.205, 0.49, 0.66])
    ax.set_title("Success probability of one new route")
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1.0])
    ax.set_yticks([93.2, 93.6, 94, 94.4], [f"{p:.1f}%" for p in [93.2, 93.6, 94, 94.4]])
    ax.set_ylim(93.1, 94.58)
    ax.set_xlabel("Signed distance along a unit gradient (× 10⁻³)", labelpad=3)
    ax.grid(axis="y")
    ax.axvline(0, lw=0.7, color=MUTED, linestyle=":")
    ax.axhline(100 * row["before"]["success"], lw=0.85, color=MUTED, linestyle="--")
    for name, title, color, mark in (
        ("preselect", "Preselect", TEAL, "s"),
        ("race", "Race", RUST, "o"),
    ):
        data = row["curves"][name]["points"]
        x = [1e3 * point["distance"] for point in data]
        y = [100 * point["success"] for point in data]
        ax.plot(x, y, color=color, marker=mark, ms=4.4, lw=1.8)
        ax.text(1.085, y[-1], title, color=color, fontsize=9.25, weight="bold", va="center")
    ax.scatter([0], [100 * row["before"]["success"]], s=25, color=INK, zorder=5)
    _save(fig, "reversal")


def mix():
    """The line uses only earlier endpoint data. Dots are reserved for fresh measurements."""
    source = table("mix/forecast.json")["tasks"]
    tests = table("mix/summary.json")["tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.109, right=0.97, bottom=0.294, top=0.845, wspace=0.104)
    for ax, name in zip(axes, TASKS, strict=True):
        ref = source[name]
        ax.set_title(LABEL[name] + f"   ·   {ref['deadline_us'] / 1000:.2f} ms deadline", size=9.6)
        ax.axhline(5, color=RUST, ls=(0, (3, 3)), lw=1.1, label="5% limit")
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y")
        for arm, marker in (("uniform", "s"), ("replica", "o")):
            first = [100 * ref["endpoints"][sc][arm]["miss"] for sc in ("shared", "first")]
            ax.plot([0, 100], first, lw=1.5, c=COLOR[arm])
            for i, item in enumerate(tests[name]):
                q = item["measured"][arm]["miss"]
                x = 100 * item["share"]
                ax.vlines(x, 100 * q["lower"], 100 * q["upper"], lw=1.2, colors=COLOR[arm])
                ax.plot(
                    x,
                    q["mean"] * 100,
                    color=COLOR[arm],
                    marker=marker,
                    markersize=5.8,
                    mec="white",
                    mew=0.6,
                    label=LABEL[arm] if i == 0 else None,
                )
        ax.set_ylim(bottom=-0.5)
    axes[0].set_ylabel("Missed deadlines")
    fig.text(
        0.54, 0.135, "Share of stalls affecting the first attempt only", ha="center", color=MUTED
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.54, -0.027),
    )
    _save(fig, "mix")


def draw_all():
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    for draw in [
        schematic,
        public,
        trace,
        rank_error,
        primary,
        population,
        reversal,
        curves,
        cost,
        geometry_curve,
        nested,
        latency,
        mix,
    ]:
        draw()
