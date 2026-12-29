"""Render all figures at manuscript size with vector marks and editable text."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from analysis.figure_data import FIGURES, MODELS, PROFILES, export
from analysis.paired_diagnostics import ARMS, check

INK = "#191c1e"
GRAY = "#616870"
AXIS = "#51565c"
LINE = "#c4c9cd"
BLUE = "#146896"
ORANGE = "#c65a1a"
GREEN = "#197967"
W = 465.12
FONT = "Liberation Sans"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT, "Arial", "DejaVu Sans"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "policy-benchmark-2026",
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.unicode_minus": True,
    "axes.axisbelow": True,
    "lines.solid_capstyle": "round",
}


def read(source, name):
    with (source / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def page(h):
    return plt.figure(figsize=(W / 72, h / 72), facecolor="white")


def box(f, x, y, w, h):
    """Use paper points measured from the top left."""
    H = f.get_figheight() * 72
    return f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(f, x, y, s, sz=7, bold=False, ha="left", **kw):
    return f.text(
        x / W,
        1 - y / (f.get_figheight() * 72),
        s,
        fontsize=sz,
        fontweight="bold" if bold else "normal",
        ha=ha,
        va="center",
        **kw,
    )


def head(f, x, key, title):
    label(f, x, 6, key, 8, True)
    label(f, x + 13, 6, title, 7, True)


def rule(f, x1, y1, x2, y2, c=AXIS, lw=0.55):
    h = f.get_figheight() * 72
    f.add_artist(
        mpl.lines.Line2D(
            [x1 / W, x2 / W],
            [1 - y1 / h, 1 - y2 / h],
            color=c,
            lw=lw,
            solid_capstyle="butt",
            transform=f.transFigure,
        )
    )


def write(f, stem, output):
    for fmt in ("pdf", "svg", "png"):
        meta = (
            {"CreationDate": None, "Creator": "Matplotlib"}
            if fmt == "pdf"
            else {"Date": None}
            if fmt == "svg"
            else {}
        )
        f.savefig(output / f"{stem}.{fmt}", format=fmt, metadata=meta, dpi=600, facecolor="white")
    plt.close(f)


def fmt(x, d=1, sign=False):
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "−")


def transitions(source, output):
    """Figure 1. Rule transitions and individual matched cost differences."""
    data = read(source, "choices")
    f = page(208)
    head(f, 1, "a", "Policy transitions after label reversal")
    head(f, 175, "b", "Change in menu regret by model and case")
    names = ["PFA", "CFA", "VFA", "DLA"]
    pos = Counter((r["before"], r["after"]) for r in data)
    total = sum(pos.values())
    kept = sum(pos[x, x] for x in names)
    check(
        total == 192 and all(a in names and b in names for a, b in pos),
        "Invalid policy transition matrix.",
    )
    peak = max(pos.values())
    scale = LinearSegmentedColormap.from_list(
        "counts", ["#f4f7fa", "#b1d3e3", "#4285ac", "#0b466d"]
    )
    # Rows and columns have the same ordering. Dark outlines mark the diagonal.
    left, top, size = 43, 36, 28.5
    lab = box(f, left, top, 4 * size, 4 * size)
    lab.set(xlim=(0, 4), ylim=(4, 0))
    lab.axis("off")
    for iy, fr in enumerate(names):
        for ix, to in enumerate(names):
            n = pos[fr, to]
            lab.add_patch(
                Rectangle(
                    (ix + 0.021, iy + 0.021),
                    0.958,
                    0.958,
                    facecolor=scale(n / peak),
                    edgecolor=INK if iy == ix else "none",
                    lw=0.75,
                )
            )
            lab.text(
                ix + 0.5,
                iy + 0.5,
                str(n),
                va="center",
                ha="center",
                fontsize=7,
                color="white" if n / peak > 0.6 else INK,
                weight="bold" if ix == iy else "normal",
            )
        label(f, left - 4, top + (iy + 0.5) * size, fr, 6.8, ha="right")
        label(f, left + (iy + 0.5) * size, top - 7, fr, 6.8, ha="center")
    label(f, 8, top + size * 2, "Original labels", 7, ha="center", rotation=90)
    label(f, left + 2 * size, 17, "Reversed labels", 7, ha="center")
    rule(f, left, 159, 157, 159, LINE, 0.5)
    for yy, text, n in [(168, "Same policy", kept), (180, "Different policy", total - kept)]:
        label(f, left, yy, text, 6.8)
        label(f, 157, yy, f"{n} / {total}", 6.8, True, ha="right")
    orders = MODELS
    codes = ["Qwen2.5\n0.5B", "Qwen2.5\n1.5B", "SmolLM2\n1.7B"]
    # 16 cases grouped by their cheapest rule. Rotations are not replicates.
    col = [sorted({r["case"] for r in data if r["cheapest"] == k}) for k in names]
    look = {(r["model"], r["case"], int(r["rotation"])): float(r["delta_pp"]) for r in data}
    check(
        len(look) == total and all(len(ids) == 4 for ids in col),
        "Incomplete case or rotation grid.",
    )
    x0 = 233
    dx = 13.8
    gap = 3
    dy = 9.0
    vgap = 3
    palette = LinearSegmentedColormap.from_list(
        "signed",
        ["#10527e", "#639fc1", "#afd2e5", "#f8f8f6", "#facb9d", "#e58d43", "#a64116"],
        N=601,
    )
    label(
        f,
        x0 + (16 * dx + 3 * gap) / 2,
        17,
        "Cheapest policy in each group of four cases",
        ha="center",
    )
    for c, ids in enumerate(col):
        x = x0 + c * (4 * dx + gap)
        label(f, x + 2 * dx, 27, names[c], 6.8, True, ha="center")
        rule(f, x, 32, x + 4 * dx, 32, AXIS, 0.55)
        for j, key in enumerate(ids):
            label(f, x + (j + 0.5) * dx, 161, str(int(key[4:])), 6.1, ha="center", rotation=52)
        for m, name in enumerate(orders):
            y = top + m * (4 * dy + vgap)
            panel = box(f, x, y, 4 * dx, 4 * dy)
            panel.set(xlim=(0, 4), ylim=(4, 0))
            panel.axis("off")
            if c == 0:
                label(
                    f,
                    x0 - 15,
                    y + 2 * dy,
                    codes[m],
                    6.7,
                    ha="right",
                    multialignment="right",
                    linespacing=1.12,
                )
            for i in range(4):
                if c == 0:
                    label(f, x0 - 4, y + (i + 0.5) * dy, str(i + 1), 5.9, ha="right")
                for j, case in enumerate(ids):
                    delta = look[name, case, i + 1]
                    face = palette(0.5 + delta / 120) if delta else "#f1f2f2"
                    panel.add_patch(
                        Rectangle((j + 0.017, i + 0.028), 0.966, 0.944, fc=face, ec="none")
                    )
                    if delta == 0:
                        panel.plot(j + 0.5, i + 0.5, "o", ms=1.85, color=INK, mew=0)
    label(f, x0 - 4, 161, "Case", 6.3, ha="right")
    # A vector colour key, including a distinct symbol for an unchanged choice.
    key = box(f, 235, 179, 132, 5.5)
    for i in range(180):
        key.add_patch(Rectangle((-60 + i * 2 / 3, 0), 1.05, 1, fc=palette(i / 179), ec="none"))
    key.set_xlim(-60, 60)
    key.set_ylim(0, 1)
    key.set(
        yticks=[], xticks=[-60, -30, 0, 30, 60], xticklabels=["−60", "−30", "0", "+30", "+60"]
    )
    key.tick_params(labelsize=6.1, length=1.9, pad=1.5)
    for sp in key.spines.values():
        sp.set_visible(False)
    label(f, 301, 201, "Change in regret (percentage points)", 6.6, ha="center")
    marker = box(f, 383, 179, 9, 6)
    marker.axis("off")
    marker.add_patch(Rectangle((0, 0), 1, 1, fc="#f1f2f2", ec="none"))
    marker.plot(0.5, 0.5, "o", mew=0, ms=1.9, c=INK)
    label(f, 395, 182, "Unchanged policy", 6.3)
    label(f, 383, 193, "Rows 1–4 are rotations", 6.3)
    write(f, "label-effects", output)


def orders(source, output):
    """Figure 2. Matched orders by period and excess regret versus uniform choice."""
    rows = sorted(read(source, "orders"), key=lambda r: int(r["period"]))
    by_arm = {r["condition"]: r for r in read(source, "regret")}
    contrasts = [by_arm[k] for k in ARMS]
    f = page(173)
    head(f, 1, "a", "Cumulative order disagreement")
    head(f, 243, "b", "Mean regret relative to uniform choice")
    ax = box(f, 33, 23, 126, 117)
    ax.set(
        xlim=(0.85, 6.15),
        ylim=(0, 90),
        xticks=range(1, 7),
        yticks=[0, 20, 40, 60, 80],
        xlabel="Period",
        ylabel="At least one different order (%)",
    )
    ax.grid(axis="y", ls="-", color="#dfe3e6", lw=0.4)
    ax.tick_params(axis="both", length=2)
    models = (*MODELS, "Pooled")
    pooled = [r for r in rows if r["model"] == "Pooled"]
    x = np.arange(1, 7)
    ax.fill_between(
        x,
        [float(r["lo"]) for r in pooled],
        [float(r["hi"]) for r in pooled],
        facecolor="#dcdfe2",
        zorder=1,
    )
    for i, (name, pretty, marker, c, offset) in enumerate(
        zip(
            models,
            ["Qwen2.5 0.5B", "Qwen2.5 1.5B", "SmolLM2 1.7B", "Pooled"],
            ["o", "^", "s", "D"],
            [BLUE, GREEN, ORANGE, INK],
            [5, 0, -6, 0],
        )
    ):
        y = [float(r["pct"]) for r in rows if r["model"] == name]
        ax.plot(
            x,
            y,
            marker=marker,
            color=c,
            lw=0.95 if i != 3 else 1.15,
            ms=3.4 if i != 2 else 3.1,
            markeredgewidth=0.75,
            markerfacecolor="white" if i in [0, 2] else c,
            zorder=3 + i,
            ls="-" if i != 2 else (0, (3, 1.8)),
        )
        ax.plot(
            [6.07, 6.38, 6.48],
            [y[-1], y[-1] + offset, y[-1] + offset],
            color=c,
            clip_on=False,
            lw=0.6,
        )
        ax.text(6.57, y[-1] + offset, pretty, va="center", ha="left", fontsize=6.25)
        ax.text(9.45, y[-1] + offset, f"{y[-1]:.1f}%", va="center", ha="right", fontsize=6.25)
    # Negative regret contrasts favour the language model relative to uniform.
    bx = box(f, 254, 23, 199, 117)
    bx.set(
        xlim=(-3.45, 4.75),
        ylim=(-0.44, 2.81),
        yticks=[],
        xticks=range(-3, 5),
        xlabel="Difference in menu regret (percentage points)",
    )
    bx.spines["left"].set_visible(False)
    bx.axvline(0, ls=(0, (3, 2.6)), lw=0.75, c=GRAY)
    for i, r in enumerate(contrasts):
        y = 2 - i
        a, b, est = [float(r[k]) for k in ["lo", "hi", "estimate"]]
        txt = ["Descriptions", "Descriptions and costs", "Costs alone"][i]
        color = BLUE if est < 0 else ORANGE
        bx.plot([a, b], [y, y], c=color, lw=1.05, marker="|", mew=0.95, ms=4)
        bx.plot(est, y, "o", mfc=color, ms=5.1, mec="white", mew=0.5, zorder=10)
        bx.text(
            -3.35,
            y + 0.42,
            txt,
            ha="left",
            va="center",
            fontsize=6.7,
            bbox={"ec": "none", "fc": "white", "pad": 0.5},
        )
        s = f"{fmt(est, 2, True)}  [{fmt(a, 2)}, {fmt(b, 2)}]"
        bx.text(4.64, y + 0.42, s, ha="right", va="center", fontsize=6.6)
    write(f, "orders-and-regret", output)


def swarm(values, scale, spacing):
    """Deterministic collision avoidance in y. The measured x values never move."""
    placed = []
    for z in sorted(values):
        x = z * scale
        nearby = [(a, b) for a, b in placed if x - a < spacing]
        candidates = [0]
        for a, b in nearby:
            d = np.sqrt(max(0, spacing**2 - (x - a) ** 2))
            candidates.extend([b + d, b - d])
        y = next(
            v
            for v in sorted(candidates, key=abs)
            if all((x - a) ** 2 + (v - b) ** 2 >= spacing**2 - 1e-7 for a, b in nearby)
        )
        placed.append((x, y))
    return np.array([v for _, v in placed])


def transfer(source, output):
    """Figure 3. Case-level changes and paired changes in mean costs."""
    records = read(source, "production")
    estimates_by_profile = {r["profile"]: r for r in read(source, "estimates")}
    estimates = [estimates_by_profile[k] for k in (*PROFILES, "all")]
    f = page(222)
    head(f, 1, "a", "Individual production cases")
    head(f, 249, "b", "Change in mean cost")
    y0 = 28
    row = 32
    h = 5 * row
    ax = box(f, 40, y0, 187, h)
    bx = box(f, 252, y0, 121, h)
    for plot in (ax, bx):
        plot.set_ylim(h, 0)
        plot.spines["left"].set_visible(False)
        plot.axvline(0, ls=(0, (3, 2.5)), lw=0.65, c=GRAY, zorder=0)
        plot.set_yticks([])
    ax.set(
        xlim=(-60, 60), xticks=[-60, -40, -20, 0, 20, 40, 60], xlabel="Change in case cost (%)"
    )
    bx.set(xlim=(-21, 33), xticks=[-20, -10, 0, 10, 20, 30], xlabel="Change in mean cost (%)")
    label(f, 462, 20, "Estimate (95% interval)", 6.5, ha="right")
    label(f, 40, 20, "Lower cost", 6.3)
    label(f, 227, 20, "Higher cost", 6.3, ha="right")
    label(f, 252, 20, "Lower", 6.3)
    label(f, 373, 20, "Higher", 6.3, ha="right")
    for i, s in enumerate(estimates):
        key = s["profile"]
        y = row * (i + 0.5)
        name = f"Profile {key}" if key != "all" else "Pooled"
        label(f, 34, y0 + y, name, 6.6, key == "all", ha="right")
        if i < 4:
            values = np.sort([float(r["case_pct"]) for r in records if r["profile"] == key])
            check(len(values) == 100, "Expected 100 cases in each production profile.")
            off = swarm(values, 187 / 120, 1.98)
            check(max(abs(off)) < 15, "Overlapping rows in panel a.")
            ax.scatter(
                values,
                y + off,
                s=1.92**2,
                c=[BLUE if v < 0 else ORANGE for v in values],
                linewidths=0,
                zorder=4,
            )
        else:
            ax.text(-53, y, "Lower cost", fontsize=6.4, ha="left", va="center")
            ax.text(53, y, "Higher cost", fontsize=6.4, ha="right", va="center")
            ax.text(-12, y, str(s["wins"]), fontsize=7, weight="bold", ha="right", va="center")
            ax.text(
                12,
                y,
                str(int(s["n"]) - int(s["wins"])),
                fontsize=7,
                weight="bold",
                ha="left",
                va="center",
            )
        a, b, est = [float(s[k]) for k in ("lo", "hi", "estimate")]
        color = INK if i == 4 else (BLUE if est < 0 else ORANGE)
        bx.plot([a, b], [y, y], lw=1.15, c=color, marker="|", ms=4.5, mew=0.9)
        bx.plot(
            est,
            y,
            marker="D" if i == 4 else "o",
            ms=5,
            markerfacecolor=color,
            markeredgecolor="white",
            mew=0.45,
        )
        label(
            f,
            462,
            y0 + y,
            f"{fmt(est, 2, True)}  [{fmt(a, 2)}, {fmt(b, 2)}]",
            6.55,
            i == 4,
            ha="right",
        )
    rule(f, 2, y0 + 4 * row, 463, y0 + 4 * row, LINE, 0.55)
    write(f, "production-transfer", output)


def render(output=FIGURES, from_csv=False):
    """Recompute the tables unless the caller requests the committed CSVs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if from_csv:
        source = FIGURES / "data"
    else:
        source = output / "data"
        export(source)
    with mpl.rc_context(STYLE):
        transitions(source, output)
        orders(source, output)
        transfer(source, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=FIGURES,
        help="Destination for PDF, SVG and 600 dpi PNG files (default: figures/)",
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Read the committed figure tables instead of recomputing them",
    )
    args = parser.parse_args()
    render(args.output, args.from_csv)
    print(f"Rendered three figures in PDF, SVG and PNG in {args.output.resolve()}")


if __name__ == "__main__":
    main()
