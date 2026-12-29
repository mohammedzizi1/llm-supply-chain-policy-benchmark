"""Rebuild vector paper figures and the GitHub preview from recorded data."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.operations import ROOT, pairs, summary

INK, SECONDARY, HAIR = "#142b40", "#485b6b", "#d2dce4"
BLUE, RED, TEAL, PLUM = "#305eaa", "#c25228", "#08746e", "#704888"
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
          "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
NAMES = ["Qwen2.5  0.5B", "Qwen2.5  1.5B", "SmolLM2  1.7B"]
OUT = ROOT / "figures"
mpl.rcParams.update({
    "pdf.fonttype": 42, "font.size": 9, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": HAIR,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": SECONDARY,
    "ytick.color": SECONDARY, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 10, "grid.color": HAIR,
    "grid.linewidth": .55, "axes.linewidth": .65, "axes.labelpad": 6,
})


def save(fig, name, preview=False):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "Creator": "Matplotlib"})
    if preview:
        fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def label_effects(rows):
    fig, panels = plt.subplots(1, 3, figsize=(8.1, 3.12), sharey=True)
    fig.subplots_adjust(left=.092, right=.985, bottom=.21, top=.725, wspace=.105)
    for i, (ax, model, name) in enumerate(zip(panels, MODELS, NAMES)):
        subset = [r for r in rows if r["model"] == model]
        changes = np.sort([r["change_pp"] for r in subset])
        s = summary(subset)
        ax.text(0, 1.385, f"({chr(97+i)})  {name}", weight="bold",
                fontsize=10.7, transform=ax.transAxes)
        ax.text(0, 1.235, f"{s['n']-s['unchanged']}/64 policies changed",
                fontsize=9.2, transform=ax.transAxes)
        ax.text(0, 1.107, f"{s['first_order_switches']}/64 first orders changed",
                fontsize=9.2, transform=ax.transAxes)
        ax.set(xlim=(.2, 64.8), ylim=(-60, 50), xticks=[1,16,32,48,64],
               yticks=[-60,-40,-20,0,20,40])
        ax.grid(axis="y")
        ax.axhline(0, color=INK, lw=.75)
        ax.bar(range(1, 65), changes, color=np.where(changes>0, RED, TEAL), width=.89)
        ax.spines["left"].set_visible(False)
        ax.text(.033, .805, f"{s['higher']} higher", fontsize=8.7, color=RED,
                transform=ax.transAxes, weight="bold")
        ax.text(.965, .075, f"{s['lower']} lower", fontsize=8.7, color=TEAL,
                transform=ax.transAxes, ha="right", weight="bold")
    panels[0].set_ylabel("Change in menu regret (pp)")
    fig.text(.54, .025, "Matched choices ranked by cost change within each model",
             ha="center", fontsize=9)
    save(fig, "label-effects", True)


def order_paths(rows):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.1, 3.22))
    fig.subplots_adjust(left=.089, right=.98, bottom=.19, top=.85, wspace=.45)
    ax.set_title("(a)  Cumulative order disagreement", loc="left", pad=11)
    for m, marker, color, offset, short in zip(MODELS+[None], "os^D",
            [BLUE, PLUM, TEAL, INK], [3,-1,-4,-1],
            ["Qwen 0.5B","Qwen 1.5B","Smol 1.7B","Pooled"]):
        subset = [r for r in rows if m is None or r["model"] == m]
        y = summary(subset)["mean_divergence_pct_by_period"]
        ax.plot(range(1,7), y, marker=marker, color=color, lw=1.6,
                ms=4, ls="--" if m is None else "-", mfc="white", mew=1.1)
        ax.text(6.22, y[-1]+offset, short, color=color, va="center", fontsize=8)
    ax.set(xlim=(.8,8.5), ylim=(0,90), xticks=list(range(1,7)), yticks=[0,20,40,60,80],
           xlabel="Period", ylabel="At least one different order (%)")
    ax.grid(axis="y")
    bx.set_title("(b)  Regret relative to uniform choice", loc="left", pad=11)
    contrast = json.loads((ROOT / "analysis/results.json").read_text())["choice"]["mean_menu_regret_minus_uniform_pp"]
    bx.axvline(0, color=SECONDARY, lw=.8, ls="--")
    for i, (arm, label) in enumerate(zip(["hidden","shown","numbers"],
                                         ["Descriptions", "Descriptions + costs", "Costs alone"])):
        x = contrast[arm]
        bx.hlines(2-i,x["lo"],x["hi"],lw=2,color=BLUE)
        bx.plot(x["estimate"],2-i,"o",color=BLUE,ms=5)
        bx.text(-2.92,2-i+.245,label,fontsize=8.6,va="center",bbox=dict(fc="white",ec="none",pad=1.0))
        bx.text(4.63,2-i+.245, f"{x['estimate']:+.2f}",va="center",ha="right",fontsize=8.6)
    bx.set(xlim=(-3.05,4.75), ylim=(-.4,2.62), yticks=[], xticks=[-3,-2,-1,0,1,2,3,4],
           xlabel="Mean difference (percentage points)")
    bx.spines["left"].set_visible(False)
    save(fig, "orders-and-regret")


def profiles():
    path = ROOT / "experiments/study/transfer/confirmation"
    with (path / "summary.csv").open() as f:
        summaries = {r["profile"]:r for r in csv.DictReader(f)
                     if r["candidate"]=="frozen" and r["reference"]=="myopic"}
    with (path / "paired.csv").open() as f:
        raw = list(csv.DictReader(f))
    fig, (ax,bx) = plt.subplots(1,2,figsize=(8.1,3.27),gridspec_kw={"width_ratios":[1.05,1]})
    fig.subplots_adjust(left=.085,right=.98,top=.84,bottom=.21,wspace=.40)
    ax.set_title("(a)  Paired production costs",loc="left",pad=12)
    bx.set_title("(b)  Change in mean cost",loc="left",pad=12)
    ax.plot([0,400],[0,400],color=SECONDARY,lw=1,ls="--")
    bx.axvline(0, color=SECONDARY, lw=.9, ls="--")
    colors = [BLUE,PLUM,RED,TEAL,INK]
    for i, key in enumerate(["1","2","3","4","all"]):
        vals=[r for r in raw if r["profile"]==key]
        if vals:
            ax.scatter([float(r["myopic"]) for r in vals],[float(r["frozen"]) for r in vals],
                       s=11,marker="os^D"[i],alpha=.65,facecolor=colors[i],linewidth=0)
        s=summaries[key]
        pt,lo,hi=[float(s[k]) for k in ("relative_mean_change_pct","relative_ci95_low_pct","relative_ci95_high_pct")]
        bx.hlines(4-i,lo,hi, color=colors[i], lw=1.8)
        bx.plot(pt,4-i,marker="os^DD"[i],color=colors[i],ms=5.3)
        bx.text(47,4-i,f"{pt:+.2f}%",ha="right",va="center",fontsize=8.4,
                weight="bold" if key=="all" else "normal",color=colors[i])
    top=max(max(float(row[key]) for row in raw) for key in ["myopic","frozen"])
    limit=50*np.ceil(top/50)
    ax.set(xlim=(0,limit),ylim=(0,limit),xlabel="Myopic expected cost",ylabel="Frozen rule expected cost")
    ax.grid()
    bx.set(ylim=(-.64,4.64),xlim=(-22,48),yticks=[4,3,2,1,0],
           yticklabels=["Profile 1","Profile 2","Profile 3","Profile 4","Pooled"],
           xticks=[-20,-10,0,10,20,30],xlabel="Frozen relative to myopic (%)")
    bx.spines["left"].set_visible(False)
    bx.axhline(.53,color=HAIR,lw=.7)
    save(fig,"production-transfer")


if __name__ == "__main__":
    matches = list(pairs())
    label_effects(matches)
    order_paths(matches)
    profiles()
