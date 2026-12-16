"""Rebuild the two repeat-1000 figures from the benchmark comparison."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "eval/runs/react-dev100-gpt6-sol-20261213/comparison.csv"
MODELS = {"gpt-6-sol": ("GPT-6 Sol", "#245487"),
          "gpt-6-luna": ("GPT-6 Luna", "#00816d"),
          "gpt-5.6-luna": ("GPT-5.6 Luna", "#b65120"),
          "none": ("No LLM", "#56585b")}
AGENT_COLORS = {"react": "#FF149D", "react-explore": "#A0FF00", "debate": "#00E7FF"}
METHODS = {"one_call": ("Single request", "o"), "batch_filter": ("Batch filter", "s"),
           "react": ("ReAct", "^"), "react-explore": ("Exploration", "D"),
           "debate": ("Debate", "P"), "bm25_top10": ("BM25", "X")}


def draw(rows, speed):
    fig = plt.figure(figsize=(8.6, 3.65))
    grid = fig.add_gridspec(1, 2, left=.10, right=.78, bottom=.20, top=.97,
                            width_ratios=(6.3, 1), wspace=.06)
    ax = fig.add_subplot(grid[0] if speed else grid[:])
    far = fig.add_subplot(grid[1], sharey=ax) if speed else None
    axes = [ax, far] if speed else [ax]
    for panel in axes:
        panel.set_axisbelow(True)
        panel.grid(axis="y", color=".86", linewidth=.55)
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_ylim(.42, .90)
        panel.yaxis.set_major_locator(FixedLocator([.45,.50,.55,.60,.65,.70,.75,.80,.85,.90]))
        panel.tick_params(length=3, width=.7)
    ax.set_ylabel("Mean relevance@10")
    if speed:
        ax.set_xscale("log")
        ax.set_xlim(2.5, 245)
        ax.set_xticks([3,5,10,20,50,100,200], ["3","5","10","20","50","100","200"])
        far.set_xscale("log")
        far.set_xlim(78000,131000)
        far.set_xticks([100000], ["100k"])
        far.spines["left"].set_visible(False)
        far.tick_params(axis="y", left=False, labelleft=False)
        for panel, side in ((ax,1),(far,0)):
            panel.plot([side], [0], marker=[(-.65,-1),(.65,1)], markersize=8,
                       color=".25", mew=.8, transform=panel.transAxes, clip_on=False)
        xlabel = "Speed (digests per hour)"
    else:
        ax.set_xscale("symlog", linthresh=.01, linscale=.65)
        ax.set_xlim(-.003,4)
        ticks=[0,.01,.03,.1,.3,1,3]
        ax.set_xticks(ticks, ["0","0.01","0.03","0.1","0.3","1","3"])
        xlabel = "Uncached model cost (USD per digest)"
    for panel in axes:
        panel.xaxis.set_minor_locator(NullLocator())
    for r in rows:
        model, method = r["model"], r["method"]
        x = (600 / float(r["repeat_minutes_per_10"]) if speed
             else float(r["repeat_uncached_usd_per_digest"]))
        panel = far if speed and method == "bm25_top10" else ax
        agent = method in AGENT_COLORS
        color = AGENT_COLORS.get(method, MODELS[model][1])
        panel.errorbar(x, float(r["repeat_mean"]), yerr=float(r["repeat_sample_sd"]),
                       fmt=METHODS[method][1], color=color, markersize=9 if agent else 6,
                       mec="#202431" if agent else "white", mew=.9 if agent else .65,
                       elinewidth=1.6 if agent else 1.0, capsize=3, zorder=5 if agent else 3)
        if (model, method) == ("gpt-6-sol", "one_call"):
            panel.annotate("", xy=(x, float(r["repeat_mean"])), xytext=(-58, 46),
                           textcoords="offset points", zorder=6,
                           arrowprops=dict(arrowstyle="simple,tail_width=0.34,head_width=1,head_length=0.88",
                                           facecolor="#ff242b", edgecolor="black",
                                           lw=1.5, mutation_scale=18, shrinkB=5))
    fig.text(.44,.07,xlabel,ha="center",fontsize=12)
    model_keys=[Line2D([],[],color=color,lw=3,label=name) for name,color in MODELS.values()]
    agent_keys=[Line2D([],[],marker=METHODS[m][1],linestyle="",markerfacecolor=c,
                       markeredgecolor="#202431",label=METHODS[m][0],markersize=8)
                for m,c in AGENT_COLORS.items()]
    method_keys=[Line2D([],[],marker=m,linestyle="",color=".20",label=name,markersize=6)
                 for method,(name,m) in METHODS.items() if method not in AGENT_COLORS]
    for keys,title,top in ((agent_keys,"M3 agents (Sol)",.99),
                           (model_keys,"Baseline model",.65),
                           (method_keys,"Baseline method",.27)):
        fig.legend(handles=keys,title=title,loc="upper left",bbox_to_anchor=(.80,top),
                   frameon=False,alignment="left",handlelength=1.25,borderaxespad=0,
                   labelspacing=.24)
    fig.savefig(HERE / ("repeat-1000-speed.pdf" if speed else "repeat-1000-cost.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    mpl.rcParams.update({"font.family":"DejaVu Serif","font.size":10.5,"axes.linewidth":.75,
                         "legend.fontsize":9.2,"legend.title_fontsize":10,"pdf.fonttype":42})
    with DATA.open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==10 and all(int(row["repeat_n"])==10 for row in rows)
    for speed in (False,True):
        draw(rows,speed)
