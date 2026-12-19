"""Extra figures: class distribution by year, and random vs month-matched vs time-aware per feature group.
Usage: python3 figs_extra.py <clean.parquet> <bias_5seeds.csv> <table_stream.csv> <out dir>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOTS = ["#257de0", "#f47230", "#00b894"]
INK, INK2 = "#191919", "#666666"
d = pd.read_parquet(sys.argv[1]); bias = pd.read_csv(sys.argv[2]); st = pd.read_csv(sys.argv[3], index_col=0); out = sys.argv[4]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)


# 1) apps per year and class
c = pd.crosstab(d["date"].dt.year, d["Malware"]).reindex(range(2008, 2021), fill_value=0)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(c)); w = 0.38
for i, (k, lab) in enumerate([(0, "Benign"), (1, "Malware")]):
    ax.bar(x + (i - 0.5) * (w + 0.02), c[k], w, color=SLOTS[i], label=lab)
ax.axvline(3.5, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
ax.set_ylim(0, c.values.max() * 1.15); ytop = c.values.max() * 1.13
ax.text(3.3, ytop, "initial training", ha="right", va="top", fontsize=8, color=INK2)
ax.text(3.7, ytop, "test period (quarterly)", ha="left", va="top", fontsize=8, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(c.index)
ax.set_ylabel("Apps (HighestModDate year)", color=INK2, fontsize=9)
ax.set_title("KronoDroid real-device apps per year after cleaning", loc="left", fontsize=10, color=INK)
style(ax); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
fig.tight_layout(); fig.savefig(f"{out}/fig_year_distribution.pdf"); fig.savefig(f"{out}/fig_year_distribution.png", dpi=200)

# 3) random split vs month-matched vs time-aware, per feature group
b = bias.groupby(["data", "input"]).F1.mean()
groups = [("Static", "static"), ("Dynamic", "dynamic"), ("Hybrid", "hybrid(all)")]
rows = {
    "Random split": [b[("original", g)] for _, g in groups],
    "Month-matched random split": [b[("time-matched", g)] for _, g in groups],
    "Time-aware, no update (AUT)": [st.loc[f"{k} / none", "AUT_mean"] for k in ("static", "dynamic", "hybrid")],
}
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(groups)); w = 0.26
for i, (lab, v) in enumerate(rows.items()):
    xs = x + (i - 1) * (w + 0.02)
    ax.bar(xs, v, w, color=SLOTS[i], label=lab)
    for xx, vv in zip(xs, v):
        ax.text(xx, vv + 0.015, f"{vv:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([g for g, _ in groups], color=INK)
ax.set_ylim(0, 1.08); ax.set_ylabel("F1", color=INK2, fontsize=9)
ax.set_title("Same features, three evaluation protocols (mean of 5 seeds)", loc="left", fontsize=10, color=INK)
style(ax); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=INK)
fig.tight_layout(); fig.savefig(f"{out}/fig_protocols.pdf"); fig.savefig(f"{out}/fig_protocols.png", dpi=200)
print("ok")
