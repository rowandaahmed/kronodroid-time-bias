"""Summary table and figures from the 5-seed grid.
Usage: python3 figs.py <grid dir> <out dir>"""
import glob, os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated default order
INK, INK2 = "#191919", "#666666"

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
r = pd.concat([pd.read_csv(f) for f in glob.glob(f"{src}/*.csv")])
r["cfg"] = r["fs"] + " / " + r["strategy"] + r["budget"].map(lambda b: "" if b in (0, 1.0) else f" {b:.0%}")

per_seed = r.groupby(["cfg", "seed"]).agg(aut=("f1_at10", "mean"), auc=("auc", "mean"), labels=("labels", "sum"),
                                         n=("n", "sum")).reset_index()
tab = per_seed.groupby("cfg").agg(AUT_mean=("aut", "mean"), AUT_sd=("aut", "std"), AUC_mean=("auc", "mean"),
                                  AUC_sd=("auc", "std"), labels=("labels", "mean"), n=("n", "mean"),
                                  seeds=("seed", "nunique"))
tab["label_share"] = tab["labels"] / tab["n"]
tab = tab.drop(columns="n").sort_values("AUT_mean", ascending=False)
tab.to_csv(f"{out}/table_stream.csv")
print(tab.to_string(float_format="%.4f"))


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 at 10% malware", color=INK2, fontsize=9)


def lines(cfgs, labels, fname, title):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    qs = sorted(r["quarter"].unique())
    for i, (c, lab) in enumerate(zip(cfgs, labels)):
        s = r[r.cfg == c].groupby("quarter")["f1_at10"]
        m, sd = s.mean().reindex(qs), s.std().reindex(qs).fillna(0)
        x = range(len(qs))
        ax.fill_between(x, m - sd, m + sd, color=SLOTS[i], alpha=0.15, linewidth=0)
        ax.plot(x, m, color=SLOTS[i], linewidth=2, label=lab)
    ax.set_xticks(range(0, len(qs), 4)); ax.set_xticklabels(qs[::4], rotation=0)
    style(ax, title)
    ax.legend(frameon=False, fontsize=8, ncol=len(cfgs), loc="lower left", labelcolor=INK)
    fig.tight_layout(); fig.savefig(f"{out}/{fname}.pdf"); fig.savefig(f"{out}/{fname}.png", dpi=200)


lines(["hybrid / none", "hybrid / random 5%", "hybrid / uncert 1%", "hybrid / uncert 5%", "hybrid / full"],
      ["No update", "Random 5%", "Uncertainty 1%", "Uncertainty 5%", "All labels"],
      "fig_strategies", "Hybrid LightGBM, trained before 2012 (mean ± sd over 5 seeds)")
lines(["static / none", "dynamic / none", "hybrid / none"], ["Static", "Dynamic", "Hybrid"],
      "fig_groups", "Feature groups without updates (mean ± sd over 5 seeds)")
