"""Paired Wilcoxon signed-rank tests across quarters (per-quarter F1 averaged over seeds).
Usage: python3 stats.py <grid dir>"""
import glob, sys
import pandas as pd
from scipy.stats import wilcoxon

r = pd.concat([pd.read_csv(f) for f in glob.glob(f"{sys.argv[1]}/*.csv")])
r["cfg"] = r["fs"] + "/" + r["strategy"] + "/" + r["budget"].astype(str)
q = r.groupby(["cfg", "quarter"])["f1_at10"].mean().unstack(0)
PAIRS = [("hybrid/uncert/0.01", "hybrid/random/0.05"), ("hybrid/uncert/0.01", "hybrid/random/0.01"),
         ("hybrid/uncert/0.05", "hybrid/random/0.05"), ("hybrid/full/1.0", "hybrid/uncert/0.05"),
         ("hybrid/uncert/0.01", "hybrid/drift/0.05"), ("hybrid/none/0.0", "static/none/0.0"),
         ("hybrid/none/0.0", "dynamic/none/0.0"), ("static/none/0.0", "dynamic/none/0.0")]
rows = []
for a, b in PAIRS:
    if a in q and b in q:
        x = q[[a, b]].dropna()
        st = wilcoxon(x[a], x[b])
        rows.append(dict(A=a, B=b, quarters=len(x), mean_diff=(x[a] - x[b]).mean(),
                         A_wins=int((x[a] > x[b]).sum()), p=st.pvalue))
out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format="%.4g"))
