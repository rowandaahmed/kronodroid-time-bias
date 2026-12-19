"""Quantify the time/label confound in KronoDroid and the effect of time-matched sampling.

Usage: python3 bias.py <clean.parquet>
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prep import feature_groups  # noqa: E402


def cv_auc(X, y, seed=0):
    aucs, f1s = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=300, verbose=-1, random_state=seed).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p)); f1s.append(f1_score(y[te], p > 0.5))
    return np.mean(aucs), np.std(aucs), np.mean(f1s)


def time_matched(d, seed=0, freq="M"):
    """Within each period (default: month) keep equal benign/malware counts, so the period carries no label signal."""
    rng = np.random.default_rng(seed)
    q = d["date"].dt.to_period(freq)
    keep = []
    for _, idx in d.groupby(q).groups.items():
        sub = d.loc[idx]
        b, m = sub.index[sub.Malware == 0], sub.index[sub.Malware == 1]
        n = min(len(b), len(m))
        if n == 0:
            continue
        keep += list(rng.choice(b, n, replace=False)) + list(rng.choice(m, n, replace=False))
    return d.loc[sorted(keep)].reset_index(drop=True)


def main(path, seed=0):
    d = pd.read_parquet(path)
    g = feature_groups(list(d.columns))
    g = {k: [c for c in v if c in d.columns and c != "date"] for k, v in g.items()}
    sets = {"hybrid(all)": sum(g.values(), []), "static": g["static"], "dynamic": g["dynamic"]}
    rows = []
    for name, data in [("original", d), ("time-matched", time_matched(d, seed))]:
        y = data.Malware.values
        t = (data["date"] - pd.Timestamp("2008-01-01")).dt.days.to_frame("days")
        a, s, f = cv_auc(t, y, seed)
        rows.append((name, len(data), "date only", a, s, f))
        for fs, cols in sets.items():
            a, s, f = cv_auc(data[cols], y, seed)
            rows.append((name, len(data), fs, a, s, f))
        # how well the features reveal the period (era proxy): predict post-2011 from features
        era = (data["date"].dt.year >= 2012).astype(int).values
        if len(set(era)) > 1:
            a, s, f = cv_auc(data[sets["hybrid(all)"]], era, seed)
            rows.append((name, len(data), "features -> period (>=2012)", a, s, f))
    out = pd.DataFrame(rows, columns=["data", "n", "input", "AUC_mean", "AUC_std", "F1"]).assign(seed=seed)
    print(out.to_string(index=False, float_format="%.4f"))
    return out


if __name__ == "__main__":
    seeds = range(int(sys.argv[2])) if len(sys.argv) > 2 else [0]
    allr = pd.concat([main(sys.argv[1], s) for s in seeds])
    if len(sys.argv) > 3:
        allr.to_csv(sys.argv[3], index=False)
