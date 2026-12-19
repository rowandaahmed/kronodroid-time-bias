"""Time-aware evaluation and drift-aware continual updating (LightGBM backbone).

Protocol (TESSERACT-style):
  * train on everything dated before 2012-01-01, then test quarter by quarter (2012Q1..2020Q2);
  * training data always precedes test data;
  * each quarter is scored at a fixed 10% malware prevalence (sample weights), so the
    shifting class ratio over time cannot inflate or deflate the numbers;
  * AUT = mean F1 over the quarters.

Strategies:
  none        no update after initial training
  full        retrain every quarter with ALL labels of the quarter (oracle, 100% labels)
  uncert      every quarter, label the `budget` most uncertain samples, retrain
  drift       label + retrain only when an unsupervised drift score passes a threshold
  seg-drift   proposed: per-segment drift scores; one expert per segment (static, dynamic,
              summary+metadata) plus a stacking learner; only the drifted experts are
              retrained, with labels chosen by the uncertainty of the drifted expert(s)

Usage: python3 stream.py <clean.parquet> <out.csv> [budget=0.05] [tau=0.75] [seed=0]
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prep import feature_groups  # noqa: E402

PREV = 0.10
P = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)


def fit(X, y, seed):
    return lgb.LGBMClassifier(random_state=seed, **P).fit(X, y)


def score(y, p):
    pm = y.mean()
    if pm in (0, 1):
        return np.nan, np.nan
    w = np.where(y == 1, PREV / pm, (1 - PREV) / (1 - pm))
    return f1_score(y, p > 0.5, sample_weight=w), roc_auc_score(y, p)


def drift_auc(ref, cur, seed):
    """Domain-classifier drift score: AUC of telling reference from current samples (0.5 = no drift)."""
    n = min(len(ref), len(cur), 3000)
    rng = np.random.default_rng(seed)
    a = ref.iloc[rng.choice(len(ref), n, replace=False)]
    b = cur.iloc[rng.choice(len(cur), n, replace=False)]
    X = pd.concat([a, b]); y = np.r_[np.zeros(n), np.ones(n)]
    idx = rng.permutation(2 * n); X, y = X.iloc[idx], y[idx]
    h = n
    m = lgb.LGBMClassifier(n_estimators=100, verbose=-1, random_state=seed, n_jobs=4).fit(X.iloc[:h], y[:h])
    return roc_auc_score(y[h:], m.predict_proba(X.iloc[h:])[:, 1])


class SegExperts:
    def __init__(self, segs, seed):
        self.segs, self.seed = segs, seed
        self.experts, self.meta = {}, None

    def _oof(self, X):
        return np.column_stack([self.experts[s].predict_proba(X[c])[:, 1] for s, c in self.segs.items()])

    def fit(self, X, y, only=None):
        for s, c in self.segs.items():
            if only is None or s in only:
                self.experts[s] = fit(X[c], y, self.seed)
        # meta-learner on a held-out slice (last 20% in time order) to avoid stacking on train fits
        k = int(len(X) * 0.8)
        tmp = {s: fit(X[c].iloc[:k], y[:k], self.seed) for s, c in self.segs.items()} if self.meta is None else None
        if tmp is not None:
            Z = np.column_stack([tmp[s].predict_proba(X[c].iloc[k:])[:, 1] for s, c in self.segs.items()])
            self.meta = LogisticRegression(max_iter=1000).fit(Z, y[k:])
        else:
            self.meta = LogisticRegression(max_iter=1000).fit(self._oof(X.iloc[k:]), y[k:])
        return self

    def predict_proba(self, X):
        return self.meta.predict_proba(self._oof(X))[:, 1]

    def expert_proba(self, X, s):
        return self.experts[s].predict_proba(X[self.segs[s]])[:, 1]


def run(d, strategy, budget, tau, seed, fs="hybrid"):
    g = feature_groups(list(d.columns))
    g = {k: [c for c in v if c in d.columns and c != "date"] for k, v in g.items()}
    segs = {"static": g["static"], "dynamic": g["dynamic"], "context": g["summary"] + g["metadata"]}
    feats = {"hybrid": sum(segs.values(), []), "static": segs["static"], "dynamic": segs["dynamic"]}[fs]
    rng = np.random.default_rng(seed)
    q = d["date"].dt.to_period("Q")
    train_idx = list(d.index[d["date"] < "2012-01-01"])
    quarters = [p for p in sorted(q.unique()) if pd.Period("2012Q1") <= p <= pd.Period("2020Q2")]
    X, y = d[feats], d["Malware"].values

    model = fit(X.loc[train_idx], y[train_idx], seed)
    experts = {sn: fit(X.loc[train_idx, segs[sn]], y[train_idx], seed) for sn in ("static", "dynamic")} \
        if strategy in ("seg-drift", "seg-select") else {}
    prev_idx, hist, base_sig = [], [], np.inf
    rows = []
    for p in quarters:
        idx = list(d.index[q == p])
        Xq, yq = X.loc[idx], y[idx]
        prob = model.predict_proba(Xq)[:, 1]
        f1, auc = score(yq, prob)
        n_lab, retrained, dsc = 0, [], {}
        k = max(1, int(budget * len(idx)))
        if strategy == "full":
            train_idx += idx; n_lab = len(idx)
            model = fit(X.loc[train_idx], y[train_idx], seed); retrained = ["all"]
        elif strategy == "uncert":
            pick = np.array(idx)[np.argsort(np.abs(prob - 0.5))[:k]]
            train_idx += list(pick); n_lab = k
            model = fit(X.loc[train_idx], y[train_idx], seed); retrained = ["all"]
        elif strategy == "random":
            pick = rng.choice(idx, k, replace=False)
            train_idx += list(pick); n_lab = k
            model = fit(X.loc[train_idx], y[train_idx], seed); retrained = ["all"]
        elif strategy == "seg-select":
            # proposed selection: every quarter, label where the static and dynamic experts disagree
            # most, weighted by the hybrid model's uncertainty
            ps = experts["static"].predict_proba(Xq[segs["static"]])[:, 1]
            pd_ = experts["dynamic"].predict_proba(Xq[segs["dynamic"]])[:, 1]
            dis = np.abs(ps - pd_)
            dsc["disagree"] = float((dis > 0.5).mean())
            pick = np.array(idx)[np.argsort(-(dis + 2 * (0.5 - np.abs(prob - 0.5))))[:k]]
            train_idx += list(pick); n_lab = k
            model = fit(X.loc[train_idx], y[train_idx], seed)
            for sn in ("static", "dynamic"):
                experts[sn] = fit(X.loc[train_idx, segs[sn]], y[train_idx], seed)
            retrained = ["all"]
        elif strategy == "drift":
            # unsupervised domain-classifier drift between this quarter and the previous one
            dsc["all"] = drift_auc(X.loc[prev_idx, feats], Xq, seed) if prev_idx else 0.5
            hist.append(dsc["all"])
            if len(hist) < 3 or dsc["all"] > np.mean(hist[:-1]) + np.std(hist[:-1]):
                pick = np.array(idx)[np.argsort(np.abs(prob - 0.5))[:k]]
                train_idx += list(pick); n_lab = k
                model = fit(X.loc[train_idx], y[train_idx], seed); retrained = ["all"]
        elif strategy == "seg-drift":
            # proposed: disagreement between the static and dynamic experts as a label-free drift signal
            ps = experts["static"].predict_proba(Xq[segs["static"]])[:, 1]
            pd_ = experts["dynamic"].predict_proba(Xq[segs["dynamic"]])[:, 1]
            dis = np.abs(ps - pd_)
            dsc["disagree"] = float((dis > 0.5).mean())
            dsc["uncert"] = float((np.abs(prob - 0.5) < 0.3).mean())
            sig = dsc["disagree"] + dsc["uncert"]
            hist.append(sig)
            if len(hist) < 3 or sig > np.mean(hist[:-1]) + 0.5 * np.std(hist[:-1]) or sig > base_sig * 1.5:
                kk = k
                pick = np.array(idx)[np.argsort(-(dis + (0.5 - np.abs(prob - 0.5))))[:kk]]
                train_idx += list(pick); n_lab = kk
                model = fit(X.loc[train_idx], y[train_idx], seed)
                for sn in ("static", "dynamic"):
                    experts[sn] = fit(X.loc[train_idx, segs[sn]], y[train_idx], seed)
                retrained = ["all"]
                base_sig = sig
        prev_idx = idx
        rows.append(dict(strategy=strategy, fs=fs, budget=budget, seed=seed, quarter=str(p), n=len(idx),
                         malware_share=float(yq.mean()), f1_at10=f1, auc=auc, labels=n_lab,
                         retrained="+".join(retrained), **{f"drift_{s}": v for s, v in dsc.items()}))
    return pd.DataFrame(rows)


STRATS = ["none", "full", "random", "uncert", "drift", "seg-drift", "seg-select"]


def main(path, out, budget=0.05, tau=0.75, seed=0):
    d = pd.read_parquet(path)
    res = pd.concat([run(d, s, budget, tau, seed) for s in STRATS])
    res.to_csv(out, index=False)
    summ = res.groupby("strategy").agg(AUT_F1=("f1_at10", "mean"), mean_AUC=("auc", "mean"),
                                       labels=("labels", "sum"),
                                       retrains=("retrained", lambda r: (r != "").sum()))
    summ["label_share"] = summ["labels"] / res.groupby("strategy")["n"].sum()
    print(summ.to_string(float_format="%.4f"))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], *(float(x) for x in a[3:5]), *(int(x) for x in a[5:6]))
