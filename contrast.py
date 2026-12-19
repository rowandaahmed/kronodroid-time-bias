"""Continual active learning with a segment-structured contrastive encoder (CPU-friendly MLP).

The encoder mirrors the hybrid tokenization: one sub-encoder per segment
(static permissions/intents, dynamic syscalls, context = summary + metadata), fused into one
embedding. Training loss = BCE + hierarchical supervised contrastive loss
(benign vs malware, and malware family; family is a training signal only, never an input).
Each segment also has an auxiliary head, so static/dynamic disagreement is available
for sample selection.

Same protocol as stream.py: train < 2012, test 2012Q1..2020Q2 per quarter, F1 at 10% prevalence.

Usage: python3 contrast.py <clean.parquet> <out.csv> <variant> <selector> <budget> <seed>
  variant:  seg | flat
  selector: uncert | segdis | random | none
"""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prep import feature_groups  # noqa: E402
from stream import score  # noqa: E402

torch.set_num_threads(4)


class Enc(nn.Module):
    def __init__(self, dims, variant, h=128, e=64):
        super().__init__()
        self.variant = variant
        if variant == "seg":
            self.subs = nn.ModuleList([nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1),
                                                     nn.Linear(h, e)) for d in dims])
            self.aux = nn.ModuleList([nn.Linear(e, 1) for _ in dims])
            fin = e * len(dims)
        else:
            self.subs = nn.ModuleList([nn.Sequential(nn.Linear(sum(dims), h * 2), nn.ReLU(), nn.Dropout(0.1),
                                                     nn.Linear(h * 2, e * len(dims)))])
            fin = e * len(dims)
        self.dims = dims
        self.fuse = nn.Sequential(nn.ReLU(), nn.Linear(fin, h), nn.ReLU(), nn.Linear(h, e))
        self.head = nn.Linear(e, 1)

    def forward(self, x):
        if self.variant == "seg":
            parts = torch.split(x, self.dims, dim=1)
            zs = [s(p) for s, p in zip(self.subs, parts)]
            aux = [a(F.relu(z)).squeeze(1) for a, z in zip(self.aux, zs)]
            z = torch.cat(zs, 1)
        else:
            z, aux = self.subs[0](x), []
        emb = self.fuse(z)
        return emb, self.head(emb).squeeze(1), aux


def supcon(emb, y, fam, t=0.2):
    """Hierarchical supervised contrastive: same class = positive, same family = double weight."""
    z = F.normalize(emb, dim=1)
    sim = z @ z.T / t
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool)
    pos = (y[:, None] == y[None, :]).float() + ((fam[:, None] == fam[None, :]) & (y[:, None] == 1)).float()
    pos = pos.masked_fill(eye, 0)
    logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1, keepdim=True)
    w = pos.sum(1).clamp(min=1)
    return -((pos * logp).sum(1) / w).mean()


def train(model, X, y, fam, epochs, seed, lam=0.5, lr=1e-3):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt, ft = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(fam)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    model.train()
    for _ in range(epochs):
        for b in torch.randperm(len(Xt), generator=g).split(512):
            emb, logit, aux = model(Xt[b])
            loss = F.binary_cross_entropy_with_logits(logit, yt[b], pos_weight=pw)
            loss = loss + sum(F.binary_cross_entropy_with_logits(a, yt[b], pos_weight=pw) for a in aux) * 0.3
            loss = loss + lam * supcon(emb, yt[b], ft[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    _, logit, aux = model(torch.tensor(X, dtype=torch.float32))
    return torch.sigmoid(logit).numpy(), [torch.sigmoid(a).numpy() for a in aux]


def main(path, out, variant, selector, budget, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    d = pd.read_parquet(path)
    g = feature_groups(list(d.columns))
    segs = [g["static"], g["dynamic"], g["summary"] + g["metadata"]]
    cols = sum(segs, [])
    X = d[cols].to_numpy(np.float32)
    X[:, len(segs[0]):] = np.log1p(np.clip(X[:, len(segs[0]):], 0, None))
    y = d["Malware"].to_numpy(np.int64)
    fam = pd.factorize(d["family"])[0]
    q = d["date"].dt.to_period("Q")
    tr = np.where(d["date"] < "2012-01-01")[0].tolist()
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6  # scaling fitted on the initial training period only
    X = (X - mu) / sd
    model = train(Enc([len(s) for s in segs], variant), X[tr], y[tr], fam[tr], 15, seed)
    rng = np.random.default_rng(seed)
    rows = []
    for p in [p for p in sorted(q.unique()) if pd.Period("2012Q1") <= p <= pd.Period("2020Q2")]:
        idx = np.where(q == p)[0]
        prob, aux = predict(model, X[idx])
        f1, auc = score(y[idx], prob)
        k = max(1, int(budget * len(idx))) if selector != "none" else 0
        if k:
            if selector == "uncert":
                s = -np.abs(prob - 0.5)
            elif selector == "segdis":
                s = np.abs(aux[0] - aux[1]) + 2 * (0.5 - np.abs(prob - 0.5))
            else:
                s = rng.random(len(idx))
            pick = idx[np.argsort(-s)[:k]]
            tr += pick.tolist()
            # fine-tune on all labelled data so far (replay of old data + new labels)
            model = train(model, X[tr], y[tr], fam[tr], 2, seed, lr=5e-4)
        rows.append(dict(variant=variant, selector=selector, budget=budget, seed=seed, quarter=str(p),
                         n=len(idx), f1_at10=f1, auc=auc, labels=k))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(f"{variant}/{selector}/b={budget}/s={seed}: AUT_F1={r.f1_at10.mean():.4f} "
          f"AUC={r.auc.mean():.4f} labels={r.labels.sum()}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], float(a[5]), int(a[6]))
