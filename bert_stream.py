"""Hybrid-tokenized BERT under the same time-aware continual protocol (needs a GPU).

Each app becomes:
  [CLS] [STATIC] PERM_x ... [SEP] [DYNAMIC] CALL_y ... [SEP] [CONTEXT] NAME_BINk ... [SEP]
Every permission / syscall / context bin is ONE added vocabulary token (no sub-word splitting),
so sequences stay short (check the printed length statistics; nothing should be truncated).
Dynamic calls are ordered by frequency (most used first) so that truncation, if any, drops rare calls.

Segment heads: mean-pooled token states of the STATIC and DYNAMIC segments each feed a small
head; their disagreement is the proposed selection signal (same as contrast.py "segdis").

Usage:
  python bert_stream.py --data clean.parquet --out res.csv --selector segdis --budget 0.01 --seed 0
  options: --model bert-base-uncased | prajjwal1/bert-small (faster) ; --epochs0 3 ; --tiny (CPU smoke test)
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prep import feature_groups  # noqa: E402
from stream import score  # noqa: E402

N_BINS = 5


def build_tokens(d, g):
    ctx = g["summary"] + g["metadata"]
    train = d["date"] < "2012-01-01"
    edges = {c: np.unique(np.quantile(d.loc[train, c], np.linspace(0, 1, N_BINS + 1)[1:-1])) for c in ctx}
    S, D, C = d[g["static"]].to_numpy(), d[g["dynamic"]].to_numpy(), d[ctx].to_numpy()
    seqs, seg = [], []
    for i in range(len(d)):
        st = ["[STATIC]"] + [f"PERM_{g['static'][j]}" for j in np.nonzero(S[i] > 0)[0]] + ["[SEP]"]
        act = np.nonzero(D[i] > 0)[0]
        act = act[np.argsort(-D[i][act])]
        dy = ["[DYNAMIC]"] + [f"CALL_{g['dynamic'][j]}" for j in act] + ["[SEP]"]
        cx = ["[CONTEXT]"] + [f"{c}_B{int(np.searchsorted(edges[c], C[i, j], side='right'))}"
                              for j, c in enumerate(ctx)] + ["[SEP]"]
        seqs.append(["[CLS]"] + st + dy + cx)
        seg.append([0] + [1] * len(st) + [2] * len(dy) + [3] * len(cx))
    return seqs, seg


class Model(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        h = bert.config.hidden_size
        self.head = nn.Linear(h, 1)
        self.aux = nn.ModuleList([nn.Linear(h, 1), nn.Linear(h, 1)])  # static, dynamic

    def forward(self, ids, att, seg):
        hs = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
        out = self.head(hs[:, 0]).squeeze(1)
        aux = []
        for k, s in enumerate((1, 2)):
            m = ((seg == s) & (att == 1)).float().unsqueeze(-1)
            aux.append(self.aux[k]((hs * m).sum(1) / m.sum(1).clamp(min=1)).squeeze(1))
        return out, aux


def batches(idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def encode(b, ids_all, seg_all, maxlen, dev):
    L = min(maxlen, max(len(ids_all[i]) for i in b))
    ids = torch.zeros(len(b), L, dtype=torch.long); att = torch.zeros_like(ids); seg = torch.zeros_like(ids)
    for r, i in enumerate(b):
        t = ids_all[i][:L]; ids[r, :len(t)] = torch.tensor(t); att[r, :len(t)] = 1
        seg[r, :len(t)] = torch.tensor(seg_all[i][:L])
    return ids.to(dev), att.to(dev), seg.to(dev)


def train(model, opt, idx, y, ids_all, seg_all, a, rng, dev, epochs):
    pw = torch.tensor((1 - y[idx].mean()) / max(y[idx].mean(), 1e-3), device=dev)
    model.train()
    for _ in range(epochs):
        for b in batches(idx, a.bs, True, rng):
            ids, att, seg = encode(b, ids_all, seg_all, a.maxlen, dev)
            yt = torch.tensor(y[b], dtype=torch.float32, device=dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                out, aux = model(ids, att, seg)
                loss = F.binary_cross_entropy_with_logits(out.float(), yt, pos_weight=pw)
                loss = loss + 0.3 * sum(F.binary_cross_entropy_with_logits(x.float(), yt, pos_weight=pw) for x in aux)
            opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def predict(model, idx, ids_all, seg_all, a, dev):
    model.eval(); P, A0, A1 = [], [], []
    for b in batches(idx, a.bs * 2, False, None):
        ids, att, seg = encode(b, ids_all, seg_all, a.maxlen, dev)
        out, aux = model(ids, att, seg)
        P.append(torch.sigmoid(out).float().cpu()); A0.append(torch.sigmoid(aux[0]).float().cpu())
        A1.append(torch.sigmoid(aux[1]).float().cpu())
    return torch.cat(P).numpy(), torch.cat(A0).numpy(), torch.cat(A1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--selector", default="segdis", choices=["none", "uncert", "segdis", "random"])
    ap.add_argument("--budget", type=float, default=0.01); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="bert-base-uncased"); ap.add_argument("--epochs0", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--replay", type=int, default=8000, help="old samples replayed at each update")
    ap.add_argument("--tiny", action="store_true", help="random tiny BERT on a data subset, for a CPU smoke test")
    a = ap.parse_args()
    from transformers import AutoTokenizer, BertConfig, BertModel, AutoModel

    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = pd.read_parquet(a.data)
    if a.tiny:
        d = d.sample(4000, random_state=0).sort_values("date").reset_index(drop=True)
    g = feature_groups(list(d.columns))
    seqs, seg_all = build_tokens(d, g)
    lens = np.array([len(s) for s in seqs])
    print(f"sequence length: mean={lens.mean():.0f} p95={np.percentile(lens, 95):.0f} max={lens.max()} "
          f"truncated(>{a.maxlen})={(lens > a.maxlen).mean():.2%}")
    vocab = sorted({t for s in seqs for t in s} - {"[CLS]", "[SEP]"})
    if a.tiny:
        tok = None
        base = {t: i for i, t in enumerate(["[PAD]", "[CLS]", "[SEP]"] + vocab)}
        bert = BertModel(BertConfig(vocab_size=len(base), hidden_size=64, num_hidden_layers=2,
                                    num_attention_heads=2, intermediate_size=128, max_position_embeddings=a.maxlen))
        ids_all = [[base[t] for t in s] for s in seqs]
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.add_tokens(vocab, special_tokens=True)  # each domain token stays whole
        bert = AutoModel.from_pretrained(a.model)
        bert.resize_token_embeddings(len(tok))
        ids_all = [tok.convert_tokens_to_ids(s) for s in seqs]
    model = Model(bert).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5 if not a.tiny else 1e-3, weight_decay=0.01)
    y = d["Malware"].to_numpy()
    q = d["date"].dt.to_period("Q")
    tr = list(np.where(d["date"] < "2012-01-01")[0])
    train(model, opt, tr, y, ids_all, seg_all, a, rng, dev, a.epochs0)
    rows = []
    for p in [p for p in sorted(q.unique()) if pd.Period("2012Q1") <= p <= pd.Period("2020Q2")]:
        idx = np.where(q == p)[0]
        if len(idx) == 0:
            continue
        prob, ps, pd_ = predict(model, idx, ids_all, seg_all, a, dev)
        f1, auc = score(y[idx], prob)
        k = 0 if a.selector == "none" else max(1, int(a.budget * len(idx)))
        if k:
            s = {"uncert": -np.abs(prob - 0.5), "segdis": np.abs(ps - pd_) + 2 * (0.5 - np.abs(prob - 0.5)),
                 "random": rng.random(len(idx))}[a.selector]
            new = list(idx[np.argsort(-s)[:k]])
            old = list(rng.choice(tr, min(a.replay, len(tr)), replace=False))
            tr += new
            train(model, opt, new * 3 + old, y, ids_all, seg_all, a, rng, dev, 1)
        rows.append(dict(model=a.model, selector=a.selector, budget=a.budget, seed=a.seed, quarter=str(p),
                         n=len(idx), f1_at10=f1, auc=auc, labels=k))
        print(rows[-1], flush=True)
    r = pd.DataFrame(rows); r.to_csv(a.out, index=False)
    print(f"AUT_F1={r.f1_at10.mean():.4f} AUC={r.auc.mean():.4f} labels={r.labels.sum()}")


if __name__ == "__main__":
    main()
