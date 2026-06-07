"""
train_policy.py -- Learn a block-ORDERING policy with REINFORCE (neural
combinatorial optimization).  Self-contained: needs only the slim dataset
(code/ml/data/*.json from make_dataset.py) + numpy + torch.  Runs locally and on
Google Colab (set device=cuda there).

Idea
----
A small MLP scores each block from per-block features; blocks are then placed in
descending-score order by a FEASIBLE-BY-CONSTRUCTION decoder (identical math to
the production solver's place_one -- disjoint footprints among co-present blocks).
The objective of the resulting layout is the (negative) reward.  We train the
scorer with REINFORCE using Plackett-Luce sampling and a greedy-rollout baseline.

Honest note: the decoder is pure-Python and CPU-bound -- it dominates runtime, so
the GPU mainly speeds the (tiny) net.  Keep instance sizes / step counts modest.

Usage
-----
    python code/ml/train_policy.py [steps] [k]          # local smoke / training
On Colab: upload code/ml/data/ + this file, then  !python train_policy.py 400 4
"""
import os, sys, json, glob, math, random
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ----- config (override via argv) -----
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4          # samples per step
LR = 3e-4
HIDDEN = 64
SEED = 0
TRAIN_INSTANCES = None     # None = all; or e.g. ["prob_1","prob_2",...]
EVAL_EVERY = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GAP, MAX_Y_CAND, MAX_X_CAND = 1, 12, 18

# =====================================================================
# Decoder (pure python; mirrors solver/myalgorithm.place_one on slim bbox data)
# =====================================================================
def _earliest_entry(release, proc, conf):
    a = release
    changed = True
    while changed:
        changed = False
        e = a + proc
        for (aj, ej) in conf:
            if a < ej and aj < e:
                a = ej; changed = True
    return a


def _place_one(inst, placed, bi):
    blk = inst["blocks"][bi]
    rel, due, proc = blk["release"], blk["due"], blk["proc"]
    prefs = blk["prefs"]; smax = max(prefs)
    bays = inst["bays"]; w1 = inst["weights"]["w1"]; w3 = inst["weights"]["w3"]
    bay_order = sorted(range(len(bays)), key=lambda j: prefs[j], reverse=True)

    best = None; best_score = float("inf")
    for bay in bay_order:
        W = bays[bay]["width"]; H = bays[bay]["height"]; rects = placed[bay]
        for oi, (minx, miny, maxx, maxy) in enumerate(blk["bb"]):
            x_lo = math.ceil(-minx); x_hi = math.floor(W - maxx)
            y_lo = math.ceil(-miny); y_hi = math.floor(H - maxy)
            if x_hi < x_lo or y_hi < y_lo:
                continue
            ys = {y_lo}
            for r in rects:
                yc = math.ceil(r[3] + GAP - miny)
                if y_lo <= yc <= y_hi:
                    ys.add(yc)
            for y_ref in sorted(ys)[:MAX_Y_CAND]:
                B = y_ref + miny; T = y_ref + maxy
                xs = {x_lo}
                for r in rects:
                    if B < r[3] and r[1] < T:
                        xc = math.ceil(r[2] + GAP - minx)
                        if x_lo <= xc <= x_hi:
                            xs.add(xc)
                for x_ref in sorted(xs)[:MAX_X_CAND]:
                    L = x_ref + minx; R = x_ref + maxx
                    conf = [(r[4], r[5]) for r in rects
                            if L < r[2] and r[0] < R and B < r[3] and r[1] < T]
                    a = _earliest_entry(rel, proc, conf); e = a + proc
                    score = w1 * max(0, e - due) + w3 * (smax - prefs[bay]) + 1e-4 * (y_ref * (W + 1) + x_ref)
                    if score < best_score:
                        best_score = score
                        best = (bay, x_ref + minx, y_ref + miny, x_ref + maxx, y_ref + maxy, a, e)
    if best is not None:
        return best
    # fallback: first fitting (bay, orient), empty window
    for bay in bay_order:
        W = bays[bay]["width"]; H = bays[bay]["height"]
        for (minx, miny, maxx, maxy) in blk["bb"]:
            x_lo = math.ceil(-minx); x_hi = math.floor(W - maxx)
            y_lo = math.ceil(-miny); y_hi = math.floor(H - maxy)
            if x_hi < x_lo or y_hi < y_lo:
                continue
            a = max(rel, max((r[5] for r in placed[bay]), default=rel))
            return (bay, x_lo + minx, y_lo + miny, x_lo + maxx, y_lo + maxy, a, a + proc)
    return (bay_order[0], 0, 0, 0, 0, rel, rel + proc)


def decode(inst, order):
    """Place blocks in `order`; return the exact objective of the layout."""
    bays = inst["bays"]; nb = len(bays)
    w = inst["weights"]; w1, w2, w3 = w["w1"], w["w2"], w["w3"]
    placed = [[] for _ in range(nb)]
    obj1 = 0; obj3 = 0; loads = [0.0] * nb
    for bi in order:
        blk = inst["blocks"][bi]
        bay, L, B, R, T, a, e = _place_one(inst, placed, bi)
        placed[bay].append((L, B, R, T, int(a), int(e)))
        obj1 += max(0, e - blk["due"])
        loads[bay] += blk["workload"]
        obj3 += max(blk["prefs"]) - blk["prefs"][bay]
    areas = [b["width"] * b["height"] for b in bays]
    avg = sum(areas) / nb; u = [avg / a for a in areas]
    obj2 = math.floor(max((abs(u[i] * loads[i] - u[j] * loads[j])
                           for i in range(nb) for j in range(nb) if i != j), default=0.0))
    return w1 * obj1 + w2 * obj2 + w3 * obj3


# =====================================================================
# Features (instance-standardized)
# =====================================================================
def features(inst):
    rows = []
    for blk in inst["blocks"]:
        areas = [(bb[2] - bb[0]) * (bb[3] - bb[1]) for bb in blk["bb"]]
        prefs = blk["prefs"]
        slack = blk["due"] - blk["release"] - blk["proc"]
        rows.append([blk["release"], blk["due"], blk["proc"], blk["workload"],
                     slack, min(areas), max(areas), len(blk["bb"]),
                     max(prefs), max(prefs) - min(prefs)])
    X = np.array(rows, dtype=np.float32)
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-6
    return (X - mu) / sd


N_FEAT = 10


class Policy(nn.Module):
    def __init__(self, f=N_FEAT, h=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):           # x: [n, f] -> logits [n]
        return self.net(x).squeeze(-1)


def pl_logprob(logits, order_idx):
    """Plackett-Luce log-prob of an ordering (LongTensor of block indices)."""
    ordered = logits[order_idx]
    suffix_lse = torch.flip(torch.logcumsumexp(torch.flip(ordered, [0]), 0), [0])
    return (ordered - suffix_lse).sum()


def edd_order(inst):
    return sorted(range(len(inst["blocks"])),
                  key=lambda i: (inst["blocks"][i]["due"], inst["blocks"][i]["proc"]))


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    names = TRAIN_INSTANCES or json.load(open(os.path.join(DATA, "manifest.json")))
    insts = {n: json.load(open(os.path.join(DATA, n + ".json"))) for n in names}
    feats = {n: torch.tensor(features(insts[n]), device=DEVICE) for n in names}
    edd = {n: decode(insts[n], edd_order(insts[n])) for n in names}

    print(f"device={DEVICE}  instances={len(names)}  steps={STEPS}  K={K}")
    print("Sanity (decoder vs EDD): " +
          ", ".join(f"{n}={edd[n]:.0f}" for n in names[:4]))

    policy = Policy().to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)

    for step in range(1, STEPS + 1):
        n = names[step % len(names)]
        inst = insts[n]; X = feats[n]
        logits = policy(X)

        with torch.no_grad():
            greedy = torch.argsort(logits, descending=True).tolist()
        base = decode(inst, greedy)

        loss = 0.0
        for _ in range(K):
            g = logits.detach() + (-torch.log(-torch.log(torch.rand_like(logits) + 1e-9) + 1e-9))
            order = torch.argsort(g, descending=True)
            obj = decode(inst, order.tolist())
            adv = (base - obj) / (abs(base) + 1.0)          # >0 if sample beats greedy
            loss = loss - adv * pl_logprob(logits, order)
        loss = loss / K
        opt.zero_grad(); loss.backward(); opt.step()

        if step % EVAL_EVERY == 0 or step == STEPS:
            tot_e = tot_p = 0.0; wins = 0
            with torch.no_grad():
                for m in names:
                    lg = policy(feats[m])
                    pol = decode(insts[m], torch.argsort(lg, descending=True).tolist())
                    tot_e += edd[m]; tot_p += pol
                    wins += pol < edd[m] - 1e-9
            print(f"step {step:4d}  policy/EDD total = {tot_p:.0f}/{tot_e:.0f} "
                  f"({(tot_e - tot_p) / tot_e * 100:+.2f}%)  beats-EDD on {wins}/{len(names)}")

    out = os.path.join(HERE, "policy.pt")
    torch.save({"state_dict": policy.state_dict(), "n_feat": N_FEAT, "hidden": HIDDEN}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
