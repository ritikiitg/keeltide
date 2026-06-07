"""
policy_order.py -- CPU inference for the trained block-ordering policy.

Loads code/ml/policy.pt (a small MLP), builds the SAME per-block features used in
training, and returns a block ordering (highest score first).  Used by lns.py as
an extra multi-start seed: we construct from both the EDD order and this order and
keep whichever is better, so the policy can only help, never hurt.

Optional everywhere: if torch or policy.pt is missing, get_order returns None.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(_HERE, "..", "ml", "policy.pt")

_cache = {}


def _features(prob_info):
    import numpy as np
    from myalgorithm import _bbox
    rows = []
    for blk in prob_info["blocks"]:
        bbs = [_bbox(blk, oi) for oi in range(len(blk["shape"]))]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in bbs]
        prefs = blk["bay_preferences"]
        slack = blk["due_date"] - blk["release_time"] - blk["processing_time"]
        rows.append([blk["release_time"], blk["due_date"], blk["processing_time"], blk["workload"],
                     slack, min(areas), max(areas), len(bbs), max(prefs), max(prefs) - min(prefs)])
    X = np.array(rows, dtype="float32")
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-6
    return (X - mu) / sd


def get_order(prob_info, policy_path=POLICY_PATH):
    """Return a block ordering from the trained policy, or None if unavailable."""
    if not os.path.exists(policy_path):
        return None
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None

    if "policy" not in _cache:
        ck = torch.load(policy_path, map_location="cpu")
        h, f = ck["hidden"], ck["n_feat"]
        net = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        # train_policy wraps this in Policy.net; remap keys net.0/2/4 -> 0/2/4
        sd = {k.replace("net.", ""): v for k, v in ck["state_dict"].items()}
        net.load_state_dict(sd)
        net.eval()
        _cache["policy"] = net

    import torch
    X = torch.tensor(_features(prob_info))
    with torch.no_grad():
        logits = _cache["policy"](X).squeeze(-1)
    return torch.argsort(logits, descending=True).tolist()
