"""
myalgorithm.py -- OGC 2026 solver.

CORE IDEA (feasible by construction):
    Within a bay, any two blocks co-present in time get DISJOINT integer
    footprints (with a 1-unit safety gap).  Disjoint footprints => no collision
    and no crane obstruction for any timing, so Stages 2/3/4 hold structurally;
    _build_ops emits EXIT before ENTRY so Stage 5 holds too.  Space is reused
    across time (same area, non-overlapping intervals) => 2D packing in
    (x, y, time), not serialization.  We place at integer reference coordinates
    (what the evaluator uses), so boundary fit / disjointness survive rounding.

PUBLIC API:
    prep(blocks)                         -> per-(block,orient) local bbox cache
    place_one(blocks, bbf, bays, placed, bi, w1, w3, forced_bay, fast) -> placement
    construct(prob_info, timelimit, order, forced_bay)                  -> assign
    objective(prob_info, assign)         -> exact objective (no Shapely; matches judge)
    algorithm(prob_info, timelimit)      -> {"operations": ...}  (competition entry point)

`assign` maps bi -> (bay, x_ref, y_ref, orient_idx, entry, exit).
`placed[bay]` is a list of footprints (L, B, R, T, entry, exit, block_id) in world AABB coords.

place_one + objective are the building blocks the LNS optimiser (lns.py) and the
later RL policy reuse, so feasibility is enforced in exactly one place.
"""
import math
import time

GAP = 1             # safety gap (grid units) between adjacent footprints
SEARCH_FRAC = 0.85  # after this fraction of the budget, take the cheapest candidate
MAX_Y_CAND = 12     # candidate vertical levels per (bay, orientation)
MAX_X_CAND = 18     # candidate horizontal positions per level


def _bbox(block, oi):
    """Local bounding box (min_x, min_y, max_x, max_y) over all layers of an orientation."""
    verts = [v for layer in block["shape"][oi]["layers"] for v in layer]
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    return min(xs), min(ys), max(xs), max(ys)


def prep(blocks):
    """Cache local bboxes: bbf[bi][oi] = (min_x, min_y, max_x, max_y)."""
    return [[_bbox(blk, oi) for oi in range(len(blk["shape"]))] for blk in blocks]


def _earliest_entry(release, proc, conflict_intervals):
    """Earliest entry >= release whose [entry, entry+proc) avoids every interval in
    conflict_intervals (time windows of spatially-overlapping placed blocks)."""
    a = release
    changed = True
    while changed:
        changed = False
        e = a + proc
        for (aj, ej) in conflict_intervals:
            if a < ej and aj < e:
                a = ej
                changed = True
    return a


def place_one(blocks, bbf, bays, placed, bi, w1, w3, forced_bay=None, fast=False,
              rng=None, top_k=1):
    """Find a feasible placement of block bi given current `placed` state.
    Returns (bay, orient_idx, x_ref, y_ref, L, B, R, T, entry, exit).  Always
    succeeds (falls back to an empty-bay window).

    Deterministic by default (returns the lowest-score spot).  If `rng` is given,
    it samples uniformly among the `top_k` lowest-score candidates (GRASP) so the
    optimiser can explore different layouts."""
    blk = blocks[bi]
    rel = blk["release_time"]
    due = blk["due_date"]
    proc = blk["processing_time"]
    prefs = blk["bay_preferences"]
    smax = max(prefs)

    if forced_bay is not None:
        bay_order = [forced_bay]
    else:
        bay_order = sorted(range(len(bays)), key=lambda j: prefs[j], reverse=True)

    best = None
    best_score = float("inf")
    cands = [] if rng is not None else None
    for bay in bay_order:
        W = bays[bay]["width"]
        H = bays[bay]["height"]
        rects = placed[bay]
        for oi in range(len(blk["shape"])):
            minx, miny, maxx, maxy = bbf[bi][oi]
            x_lo = math.ceil(-minx); x_hi = math.floor(W - maxx)
            y_lo = math.ceil(-miny); y_hi = math.floor(H - maxy)
            if x_hi < x_lo or y_hi < y_lo:
                continue

            ys = {y_lo}
            for r in rects:                                   # r = (L,B,R,T,a,e,bid)
                yc = math.ceil(r[3] + GAP - miny)
                if y_lo <= yc <= y_hi:
                    ys.add(yc)
            for y_ref in sorted(ys)[:MAX_Y_CAND]:
                B = y_ref + miny; T = y_ref + maxy
                xs = {x_lo}
                for r in rects:
                    if B < r[3] and r[1] < T:                 # vertical bands overlap
                        xc = math.ceil(r[2] + GAP - minx)
                        if x_lo <= xc <= x_hi:
                            xs.add(xc)
                for x_ref in sorted(xs)[:MAX_X_CAND]:
                    L = x_ref + minx; R = x_ref + maxx
                    conf = [(r[4], r[5]) for r in rects
                            if L < r[2] and r[0] < R and B < r[3] and r[1] < T]
                    a = _earliest_entry(rel, proc, conf)
                    e = a + proc
                    tard = max(0, e - due)
                    score = w1 * tard + w3 * (smax - prefs[bay]) + 1e-4 * (y_ref * (W + 1) + x_ref)
                    place = (bay, oi, x_ref, y_ref, L, B, R, T, a, e)
                    if cands is not None:
                        cands.append((score, place))
                    elif score < best_score:
                        best_score = score
                        best = place
                    if fast:
                        break
                if fast and (best is not None or cands):
                    break
            if fast and (best is not None or cands):
                break
        if fast and (best is not None or cands):
            break

    if cands:
        cands.sort(key=lambda c: c[0])
        return cands[rng.randrange(min(top_k, len(cands)))][1]
    if best is not None:
        return best

    # Fallback: first (bay, orientation) that fits, lower-left, in an empty window.
    for bay in bay_order:
        W = bays[bay]["width"]; H = bays[bay]["height"]
        for oi in range(len(blk["shape"])):
            minx, miny, maxx, maxy = bbf[bi][oi]
            x_lo = math.ceil(-minx); x_hi = math.floor(W - maxx)
            y_lo = math.ceil(-miny); y_hi = math.floor(H - maxy)
            if x_hi < x_lo or y_hi < y_lo:
                continue
            a = rel
            if placed[bay]:
                a = max(rel, max(r[5] for r in placed[bay]))
            return (bay, oi, x_lo, y_lo, x_lo + minx, y_lo + miny, x_lo + maxx, y_lo + maxy, a, a + proc)

    # Truly cannot fit anywhere (degenerate): least-bad placement.
    bay = bay_order[0]
    minx, miny, _, _ = bbf[bi][0]
    return (bay, 0, math.ceil(-minx), math.ceil(-miny), 0, 0, 0, 0, rel, rel + proc)


def construct(prob_info, timelimit=60, order=None, forced_bay=None):
    """Greedy feasible-by-construction packing.  Returns assign: bi -> (bay, x, y, oi, entry, exit)."""
    t0 = time.time()
    bays = prob_info["bays"]
    blocks = prob_info["blocks"]
    nb = len(bays)
    n = len(blocks)
    w1 = prob_info.get("weights", {}).get("w1", 1.0)
    w3 = prob_info.get("weights", {}).get("w3", 1.0)
    bbf = prep(blocks)

    if order is None:
        order = sorted(range(n), key=lambda i: (blocks[i]["due_date"], blocks[i]["processing_time"]))

    placed = [[] for _ in range(nb)]
    assign = {}
    for bi in order:
        fast = (time.time() - t0) > timelimit * SEARCH_FRAC
        fb = forced_bay.get(bi) if forced_bay else None
        bay, oi, x_ref, y_ref, L, B, R, T, a, e = place_one(
            blocks, bbf, bays, placed, bi, w1, w3, forced_bay=fb, fast=fast)
        placed[bay].append((L, B, R, T, int(a), int(e), bi))
        assign[bi] = (bay, int(x_ref), int(y_ref), oi, int(a), int(e))
    return assign


def objective(prob_info, assign):
    """Exact objective value, computed directly from the assignment (no Shapely).
    Matches utils.check_feasibility's formula, so it is a valid evaluator for a
    layout that is feasible by construction."""
    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    nb = len(bays)
    w = prob_info.get("weights", {})
    w1 = w.get("w1", 1.0); w2 = w.get("w2", 1.0); w3 = w.get("w3", 1.0)

    obj1 = 0.0
    obj3 = 0.0
    loads = [0.0] * nb
    for bi, (bay, x, y, oi, a, e) in assign.items():
        blk = blocks[bi]
        obj1 += max(0, e - blk["due_date"])
        loads[bay] += blk["workload"]
        obj3 += max(blk["bay_preferences"]) - blk["bay_preferences"][bay]

    areas = [b["width"] * b["height"] for b in bays]
    avg = sum(areas) / nb
    u = [avg / a for a in areas]
    if nb >= 2:
        obj2 = math.floor(max(abs(u[i] * loads[i] - u[j] * loads[j])
                              for i in range(nb) for j in range(nb) if i != j))
    else:
        obj2 = 0.0
    return w1 * obj1 + w2 * obj2 + w3 * obj3


def _build_ops(assign):
    """assign: bi -> (bay, x, y, oi, entry, exit). Emit operations dict (EXIT before ENTRY)."""
    buckets = {}
    for bi, (bay, x, y, oi, a, e) in assign.items():
        buckets.setdefault(e, []).append((0, "EXIT", bi, bay, None, None, None))
        buckets.setdefault(a, []).append((1, "ENTRY", bi, bay, x, y, oi))
    ops = {}
    for t in sorted(buckets):
        items = sorted(buckets[t], key=lambda r: (r[0], r[2]))
        lst = []
        for _, kind, bi, bay, x, y, oi in items:
            op = {"type": kind, "block_id": bi, "bay_id": bay}
            if kind == "ENTRY":
                op["x"] = x; op["y"] = y; op["orient_idx"] = oi
            lst.append(op)
        ops[str(t)] = lst
    return ops


def algorithm(prob_info, timelimit=60):
    """Competition entry point.  v2 = greedy construction + LNS layout search +
    CP-SAT re-timing polish.  Falls back to pure construction if anything goes
    wrong, so we always return a feasible solution within the budget."""
    try:
        import lns
        assign, _ = lns.solve(prob_info, timelimit=timelimit)
    except Exception:
        assign = construct(prob_info, timelimit)
    return {"operations": _build_ops(assign)}
