"""
lns.py -- Large Neighborhood Search over the LAYOUT (v2 optimiser).

CP-SAT showed per-layout timing is already near-optimal, so the gains are in the
layout.  LNS repeatedly destroys a small subset of placements and reinserts them
(via the feasible decoder place_one) in a different order / bay / position,
keeping changes that lower the objective.  Because construction is feasible by
design, every candidate is feasible and we evaluate it with the Shapely-free
objective() -- so thousands of moves fit in the time budget.  A final CP-SAT
re-timing pass polishes the winner.

    solve(prob_info, timelimit, seed, cpsat_polish) -> (assign, info)
"""
import random
import time

import myalgorithm as mg

try:                            # CP-SAT polish is optional (OR-Tools may be absent)
    import schedule_cpsat
    _HAS_CPSAT = True
except Exception:
    _HAS_CPSAT = False


def _build_state(prob_info, bbf, bays, blocks, w1, w3, order):
    """Construct a feasible layout by placing blocks in `order`. Returns (placed, assign)."""
    placed = [[] for _ in range(len(bays))]
    assign = {}
    for bi in order:
        bay, oi, x, y, L, B, R, T, a, e = mg.place_one(blocks, bbf, bays, placed, bi, w1, w3)
        placed[bay].append((L, B, R, T, int(a), int(e), bi))
        assign[bi] = (bay, int(x), int(y), oi, int(a), int(e))
    return placed, assign


def _reinsert(prob_info, bbf, bays, blocks, w1, w3, placed, assign, victims, rng, top_k):
    """Remove victims from (placed, assign) and reinsert them (GRASP); mutates both."""
    vset = set(victims)
    for bay in range(len(bays)):
        placed[bay] = [r for r in placed[bay] if r[6] not in vset]
    for bi in victims:
        assign.pop(bi, None)
    for bi in victims:
        bay, oi, x, y, L, B, R, T, a, e = mg.place_one(
            blocks, bbf, bays, placed, bi, w1, w3, rng=rng, top_k=top_k)
        placed[bay].append((L, B, R, T, int(a), int(e), bi))
        assign[bi] = (bay, int(x), int(y), oi, int(a), int(e))


def solve(prob_info, timelimit=60, seed=0, cpsat_polish=True):
    t0 = time.time()
    random.seed(seed)
    bays = prob_info["bays"]
    blocks = prob_info["blocks"]
    n = len(blocks)
    w1 = prob_info.get("weights", {}).get("w1", 1.0)
    w3 = prob_info.get("weights", {}).get("w3", 1.0)
    bbf = mg.prep(blocks)

    # Multi-start: EDD order, plus the learned-policy order if available. Keep the better.
    edd = sorted(range(len(blocks)), key=lambda i: (blocks[i]["due_date"], blocks[i]["processing_time"]))
    placed, assign = _build_state(prob_info, bbf, bays, blocks, w1, w3, edd)
    best_placed = [list(b) for b in placed]
    best_assign = dict(assign)
    best_obj = mg.objective(prob_info, best_assign)
    seed = "edd"

    try:
        import policy_order
        porder = policy_order.get_order(prob_info)
        if porder:
            p_placed, p_assign = _build_state(prob_info, bbf, bays, blocks, w1, w3, porder)
            p_obj = mg.objective(prob_info, p_assign)
            if p_obj < best_obj:
                best_placed = [list(b) for b in p_placed]
                best_assign = dict(p_assign)
                best_obj = p_obj
                seed = "policy"
    except Exception:
        pass
    init_obj = best_obj

    search_budget = timelimit * (0.78 if cpsat_polish else 0.95)
    kmax = max(2, n // 15)
    it = acc = 0
    while time.time() - t0 < search_budget:
        it += 1
        placed = [list(b) for b in best_placed]
        assign = dict(best_assign)

        k = random.randint(1, kmax)
        if random.random() < 0.55:
            # destroy the most-tardy blocks (most leverage on the dominant term)
            tard = sorted(((max(0, assign[bi][5] - blocks[bi]["due_date"]), bi) for bi in assign),
                          reverse=True)
            victims = [bi for t, bi in tard[:k] if t > 0]
            if len(victims) < k:
                pool = [bi for bi in range(n) if bi not in set(victims)]
                victims += random.sample(pool, min(k - len(victims), len(pool)))
        else:
            victims = random.sample(range(n), k)

        # reinsert order: half EDD, half shuffled (diversify)
        if random.random() < 0.5:
            random.shuffle(victims)
        else:
            victims.sort(key=lambda i: (blocks[i]["due_date"], blocks[i]["processing_time"]))

        top_k = random.choice([1, 2, 3, 4])     # GRASP greediness (1 = pure greedy)
        _reinsert(prob_info, bbf, bays, blocks, w1, w3, placed, assign, victims, random, top_k)
        obj = mg.objective(prob_info, assign)
        if obj < best_obj:
            best_obj = obj
            best_assign = dict(assign)
            best_placed = [list(b) for b in placed]
            acc += 1

    info = {"iters": it, "accepted": acc, "init_obj": init_obj, "lns_obj": best_obj, "seed": seed}

    if cpsat_polish and _HAS_CPSAT:
        rem = timelimit - (time.time() - t0)
        if rem > 1.0:
            new, cinfo = schedule_cpsat.optimize_timing(
                prob_info, best_assign, time_limit=min(rem, timelimit * 0.2))
            if mg.objective(prob_info, new) < best_obj:
                best_assign = new
                best_obj = mg.objective(prob_info, best_assign)
            info["cpsat"] = cinfo

    info["final_obj"] = best_obj
    return best_assign, info
