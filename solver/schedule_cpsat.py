"""
schedule_cpsat.py -- CP-SAT optimal re-timing of a FIXED spatial layout.

Given a layout (each block's bay, position, and orientation fixed), the blocks
whose footprints overlap inside a bay form a conflict graph: two conflicting
blocks can never be co-present, so their time intervals must be disjoint.  All
other feasibility (boundary, crane, collisions) is already guaranteed by the
disjoint-footprint construction and does not depend on timing.  So re-timing is a
pure DISJUNCTIVE SCHEDULING problem -- minimise total weighted tardiness subject
to the conflict-graph no-overlap constraints -- which CP-SAT solves very well.

Only obj1 (tardiness) is affected by timing; obj2/obj3 are fixed by the layout.

    optimize_timing(prob_info, assign, time_limit, ...) -> (new_assign, info)
"""
from collections import defaultdict
from ortools.sat.python import cp_model


def _bbox(block, oi):
    verts = [v for layer in block["shape"][oi]["layers"] for v in layer]
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    return min(xs), min(ys), max(xs), max(ys)


def _footprint(block, x, y, oi):
    minx, miny, maxx, maxy = _bbox(block, oi)
    return (x + minx, y + miny, x + maxx, y + maxy)


def optimize_timing(prob_info, assign, time_limit=10.0, workers=8, hint=True):
    """Re-time a fixed layout to minimise weighted tardiness.  Returns
    (new_assign, info).  new_assign keeps bay/x/y/orient; only entry/exit change."""
    blocks = prob_info["blocks"]
    w1 = prob_info.get("weights", {}).get("w1", 1.0)

    ids = list(assign.keys())
    fp, bay, rel, proc, due = {}, {}, {}, {}, {}
    for bi in ids:
        b, x, y, oi, a, e = assign[bi]
        fp[bi] = _footprint(blocks[bi], x, y, oi)
        bay[bi] = b
        rel[bi] = blocks[bi]["release_time"]
        proc[bi] = blocks[bi]["processing_time"]
        due[bi] = blocks[bi]["due_date"]

    horizon = max(rel[bi] for bi in ids) + sum(proc[bi] for bi in ids)

    m = cp_model.CpModel()
    entry, interval, tard = {}, {}, {}
    for bi in ids:
        entry[bi] = m.NewIntVar(rel[bi], horizon, f"e{bi}")
        end = m.NewIntVar(rel[bi] + proc[bi], horizon + proc[bi], f"end{bi}")
        interval[bi] = m.NewIntervalVar(entry[bi], proc[bi], end, f"iv{bi}")
        t = m.NewIntVar(0, horizon + proc[bi], f"t{bi}")
        m.Add(t >= entry[bi] + proc[bi] - due[bi])     # tardiness = max(0, exit - due)
        tard[bi] = t
        if hint:
            m.AddHint(entry[bi], assign[bi][4])

    # Conflict edges: same bay AND overlapping footprints -> disjoint in time.
    by_bay = defaultdict(list)
    for bi in ids:
        by_bay[bay[bi]].append(bi)
    n_edges = 0
    for members in by_bay.values():
        for ii in range(len(members)):
            i = members[ii]
            Li, Bi, Ri, Ti = fp[i]
            for jj in range(ii + 1, len(members)):
                j = members[jj]
                Lj, Bj, Rj, Tj = fp[j]
                if Li < Rj and Lj < Ri and Bi < Tj and Bj < Ti:   # AABB overlap
                    m.AddNoOverlap([interval[i], interval[j]])
                    n_edges += 1

    m.Minimize(w1 * sum(tard.values()))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(workers)
    status = solver.Solve(m)

    info = {"status": solver.StatusName(status), "edges": n_edges}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return assign, {**info, "improved": False}

    new = {}
    for bi in ids:
        b, x, y, oi, a, e = assign[bi]
        ne = int(solver.Value(entry[bi]))
        new[bi] = (b, x, y, oi, ne, ne + proc[bi])
    info.update(objective=solver.ObjectiveValue(), best_bound=solver.BestObjectiveBound())
    return new, info
