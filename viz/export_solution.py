"""
export_solution.py -- Produce compact JSON the web visualizer can render.

For each instance it solves with our solver (and optionally the baseline) and
writes a lean self-contained file to code/viz/data/<name>.json containing bay
sizes, block metadata, the chosen-orientation layer polygons (local coords), the
entry/exit schedule, and the objective breakdown.

Usage:
    python code/viz/export_solution.py [timelimit] [inst1 inst2 ...]
"""
import sys, os, json, glob, io, re
from contextlib import redirect_stdout

HERE   = os.path.dirname(os.path.abspath(__file__))            # code/viz
SOLVER = os.path.join(HERE, "..", "solver")
TRAIN  = os.path.join(HERE, "..", "training_extracted", "train")
OUTDIR = os.path.join(HERE, "app", "public", "data")

sys.path.insert(0, SOLVER)
from utils import check_feasibility
import myalgorithm as mg

TIMELIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
ONLY = set(sys.argv[2:]) if len(sys.argv) > 2 else None


def layers_local(block, oi):
    """Layer polygons (list of [x,y]) for the chosen orientation, local coords."""
    return [[[round(v[0], 4), round(v[1], 4)] for v in layer]
            for layer in block["shape"][oi]["layers"]]


def export(name, prob):
    try:                                                    # full v3 solver (LNS + policy + CP-SAT)
        import lns
        assign, _ = lns.solve(prob, timelimit=TIMELIMIT)
    except Exception:
        assign = mg.construct(prob, timelimit=TIMELIMIT)    # fallback: fast v1 layout
    sol = {"operations": mg._build_ops(assign)}
    res = check_feasibility(prob, sol)
    blocks = prob["blocks"]

    placements = []
    for bi, (bay, x, y, oi, a, e) in assign.items():
        blk = blocks[bi]
        placements.append({
            "block_id": bi, "bay": bay, "x": x, "y": y, "orient": oi,
            "entry": a, "exit": e,
            "release": blk["release_time"], "due": blk["due_date"],
            "proc": blk["processing_time"], "workload": blk["workload"],
            "tardiness": max(0, e - blk["due_date"]),
            "pref_used": blk["bay_preferences"][bay],
            "pref_max": max(blk["bay_preferences"]),
            "layers": layers_local(blk, oi),
        })

    horizon = max((p["exit"] for p in placements), default=0)
    w = prob["weights"]
    out = {
        "name": name,
        "bays": prob["bays"],
        "weights": w,
        "horizon": horizon,
        "n_blocks": len(blocks),
        "metrics": {
            "feasible": res["feasible"],
            "objective": res["objective"],
            "obj1": res["obj1"], "obj2": res["obj2"], "obj3": res["obj3"],
            "w_obj1": w["w1"] * (res["obj1"] or 0),
            "w_obj2": w["w2"] * (res["obj2"] or 0),
            "w_obj3": w["w3"] * (res["obj3"] or 0),
        },
        "placements": placements,
    }
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, name + ".json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    kb = os.path.getsize(path) / 1024
    print(f"{name}: feasible={res['feasible']} obj={res['objective']:.0f} "
          f"blocks={len(blocks)} bays={len(prob['bays'])} horizon={horizon} -> data/{name}.json ({kb:.0f} KB)")
    return name


files = sorted(glob.glob(os.path.join(TRAIN, "prob_*.json")),
               key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
if ONLY:
    files = [f for f in files if os.path.basename(f).replace(".json", "") in ONLY]

manifest = []
for f in files:
    name = os.path.basename(f).replace(".json", "")
    with open(f) as fh:
        prob = json.load(fh)
    buf = io.StringIO()
    with redirect_stdout(buf):
        result = export(name, prob)
    print(buf.getvalue().strip())
    manifest.append(name)

with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
    json.dump(manifest, f)
print(f"\nmanifest: {manifest}")
