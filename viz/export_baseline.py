"""
export_baseline.py -- Produce the PROVIDED baseline greedy's solutions in the
visualizer format, for the side-by-side compare view.  Writes
code/viz/app/public/data/<name>.baseline.json.

Many baseline solutions are infeasible (overlaps / crane violations) -- we still
emit their layout so the compare view can show *why* ours is better; the metrics
record feasible=false and the failing stage.

Usage:
    python code/viz/export_baseline.py [timelimit] [inst1 ...]
"""
import sys, os, json, glob, io, re
from contextlib import redirect_stdout

HERE   = os.path.dirname(os.path.abspath(__file__))            # code/viz
SOLVER = os.path.join(HERE, "..", "solver")
TRAIN  = os.path.join(HERE, "..", "training_extracted", "train")
OUTDIR = os.path.join(HERE, "app", "public", "data")

sys.path.insert(0, SOLVER)
from utils import check_feasibility
import baseline_greedy

TIMELIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
ONLY = set(sys.argv[2:]) if len(sys.argv) > 2 else None


def layers_local(block, oi):
    return [[[round(v[0], 4), round(v[1], 4)] for v in layer] for layer in block["shape"][oi]["layers"]]


def ops_to_placements(prob, sol):
    blocks = prob["blocks"]
    entry, exit_, info = {}, {}, {}
    for t_str, ops in sol["operations"].items():
        t = int(t_str)
        for op in ops:
            bid = op["block_id"]
            if op["type"] == "ENTRY":
                entry[bid] = t
                info[bid] = (op["bay_id"], op["x"], op["y"], op["orient_idx"])
            else:
                exit_[bid] = t
    placements = []
    for bid, (bay, x, y, oi) in info.items():
        a = entry.get(bid, 0); e = exit_.get(bid, a)
        blk = blocks[bid]
        placements.append({
            "block_id": bid, "bay": bay, "x": x, "y": y, "orient": oi,
            "entry": a, "exit": e, "due": blk["due_date"],
            "tardiness": max(0, e - blk["due_date"]),
            "layers": layers_local(blk, oi),
        })
    return placements


def main():
    files = sorted(glob.glob(os.path.join(TRAIN, "prob_*.json")),
                   key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    if ONLY:
        files = [f for f in files if os.path.basename(f).replace(".json", "") in ONLY]
    os.makedirs(OUTDIR, exist_ok=True)
    for f in files:
        name = os.path.basename(f).replace(".json", "")
        with open(f) as fh:
            prob = json.load(fh)
        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                sol = baseline_greedy.greedyalgorithm(prob, timelimit=TIMELIMIT)
                res = check_feasibility(prob, sol)
                placements = ops_to_placements(prob, sol)
            except Exception as ex:
                sol, res, placements = {"operations": {}}, {"feasible": False, "stage": -1,
                    "objective": None, "obj1": None, "obj2": None, "obj3": None}, []
        w = prob["weights"]
        horizon = max((p["exit"] for p in placements), default=0)
        out = {
            "name": name, "bays": prob["bays"], "weights": w, "horizon": horizon,
            "n_blocks": len(prob["blocks"]),
            "metrics": {
                "feasible": res["feasible"], "stage": res.get("stage"),
                "objective": res["objective"], "obj1": res["obj1"], "obj2": res["obj2"], "obj3": res["obj3"],
                "w_obj1": (w["w1"] * res["obj1"]) if res["obj1"] is not None else None,
                "w_obj2": (w["w2"] * res["obj2"]) if res["obj2"] is not None else None,
                "w_obj3": (w["w3"] * res["obj3"]) if res["obj3"] is not None else None,
            },
            "placements": placements,
        }
        path = os.path.join(OUTDIR, name + ".baseline.json")
        with open(path, "w") as fh:
            json.dump(out, fh, separators=(",", ":"))
        status = "feasible obj=%.0f" % res["objective"] if res["feasible"] else f"INFEASIBLE(stage {res.get('stage')})"
        print(f"{name}: baseline {status} -> {name}.baseline.json")


if __name__ == "__main__":
    main()
