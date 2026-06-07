"""
run_baseline.py -- Benchmark harness for the OGC 2026 baseline greedy solver.

Runs baseline_greedy.greedyalgorithm on every training instance, validates with
the official check_feasibility, and records the objective breakdown to CSV.
These are the reference numbers our own solver must beat.

Usage:
    python code/bench/run_baseline.py [timelimit_seconds]   (default 20)
"""
import sys, os, json, glob, io, time, csv, re
from contextlib import redirect_stdout

HERE  = os.path.dirname(os.path.abspath(__file__))          # code/bench
BASE  = os.path.join(HERE, "..", "baseline_extracted", "ogc2026", "baseline")
TRAIN = os.path.join(HERE, "..", "training_extracted", "train")
OUT   = os.path.join(HERE, "baseline_results.csv")

sys.path.insert(0, BASE)
import baseline_greedy
from utils import check_feasibility

TIMELIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0

files = sorted(
    glob.glob(os.path.join(TRAIN, "prob_*.json")),
    key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]),
)

rows = []
print(f"Running baseline on {len(files)} instances, timelimit={TIMELIMIT}s each\n")
hdr = (f"{'instance':<10}{'blocks':<8}{'bays':<6}{'feas':<6}"
       f"{'objective':<14}{'obj1_tard':<12}{'obj2_imb':<10}{'obj3_pref':<10}{'sec':<7}")
print(hdr)
print("-" * len(hdr))

for f in files:
    name = os.path.basename(f).replace(".json", "")
    with open(f) as fh:
        prob = json.load(fh)
    t0 = time.time()
    buf = io.StringIO()
    with redirect_stdout(buf):                       # silence the solver's verbose logging
        sol = baseline_greedy.greedyalgorithm(prob, timelimit=TIMELIMIT)
        res = check_feasibility(prob, sol)
    el = time.time() - t0
    feas = res["feasible"]
    obj = res["objective"] if feas else None
    o1, o2, o3 = (res["obj1"], res["obj2"], res["obj3"]) if feas else (None, None, None)
    rows.append([name, len(prob["blocks"]), len(prob["bays"]), feas, obj, o1, o2, o3, round(el, 1)])
    fmt = lambda v: ("%.0f" % v) if v is not None else "-"
    print(f"{name:<10}{len(prob['blocks']):<8}{len(prob['bays']):<6}{str(feas):<6}"
          f"{(fmt(obj) if feas else 'INFEAS'):<14}{fmt(o1):<12}{fmt(o2):<10}{fmt(o3):<10}{el:<7.1f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "blocks", "bays", "feasible", "objective",
                "obj1_tardiness", "obj2_imbalance", "obj3_preference", "seconds"])
    w.writerows(rows)

feas_n = sum(1 for r in rows if r[3])
print(f"\nFeasible: {feas_n}/{len(rows)}   Saved -> {OUT}")
