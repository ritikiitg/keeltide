"""
run_solver.py -- Benchmark OUR solver and compare against the baseline.

Usage:
    python code/solver/run_solver.py [timelimit] [inst1 inst2 ...]
        timelimit : wall-clock seconds per instance (default 20)
        instN     : optional subset, e.g. prob_1 prob_9 prob_20

Writes code/solver/our_results.csv and prints a per-instance verdict vs
code/bench/baseline_results.csv.
"""
import sys, os, json, glob, io, time, csv, re
from contextlib import redirect_stdout

HERE     = os.path.dirname(os.path.abspath(__file__))      # code/solver
TRAIN    = os.path.join(HERE, "..", "training_extracted", "train")
BASE_CSV = os.path.join(HERE, "..", "bench", "baseline_results.csv")
OUT      = os.path.join(HERE, "our_results.csv")

sys.path.insert(0, HERE)
from utils import check_feasibility
import myalgorithm

TIMELIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
ONLY      = set(sys.argv[2:]) if len(sys.argv) > 2 else None

baseline = {}
if os.path.exists(BASE_CSV):
    with open(BASE_CSV) as f:
        for row in csv.DictReader(f):
            baseline[row["instance"]] = row

files = sorted(
    glob.glob(os.path.join(TRAIN, "prob_*.json")),
    key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]),
)
if ONLY:
    files = [f for f in files if os.path.basename(f).replace(".json", "") in ONLY]

rows = []
hdr = f"{'instance':<10}{'feas':<6}{'objective':<14}{'sec':<7}{'baseline':<14}{'verdict'}"
print(f"Our solver v1, timelimit={TIMELIMIT}s\n")
print(hdr)
print("-" * (len(hdr) + 12))

n_feas = n_fixed = n_better = n_worse = n_regress = 0
for f in files:
    name = os.path.basename(f).replace(".json", "")
    prob = json.load(open(f))
    t0 = time.time(); buf = io.StringIO()
    with redirect_stdout(buf):
        sol = myalgorithm.algorithm(prob, timelimit=TIMELIMIT)
        res = check_feasibility(prob, sol)
    el = time.time() - t0
    feas = res["feasible"]
    obj = res["objective"] if feas else None

    b = baseline.get(name)
    b_feas = bool(b) and b["feasible"] == "True"
    b_obj = float(b["objective"]) if b_feas else None

    if feas:
        n_feas += 1
    if feas and not b_feas:
        verdict = "FIXED (baseline infeasible)"; n_fixed += 1
    elif feas and b_feas:
        delta = (b_obj - obj) / b_obj * 100 if b_obj else 0.0
        if obj < b_obj:
            verdict = f"better {delta:+.1f}%"; n_better += 1
        else:
            verdict = f"worse {delta:+.1f}%"; n_worse += 1
    elif not feas and b_feas:
        verdict = "REGRESSION (we are infeasible)"; n_regress += 1
    else:
        verdict = "both infeasible"

    rows.append([name, feas, obj, round(el, 1), b_obj])
    obj_s  = "%.0f" % obj if feas else "INFEAS"
    base_s = ("%.0f" % b_obj) if b_feas else ("INFEAS" if b else "?")
    print(f"{name:<10}{str(feas):<6}{obj_s:<14}{el:<7.1f}{base_s:<14}{verdict}")

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["instance", "feasible", "objective", "seconds", "baseline_objective"])
    w.writerows(rows)

print("\n" + "-" * 60)
print(f"feasible: {n_feas}/{len(files)}   "
      f"fixed: {n_fixed}   better: {n_better}   worse: {n_worse}   regressions: {n_regress}")
print(f"Saved -> {OUT}")
