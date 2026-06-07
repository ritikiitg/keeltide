<div align="center">

<img src="viz/app/public/logo.png" width="120" alt="Keeltide"/>

# Keeltide
**Pack the block. Beat the clock.**

### [▶ Live demo — keeltide.vercel.app](https://keeltide.vercel.app/)

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-keeltide.vercel.app-4cc2ff?logo=vercel&logoColor=white)](https://keeltide.vercel.app/)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![Three.js](https://img.shields.io/badge/Three.js-r169-000000?logo=three.js&logoColor=white)
![OR-Tools](https://img.shields.io/badge/CP--SAT-OR--Tools-EA4335)
![PyTorch](https://img.shields.io/badge/PyTorch-policy-EE4C2C?logo=pytorch&logoColor=white)
![feasible](https://img.shields.io/badge/feasible-20%2F20-3fb950)

</div>

### Highlights
- ✅ **20/20** instances feasible (provided baseline: only 9/20).
- 📉 **64–98%** lower objective on every comparable instance; fixes all 11 the baseline failed.
- ⏱️ **Time-safe** — finishes well under budget (baseline overran 60s → 223s on prob_20).
- 🧩 **Feasible by construction** — no repair loop; crane / collision / boundary hold structurally.
- 🤖 **Learned ML policy** (REINFORCE) adds **+11.6%** as a best-of seed, with zero regressions.
- 🎥 **Interactive React + Three.js visualizer** — 2D / 3D / baseline-vs-ours compare.

## Demo
> 🔗 **Try it live:** [keeltide.vercel.app](https://keeltide.vercel.app/)

<div align="center">

[![Keeltide demo](keeltide.gif)](https://keeltide.vercel.app/)

</div>

Solution to the Optimization Grand Challenge 2026 (shipyard block stowage &
scheduling): decide each block's **bay, position, orientation, and entry/exit
times** to minimize `w1·tardiness + w2·imbalance + w3·preference`, subject to
crane-access, collision, and boundary feasibility.

## Results (20 training instances)
| | provided baseline | **this solver (v3)** |
|---|---|---|
| feasible | 9 / 20 | **20 / 20** |
| vs baseline | — | **64–98% lower objective; fixes all 11 it failed** |
| time | overran budget (223s on prob_20) | **time-safe, well under limit** |

## How it works
1. **Feasible-by-construction packing** — co-present blocks in a bay get disjoint
   footprints, so crane/collision/boundary feasibility holds structurally.
2. **Best-of multi-start seed** — EDD order **and** a learned ML ordering policy
   (kept whichever is better → never worse).
3. **LNS** — destroy-and-reinsert layout search (GRASP-randomized).
4. **CP-SAT re-timing** — exact disjunctive scheduling polish (OR-Tools).

The ML policy (REINFORCE, trained on Colab) adds +11.6% overall, −87% on prob_1,
with zero regressions.

## Layout
```
solver/      myalgorithm.py (entry point) + lns.py + schedule_cpsat.py +
             policy_order.py + utils.py (official judge) + run_solver.py
ml/          make_dataset.py, train_policy.py, COLAB.md, policy.pt
viz/         export_solution.py, export_baseline.py, app/ (React+Three.js)
bench/       run_baseline.py + results CSVs
```

## Run
```bash
# solver benchmark (vs baseline)
python solver/run_solver.py 20

# visualizer (http://localhost:5173)
cd viz/app && npm install && npm run dev

# train the ML policy on Colab — see ml/COLAB.md
```

## Requirements
Python 3.11+, `shapely ortools torch numpy`; Node 18+ for the visualizer.
