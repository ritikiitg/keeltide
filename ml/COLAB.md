# Train the ML policy on Google Colab — step by step

## What this does (plain English)
We train a tiny neural network that learns a good **order** to place the ship
blocks in. Our solver then places blocks in that learned order. A better order =
lower objective (less tardiness). You train it once on Colab (free GPU), download
one file (`policy.pt`), and drop it into the project — the solver picks it up
automatically.

You do **not** need to understand the code. Just upload 2 files and run 4 cells.

---

## The 2 files you will upload
Both are already on your computer here:

1. `C:\Users\unkno\Desktop\LG\code\ml\train_policy.py`   ← the training program
2. `C:\Users\unkno\Desktop\LG\code\ml\ml_data.zip`       ← the data (308 KB)

Keep that folder open in File Explorer so you can drag the files in later.

---

## Step 1 — open Colab and turn on the GPU
1. Go to **https://colab.research.google.com** → sign in → **New notebook**.
2. Top menu: **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save.**

Paste this into the first cell and press ▶ (Shift+Enter):
```python
import torch
print("GPU available:", torch.cuda.is_available())
```
✅ Expect: `GPU available: True`

---

## Step 2 — upload the 2 files
New cell, run it. A **“Choose Files”** button appears — click it and select
**both** `train_policy.py` and `ml_data.zip` from the folder above.
```python
from google.colab import files
uploaded = files.upload()          # pick train_policy.py AND ml_data.zip
```
✅ Expect: two lines like `Saving train_policy.py to train_policy.py` and
`Saving ml_data.zip to ml_data.zip`.

---

## Step 3 — unzip the data
New cell, run it:
```python
!unzip -o ml_data.zip
!ls data | head
```
✅ Expect: a list of files including `manifest.json`, `prob_1.json`, `prob_2.json`, …
(There should now be a `data/` folder next to `train_policy.py`.)

---

## Step 4 — train
New cell, run it. The two numbers are **(training steps, samples per step)** —
start here; you can raise the first number later for a better policy:
```python
!python train_policy.py 800 6
```
✅ Expect output every 50 steps, like:
```
device=cuda  instances=20  steps=800  K=6
step  50  policy/EDD total = .../...  (-XX%)  beats-EDD on 7/20
step 100  policy/EDD total = .../...  (-XX%)  beats-EDD on 9/20
...
saved -> /content/policy.pt
```
**How to read it:** “beats-EDD on N/20” is how many instances the learned order
already beats the simple heuristic on. You want that number to climb over time.
This takes a while (the placement simulator runs on CPU) — a few minutes is fine.

---

## Step 5 — download the trained policy
New cell, run it. Your browser downloads **`policy.pt`**:
```python
from google.colab import files
files.download('policy.pt')
```

Then **move that downloaded `policy.pt` into**:
```
C:\Users\unkno\Desktop\LG\code\ml\policy.pt   (replace the existing one)
```
That's it — the solver automatically uses it as a “smart start” next time it runs.
Tell me when it's there and I'll re-run the benchmark so we can see the gain.

---

## If something goes wrong
- **`GPU available: False`** → you skipped Runtime → Change runtime type. (Training
  still works on CPU, just slower — the GPU isn't the bottleneck here anyway.)
- **`No such file or directory: train_policy.py`** → Step 2 upload didn't finish, or
  you're in the wrong folder. Re-run Step 2; run `!ls` to check both files are present.
- **`unzip: cannot find ml_data.zip`** → you only uploaded one file in Step 2. Re-run
  Step 2 and select **both**.
- **It's very slow** → lower the first number, e.g. `!python train_policy.py 300 4`.

## Want a stronger result?
Raise the steps (e.g. `1500 6`). More steps → the policy usually beats EDD on more
instances. You can run Step 4 again anytime; just re-download `policy.pt` after.
