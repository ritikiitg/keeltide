"""
make_dataset.py -- Build slim, bbox-only instances for ML training.

Our placement decoder needs only each block's per-orientation BOUNDING BOX (plus
release/due/proc/workload/preferences and bay sizes) -- not the full polygons.
So we precompute that into tiny JSON files (KB each) that are trivial to upload
to Colab and fast to train on.

Output: code/ml/data/<name>.json  and  code/ml/data/manifest.json

Usage:
    python code/ml/make_dataset.py
"""
import os, sys, json, glob, re

HERE  = os.path.dirname(os.path.abspath(__file__))      # code/ml
TRAIN = os.path.join(HERE, "..", "training_extracted", "train")
OUT   = os.path.join(HERE, "data")


def bbox(block, oi):
    verts = [v for layer in block["shape"][oi]["layers"] for v in layer]
    xs = [v[0] for v in verts]; ys = [v[1] for v in verts]
    return [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]


def slim(prob, name):
    blocks = []
    for blk in prob["blocks"]:
        blocks.append({
            "release": blk["release_time"],
            "due": blk["due_date"],
            "proc": blk["processing_time"],
            "workload": blk["workload"],
            "prefs": blk["bay_preferences"],
            "bb": [bbox(blk, oi) for oi in range(len(blk["shape"]))],
        })
    return {"name": name, "bays": prob["bays"], "weights": prob["weights"], "blocks": blocks}


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(TRAIN, "prob_*.json")),
                   key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    manifest = []
    for f in files:
        name = os.path.basename(f).replace(".json", "")
        with open(f) as fh:
            prob = json.load(fh)
        s = slim(prob, name)
        path = os.path.join(OUT, name + ".json")
        with open(path, "w") as fh:
            json.dump(s, fh, separators=(",", ":"))
        manifest.append(name)
        print(f"{name}: {len(s['blocks'])} blocks, {len(s['bays'])} bays -> {os.path.getsize(path)/1024:.1f} KB")
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    total = sum(os.path.getsize(os.path.join(OUT, n + ".json")) for n in manifest) / 1024
    print(f"\n{len(manifest)} instances, {total:.0f} KB total -> {OUT}")


if __name__ == "__main__":
    main()
