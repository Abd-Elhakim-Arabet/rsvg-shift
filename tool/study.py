"""SAM vs manual comparison set: pairs of similar tiles; in each pair one tile opens with the SAM 3 annotations and the
other opens empty (annotated by hand, no SAM help at all). Same source and nearly the same object count (SAM 3 objects
with score >= 0.5, the only count we have before review), so the time per tile and per object can be compared.

Written once to data/study/study_set.json (seed 0); delete the file to draw a new set.
"""
import glob, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "study", "study_set.json")
N_PAIRS_PER_SOURCE, LO, HI, MIN_OTHER = 2, 6, 12, 2   # 8 pairs = 16 tiles, 6-12 objects, >= 2 non-vehicle objects


def make(boxes_dir, seed=0):
    rng = random.Random(seed)
    by_src = {}
    for f in sorted(glob.glob(os.path.join(boxes_dir, "*.json"))):
        a = json.load(open(f))
        k = [o for o in a["objects"] if o["score"] >= 0.5]
        other = sum(o["category"] != "vehicle" for o in k)
        if a["gate2_det"] and LO <= len(k) <= HI and other >= MIN_OTHER:
            by_src.setdefault(a["source"], []).append(dict(id=a["image_id"], n=len(k), n_other=other,
                                                           cats=sorted({o["category"] for o in k})))
    pairs = []
    for src in sorted(by_src):
        pool = by_src[src][:]
        rng.shuffle(pool)
        used, got = set(), 0
        for t in pool:
            if got == N_PAIRS_PER_SOURCE:
                break
            if t["id"] in used:
                continue
            mate = next((u for u in pool if u["id"] not in used and u["id"] != t["id"] and u["n"] == t["n"]
                         and abs(u["n_other"] - t["n_other"]) <= 1), None)
            if mate is None:
                continue
            used |= {t["id"], mate["id"]}
            sam, man = (t, mate) if rng.random() < 0.5 else (mate, t)
            pairs.append(dict(pair=len(pairs) + 1, source=src, sam=sam, manual=man))
            got += 1
    # order of work: alternate which arm comes first so practice effects cancel out
    order = []
    for i, p in enumerate(pairs):
        a, b = (p["sam"]["id"], p["manual"]["id"]) if i % 2 == 0 else (p["manual"]["id"], p["sam"]["id"])
        order += [a, b]
    s = dict(created_seed=seed, rule=f"same source, same SAM 3 object count ({LO}-{HI}, score >= 0.5), "
                                    f">= {MIN_OTHER} non-vehicle objects, non-vehicle count within 1",
             pairs=pairs, order=order)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(s, open(OUT, "w"), indent=1)
    return s


def load(boxes_dir):
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return make(boxes_dir)


def arms(s):
    """tile id -> 'sam' | 'manual'"""
    out = {}
    for p in s["pairs"]:
        out[p["sam"]["id"]] = "sam"
        out[p["manual"]["id"]] = "manual"
    return out


if __name__ == "__main__":
    s = make(os.path.join(ROOT, "data", "boxes_sam3"))
    for p in s["pairs"]:
        print(p["pair"], p["source"], "SAM:", p["sam"]["id"], p["sam"]["n"], p["sam"]["cats"], "| manual:",
              p["manual"]["id"], p["manual"]["n"], p["manual"]["cats"])
