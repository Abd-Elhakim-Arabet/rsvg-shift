"""Location sampling and quality gates: do they do what they are meant to do?

  osm_vs_random  OSM-guided tiles vs the 10 % drawn uniformly at random in the same regions: objects, categories,
                 novel categories, gate-2 pass rate (SAM 3 objects >= 0.5)
  seed_hit       for each seed category: share of tiles picked for it where SAM 3 finds that category, against the
                 share among random tiles (lift)
  prior          does the OSM object count of a cell predict how many objects SAM 3 finds?
  coverage       tiles per category in the collected set vs what uniform sampling would have given
  gates          gate-1 thresholds: rejections per check at 0.8x / 1x / 1.25x the threshold; objects in tiles that
                 only just passed vs comfortably passed; contact sheets of every rejected tile (for a visual audit)
Output: analysis/results/sampling_*.json, analysis/figures/rejected_*.jpg
"""
import collections, glob, json, math, os, random, statistics, sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import stats

import engine as E
sys.path.insert(0, os.path.join(E.ROOT, "scripts"))
import quality as Q  # noqa: E402
import boxes as B  # noqa: E402

MAN = os.path.join(E.ROOT, "data", "tiles", "manifest.jsonl")
RAW = os.path.join(E.ROOT, "data", "boxes_sam3")
TILES = os.path.join(E.ROOT, "data", "tiles")
T = 0.5
# OSM seed name -> our vocabulary (seeds outside the vocabulary are site types: substation, harbour, dam ...)
SEED2CAT = {"wastewater plant": "clarifier tank"}


def manifest():
    return [json.loads(l) for l in open(MAN)]


def objects(tid):
    p = os.path.join(RAW, tid + ".json")
    if not os.path.exists(p):
        return None
    return [o for o in json.load(open(p))["objects"] if o["score"] >= T]


def tile_rows():
    rows = []
    for m in manifest():
        if not m.get("kept"):
            continue
        ob = objects(m["id"])
        if ob is None:
            continue
        cs = collections.Counter(o["category"] for o in ob)
        rows.append(dict(id=m["id"], source=m["source"], region=m.get("region"), seed=m.get("seed"), random=m.get("seed") == "random",
                         osm=m.get("osm_objects", 0), n=len(ob), n_cat=len(cs), cats=dict(cs),
                         n_novel=sum(1 for c in cs if B.VOCAB.get(c, ("seen",))[0] == "novel"),
                         n_nonveh=sum(v for c, v in cs.items() if c != "vehicle"), gate2=len(ob) >= Q.MIN_OBJECTS))
    return rows


def describe(x):
    x = sorted(x)
    return dict(n=len(x), mean=statistics.mean(x), median=statistics.median(x), q25=x[len(x) // 4], q75=x[3 * len(x) // 4])


def osm_vs_random(rows):
    out = {}
    for key in ("n", "n_cat", "n_novel", "n_nonveh"):
        a = [r[key] for r in rows if not r["random"]]
        b = [r[key] for r in rows if r["random"]]
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        out[key] = dict(osm=describe(a), random=describe(b), p_value=float(u.pvalue))
    a = [r["gate2"] for r in rows if not r["random"]]; b = [r["gate2"] for r in rows if r["random"]]
    out["gate2_pass"] = dict(osm=sum(a) / len(a), random=sum(b) / len(b))
    # same comparison within each source, so differences between sources do not mix in
    out["by_source"] = {}
    for s in sorted({r["source"] for r in rows}):
        a = [r["n_cat"] for r in rows if r["source"] == s and not r["random"]]
        b = [r["n_cat"] for r in rows if r["source"] == s and r["random"]]
        out["by_source"][s] = dict(osm_mean_cat=statistics.mean(a), random_mean_cat=statistics.mean(b), n_osm=len(a), n_random=len(b),
                                   p_value=float(stats.mannwhitneyu(a, b).pvalue))
    print(json.dumps(out, indent=1))
    E.save("sampling_osm_vs_random", out)


def seed_hit(rows):
    rnd = [r for r in rows if r["random"]]
    out = {}
    for seed in sorted({r["seed"] for r in rows if r["seed"] != "random"}):
        c = SEED2CAT.get(seed, seed)
        if c not in B.VOCAB:
            continue
        picked = [r for r in rows if r["seed"] == seed]
        hit = sum(c in r["cats"] for r in picked) / len(picked)
        base = sum(c in r["cats"] for r in rnd) / len(rnd)
        out[c] = dict(n_tiles=len(picked), hit=hit, base_rate=base, lift=(hit / base) if base else None,
                      level=B.VOCAB[c][0])
    for c, v in sorted(out.items(), key=lambda kv: -kv[1]["hit"]):
        print(f"{c:22s} {v['n_tiles']:4d} tiles  SAM 3 finds it in {v['hit']:.0%}  random tiles {v['base_rate']:.1%}  lift {v['lift'] or float('inf'):.1f}")
    E.save("sampling_seed_hit", out)


def prior(rows):
    out = {}
    x = [r["osm"] for r in rows]; y = [r["n"] for r in rows]
    out["all"] = dict(spearman=float(stats.spearmanr(x, y)[0]), n=len(x))
    for s in sorted({r["source"] for r in rows}):
        rr = [r for r in rows if r["source"] == s]
        out[s] = dict(spearman=float(stats.spearmanr([r["osm"] for r in rr], [r["n"] for r in rr])[0]), n=len(rr))
    # how well would the OSM count alone have predicted gate 2 (>= 3 SAM objects)?
    a = [r for r in rows if r["osm"] >= Q.MIN_OBJECTS]
    out["osm_ge3_then_gate2"] = sum(r["gate2"] for r in a) / len(a)
    print(json.dumps(out, indent=1))
    E.save("sampling_prior", out)


def coverage(rows):
    rnd = [r for r in rows if r["random"]]
    N = len(rows)
    out = {}
    for c in B.VOCAB:
        have = sum(c in r["cats"] for r in rows)
        base = sum(c in r["cats"] for r in rnd) / len(rnd)
        out[c] = dict(tiles=have, expected_if_uniform=base * N, instances=sum(r["cats"].get(c, 0) for r in rows), level=B.VOCAB[c][0])
    for c, v in sorted(out.items(), key=lambda kv: -kv[1]["tiles"]):
        print(f"{c:22s} tiles {v['tiles']:5d}  uniform would give ~{v['expected_if_uniform']:7.0f}  instances {v['instances']}")
    E.save("sampling_coverage", out)


CHECKS = [("water", "water_max", ">"), ("flat", "flat_max", ">"), ("edges", "edge_min", "<"), ("bright", "bright_max", ">"),
          ("sharp", "sharp_min", "<"), ("nodata", "nodata_max", ">"), ("cast", "cast_max", ">")]


def gates(rows):
    M = manifest()
    out = dict(reasons=collections.Counter(), sensitivity={}, borderline={})
    for m in M:
        for r in m.get("gate1_reasons", []):
            out["reasons"][r.split(" ")[0] if not r.startswith("few edges") else "few edges"] += 1
    for k, th, op in CHECKS:
        row = {}
        for f in (0.8, 1.0, 1.25):
            n = 0
            for m in M:
                p = Q.PROFILES[m["source"]]
                v, t = m["scores"][k], p[th] * f
                n += (v > t) if op == ">" else (v < t)
            row[str(f)] = n
        out["sensitivity"][k] = row
    # tiles that only just passed a check (within 10 % of a threshold) vs the rest: SAM 3 objects
    nobj = {r["id"]: r for r in rows}
    near, far = [], []
    for m in M:
        if not m.get("gate1") or m["id"] not in nobj:
            continue
        p = Q.PROFILES[m["source"]]
        close = any((abs(m["scores"][k] - p[th]) / p[th] < 0.10) for k, th, _ in CHECKS if p[th])
        (near if close else far).append(nobj[m["id"]])
    out["borderline"] = dict(near=dict(tiles=len(near), objects=describe([r["n"] for r in near]), categories=describe([r["n_cat"] for r in near]),
                                       gate2=sum(r["gate2"] for r in near) / len(near)),
                             far=dict(tiles=len(far), objects=describe([r["n"] for r in far]), categories=describe([r["n_cat"] for r in far]),
                                      gate2=sum(r["gate2"] for r in far) / len(far)),
                             p_value=float(stats.mannwhitneyu([r["n"] for r in near], [r["n"] for r in far]).pvalue))
    # correlation of each pixel statistic with the number of objects found, among kept tiles
    out["spearman_with_objects"] = {}
    for k, _, _ in CHECKS:
        xs = [m["scores"][k] for m in M if m["id"] in nobj]
        ys = [nobj[m["id"]]["n"] for m in M if m["id"] in nobj]
        out["spearman_with_objects"][k] = float(stats.spearmanr(xs, ys)[0])
    gate2_fail = [r for r in rows if not r["gate2"]]
    out["gate2"] = dict(fail=len(gate2_fail), of=len(rows))
    out["reasons"] = dict(out["reasons"])
    print(json.dumps(out, indent=1))
    E.save("sampling_gates", out)
    sheets([m for m in M if not m.get("gate1")], "rejected")
    sheets(gate2_fail, "gate2_fail", key="id")


def sheets(items, name, key="id", per=48, cols=8, px=160):
    """Contact sheets with the reason under each thumbnail, for a visual audit of the rejected tiles."""
    man = {m["id"]: m for m in manifest()}
    for k0 in range(0, len(items), per):
        part = items[k0:k0 + per]
        rows_n = math.ceil(len(part) / cols)
        S = Image.new("RGB", (cols * px, rows_n * (px + 16)), "white")
        d = ImageDraw.Draw(S)
        for i, it in enumerate(part):
            m = man[it[key]]
            p = os.path.join(TILES, m["file"])
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert("RGB").resize((px, px))
            x, y = (i % cols) * px, (i // cols) * (px + 16)
            S.paste(im, (x, y))
            lab = ",".join(r.split(" ")[0] for r in m.get("gate1_reasons", [])) or f"{it.get('n', '?')} obj"
            d.text((x + 3, y + px + 2), f"{i + k0}:{lab}"[:26], fill="black")
        S.save(os.path.join(E.FIG, f"{name}_{k0 // per}.jpg"), quality=80)
    print("sheets", name, math.ceil(len(items) / per))


if __name__ == "__main__":
    R = tile_rows()
    print(len(R), "kept tiles with boxes;", sum(r["random"] for r in R), "drawn at random")
    todo = sys.argv[1:] or ["osm_vs_random", "seed_hit", "prior", "coverage", "gates"]
    for t in todo:
        print("=====", t)
        globals()[t](R)
