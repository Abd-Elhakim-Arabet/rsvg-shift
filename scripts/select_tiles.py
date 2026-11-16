"""Choose which tiles the human reviews, so that the benchmark quotas are met for the least review time.

Benchmark (projects-reports/rsvg-shift/benchmark_spec.md): block B = 400 single-target objects of seen categories,
block C = 500 of fine / novel categories, on new sources; no category above 15 % of a block; at least 60 % of objects
with a same-category distractor; at most PER_TILE single-target objects per tile (the design effect, journey report
Sec. 3). We aim at SLACK x the targets, because some objects will be rejected in review or in the sentence check.

Supply per tile: the reviewed objects for tiles already done, else the SAM 3 proposals with score >= 0.5 minus those
the size rule dismisses. Each tile "costs" its expected review time (FIXED_S + S_PER_OBJ x objects, measured on the 24
first reviewed tiles), and offers up to PER_TILE objects of different categories, each worth the remaining need of its
(block, category) and of its source, with a bonus when it has a same-category distractor. Tiles are picked greedily by
value per second (done tiles cost nothing), which is the classic greedy for budgeted coverage.

Output: data/selection/benchmark_tiles.json  (ranked tiles with their planned objects, plus the expected coverage).
Usage:  .venv/bin/python scripts/select_tiles.py [--max-tiles 450]
        .venv/bin/python scripts/select_tiles.py --extend [--add 300]   (more tiles after rejections / lost objects)
"""
import argparse, collections, glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import size_filter as SF  # noqa: E402

VOCAB_LEVEL = None
BOXES, REVIEW = (os.path.join(ROOT, "data", d) for d in ("boxes_sam3", "review_boxes_sam3"))
OUT = os.path.join(ROOT, "data", "selection", "benchmark_tiles.json")
TARGET = {"B": 400, "C": 500}
SLACK = 1.3
CAP_SHARE = 0.15
PER_TILE = 3
FIXED_S, S_PER_OBJ = 30.0, 3.1
DISTR_W = 7.0
SOURCES = ("ign", "naip", "pdok", "swisstopo")
STUDY = os.path.join(ROOT, "data", "study", "study_set.json")


def levels():
    import boxes as B
    return {c: lvl for c, (lvl, _) in B.VOCAB.items()}


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def supply():
    """tile id -> dict(source, done, n_objects, cats={category: count})"""
    man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "tiles", "manifest.jsonl")) if l.strip()}
    study = json.load(open(STUDY)) if os.path.exists(STUDY) else {"pairs": []}
    manual = {p["manual"]["id"] for p in study["pairs"]}
    out = {}
    for p in sorted(glob.glob(os.path.join(BOXES, "*.json"))):
        tid = os.path.basename(p)[:-5]
        if tid in manual:              # comparison tiles annotated from scratch: not part of the selection
            continue
        rp = os.path.join(REVIEW, tid + ".json")
        rv = json.load(open(rp)) if os.path.exists(rp) else None
        status = (rv or {}).get("review", {}).get("status")
        if status == "rejected":
            continue
        if status == "done":
            objs = rv["objects"]
        else:
            a = json.load(open(p))
            if not a.get("gate2_det", True):
                continue
            why = SF.reasons([(o["category"], SF.length_px(box=xyxy(o["hbb"]), obb=o.get("obb"))) for o in a["objects"]],
                             man.get(tid, {}).get("gsd_m"))
            objs = [o for o, w in zip(a["objects"], why) if o["score"] >= 0.5 and not w]
        cats = collections.Counter(o["category"] for o in objs)
        out[tid] = dict(source=man.get(tid, {}).get("source", tid.split("_")[0]), done=status == "done",
                        in_progress=status == "in progress", n_objects=len(objs), cats=dict(cats))
    return out


def select(sup, lvl, max_tiles, pre=()):
    """pre: [(tile, [(cat, block, distractor)])] already in the benchmark; counted first, never re-picked."""
    goal = {b: TARGET[b] * SLACK for b in TARGET}
    cap = {b: TARGET[b] * CAP_SHARE * SLACK for b in TARGET}
    blk = lambda c: "C" if lvl.get(c) in ("fine", "novel") else "B"
    got = collections.Counter()           # (block, cat) -> planned objects
    got_b = collections.Counter()         # block -> planned objects
    got_s = collections.Counter()         # (block, source) -> planned objects
    distr = collections.Counter()         # block -> planned objects with a same-category distractor

    def picks(t):
        """best up-to-PER_TILE objects (distinct categories) for tile t -> (value, [(cat, block, has_distractor)])"""
        cand = []
        for c, n in t["cats"].items():
            b = blk(c)
            need_c = max(0.0, cap[b] - got[(b, c)]) / cap[b]
            need_b = max(0.0, goal[b] - got_b[b]) / goal[b]
            need_s = max(0.0, goal[b] / 4 - got_s[(b, t["source"])]) / (goal[b] / 4)
            if need_c <= 0 or need_b <= 0:
                continue
            # distractor bonus grows while the block is below the 60 % rule (aim at 65 % for slack)
            share = distr[b] / got_b[b] if got_b[b] else 0.0
            v = need_c * (0.5 + 0.5 * need_s) * ((1.0 + DISTR_W * max(0.2, (0.65 - share) / 0.65)) if n >= 2 else 1.0)
            # scarce categories first: a category with little supply anywhere is worth more
            v *= 1 + 2 * SCARCE.get(c, 0)
            cand.append((v, c, b, n >= 2))
        cand.sort(reverse=True)
        sel = cand[:PER_TILE]
        return sum(x[0] for x in sel), [(c, b, d) for _, c, b, d in sel]

    total_supply = collections.Counter()
    for t in sup.values():
        for c in t["cats"]:
            total_supply[c] += 1
    # scarcity = how far the number of tiles offering the category falls short of its cap
    SCARCE.update({c: max(0.0, 1 - n / cap[blk(c)]) for c, n in total_supply.items()})

    for t, p in pre:
        for c, b, d in p:
            got[(b, c)] += 1; got_b[b] += 1; got_s[(b, t["source"])] += 1; distr[b] += d
    pre_ids = {t["id"] for t, _ in pre}
    chosen, left = [], {k: v for k, v in sup.items() if k not in pre_ids}
    while left and len(chosen) < max_tiles:
        best, bv, bp = None, 0.0, None
        for tid, t in left.items():
            v, p = picks(t)
            if not p:
                continue
            cost = 0.0 if t["done"] else FIXED_S + S_PER_OBJ * t["n_objects"]
            r = v / (cost + 1e-3) if cost else 1e9 + v
            if r > bv:
                best, bv, bp = tid, r, p
        if best is None:
            break
        t = left.pop(best)
        for c, b, d in bp:
            got[(b, c)] += 1; got_b[b] += 1; got_s[(b, t["source"])] += 1; distr[b] += d
        chosen.append(dict(id=best, source=t["source"], done=t["done"], in_progress=t["in_progress"], n_objects=t["n_objects"],
                           review_s=0 if t["done"] else round(FIXED_S + S_PER_OBJ * t["n_objects"]),
                           plan=[dict(category=c, block=b, distractor=d) for c, b, d in bp]))
        if all(got_b[b] >= goal[b] for b in goal):
            break
    return chosen, dict(got=got, got_b=got_b, got_s=got_s, distr=distr, goal=goal, cap=cap, supply=total_supply)


SCARCE = {}


def extend(lvl, add):
    """Keep the current selection, refill planned objects lost in review on done tiles (free), then append new tiles
    with the same greedy until the goals are met again. Rejected tiles stay listed (plan kept, marked rejected)."""
    old = json.load(open(OUT))
    sup = supply()
    trip = lambda t: [(p["category"], p["block"], p["distractor"]) for p in t["plan"]]
    kept, refill = [], []
    for t in old["tiles"]:
        rp = os.path.join(REVIEW, t["id"] + ".json")
        status = (json.load(open(rp)) if os.path.exists(rp) else {}).get("review", {}).get("status")
        t["rejected"] = status == "rejected"
        if t["rejected"]:
            continue
        s = sup.get(t["id"])
        if status == "done" and s:
            t["plan"] = [p for p in t["plan"] if p["category"] in s["cats"]]   # planned objects lost in review
            if len(t["plan"]) < min(PER_TILE, len(s["cats"])):
                refill.append(t)
        kept.append(t)
    # free refill: the greedy restricted to one done tile's unused categories, everything else counted as given
    for t in refill:
        s = sup[t["id"]]; have = {p["category"] for p in t["plan"]}
        sub = {t["id"]: dict(s, done=True, cats={c: n for c, n in s["cats"].items() if c not in have})}
        pre = [(x, trip(x)) for x in kept if x["id"] != t["id"]] + [(dict(t, id="_self"), trip(t))]
        ch, _ = select(sub, lvl, 1, pre=pre)
        if ch:
            t["plan"] += [dict(p, refill=True) for p in ch[0]["plan"]][:PER_TILE - len(t["plan"])]
    pre = [(x, trip(x)) for x in kept]
    chosen, st = select(sup, lvl, add, pre=pre)
    n0 = len(old["tiles"])
    for i, t in enumerate(chosen):
        t["rank"] = n0 + i + 1; t["extra"] = True
    tiles = old["tiles"] + chosen
    summary = dict(old["summary"], tiles=len(tiles), tiles_by_source=dict(collections.Counter(t["source"] for t in tiles)), extended=time.strftime("%F %T"), added=len(chosen),
                   refilled_tiles=sum(any(p.get("refill") for p in t["plan"]) for t in refill),
                   rejected=sum(t.get("rejected", False) for t in tiles),
                   expected={b: st["got_b"][b] for b in TARGET}, goal={b: round(st["goal"][b]) for b in TARGET},
                   by_source={b: {s_: st["got_s"][(b, s_)] for s_ in SOURCES} for b in TARGET},
                   distractor_share={b: round(st["distr"][b] / max(st["got_b"][b], 1), 3) for b in TARGET},
                   review_hours_added=round(sum(t["review_s"] for t in chosen) / 3600, 1))
    os.rename(OUT, OUT.replace(".json", f"_before_extend_{time.strftime('%Y%m%d_%H%M')}.json"))
    json.dump(dict(summary=summary, tiles=tiles), open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("coverage",)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tiles", type=int, default=450)
    ap.add_argument("--extend", action="store_true", help="keep the current selection and add tiles (see extend())")
    ap.add_argument("--add", type=int, default=300, help="with --extend: at most this many new tiles")
    ap.add_argument("--slack", type=float, default=SLACK, help="goal = target x slack (raise it to add tiles once goals are met)")
    a = ap.parse_args()
    globals()["SLACK"] = a.slack
    lvl = levels()
    if a.extend:
        return extend(lvl, a.add)
    sup = supply()
    chosen, st = select(sup, lvl, a.max_tiles)
    # review order: tiles already done first (free), then by the greedy rank; in-progress tiles next to the done ones
    order = [t for t in chosen if t["done"]] + [t for t in chosen if t["in_progress"] and not t["done"]] + \
            [t for t in chosen if not t["done"] and not t["in_progress"]]
    for i, t in enumerate(order):
        t["rank"] = i + 1
    cov = {b: {c: dict(planned=st["got"][(b, c)], cap=round(st["cap"][b]), tiles_offering=st["supply"][c])
               for c in sorted({c for (bb, c) in st["got"] if bb == b} | {c for c in st["supply"] if (lvl.get(c) in ("fine", "novel")) == (b == "C")})}
           for b in TARGET}
    summary = dict(
        tiles=len(order), tiles_done=sum(t["done"] for t in order), tiles_to_review=sum(not t["done"] for t in order),
        review_hours=round(sum(t["review_s"] for t in order) / 3600, 1),
        planned={b: st["got_b"][b] for b in TARGET}, goal={b: round(st["goal"][b]) for b in TARGET}, target=TARGET,
        distractor_share={b: round(st["distr"][b] / max(st["got_b"][b], 1), 3) for b in TARGET},
        by_source={b: {s: st["got_s"][(b, s)] for s in SOURCES} for b in TARGET},
        tiles_by_source=dict(collections.Counter(t["source"] for t in order)), coverage=cov,
        rules=dict(per_tile=PER_TILE, slack=SLACK, cap_share=CAP_SHARE, cost_s=f"{FIXED_S} + {S_PER_OBJ} x objects"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(summary=summary, tiles=order), open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "coverage"}, indent=1))
    for b in TARGET:
        print(f"--- block {b}")
        for c, r in cov[b].items():
            print(f"   {c:20s} planned {r['planned']:3d} / cap {r['cap']:3d}   tiles offering it {r['tiles_offering']}")


if __name__ == "__main__":
    main()
