#!/usr/bin/env python
"""Apply the v4 label fixes (docs/label_fixes_v4.json) to the reviewed boxes and to the sentence plan.

  apply   1. data/review_boxes_sam3: delete or relabel the listed objects (each change is recorded on the tile:
             review.label_fixes_v4 and, for a relabel, object.label_fix). A backup of the folder is made first.
          2. data/claude_writer: drop the sentences of deleted objects and write data/claude_writer/tasks/<tile>/fix1.json
             with the sentences that must be written again:
               - relabelled objects (new category word);
               - other objects of a category whose count changed, when the sentence counts or compares
                 ("the only ...", "two", "larger than" ...);
               - m1 when its category count changed (re-planned; replaced by an easy zero when no group is left);
               - a hard zero whose source object was deleted, relabelled or rewritten;
               - an easy zero whose category is now present.
             Answers go in answers_fix1.json; `claude_writer.py ingest` reads them after the first answers.
Idempotent: tiles already fixed (review.label_fixes_v4 present) are skipped.
"""
import argparse, collections, json, math, os, random, re, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import claude_writer as W  # noqa: E402
S, B = W.S, W.B

FIXES = os.path.join(S.ROOT, "docs", "label_fixes_v4.json")
REVIEW = os.path.join(S.ROOT, "data", "review_boxes_sam3")
ARCH = os.path.join(S.ROOT, "data", "archive")
COUNTS = re.compile(r"\b(only|one|two|three|four|five|six|seven|eight|both|pair|other|another|than|second|third|row|group|"
                    r"\w+est|larger|smaller|bigger|longer|shorter|wider)\b", re.I)


def backup(src, tag):
    dst = os.path.join(ARCH, f"{os.path.basename(src)}_pre_labelfix_{tag}")
    if not os.path.exists(dst):
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)


def apply(a):
    fx = json.load(open(a.fixes))["fixes"]
    by = collections.defaultdict(list)
    for x in fx:
        by[x["tile"]].append(x)
    tag = time.strftime("%Y%m%d")
    backup(REVIEW, tag); backup(W.PLAN, tag); backup(W.OUT, tag)
    plan = W.jl(W.PLAN)
    n_fix = n_jobs = 0
    for tid, F in sorted(by.items()):
        p = os.path.join(REVIEW, tid + ".json")
        t = json.load(open(p))
        done = {x["obj_id"] for x in t["review"].get("label_fixes_v4", [])}
        F = [x for x in F if x["obj_id"] not in done]      # a fix is applied once; later rounds add to the list
        if not F:
            continue
        old_cnt = collections.Counter(o["category"] for o in t["objects"])
        dele = {x["obj_id"] for x in F if x["action"] == "delete"}
        rel = {x["obj_id"]: x["new_category"] for x in F if x["action"] == "relabel"}
        for o in t["objects"]:
            if o["obj_id"] in rel:
                o["label_fix"] = dict(old_category=o["category"], date="2026-10-31")
                o["category"], o["cat_level"] = rel[o["obj_id"]], B.VOCAB[rel[o["obj_id"]]][0]
        t["objects"] = [o for o in t["objects"] if o["obj_id"] not in dele]
        t["n_objects"] = len(t["objects"])
        t["review"]["label_fixes_v4"] = t["review"].get("label_fixes_v4", []) + [dict({k: x[k] for k in x if k != "tile"}, round=a.tag) for x in F]
        W.jw(p, t)
        n_fix += len(F)
        P = plan["tiles"].get(tid)
        if P:
            n_jobs += replan(plan, P, t, dele, rel, old_cnt, a.tag)
    plan["updated"] = time.strftime("%F %T")
    W.jw(W.PLAN, plan)
    print(f"{n_fix} fixes applied on {len(by)} tiles; {n_jobs} sentences to rewrite (tasks/*/fix{a.tag}.json)")


def replan(plan, P, t, dele, rel, old_cnt, tag="1"):
    tid, objs = t["image_id"], t["objects"]
    cnt = collections.Counter(o["category"] for o in objs)
    changed = {c for c in set(cnt) | set(old_cnt) if cnt[c] != old_cnt[c]}
    rec = W.jl(os.path.join(W.OUT, tid + ".json")) or {"expressions": []}
    txt = {e["expr_id"]: e["text"] for e in rec["expressions"]}
    tl = plan["tally"]
    if not objs:                                  # every object deleted: the tile leaves the sentence set
        for x in P["objects"]:
            tl["types"][x["type"]] -= 1
        for z in P["zeros"]:
            tl["zero"][z["kind"]] -= 1
        del plan["tiles"][tid]
        o = os.path.join(W.OUT, tid + ".json")
        if os.path.exists(o):
            os.remove(o)                              # a copy is in data/archive/out_pre_labelfix_*
        return 0
    keep = []
    for x in P["objects"]:
        if x["obj_id"] in dele:
            tl["types"][x["type"]] -= 1
            continue
        keep.append(x)
    P["objects"] = keep
    redo = set()
    for x in keep:
        oid = x["obj_id"]
        if oid in rel:
            x["category"] = rel[oid]
            redo.add(oid)
        x["n_same"] = cnt[x["category"]] - 1
        x["ask_fine"] = x["category"] in W.FINE_CATS and x["plan_block"] != "B"
        if x["category"] in changed and oid not in redo:
            gained = cnt[x["category"]] > old_cnt[x["category"]]
            if gained or COUNTS.search(txt.get(f"{oid}s", "") + " " + txt.get(f"{oid}c", "")):
                redo.add(oid)
    jobs_extra = []
    m = P["multi"]
    if m and (m["category"] in changed or set(m["targets"]) & (dele | set(rel))):
        rng = random.Random(tid + "fix")
        groups = sorted(c for c, n in cnt.items() if n >= 2)
        if groups:
            c = m["category"] if cnt[m["category"]] >= 2 else rng.choice(groups)
            os_ = [o for o in objs if o["category"] == c]
            tg = [i for i in m["targets"] if i not in dele and i not in rel] if c == m["category"] else []
            if len(tg) < 2:
                tg = [o["obj_id"] for o in os_] if len(os_) <= 6 else \
                    [o["obj_id"] for o in sorted(os_, key=lambda o: math.dist(S.centre(o), S.centre(os_[0])))[:min(4, len(os_))]]
            P["multi"] = dict(category=c, targets=sorted(tg), n_cat=len(os_))
            jobs_extra.append("m1")
        else:                                     # no category with two objects left: m1 becomes an easy zero (count rule 2n+2)
            P["multi"] = None
            P["zeros"].append(dict(id="z2", kind="easy", absent=[]))
            tl["zero"]["easy"] += 1
            jobs_extra.append("z2")
    absent = [c for c in B.VOCAB if c not in cnt]
    for z in P["zeros"]:
        if z["kind"] == "hard":
            if z["source"] in dele or z["source"] in redo or z["source"] not in {x["obj_id"] for x in keep}:
                if z["source"] in dele or not any(x["obj_id"] == z["source"] for x in keep):
                    src = next((x for x in keep if x["planned"]), None) or max(
                        keep, key=lambda x: next(o["hbb"][2] * o["hbb"][3] for o in objs if o["obj_id"] == x["obj_id"]))
                    z["source"] = src["obj_id"]
                    redo.add(src["obj_id"])           # its complex sentence is written in the same task, before the zero
                z["category"] = next(x["category"] for x in keep if x["obj_id"] == z["source"])
                jobs_extra.append(z["id"])
        else:
            z["absent"] = absent
            r = next((e for e in rec["expressions"] if e["expr_id"] == z["id"]), None)
            if z["id"] not in jobs_extra and (not r or (r.get("category") or "") not in absent):
                jobs_extra.append(z["id"])
    P["n_expected"] = 2 * len(keep) + 2
    P.setdefault("label_fixes_v4", {})[tag] = dict(deleted=sorted(dele), relabelled=rel, rewrite=sorted(redo) + jobs_extra)
    # the old out record: drop deleted objects' sentences and the history of sentences being rewritten
    ids_redo = {f"{i}{k}" for i in redo for k in "sc"} | set(jobs_extra)
    E = []
    for e in rec["expressions"]:
        if e["targets"] and set(e["targets"]) & dele and e["kind"] in ("simple", "complex"):
            continue
        if e["expr_id"] in ids_redo:
            e.pop("repairs", None)
        E.append(e)
    rec["expressions"] = E
    if os.path.exists(os.path.join(W.OUT, tid + ".json")):
        W.jw(os.path.join(W.OUT, tid + ".json"), rec)
    write_fix_task(t, P, redo, jobs_extra, tag)
    return 2 * len(redo) + len(jobs_extra)


def write_fix_task(t, P, redo, extra, tag="1"):
    tid, d = t["image_id"], os.path.join(W.TASKS, t["image_id"])
    os.makedirs(d, exist_ok=True)
    im = S.Image.open(os.path.join(S.TILES, t["file"])).convert("RGB")
    objs = t["objects"]
    same = lambda c, ex: {o["obj_id"] for o in objs if o["category"] == c and o["obj_id"] not in ex}
    srcs = {z["source"] for z in P["zeros"] if z["kind"] == "hard"}
    jobs = []
    for x in sorted((x for x in P["objects"] if x["obj_id"] in redo), key=lambda x: x["obj_id"] not in srcs):
        oid = x["obj_id"]
        S.marked(im, objs, {oid}, same(x["category"], {oid})).save(os.path.join(d, f"obj{oid}_scene.png"))
        S.zoom(im, objs, {oid})[0].save(os.path.join(d, f"obj{oid}_zoom.png"))
        jobs.append(dict(job=f"obj{oid}", images=[f"obj{oid}_scene.png", f"obj{oid}_zoom.png"], prompt=W.p_object(x)))
    m = P["multi"]
    if "m1" in extra and m:
        tg = set(m["targets"])
        S.marked(im, objs, tg, same(m["category"], tg)).save(os.path.join(d, "multi_scene.png"))
        S.zoom(im, objs, tg, factor=2.0)[0].save(os.path.join(d, "multi_zoom.png"))
        jobs.append(dict(job="m1", images=["multi_scene.png", "multi_zoom.png"], prompt=W.p_multi(m)))
    for z in P["zeros"]:
        if z["id"] not in extra:
            continue
        if z["kind"] == "hard":
            s = z["source"]
            if s not in redo:                         # source sentence unchanged: show the zero its images (regenerated)
                x = next(x for x in P["objects"] if x["obj_id"] == s)
                S.marked(im, objs, {s}, same(x["category"], {s})).save(os.path.join(d, f"obj{s}_scene.png"))
                S.zoom(im, objs, {s})[0].save(os.path.join(d, f"obj{s}_zoom.png"))
            jobs.append(dict(job=z["id"], images=[f"obj{s}_scene.png", f"obj{s}_zoom.png"], prompt=W.p_zero(z)))
        else:
            im.save(os.path.join(d, "scene.png"))
            jobs.append(dict(job=z["id"], images=["scene.png"], prompt=W.p_zero(z)))
    if jobs:
        W.jw(os.path.join(d, f"fix{tag}.json"), dict(tile=tid, part=f"fix{tag}", answers=f"answers_fix{tag}.json", jobs=jobs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("apply"); p.add_argument("--fixes", default=FIXES); p.add_argument("--tag", default="1",
                                                     help="round tag: task files fix<tag>.json (round 2 = 'b', sorts after the numbered ones)")
    a = ap.parse_args()
    apply(a)


if __name__ == "__main__":
    main()
