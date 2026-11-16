"""Score a model on RSVG-Shift (metrics of benchmark_spec.md, Sec. 6).

Ground truth: the benchmark file, JSON Lines, one record per image as in benchmark_spec.md Sec. 3b
(image_id, source, block, objects with hbb / obb / mask, expressions with targets and tags).

Predictions: JSON Lines, one line per expression:
  {"image_id": "...", "expr_id": "e1", "boxes": [[x1, y1, x2, y2], ...], "scores": [...],
   "obbs": [[[x, y] x 4], ...] (optional), "masks": [<COCO RLE>, ...] (optional)}
An empty "boxes" list means the model says "nothing matches". Boxes are in pixels, upright, corner format.

Rules.
  - Single-target: the top-scored box is the answer (Pr@0.5 main, Pr@0.7, mIoU, cumIoU), for the upright box and,
    when given, the rotated box (exact convex polygon IoU) and the mask.
  - Block G and the "says none" counts: boxes with score >= --thr (default 0.5) are the answer; a single-box model
    without scores always answers one box, so N-acc is n/a for it (spec: tune the threshold on DIOR-RSVG val).
      N-acc  zero-target expressions answered with no box (hard and easy reported apart)
      T-acc  expressions with targets not answered with "none"
      multi  precision / recall / F1 with Hungarian matching at IoU >= 0.5, and Pr@(F1=1)
  - Paired consistency: objects whose simple AND complex expressions are both correct at IoU 0.5.
  - Shift gaps: text = simple - complex (within A), source = A - B, category = B - C.
  - 95 % confidence intervals by bootstrap over IMAGES (expressions on one image are correlated: design effect,
    journey report Sec. 3); --compare runs a paired bootstrap of the difference between two models.

Usage:
  python benchmark/evaluate.py --gt bench.jsonl --pred model.jsonl [--compare other.jsonl] [--thr 0.5] [--out res.json]
  python benchmark/evaluate.py --selftest
"""
import argparse, json, random, sys
from collections import defaultdict

import numpy as np

N_BOOT = 2000


# ---------------- geometry ----------------
def iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return (inter / union if union > 0 else 0.0), inter, union


def xywh2xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def _area(p):
    x, y = np.asarray(p, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _ccw(p):
    p = [tuple(map(float, q)) for q in p]
    x, y = np.asarray(p).T
    return p if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0 else p[::-1]


def _clip(subject, clipper):
    """Sutherland-Hodgman: intersection of two convex polygons (counter-clockwise)."""
    out = subject
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
        def cross(p, q):
            dx, dy = q[0] - p[0], q[1] - p[1]
            ex, ey = b[0] - a[0], b[1] - a[1]
            den = dx * ey - dy * ex                    # segment p->q meets the clip line a->b at p + t (q - p)
            t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / den if den else 0.0
            return (p[0] + t * dx, p[1] + t * dy)
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(cross(s, e))
                out.append(e)
            elif inside(s):
                out.append(cross(s, e))
            s = e
    return out


def iou_poly(p, q):
    p, q = _ccw(p), _ccw(q)
    inter_poly = _clip(p, q)
    inter = _area(inter_poly) if len(inter_poly) >= 3 else 0.0
    union = _area(p) + _area(q) - inter
    return (inter / union if union > 0 else 0.0), inter, union


def iou_mask(a, b):
    from pycocotools import mask as mu
    norm = lambda m: dict(size=m["size"], counts=m["counts"].encode() if isinstance(m["counts"], str) else m["counts"])
    a, b = norm(a), norm(b)
    inter = float(mu.area(mu.merge([a, b], intersect=True)))
    union = float(mu.area(mu.merge([a, b], intersect=False)))
    return (inter / union if union > 0 else 0.0), inter, union


def hungarian_tp(pred, gt, thr=0.5):
    if not pred or not gt:
        return 0
    from scipy.optimize import linear_sum_assignment
    m = np.array([[iou_xyxy(p, g)[0] for g in gt] for p in pred])
    r, c = linear_sum_assignment(-m)
    return int((m[r, c] >= thr).sum())


# ---------------- per-expression scoring ----------------
def score_expression(rec, e, pr, thr):
    """-> dict of per-expression outcomes (None where not applicable)."""
    objs = {o["obj_id"]: o for o in rec["objects"]}
    boxes = pr.get("boxes") or []
    scores = pr.get("scores")
    order = list(np.argsort(-np.asarray(scores))) if scores is not None and len(scores) == len(boxes) else list(range(len(boxes)))
    kept = [i for i in order if scores is None or scores[i] >= thr]
    says_none = (len(kept) == 0) if scores is not None else (len(boxes) == 0)
    r = dict(image_id=rec["image_id"], block=e.get("block", rec.get("block")), source=rec.get("source"), n_type=e["n_type"],
             complexity=e.get("complexity"), expr_type=e.get("expr_type"), zero_kind=e.get("zero_kind"),
             says_none=says_none, scored=scores is not None)
    tg = e.get("targets") or []
    if e["n_type"] == "single" and len(tg) == 1:
        o = objs[tg[0]]
        r.update(category=o.get("category"), cat_level=o.get("cat_level"), obj=(rec["image_id"], tg[0]))
        if order:
            top = order[0]
            r["iou"], r["inter"], r["union"] = iou_xyxy(boxes[top], xywh2xyxy(o["hbb"]))
            if pr.get("obbs") and o.get("obb"):
                r["iou_obb"], r["inter_obb"], r["union_obb"] = iou_poly(pr["obbs"][top], o["obb"])
            if pr.get("masks") and o.get("mask"):
                m = o["mask"]
                if isinstance(m, str):
                    import ast
                    m = ast.literal_eval(m)
                r["iou_mask"], r["inter_mask"], r["union_mask"] = iou_mask(pr["masks"][top], m)
        else:
            r["iou"], r["inter"] = 0.0, 0.0
            o_b = xywh2xyxy(o["hbb"]); r["union"] = (o_b[2] - o_b[0]) * (o_b[3] - o_b[1])
    if e["n_type"] in ("multi", "single"):
        gt = [xywh2xyxy(objs[t]["hbb"]) for t in tg]
        pb = [boxes[i] for i in kept] if scores is not None else boxes
        tp = hungarian_tp(pb, gt)
        r.update(m_tp=tp, m_np=len(pb), m_ng=len(gt))
    return r


# ---------------- aggregation ----------------
def agg(rows):
    """metrics over a list of per-expression rows (any mix)."""
    out = {}
    s = [r for r in rows if "iou" in r]
    if s:
        iou = np.array([r["iou"] for r in s])
        out.update(n_single=len(s), pr50=float((iou >= 0.5).mean()), pr70=float((iou >= 0.7).mean()), miou=float(iou.mean()),
                   cumiou=float(sum(r["inter"] for r in s) / max(sum(r["union"] for r in s), 1e-9)))
        for k in ("obb", "mask"):
            t = [r for r in s if f"iou_{k}" in r]
            if t:
                v = np.array([r[f"iou_{k}"] for r in t])
                out.update({f"{k}_n": len(t), f"{k}_pr50": float((v >= 0.5).mean()), f"{k}_miou": float(v.mean())})
    z = [r for r in rows if r["n_type"] == "zero"]
    if z and all(r["scored"] for r in z):
        out["n_acc"] = float(np.mean([r["says_none"] for r in z])); out["n_zero"] = len(z)
        for kind in ("hard", "easy"):
            zk = [r for r in z if r.get("zero_kind") == kind]
            if zk:
                out[f"n_acc_{kind}"] = float(np.mean([r["says_none"] for r in zk]))
    elif z:
        out["n_acc"] = None
    t = [r for r in rows if r["n_type"] in ("single", "multi") and r["scored"]]
    if t:
        out["t_acc"] = float(np.mean([not r["says_none"] for r in t]))
    m = [r for r in rows if r["n_type"] == "multi"]
    if m:
        tp, npred, ng = (sum(r[k] for r in m) for k in ("m_tp", "m_np", "m_ng"))
        p, rc = tp / max(npred, 1), tp / max(ng, 1)
        out.update(n_multi=len(m), multi_p=p, multi_r=rc, multi_f1=2 * p * rc / max(p + rc, 1e-9),
                   multi_pr_f1_1=float(np.mean([r["m_tp"] == r["m_np"] == r["m_ng"] for r in m])))
    return out


def consistency(rows):
    by = defaultdict(dict)
    for r in rows:
        if "iou" in r and r.get("complexity"):
            by[r["obj"]][r["complexity"]] = r["iou"] >= 0.5
    pairs = [v for v in by.values() if "simple" in v and "complex" in v]
    return dict(n_pairs=len(pairs), both_correct=float(np.mean([v["simple"] and v["complex"] for v in pairs]))) if pairs else {}


GAPS = {"text (A simple - A complex)": (lambda r: r["block"] == "A" and r["complexity"] == "simple",
                                       lambda r: r["block"] == "A" and r["complexity"] == "complex"),
        "source (A - B)": (lambda r: r["block"] == "A", lambda r: r["block"] == "B"),
        "category (B - C)": (lambda r: r["block"] == "B", lambda r: r["block"] == "C")}


def pr50(rows):
    s = [r["iou"] >= 0.5 for r in rows if "iou" in r]
    return float(np.mean(s)) if s else None


def bootstrap(rows, stat, n=N_BOOT, seed=0):
    """95 % CI by resampling images (all expressions of an image together)."""
    by = defaultdict(list)
    for r in rows:
        by[r["image_id"]].append(r)
    ims = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [r for i in (rng.choice(ims) for _ in ims) for r in by[i]]
        v = stat(smp)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def report(rows):
    res = dict(overall=agg(rows), consistency=consistency(rows), by={})
    res["overall"]["pr50_ci"] = bootstrap(rows, pr50)
    for key in ("block", "complexity", "cat_level", "expr_type", "source", "n_type", "category"):
        vals = sorted({r.get(key) for r in rows if r.get(key) is not None})
        res["by"][key] = {}
        for v in vals:
            sub = [r for r in rows if r.get(key) == v]
            a = agg(sub)
            if key in ("block", "complexity", "cat_level") and "pr50" in a:
                a["pr50_ci"] = bootstrap(sub, pr50, n=500)
            res["by"][key][str(v)] = a
    res["gaps"] = {}
    for name, (fa, fb) in GAPS.items():
        A, Bs = [r for r in rows if fa(r)], [r for r in rows if fb(r)]
        if pr50(A) is not None and pr50(Bs) is not None:
            stat = lambda smp: (lambda a, b: None if a is None or b is None else a - b)(pr50([r for r in smp if fa(r)]), pr50([r for r in smp if fb(r)]))
            res["gaps"][name] = dict(pr50_gap=pr50(A) - pr50(Bs), ci=bootstrap(rows, stat, n=1000))
    return res


def evaluate(gt_path, pred_path, thr):
    recs = [json.loads(l) for l in open(gt_path) if l.strip()]
    preds = {}
    for l in open(pred_path):
        if l.strip():
            p = json.loads(l); preds[(p["image_id"], p["expr_id"])] = p
    rows, missing = [], 0
    for rec in recs:
        for e in rec["expressions"]:
            p = preds.get((rec["image_id"], e["expr_id"]))
            if p is None:
                missing += 1; p = {"boxes": [], "scores": []}     # a missing answer counts as "none"
            rows.append(score_expression(rec, e, p, thr))
    return rows, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt"); ap.add_argument("--pred"); ap.add_argument("--compare")
    ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rows, missing = evaluate(a.gt, a.pred, a.thr)
    res = dict(pred=a.pred, expressions=len(rows), missing_predictions=missing, threshold=a.thr, **report(rows))
    if a.compare:
        rows2, _ = evaluate(a.gt, a.compare, a.thr)
        both = list(zip(rows, rows2))          # same ground truth, same order
        diff = pr50([x for x, _ in both]) - pr50([y for _, y in both])
        by = defaultdict(list)
        for x, y in both:
            by[x["image_id"]].append((x, y))
        rng, ims, vals = random.Random(1), list(by), []
        for _ in range(N_BOOT):
            smp = [p for i in (rng.choice(ims) for _ in ims) for p in by[i]]
            a1, a2 = pr50([x for x, _ in smp]), pr50([y for _, y in smp])
            if a1 is not None and a2 is not None:
                vals.append(a1 - a2)
        res["compare"] = dict(other=a.compare, pr50_diff=diff, ci=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                              p_le_0=float(np.mean(np.array(vals) <= 0)))
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        open(a.out, "w").write(txt)
    o = res["overall"]
    print(f"{len(rows)} expressions ({missing} without prediction). Pr@0.5 {o.get('pr50', float('nan')):.3f} "
          f"CI {res['overall']['pr50_ci']}  mIoU {o.get('miou', float('nan')):.3f}  N-acc {o.get('n_acc')}  multi F1 {o.get('multi_f1')}")
    for k, v in res["gaps"].items():
        print(f"  gap {k}: {v['pr50_gap']:+.3f}  CI {v['ci']}")
    if "compare" in res:
        print(f"  vs {a.compare}: {res['compare']['pr50_diff']:+.3f}  CI {res['compare']['ci']}")
    if not a.out:
        print(txt)


# ---------------- self-test ----------------
def selftest():
    # geometry
    assert abs(iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10])[0] - 1 / 3) < 1e-9
    sq = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert abs(iou_poly(sq, [[5, 0], [15, 0], [15, 10], [5, 10]])[0] - 1 / 3) < 1e-9
    assert abs(iou_poly(sq, sq[::-1])[0] - 1) < 1e-9
    dia = [[5, -2], [12, 5], [5, 12], [-2, 5]]                     # a diamond (area 98) sticking out of each side
    inter_expected = 98 - 4 * 4                                     # minus the four tips outside, 2 x 2 triangles of area 4
    got = iou_poly(sq, dia)
    assert abs(got[1] - inter_expected) < 1e-6, got
    from pycocotools import mask as mu
    a = np.zeros((20, 20), np.uint8, order="F"); a[0:10, 0:10] = 1
    b = np.zeros((20, 20), np.uint8, order="F"); b[0:10, 5:15] = 1
    ra, rb = mu.encode(a), mu.encode(b)
    assert abs(iou_mask(ra, rb)[0] - 1 / 3) < 1e-9
    assert hungarian_tp([[0, 0, 10, 10], [20, 20, 30, 30]], [[21, 21, 30, 30], [0, 0, 10, 10]]) == 2
    # a tiny benchmark: 2 images, single / multi / zero
    import os, tempfile
    gt = [dict(image_id="i1", source="pdok", block="B", objects=[
              dict(obj_id=1, category="car", cat_level="seen", hbb=[0, 0, 10, 10], obb=sq),
              dict(obj_id=2, category="car", cat_level="seen", hbb=[50, 50, 10, 10])],
              expressions=[dict(expr_id="e1", text="the car", targets=[1], n_type="single", complexity="simple"),
                           dict(expr_id="e2", text="the car top left", targets=[1], n_type="single", complexity="complex"),
                           dict(expr_id="e3", text="all cars", targets=[1, 2], n_type="multi", complexity="simple"),
                           dict(expr_id="e4", text="the red bus", targets=[], n_type="zero", zero_kind="hard")]),
          dict(image_id="i2", source="ign", block="C", objects=[dict(obj_id=1, category="excavator", cat_level="novel", hbb=[0, 0, 20, 20])],
               expressions=[dict(expr_id="e1", text="the excavator", targets=[1], n_type="single", complexity="simple"),
                            dict(expr_id="e2", text="the crane", targets=[], n_type="zero", zero_kind="easy")])]
    pred = [dict(image_id="i1", expr_id="e1", boxes=[[0, 0, 10, 10]], scores=[0.9], obbs=[sq]),
            dict(image_id="i1", expr_id="e2", boxes=[[50, 50, 60, 60], [0, 0, 10, 10]], scores=[0.8, 0.7]),   # wrong top box
            dict(image_id="i1", expr_id="e3", boxes=[[0, 0, 10, 10], [50, 50, 60, 60]], scores=[0.9, 0.9]),
            dict(image_id="i1", expr_id="e4", boxes=[[0, 0, 10, 10]], scores=[0.2]),                          # says none
            dict(image_id="i2", expr_id="e1", boxes=[[0, 0, 20, 15]], scores=[0.9]),                           # IoU 0.75
            dict(image_id="i2", expr_id="e2", boxes=[[0, 0, 20, 20]], scores=[0.6])]                           # false alarm
    d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
    try:
        g, p = os.path.join(d, "gt.jsonl"), os.path.join(d, "pred.jsonl")
        open(g, "w").write("\n".join(json.dumps(x) for x in gt)); open(p, "w").write("\n".join(json.dumps(x) for x in pred))
        rows, missing = evaluate(g, p, 0.5)
    finally:
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
    r = report(rows)
    o = r["overall"]
    assert missing == 0 and o["n_single"] == 3
    assert abs(o["pr50"] - 2 / 3) < 1e-9 and abs(o["pr70"] - 2 / 3) < 1e-9, o
    assert abs(o["miou"] - (1 + 0 + 0.75) / 3) < 1e-9
    assert o["n_acc"] == 0.5 and o["n_acc_hard"] == 1.0 and o["n_acc_easy"] == 0.0
    assert o["multi_f1"] == 1.0 and o["multi_pr_f1_1"] == 1.0 and o["t_acc"] == 1.0
    assert r["consistency"] == dict(n_pairs=1, both_correct=0.0)
    assert abs(r["gaps"]["category (B - C)"]["pr50_gap"] - (0.5 - 1.0)) < 1e-9
    assert o["obb_n"] == 1 and o["obb_pr50"] == 1.0
    print("selftest ok")


if __name__ == "__main__":
    main()
