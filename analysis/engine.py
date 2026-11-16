"""Shared engine for the analysis experiments (analysis/*.py).

Everything starts from the published SAM 3 predictions (validation/<ds>/predictions*.json.gz) and the answer keys read
by validation/common.py, so every number in the journey report can be recomputed without a GPU.

A *variant* is a function  f(dets, gt, cat, thr) -> (tp, n_pred, n_gt)  for one image. The engine evaluates a variant
on every image, category and threshold of the grid (in parallel, cached on disk), then scores it the same way as the
published results: threshold picked on one half of the images and counted on the other half (held-out), or picked
and counted on all images (in-sample).
"""
import gzip, hashlib, json, os, pickle, random, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "validation"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import common as C  # noqa: E402
import evaluate as EV  # noqa: E402

CACHE = os.path.join(ROOT, "data", "analysis")
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
for d in (CACHE, RES, FIG):
    os.makedirs(d, exist_ok=True)
GRID = C.GRID
FEW = 20
WORKERS = 16


def _init():
    import torch
    torch.set_num_threads(1)


_DATA = {}


def data(ds):
    """-> dict(ids, zoom, whole, gt, crop): predictions per image (lists aligned with ids), answer key, crop-only dets."""
    if ds not in _DATA:
        z, w = EV.load_preds(ds, ""), EV.load_preds(ds, "_whole")
        ids = [r["id"] for r in z]
        gt = EV.load_gt(ds, ids)
        crop = []
        for rz, rw in zip(z, w):
            S = {(d[2], d[1], tuple(d[0])) for d in rw["dets"]}
            crop.append([d for d in rz["dets"] if (d[2], d[1], tuple(d[0])) not in S])
        _DATA[ds] = dict(ids=ids, zoom=[r["dets"] for r in z], whole=[r["dets"] for r in w], gt=gt, crop=crop,
                         obb=EV.META[ds]["metric"] == "obb", size=_sizes(ds, ids))
    return _DATA[ds]


def _sizes(ds, ids):
    doc = json.load(gzip.open(os.path.join(C.PUBLISH, ds, "predictions.json.gz"), "rt"))
    s = {r["id"]: r["size"] for r in doc["images"]}
    return [s[i] for i in ids]


def results(ds):
    return json.load(open(os.path.join(C.PUBLISH, ds, "results.json")))


def cats(ds, min_gt=FEW):
    r = results(ds)["categories"]
    return [c for c, x in r.items() if x["n_gt"] >= min_gt]


def chosen_tiling(ds, c):
    return results(ds)["categories"][c]["tiling"]


def match(pred_boxes, gt_boxes, obb, thr=C.IOU):
    return (C.match_obb if obb else C.match_hbb)(pred_boxes, gt_boxes, thr)


def geom(d, obb):
    return d[3] if obb else d[0]


def gt_geom(o, obb):
    return o[3] if obb else o[2]


# ---------------- evaluating a variant ----------------
def _job(args):
    fn, src, gt, cs, tiling, extra = args
    return {(c, t): fn(src[tiling[c]], gt, c, t, **extra) for c in cs for t in GRID}


def run(ds, name, fn, source="chosen", cs=None, extra=None, per_image=None, force=False):
    """Evaluate variant fn on every image, category and grid threshold -> list (per image) of {(cat, thr): counts}.
    source: 'zoom' | 'whole' | 'chosen' (the tiling published for each category).
    extra: keyword args for fn; per_image: optional list of per-image extra keyword args. Cached on disk by arguments."""
    D = data(ds)
    cs = cs or cats(ds)
    tiling = {c: (chosen_tiling(ds, c).replace("no zoom", "whole") if source == "chosen" else source) for c in cs}
    extra = dict(extra or {}, obb=D["obb"]) if "obb" in fn.__code__.co_varnames else dict(extra or {})
    key = hashlib.md5(json.dumps([ds, name, tiling, extra], sort_keys=True, default=str).encode()).hexdigest()[:10]
    p = os.path.join(CACHE, f"{ds}_{name}_{key}.pkl")
    if os.path.exists(p) and not force:
        return pickle.load(open(p, "rb"))
    jobs = [(fn, dict(zoom=D["zoom"][i], whole=D["whole"][i], crop=D["crop"][i]), D["gt"][D["ids"][i]], cs, tiling,
             dict(extra, **(per_image[i] if per_image else {}))) for i in range(len(D["ids"]))]
    with Pool(WORKERS, initializer=_init) as pool:
        per = pool.map(_job, jobs, chunksize=4)
    pickle.dump(per, open(p, "wb"))
    return per


def total(per, idx, c, t):
    tp = n_p = n_g = 0
    for i in idx:
        a, b, g = per[i][(c, t)][:3]
        tp += a; n_p += b; n_g += g
    p, r, f = C.prf(tp, n_p, n_g)
    return dict(p=p, r=r, f1=f, tp=tp, n_pred=n_p, n_gt=n_g)


def best_t(per, idx, c, grid=GRID):
    return max(grid, key=lambda t: (total(per, idx, c, t)["f1"], -t))


def folds(n, seed=0):
    o = list(range(n))
    random.Random(seed).shuffle(o)
    return [sorted(o[: n // 2]), sorted(o[n // 2:])]


def held_out(per, c, seed=0, grid=GRID):
    F = folds(len(per), seed)
    h = dict(tp=0, n_pred=0, n_gt=0)
    ts = []
    for k in (0, 1):
        t = best_t(per, F[1 - k], c, grid)
        ts.append(t)
        x = total(per, F[k], c, t)
        for q in h:
            h[q] += x[q]
    h["p"], h["r"], h["f1"] = C.prf(h["tp"], h["n_pred"], h["n_gt"])
    h["thr"] = ts
    return h


def in_sample(per, c, grid=GRID):
    idx = range(len(per))
    t = best_t(per, idx, c, grid)
    return dict(total(per, idx, c, t), thr=t)


def micro(rows):
    s = {q: sum(r[q] for r in rows) for q in ("tp", "n_pred", "n_gt")}
    s["p"], s["r"], s["f1"] = C.prf(s["tp"], s["n_pred"], s["n_gt"])
    return s


# ---------------- standard variants ----------------
def v_nmm(dets, gt, c, t, ios=0.5, iou=C.IOU, obb=False):
    d = C.nmm([x for x in dets if x[2] == c and x[1] >= t], ios)
    g = [o for o in gt if o[1] == c]
    tp, _, _ = match([geom(x, obb) for x in d], [gt_geom(o, obb) for o in g], obb, iou)
    return tp, len(d), len(g)


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name + ".json"), "w"), indent=1, default=float)


def load(name):
    return json.load(open(os.path.join(RES, name + ".json")))
