"""Box-stage experiments on the two answer keys (xView, FAIR1M), from the published predictions only.

  luck        held-out F1 over 50 different image splits + bootstrap 95 % interval of the in-sample F1
  iou         how strict the overlap rule is: F1 at IoU 0.3 / 0.5 / 0.7, and the IoU of matched boxes
  merge       how duplicates are merged: none / NMS / NMM at several overlap levels
  calib       is the SAM 3 score a probability? precision per score band; what the 0.35-0.5 "suggestion" band adds
  errors      what the errors are: duplicates, loose boxes, wrong label, background; misses by cause
  size        recall by object size, zoom vs no zoom
  sizerule    a fixed size rule instead of choosing the tiling per category: crop detections kept only if small
  production  the configuration actually used on our 3,877 tiles (whole tile, NMS, fixed thresholds) vs the validated one
Usage: ../.venv/bin/python box_stage.py [experiment ...]   (default: all). Results in analysis/results/box_<exp>.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import math, random, statistics, sys
import numpy as np
import torch
from torchvision.ops import box_iou, nms

import engine as E
from engine import C

DS = ("xview", "fair1m")


def iou_mat(P, G, obb):
    """IoU matrix between predicted and reference geometries (HBB xyxy or OBB 4x2)."""
    if not len(P) or not len(G):
        return np.zeros((len(P), len(G)))
    if not obb:
        return box_iou(torch.tensor(P, dtype=torch.float32).reshape(-1, 4), torch.tensor(G, dtype=torch.float32).reshape(-1, 4)).numpy()
    Pa, Ga = np.float32(P), np.float32(G)
    pb = np.concatenate([Pa.min(1), Pa.max(1)], 1); gb = np.concatenate([Ga.min(1), Ga.max(1)], 1)
    M = np.zeros((len(P), len(G)))
    ov = ((pb[:, None, 0] < gb[None, :, 2]) & (gb[None, :, 0] < pb[:, None, 2]) & (pb[:, None, 1] < gb[None, :, 3]) & (gb[None, :, 1] < pb[:, None, 3]))
    for i, j in zip(*np.nonzero(ov)):
        M[i, j] = C.riou(P[i], G[j])
    return M


def greedy(M, thr=0.5):
    """One-to-one matching in prediction order (predictions sorted by score) -> pred->gt index or -1."""
    a, used = [-1] * M.shape[0], set()
    for i in range(M.shape[0]):
        best, j = thr, -1
        for k in np.argsort(-M[i]):
            if M[i, k] < best:
                break
            if k not in used:
                j = int(k); break
        if j >= 0:
            used.add(j); a[i] = j
    return a


def merged(dets, c, t, ios=0.5):
    return C.nmm([x for x in dets if x[2] == c and x[1] >= t], ios)


def pub_thr(ds, c):
    return E.results(ds)["categories"][c]["thr"]


def src(ds, c):
    return "zoom" if E.chosen_tiling(ds, c) == "zoom" else "whole"


def fmt(x):
    return f"{x['p']:.2f}/{x['r']:.2f}/{x['f1']:.2f}"


# ---------------------------------------------------------------- luck
def luck():
    out = {}
    for ds in DS:
        per = E.run(ds, "nmm", E.v_nmm)
        n = len(per)
        rows = {}
        for c in E.cats(ds) + ["_micro"]:
            if c == "_micro":
                cs = E.cats(ds)
                hs = [E.micro([E.held_out(per, k, seed=s) for k in cs])["f1"] for s in range(50)]
                ins = E.micro([E.in_sample(per, k) for k in cs])
                ts = {k: E.in_sample(per, k)["thr"] for k in cs}
                boot = []
                rng = random.Random(1)
                for _ in range(1000):
                    idx = [rng.randrange(n) for _ in range(n)]
                    boot.append(E.micro([E.total(per, idx, k, ts[k]) for k in cs])["f1"])
            else:
                hs = [E.held_out(per, c, seed=s)["f1"] for s in range(50)]
                ins = E.in_sample(per, c)
                rng = random.Random(1)
                boot = []
                for _ in range(1000):
                    idx = [rng.randrange(n) for _ in range(n)]
                    boot.append(E.total(per, idx, c, ins["thr"])["f1"])
            boot.sort()
            rows[c] = dict(n_gt=ins["n_gt"], in_sample=ins["f1"], held_mean=statistics.mean(hs), held_sd=statistics.pstdev(hs),
                           held_min=min(hs), held_max=max(hs), held_seed0=hs[0], boot_lo=boot[25], boot_hi=boot[974],
                           optimism=ins["f1"] - statistics.mean(hs))
            print(f"{ds} {c:20s} GT {ins['n_gt']:6d}  in-sample {ins['f1']:.3f}  held-out over 50 splits {rows[c]['held_mean']:.3f} "
                  f"[{rows[c]['held_min']:.3f}-{rows[c]['held_max']:.3f}]  bootstrap 95% {rows[c]['boot_lo']:.3f}-{rows[c]['boot_hi']:.3f}", flush=True)
        out[ds] = rows
    E.save("box_luck", out)


# ---------------------------------------------------------------- iou
def _ious(dets, gt, c, t, obb):
    d = merged(dets, c, t)
    g = [o for o in gt if o[1] == c]
    M = iou_mat([E.geom(x, obb) for x in d], [E.gt_geom(o, obb) for o in g], obb)
    a = greedy(M, 0.1)
    return [float(M[i, j]) for i, j in enumerate(a) if j >= 0]


def iou():
    out = {}
    for ds in DS:
        D = E.data(ds)
        rows = {}
        pers = {thr: E.run(ds, f"nmm_iou{thr}", E.v_nmm, extra=dict(iou=thr)) for thr in (0.3, 0.5, 0.7)}
        for c in E.cats(ds):
            t = pub_thr(ds, c)
            vals = []
            for i, iid in enumerate(D["ids"]):
                vals += _ious(D[src(ds, c)][i], D["gt"][iid], c, t, D["obb"])
            vals.sort()
            q = lambda f: vals[int(f * (len(vals) - 1))] if vals else None
            rows[c] = dict(n_gt=E.in_sample(pers[0.5], c)["n_gt"],
                           f1={str(k): E.held_out(v, c)["f1"] for k, v in pers.items()},
                           matched_iou=dict(n=len(vals), q25=q(.25), median=q(.5), q75=q(.75),
                                            share_ge_07=sum(v >= 0.7 for v in vals) / len(vals) if vals else None,
                                            share_03_05=sum(0.3 <= v < 0.5 for v in vals) / len(vals) if vals else None))
            print(ds, c, rows[c], flush=True)
        cs = E.cats(ds)
        rows["_micro"] = dict(f1={str(k): E.micro([E.held_out(v, c) for c in cs])["f1"] for k, v in pers.items()})
        print(ds, "micro", rows["_micro"])
        out[ds] = rows
    E.save("box_iou", out)


# ---------------------------------------------------------------- merge
def v_merge(dets, gt, c, t, how="nmm", thr=0.5, obb=False):
    x = [d for d in dets if d[2] == c and d[1] >= t]
    if how == "nmm":
        d = C.nmm(x, thr)
    elif how == "nms" and x:
        b = torch.tensor([q[0] for q in x], dtype=torch.float32)
        s = torch.tensor([q[1] for q in x])
        d = [x[k] for k in nms(b, s, thr).tolist()]
    else:
        d = sorted(x, key=lambda q: -q[1])
    g = [o for o in gt if o[1] == c]
    tp, _, _ = E.match([E.geom(q, obb) for q in d], [E.gt_geom(o, obb) for o in g], obb)
    return tp, len(d), len(g)


MERGES = [("none", "none", 0), ("NMS IoU 0.5", "nms", 0.5), ("NMS IoU 0.3", "nms", 0.3), ("NMM IoS 0.3", "nmm", 0.3),
          ("NMM IoS 0.5", "nmm", 0.5), ("NMM IoS 0.7", "nmm", 0.7), ("NMM IoS 0.9", "nmm", 0.9)]


def merge():
    out = {}
    for ds in DS:
        rows = {}
        for lab, how, thr in MERGES:
            for tl in ("zoom", "whole"):
                per = E.run(ds, f"merge_{how}{thr}", v_merge, source=tl, extra=dict(how=how, thr=thr))
                cs = E.cats(ds)
                r = {c: E.held_out(per, c) for c in cs}
                rows[f"{lab} | {tl}"] = dict(micro=E.micro(list(r.values())), cats={c: dict(f1=v["f1"], p=v["p"], r=v["r"]) for c, v in r.items()})
                print(ds, lab, tl, fmt(rows[f"{lab} | {tl}"]["micro"]), flush=True)
        out[ds] = rows
    E.save("box_merge", out)


# ---------------------------------------------------------------- calib
BANDS = [0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.01]


def _calib(dets, gt, c, obb):
    d = merged(dets, c, 0.15)
    g = [o for o in gt if o[1] == c]
    M = iou_mat([E.geom(x, obb) for x in d], [E.gt_geom(o, obb) for o in g], obb)
    a = greedy(M, 0.5)
    return [(x[1], j >= 0) for x, j in zip(d, a)], len(g)


def calib():
    out = {}
    for ds in DS:
        D = E.data(ds)
        rows = {}
        allp = []
        for c in E.cats(ds):
            pts, ng = [], 0
            for i, iid in enumerate(D["ids"]):
                p, n = _calib(D[src(ds, c)][i], D["gt"][iid], c, D["obb"])
                pts += p; ng += n
            allp += [(s, ok, c) for s, ok in pts]
            bands = []
            for lo, hi in zip(BANDS, BANDS[1:]):
                b = [ok for s, ok in pts if lo <= s < hi]
                bands.append(dict(lo=lo, hi=min(hi, 1.0), n=len(b), precision=(sum(b) / len(b)) if b else None, tp=sum(b)))
            tp_hi = sum(ok for s, ok in pts if s >= 0.5)
            tp_band = sum(ok for s, ok in pts if 0.35 <= s < 0.5)
            n_band = sum(1 for s, ok in pts if 0.35 <= s < 0.5)
            rows[c] = dict(n_gt=ng, bands=bands, recall_at_05=tp_hi / ng, recall_added_by_suggestions=tp_band / ng,
                           suggestions_per_true=(n_band / tp_band) if tp_band else None, n_suggestions=n_band)
            print(ds, c, f"R@0.5 {tp_hi/ng:.2f}  +band {tp_band/ng:.2f}  band precision {tp_band/max(n_band,1):.2f} ({n_band})", flush=True)
        bands = []
        for lo, hi in zip(BANDS, BANDS[1:]):
            b = [ok for s, ok, _ in allp if lo <= s < hi]
            bands.append(dict(lo=lo, hi=min(hi, 1.0), n=len(b), precision=(sum(b) / len(b)) if b else None))
        rows["_all"] = dict(bands=bands)
        out[ds] = rows
    E.save("box_calib", out)


# ---------------------------------------------------------------- errors
def _errors(dets_all, gt, c, t, thr_of, obb):
    """Classify every false detection and every missed reference of category c at threshold t."""
    d = merged(dets_all, c, t)
    g = [o for o in gt if o[1] == c]
    M = iou_mat([E.geom(x, obb) for x in d], [E.gt_geom(o, obb) for o in g], obb)
    a = greedy(M, 0.5)
    hit = {j for j in a if j >= 0}
    other = [o for o in gt if o[1] != c]
    Mo = iou_mat([E.geom(x, obb) for x in d], [E.gt_geom(o, obb) for o in other], obb)
    fp = dict(duplicate=0, loose_box=0, wrong_label=0, background=0)
    for i, j in enumerate(a):
        if j >= 0:
            continue
        row = M[i] if M.shape[1] else np.zeros(0)
        if len(row) and (row >= 0.5).any():
            fp["duplicate"] += 1
        elif len(row) and (row >= 0.1).any():
            fp["loose_box"] += 1
        elif Mo.shape[1] and (Mo[i] >= 0.5).any():
            fp["wrong_label"] += 1
        else:
            fp["background"] += 1
    low = merged(dets_all, c, 0.15)
    Ml = iou_mat([E.geom(x, obb) for x in low], [E.gt_geom(o, obb) for o in g], obb)
    od = [x for x in C.nmm([x for x in dets_all if x[2] != c and x[1] >= thr_of.get(x[2], 0.5)])]
    Mx = iou_mat([E.geom(x, obb) for x in od], [E.gt_geom(o, obb) for o in g], obb)
    fn = dict(loose_box=0, below_threshold=0, other_label=0, missed=0)
    for j in range(len(g)):
        if j in hit:
            continue
        if M.shape[0] and (M[:, j] >= 0.1).any():
            fn["loose_box"] += 1
        elif Ml.shape[0] and (Ml[:, j] >= 0.5).any():
            fn["below_threshold"] += 1
        elif Mx.shape[0] and (Mx[:, j] >= 0.5).any():
            fn["other_label"] += 1
        else:
            fn["missed"] += 1
    return len(hit), len(d), len(g), fp, fn


def errors():
    out = {}
    for ds in DS:
        D = E.data(ds)
        thr_of = {c: pub_thr(ds, c) for c in E.results(ds)["categories"]}
        rows = {}
        for c in E.cats(ds):
            T = dict(tp=0, n_pred=0, n_gt=0, fp=dict(duplicate=0, loose_box=0, wrong_label=0, background=0),
                     fn=dict(loose_box=0, below_threshold=0, other_label=0, missed=0))
            for i, iid in enumerate(D["ids"]):
                tp, npd, ng, fp, fn = _errors(D[src(ds, c)][i], D["gt"][iid], c, thr_of[c], thr_of, D["obb"])
                T["tp"] += tp; T["n_pred"] += npd; T["n_gt"] += ng
                for k in fp: T["fp"][k] += fp[k]
                for k in fn: T["fn"][k] += fn[k]
            rows[c] = T
            print(ds, c, T, flush=True)
        out[ds] = rows
    E.save("box_errors", out)


# ---------------------------------------------------------------- size
SIZE_BINS = [0, 16, 32, 64, 128, 256, 10 ** 6]


def _long(o, obb):
    if obb:
        p = o[3]
        return max(math.dist(p[0], p[1]), math.dist(p[1], p[2]))
    b = o[2]
    return max(b[2] - b[0], b[3] - b[1])


def size():
    out = {}
    for ds in DS:
        D = E.data(ds)
        rows = {}
        groups = [[c] for c in E.cats(ds) if E.results(ds)["categories"][c]["n_gt"] >= 100] + [E.cats(ds)]
        for cs in groups:
            name = cs[0] if len(cs) == 1 else "_all"
            r = {}
            for tl in ("zoom", "whole"):
                per = E.run(ds, "nmm", E.v_nmm, source=tl)
                found = [[0, 0] for _ in SIZE_BINS[:-1]]
                for c in cs:
                    t = E.in_sample(per, c)["thr"]
                    for i, iid in enumerate(D["ids"]):
                        d = merged(D[tl][i], c, t)
                        g = [o for o in D["gt"][iid] if o[1] == c]
                        _, _, hit = E.match([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
                        for o, h in zip(g, hit):
                            L = _long(o, D["obb"])
                            k = next(k for k in range(len(SIZE_BINS) - 1) if L < SIZE_BINS[k + 1])
                            found[k][0] += h; found[k][1] += 1
                r[tl] = [dict(lo=SIZE_BINS[k], hi=SIZE_BINS[k + 1], found=f, n=n, recall=f / n if n else None) for k, (f, n) in enumerate(found)]
            rows[name] = r
            print(ds, name, [(b["lo"], b["n"], round(b["recall"] or 0, 2), round(w["recall"] or 0, 2)) for b, w in zip(r["zoom"], r["whole"])], flush=True)
        out[ds] = rows
    E.save("box_size", out)


# ---------------------------------------------------------------- sizerule
def v_rule(dets, gt, c, t, frac=1.0, crop_side=400, crops=None, obb=False):
    """dets = whole-image detections; crops = crop detections, kept only if their long side < frac * crop side."""
    lim = frac * crop_side
    x = dets + [d for d in (crops or []) if max(d[0][2] - d[0][0], d[0][3] - d[0][1]) < lim]
    return E.v_nmm(x, gt, c, t, obb=obb)


FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 9.0]


def sizerule():
    out = {}
    for ds in DS:
        D = E.data(ds)
        cs = E.cats(ds)
        pim = [dict(crop_side=round(min(s) / 2), crops=D["crop"][i]) for i, s in enumerate(D["size"])]
        rows = {}
        for f in FRACS:
            per = E.run(ds, f"rule{f}", v_rule, source="whole", extra=dict(frac=f), per_image=pim)
            r = {c: E.held_out(per, c) for c in cs}
            rows[str(f)] = dict(micro=E.micro(list(r.values())), cats={c: v["f1"] for c, v in r.items()},
                                micro_no_vehicle=E.micro([v for c, v in r.items() if c != "vehicle"]))
            print(ds, "frac", f, fmt(rows[str(f)]["micro"]), "without vehicles", fmt(rows[str(f)]["micro_no_vehicle"]), flush=True)
        per = E.run(ds, "nmm", E.v_nmm)
        r = {c: E.held_out(per, c) for c in cs}
        rows["chosen per category"] = dict(micro=E.micro(list(r.values())), cats={c: v["f1"] for c, v in r.items()},
                                           micro_no_vehicle=E.micro([v for c, v in r.items() if c != "vehicle"]))
        out[ds] = rows
    E.save("box_sizerule", out)


# ---------------------------------------------------------------- production
def production_dets(dets, lo=0.35):
    """What scripts/boxes_sam3.py did on our tiles: whole tile, score >= 0.35, NMS IoU 0.5 per category, then a box
    overlapping a higher-scoring box of another category at IoU >= 0.8 is dropped (kept as an alternative label)."""
    x = [d for d in dets if d[1] >= lo]
    keep = []
    for c in {d[2] for d in x}:
        xc = [d for d in x if d[2] == c]
        b = torch.tensor([d[0] for d in xc], dtype=torch.float32)
        keep += [xc[k] for k in nms(b, torch.tensor([d[1] for d in xc]), 0.5).tolist()]
    keep.sort(key=lambda d: -d[1])
    out = []
    for d in keep:
        if out and float(box_iou(torch.tensor([d[0]], dtype=torch.float32), torch.tensor([o[0] for o in out], dtype=torch.float32)).max()) >= 0.8:
            continue
        out.append(d)
    return out


def production():
    out = {}
    for ds in DS:
        D = E.data(ds)
        cs = E.cats(ds)
        rows = {}
        for c in cs:
            r = {}
            for lab in ("production", "validated"):
                for t in (0.35, 0.5):
                    tp = npd = ng = 0
                    for i, iid in enumerate(D["ids"]):
                        if lab == "production":
                            d = [x for x in production_dets(D["whole"][i]) if x[2] == c and x[1] >= t]
                        else:
                            d = merged(D[src(ds, c)][i], c, t)
                        g = [o for o in D["gt"][iid] if o[1] == c]
                        a, _, _ = E.match([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
                        tp += a; npd += len(d); ng += len(g)
                    p, rr, f = C.prf(tp, npd, ng)
                    r[f"{lab} @{t}"] = dict(p=p, r=rr, f1=f, tp=tp, n_pred=npd, n_gt=ng)
            rows[c] = r
            print(ds, c, {k: fmt(v) for k, v in r.items()}, flush=True)
        rows["_micro"] = {k: E.micro([rows[c][k] for c in cs]) for k in rows[cs[0]]}
        print(ds, "micro", {k: fmt(v) for k, v in rows["_micro"].items()})
        out[ds] = rows
    E.save("box_production", out)


# ---------------------------------------------------------------- sizefilter
def sizefilter():
    """Sweep of the too-big-box rule (scripts/size_filter.py): metre limits scaled by k, relative ratio r.
    At each category's published tiling and threshold: false alarms removed, true objects lost, micro F1."""
    import size_filter as SF
    GSD = {"xview": 0.3, "fair1m": 0.3}
    base_max, base_ratio = dict(SF.MAX_M), SF.RATIO
    out = {}
    for ds in DS:
        D = E.data(ds)
        cs = E.cats(ds)
        # matched detections once (flags), then apply the rule with different settings
        cache = []
        for i, iid in enumerate(D["ids"]):
            for c in cs:
                d = merged(D[src(ds, c)][i], c, pub_thr(ds, c))
                g = [o for o in D["gt"][iid] if o[1] == c]
                _, pt, _ = E.match([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
                L = [SF.length_px(box=x[0], obb=x[3]) for x in d]
                cache.append((c, L, pt, len(g)))
        rows = {}
        for k in (0.5, 0.75, 1.0, 1.5, 2.0, None):
            for r in (2.0, 3.0, 4.0, 6.0, None):
                SF.MAX_M = {c: (v * k if (v and k) else None) for c, v in base_max.items()}
                SF.RATIO = r if r else 1e9
                tp = npd = ng = lost = removed = 0
                for c, L, pt, n in cache:
                    why = SF.reasons([(c, l) for l in L], GSD[ds])
                    for f, w in zip(pt, why):
                        if w:
                            lost += f; removed += not f
                    tp += sum(pt); npd += len(pt); ng += n
                p0, r0, f0 = C.prf(tp, npd, ng)
                p1, r1, f1 = C.prf(tp - lost, npd - lost - removed, ng)
                rows[f"k={k} r={r}"] = dict(k=k, ratio=r, false_alarms_removed=removed, true_lost=lost, f1_before=f0, f1_after=f1, p_after=p1, r_after=r1)
                print(ds, f"limits x{k} ratio {r}: removed {removed} false alarms, lost {lost} true objects, micro F1 {f0:.4f} -> {f1:.4f}", flush=True)
        out[ds] = rows
    SF.MAX_M, SF.RATIO = base_max, base_ratio
    E.save("box_sizefilter", out)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["luck", "iou", "merge", "calib", "errors", "size", "sizerule", "production", "sizefilter"]
    for t in todo:
        print(f"===== {t}", flush=True)
        globals()[t]()
