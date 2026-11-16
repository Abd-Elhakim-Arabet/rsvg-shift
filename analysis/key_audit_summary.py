"""Corrected precision once the audited share of real-but-unlabelled objects is added back (audit/key_audit.json).

At score >= 0.5 (and in the 0.35-0.5 band), with the published tiling:
  key precision        = TP / detections
  corrected precision  = (TP + s * U) / detections,  U = detections overlapping no reference object, s = audited share
                         of real objects among them (lower bound: 'real' only; upper bound: 'real' + 'unsure').
Output: analysis/results/key_audit.json
"""
import json, os
import engine as E
from box_stage import iou_mat, merged, src, greedy

A = json.load(open(os.path.join(E.HERE, "audit", "key_audit.json")))
S = E.load("key_audit_samples")
out = {}
for key, lab in A.items():
    if key == "how":
        continue
    ds, c, band = key.split("|")
    lo, hi = (0.5, 1.01) if band == "high" else (0.35, 0.5)
    D = E.data(ds)
    tp = n = U = 0
    for i, iid in enumerate(D["ids"]):
        d = [x for x in merged(D[src(ds, c)][i], c, 0.35) if lo <= x[1] < hi]
        g = [o for o in D["gt"][iid] if o[1] == c]
        M = iou_mat([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
        a = greedy(M, 0.5)
        tp += sum(j >= 0 for j in a); n += len(d)
        Ma = iou_mat([x[0] for x in d], [o[2] for o in D["gt"][iid]], False)
        U += sum(1 for k in range(len(d)) if not (Ma.shape[1] and Ma[k].max() >= 0.1))
    m = len(S[key]["picked"])
    s_lo, s_hi = len(lab["real"]) / m, (len(lab["real"]) + len(lab["unsure"])) / m
    out[key] = dict(detections=n, tp=tp, no_overlap=U, sampled=m, real=len(lab["real"]), unsure=len(lab["unsure"]),
                    key_precision=tp / n, corrected_lo=(tp + s_lo * U) / n, corrected_hi=(tp + s_hi * U) / n)
    print(f"{key:22s} detections {n:5d}  key precision {tp/n:.2f}  no-overlap {U}  real {s_lo:.0%}-{s_hi:.0%}  corrected {out[key]['corrected_lo']:.2f}-{out[key]['corrected_hi']:.2f}")
E.save("key_audit", out)
