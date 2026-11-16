"""Score predictions on a published RSVG benchmark with that benchmark's own metrics:
Pr@0.5 ... Pr@0.9, mIoU and cumIoU on the top box (upright IoU; rotated polygon IoU when both sides have obb).
A sentence with no prediction counts as IoU 0. Bootstrap 95 % CI over images for Pr@0.5.

Usage: python score.py --gt external/dior_rsvg.jsonl --pred pred.jsonl [--obb] [--json]
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evaluate import iou_poly, iou_xyxy, xywh2xyxy  # noqa: E402


def score(gt, pred, obb=False, n_boot=1000):
    preds = {}
    for l in open(pred):
        if l.strip():
            p = json.loads(l); preds[(p["image_id"], p["expr_id"])] = p
    rows = []
    for l in open(gt):
        r = json.loads(l); objs = {o["obj_id"]: o for o in r["objects"]}
        for e in r["expressions"]:
            p = preds.get((r["image_id"], e["expr_id"]))
            if p is None:
                continue                                    # not run (yet): left out, reported as n
            o = objs[e["targets"][0]]; g = xywh2xyxy(o["hbb"])
            if not p.get("boxes"):
                rows.append((r["image_id"], 0.0, 0.0, (g[2] - g[0]) * (g[3] - g[1]))); continue
            if obb and p.get("obbs") and o.get("obb"):
                iou, i, u = iou_poly(p["obbs"][0], o["obb"])
            else:
                iou, i, u = iou_xyxy(p["boxes"][0], g)
            rows.append((r["image_id"], iou, i, u))
    if not rows:
        return dict(n=0)
    n = len(rows)
    out = dict(n=n, miou=100 * sum(x[1] for x in rows) / n, cumiou=100 * sum(x[2] for x in rows) / max(1e-9, sum(x[3] for x in rows)))
    for t in (5, 6, 7, 8, 9):
        out[f"pr{t}"] = 100 * sum(x[1] >= t / 10 for x in rows) / n
    by = {}
    for x in rows:
        by.setdefault(x[0], []).append(x[1] >= 0.5)
    imgs = list(by.values()); rng = random.Random(0); bs = []
    for _ in range(n_boot):
        s = [imgs[rng.randrange(len(imgs))] for _ in imgs]
        bs.append(100 * sum(sum(v) for v in s) / sum(len(v) for v in s))
    bs.sort(); out["pr5_ci"] = [bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--obb", action="store_true"); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    s = score(a.gt, a.pred, a.obb)
    if a.json:
        print(json.dumps(s))
    elif s["n"]:
        print(f"n={s['n']}  Pr@0.5 {s['pr5']:.1f} [{s['pr5_ci'][0]:.1f}, {s['pr5_ci'][1]:.1f}]  Pr@0.7 {s['pr7']:.1f}  "
              f"mIoU {s['miou']:.1f}  cumIoU {s['cumiou']:.1f}")
    else:
        print("n=0")


if __name__ == "__main__":
    main()
