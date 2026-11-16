"""Does dismissing too-big boxes (scripts/size_filter.py) help on the answer keys?

For each category, at its published threshold and tiling (results.json), the merged detections of every image are
matched to the answer key as in evaluate.py, then the size rules are applied and the same counts are recomputed:
a dismissed detection that had matched a true object is a recall loss, one that had not is a removed false alarm.
Metres per pixel: xView 0.3; FAIR1M images vary (about 0.3-0.8 m), so 0.3 is used, which makes the physical rule
as lenient as possible there.

Output: validation/size_filter.md
Usage:  .venv/bin/python validation/size_filter_check.py [--ratio 4]
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import common as C  # noqa: E402
import size_filter as SF  # noqa: E402

GSD = {"xview": 0.3, "fair1m": 0.3}


def run(ds, ratio):
    res = json.load(open(os.path.join(C.PUBLISH, ds, "results.json")))
    base = os.path.join(C.CACHE, ds, f"sam3_{res['n_images']}")
    zoom = pickle.load(open(base + ".pkl", "rb"))
    whole = {r["id"]: r["dets"] for r in pickle.load(open(base + "_whole.pkl", "rb"))}
    obb = res["metric"] == "obb"
    SF.RATIO = ratio
    rows = []
    for c, x in res["categories"].items():
        t, tl = x["thr"], x.get("tiling", "zoom")
        tp = npred = ngt = lost = removed = 0
        for r in zoom:
            dets = r["dets"] if tl == "zoom" else whole[r["id"]]
            d, g, pt, _ = C.match_image(dets, r["gt"], c, t, obb)
            why = SF.reasons([(c, SF.length_px(box=q[0], obb=q[3])) for q in d], GSD[ds])
            for flag, w in zip(pt, why):
                if w:
                    lost += flag
                    removed += not flag
            tp += sum(pt); npred += len(d); ngt += len(g)
        p0, r0, f0 = C.prf(tp, npred, ngt)
        p1, r1, f1 = C.prf(tp - lost, npred - lost - removed, ngt)
        rows.append(dict(cat=c, n_gt=ngt, thr=t, tiling=tl, before=(p0, r0, f0), after=(p1, r1, f1), removed=removed, lost=lost))
        print(f"{ds} {c}: dismissed {removed + lost} ({removed} false alarms, {lost} true objects)  F1 {f0:.3f} -> {f1:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=SF.RATIO)
    a = ap.parse_args()
    out = ["# Dismissing too-big boxes: effect on the answer keys", "",
           f"Rules from `scripts/size_filter.py`: longest side above a per-category physical limit (metres), or, for "
           f"standard-size categories ({', '.join(sorted(SF.STANDARD))}), more than {a.ratio:g}x the median of the other boxes "
           f"with the same label in the image (at least {SF.MIN_PEERS} of them). Applied after merging, at each category's "
           "published threshold and tiling; in-sample counts. Metres per pixel: xView 0.3, FAIR1M 0.3 (its finest, so the "
           "physical rule is as lenient as possible).", ""]
    for ds in ("xview", "fair1m"):
        rows = run(ds, a.ratio)
        out += [f"## {ds}", "", "| category | answer-key objects | dismissed: false alarms | dismissed: true objects | P before → after | R before → after | F1 before → after |",
                "|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["n_gt"]):
            b, f = r["before"], r["after"]
            out.append(f"| {r['cat']} | {r['n_gt']} | {r['removed']} | {r['lost']} | {b[0]:.3f} → {f[0]:.3f} | {b[1]:.3f} → {f[1]:.3f} | {b[2]:.3f} → {f[2]:.3f} |")
        out.append("")
    open(os.path.join(HERE, "size_filter.md"), "w").write("\n".join(out) + "\n")
    print("wrote validation/size_filter.md")


if __name__ == "__main__":
    main()
