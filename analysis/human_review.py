"""What the human reviewer did to SAM 3's proposals on our own tiles: an in-domain answer key.

For every tile marked done in the review tool, the final objects are compared with the raw SAM 3 output
(data/boxes_sam3): a raw object with score >= 0.5 either survives (unchanged or edited) or is gone (deleted by the
reviewer, or dismissed by the size rule and not brought back); objects with no raw source were added by hand;
objects whose source scored 0.35-0.5 are accepted suggestions.

  precision of SAM 3 at 0.5 = surviving raw objects / raw objects >= 0.5
  recall of SAM 3 at 0.5    = surviving raw objects / final objects
(the final objects are the reference: the reviewer's judgement, not an independent key; see the caveats in the report).
Output: analysis/results/human_review.json
"""
import glob, json, math, os, statistics, sys

import engine as E
sys.path.insert(0, os.path.join(E.ROOT, "scripts"))
import size_filter as SF  # noqa: E402

RAW = os.path.join(E.ROOT, "data", "boxes_sam3")
REV = os.path.join(E.ROOT, "data", "review_boxes_sam3")
SHOW_T, SUG_T = 0.5, 0.35


def xyxy_from_xywh(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def long_side(b):
    return max(b[2] - b[0], b[3] - b[1])


def main():
    tiles = []
    for f in sorted(glob.glob(os.path.join(REV, "*.json"))):
        r = json.load(open(f))
        if r["review"].get("status") != "done" or r["review"].get("arm") == "manual":
            continue
        raw = json.load(open(os.path.join(RAW, os.path.basename(f))))
        tiles.append((r, raw))
    cat = {}
    bands = {k: [0, 0] for k in ("0.35-0.5", "0.5-0.65", "0.65-0.8", "0.8-1")}
    edits, add_sizes, kept_sizes, secs, n_final_all = [], [], [], [], []
    per_tile = []
    for r, raw in tiles:
        gsd = raw.get("gsd_m")
        R = {o["obj_id"]: o for o in raw["objects"]}
        why = SF.reasons([(o["category"], SF.length_px(box=xyxy_from_xywh(o["hbb"]), obb=o.get("obb"))) for o in raw["objects"]], gsd)
        dismissed = {o["obj_id"] for o, w in zip(raw["objects"], why) if w}
        fin = r["objects"]
        src = {o["src_id"]: o for o in fin if o.get("src_id") is not None}
        row = dict(id=raw["image_id"], seconds=r["review"].get("active_seconds", 0), n_final=len(fin), kept=0, deleted=0,
                   dismissed=0, added=0, edited=0, sug=0)
        for o in raw["objects"]:
            s = o["score"]
            b = "0.35-0.5" if s < 0.5 else "0.5-0.65" if s < 0.65 else "0.65-0.8" if s < 0.8 else "0.8-1"
            if s >= SUG_T:
                bands[b][0] += o["obj_id"] in src; bands[b][1] += 1
            if s < SHOW_T:
                continue
            c = cat.setdefault(o["category"], dict(raw=0, kept=0, edited_geom=0, relabelled_from=0, deleted=0, dismissed=0,
                                                   added=0, suggestions=0, final=0))
            c["raw"] += 1
            if o["obj_id"] in src and src[o["obj_id"]]["category"] == o["category"]:
                c["kept"] += 1; row["kept"] += 1
            elif o["obj_id"] in src:
                c["relabelled_from"] += 1; row["kept"] += 1
            elif o["obj_id"] in dismissed:
                c["dismissed"] += 1; row["dismissed"] += 1
            else:
                c["deleted"] += 1; row["deleted"] += 1
        for o in fin:
            c = cat.setdefault(o["category"], dict(raw=0, kept=0, edited_geom=0, relabelled_from=0, deleted=0, dismissed=0,
                                                   added=0, suggestions=0, final=0))
            c["final"] += 1
            b = xyxy_from_xywh(o["hbb"])
            if o.get("src_id") is None:
                c["added"] += 1; row["added"] += 1
                add_sizes.append((o["category"], long_side(b) * (gsd or 0), long_side(b)))
                continue
            ro = R.get(o["src_id"])
            if ro is None:
                continue
            if ro["score"] < SHOW_T:
                c["suggestions"] += 1; row["sug"] += 1
            kept_sizes.append((o["category"], long_side(b) * (gsd or 0), long_side(b)))
            if o.get("change") == "edited":
                row["edited"] += 1
                relab = ro["category"] != o["category"]
                if relab:
                    c["relabelled_to"] = c.get("relabelled_to", 0) + 1
                gi = iou(xyxy_from_xywh(ro["hbb"]), b)
                if gi < 0.999:
                    c["edited_geom"] += 1
                edits.append(dict(category=o["category"], from_category=ro["category"], relabelled=relab, hbb_iou=round(gi, 3),
                                  long_side_px=round(long_side(b), 1)))
        per_tile.append(row)
        secs.append(row["seconds"]); n_final_all.append(row["n_final"])
    tot = {k: sum(c[k] for c in cat.values()) for k in ("raw", "kept", "relabelled_from", "deleted", "dismissed", "added", "suggestions", "final")}
    prec = tot["kept"] / tot["raw"] if tot["raw"] else None
    for c in cat.values():
        c["precision_at_05"] = c["kept"] / c["raw"] if c["raw"] else None
        k05 = c["kept"]
        c["recall_at_05"] = k05 / c["final"] if c["final"] else None
        c["recall_with_suggestions"] = (k05 + c["suggestions"]) / c["final"] if c["final"] else None
    out = dict(
        n_tiles=len(tiles), sources=sorted({raw["source"] for _, raw in tiles}),
        totals=tot, precision_at_05=prec,
        recall_at_05=tot["kept"] / tot["final"] if tot["final"] else None,
        recall_with_suggestions=(tot["kept"] + tot["suggestions"]) / tot["final"] if tot["final"] else None,
        score_bands={k: dict(kept=a, n=n, kept_share=a / n if n else None) for k, (a, n) in bands.items()},
        categories=dict(sorted(cat.items(), key=lambda kv: -kv[1]["final"])),
        edits=dict(n=len(edits), relabelled=sum(e["relabelled"] for e in edits),
                   geometry_changed=sum(e["hbb_iou"] < 0.999 for e in edits),
                   median_iou_geometry=statistics.median([e["hbb_iou"] for e in edits if e["hbb_iou"] < 0.999]) if edits else None,
                   list=edits),
        added_long_side_px=dict(median=statistics.median([a[2] for a in add_sizes]) if add_sizes else None,
                                list=[dict(category=a[0], metres=round(a[1], 1), px=round(a[2], 1)) for a in add_sizes]),
        kept_long_side_px_median=statistics.median([a[2] for a in kept_sizes]) if kept_sizes else None,
        time=dict(total_s=sum(secs), median_tile_s=statistics.median(secs) if secs else None,
                  s_per_object=sum(secs) / sum(n_final_all) if n_final_all else None),
        per_tile=per_tile)
    E.save("human_review", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_tile", "edits", "added_long_side_px")}, indent=1)[:4000])
    print("edits", {k: v for k, v in out["edits"].items() if k != "list"})
    print("added", out["added_long_side_px"]["median"], "kept median", out["kept_long_side_px_median"])


if __name__ == "__main__":
    main()
