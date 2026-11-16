"""Are the answer keys complete? Crops of SAM 3 "false alarms" that overlap no reference object of any class.

For xView and FAIR1M vehicles (and FAIR1M ships), 48 detections are drawn at random (seed 0) from the merged
detections at the published tiling that overlap no reference box at all (IoU < 0.1 with every reference object),
in two score bands: >= 0.5 (what opens as an object in the tool) and 0.35-0.5 (what opens as a dashed suggestion).
Each crop shows the detection in red with its surroundings; a person (or the AI assistant, flagged as such in
audit/key_audit.json) marks whether a real object of that category is there. That gives the share of "false
alarms" that are in fact objects missing from the answer key, and so a corrected precision.
Output: analysis/figures/keyaudit_<ds>_<cat>_<band>.jpg, analysis/results/key_audit_samples.json
"""
import io, json, os, random

import numpy as np
from PIL import Image, ImageDraw

import engine as E
from engine import C
from box_stage import iou_mat, merged, src

CASES = [("xview", "vehicle"), ("fair1m", "vehicle"), ("fair1m", "ship")]
BANDS = {"high": (0.5, 1.01), "band": (0.35, 0.5)}
N = 48


_XV = {}


def image(ds, iid):
    if ds == "xview":
        return _XV[iid]
    return Image.open(os.path.join(C.FAIR_DIR, "images", iid)).convert("RGB")


def main():
    out = {}
    for ds, c in CASES:
        D = E.data(ds)
        pool = {b: [] for b in BANDS}
        for i, iid in enumerate(D["ids"]):
            d = merged(D[src(ds, c)][i], c, 0.35)
            g = D["gt"][iid]
            if not d:
                continue
            M = iou_mat([x[0] for x in d], [o[2] for o in g], False)   # upright boxes: any overlap counts
            for k, x in enumerate(d):
                if M.shape[1] and M[k].max() >= 0.1:
                    continue
                for b, (lo, hi) in BANDS.items():
                    if lo <= x[1] < hi:
                        pool[b].append((iid, x[0], x[1]))
        picks = {b: random.Random(0).sample(items, min(N, len(items))) for b, items in pool.items()}
        if ds == "xview":
            ids = sorted({p[0] for v in picks.values() for p in v})
            _XV.update({k: v[0] for k, v in C.xview_load(ids).items()})
        for b, items in pool.items():
            pick = picks[b]
            out[f"{ds}|{c}|{b}"] = dict(n_pool=len(items), picked=[dict(image=p[0], hbb=p[1], score=p[2]) for p in pick])
            sheet(ds, c, b, pick)
            print(ds, c, b, "pool", len(items), flush=True)
    E.save("key_audit_samples", out)


def sheet(ds, c, b, pick, px=150, cols=8):
    rows = (len(pick) + cols - 1) // cols
    S = Image.new("RGB", (cols * px, rows * (px + 14)), "white")
    dr = ImageDraw.Draw(S)
    cache = {}
    for k, (iid, hb, s) in enumerate(pick):
        if iid not in cache:
            cache[iid] = image(ds, iid)
        im = cache[iid]
        x0, y0, x1, y1 = hb
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(40, 2.5 * max(x1 - x0, y1 - y0))
        box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
        cr = im.crop(box).resize((px, px))
        d2 = ImageDraw.Draw(cr)
        f = px / (2 * half)
        d2.rectangle([(x0 - box[0]) * f, (y0 - box[1]) * f, (x1 - box[0]) * f, (y1 - box[1]) * f], outline=(255, 40, 40), width=2)
        x, y = (k % cols) * px, (k // cols) * (px + 14)
        S.paste(cr, (x, y))
        dr.text((x + 2, y + px + 1), f"{k}: {s:.2f}", fill="black")
    S.save(os.path.join(E.FIG, f"keyaudit_{ds}_{c.replace(' ', '_')}_{b}.jpg"), quality=85)


if __name__ == "__main__":
    main()
