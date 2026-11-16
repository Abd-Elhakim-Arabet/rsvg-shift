"""Box stage: open-vocabulary detectors + SAM 2 -> HBB, OBB and mask for every object in a tile (spec §4, step 1).

  detect : Grounding DINO (base) and OWLv2 (large) over VOCAB. Neither is trained on FAIR1M / xView, so they can be
           validated on them later (spec §4, validation rule).
  merge  : per-category NMS over both detectors; `agree` = the other detector found the same box (IoU >= 0.5).
           Class-agnostic NMS at IoU >= 0.8 then keeps the higher-scoring label (the others go to `alt`).
  segment: SAM 2.1 (large) prompted with each box -> mask; OBB = min-area rectangle of the mask's largest contour;
           HBB = the mask's tight box when it agrees with the detector box (IoU >= 0.5), else the detector box.
  gate 2 : the tile passes if >= quality.MIN_OBJECTS objects were found.

Output: data/boxes/<tile id>.json (raw pipeline output; the review GUI writes its edits to data/review/).
Usage:  .venv/bin/python scripts/boxes.py [--limit 30] [--ids a,b] [--gpu 0] [--redo]
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from torchvision.ops import box_iou, nms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES = os.path.join(ROOT, "data", "tiles")
OUT = os.path.join(ROOT, "data", "archive", "boxes_owlv2_gdino")   # first box stage (OWLv2 + GDINO + SAM 2.1), replaced by boxes_sam3.py
GDINO, OWL, SAM = "IDEA-Research/grounding-dino-base", "google/owlv2-large-patch14-ensemble", "facebook/sam2.1-hiera-large"

# Category -> (level, detector prompts). Object-level classes only: scene classes (airport, harbor, golf field,
# train station, service area) are left to the VLM / tile context. `fine` names are added later by the VLM.
VOCAB = {
    "airplane":           ("seen",  ["airplane"]),
    "helicopter":         ("novel", ["helicopter"]),          # added 2026-10-31 (label fixes v4: rotorcraft were labelled airplane)
    "ship":               ("seen",  ["ship", "boat"]),
    "vehicle":            ("seen",  ["car", "truck", "bus"]),
    "storage tank":       ("seen",  ["storage tank"]),
    "tennis court":       ("seen",  ["tennis court"]),
    "basketball court":   ("seen",  ["basketball court"]),
    "baseball field":     ("seen",  ["baseball field"]),
    "ground track field": ("seen",  ["running track"]),
    "bridge":             ("seen",  ["bridge"]),
    "chimney":            ("seen",  ["chimney"]),
    "windmill":           ("seen",  ["windmill"]),
    "stadium":            ("seen",  ["stadium"]),
    "wind turbine":       ("novel", ["wind turbine"]),
    "solar panel":        ("novel", ["solar panel"]),
    "roundabout":         ("novel", ["roundabout"]),
    "swimming pool":      ("novel", ["swimming pool"]),
    "water tower":        ("novel", ["water tower"]),
    "silo":               ("novel", ["silo"]),
    "greenhouse":         ("novel", ["greenhouse"]),
    "cooling tower":      ("novel", ["cooling tower"]),
    "crane":              ("novel", ["crane"]),
    "excavator":          ("novel", ["excavator"]),
    "tractor":            ("novel", ["tractor"]),
    "shipping container": ("novel", ["shipping container"]),
    "soccer field":       ("novel", ["soccer field"]),
    "helipad":            ("novel", ["helipad"]),
    "train":              ("novel", ["train"]),
    "transmission tower": ("novel", ["transmission tower"]),
    "clarifier tank":     ("novel", ["circular water treatment basin"]),
}
PROMPTS = [(p, c) for c, (_, ps) in VOCAB.items() for p in ps]
GD_CHUNK, GD_BOX_T, GD_TEXT_T, OWL_T = 8, 0.30, 0.25, 0.20
MIN_SIDE, MAX_AREA = 6, 0.6          # drop boxes thinner than 6 px or covering > 60% of the tile
MIN_SIDE = 4                          # small cars at 0.3 m are ~8-15 px; keep boxes down to 4 px
# Multi-scale slicing: small objects are also searched in overlapping crops zoomed 2x and 3x.
ZOOMS, CROP_OVERLAP, EDGE = (1, 2, 3), 0.25, 3
SMALL = {"airplane", "ship", "vehicle", "storage tank", "excavator", "tractor", "shipping container", "crane", "train",
         "wind turbine", "swimming pool", "transmission tower", "helipad", "water tower", "chimney", "windmill", "silo"}
SMALL_PROMPTS = [(p, c) for p, c in PROMPTS if c in SMALL]


def crop_grid(W, H, c, overlap):
    """Top-left corners of c x c crops covering a W x H image with the given overlap."""
    def axis(n):
        if c >= n:
            return [0]
        k = int(np.ceil((n - c) / (c * (1 - overlap)))) + 1
        return [int(round(i * (n - c) / (k - 1))) for i in range(k)]
    return [(x, y) for y in axis(H) for x in axis(W)]


def cut_by_crop(b, c, x0, y0, W, H):
    """True if box b (crop coords) touches a crop edge that is not also an image edge."""
    return ((b[0] < EDGE and x0 > 0) or (b[1] < EDGE and y0 > 0) or
            (b[2] > c - EDGE and x0 + c < W) or (b[3] > c - EDGE and y0 + c < H))


class Models:
    def __init__(self, device, sam=True, detectors=True):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Owlv2ForObjectDetection,
                                  Owlv2Processor, Sam2Model, Sam2Processor)
        self.dev = device
        if detectors:
            self.gd_p = AutoProcessor.from_pretrained(GDINO)
            self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO).to(device).eval()
            self.owl_p = Owlv2Processor.from_pretrained(OWL)
            self.owl = Owlv2ForObjectDetection.from_pretrained(OWL).to(device).eval()
        if sam:
            self.sam_p = Sam2Processor.from_pretrained(SAM)
            self.sam = Sam2Model.from_pretrained(SAM).to(device).eval()

    @torch.no_grad()
    def gdino(self, im, prompts=PROMPTS):
        boxes, scores, cats = [], [], []
        for i in range(0, len(prompts), GD_CHUNK):
            chunk = prompts[i:i + GD_CHUNK]
            text = ". ".join(p for p, _ in chunk) + "."
            inp = self.gd_p(images=im, text=text, return_tensors="pt").to(self.dev)
            out = self.gd(**inp)
            r = self.gd_p.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=GD_BOX_T, text_threshold=GD_TEXT_T, target_sizes=[im.size[::-1]])[0]
            lut = {p: c for p, c in chunk}
            for b, s, lab in zip(r["boxes"], r["scores"], r["text_labels"]):
                c = lut.get(lab) or next((c for p, c in chunk if p in lab or lab in p), None) if lab else None
                if c:
                    boxes.append(b.tolist()); scores.append(float(s)); cats.append(c)
        return boxes, scores, cats

    @torch.no_grad()
    def owlv2(self, im, prompts=PROMPTS):
        inp = self.owl_p(text=[[p for p, _ in prompts]], images=im, return_tensors="pt").to(self.dev)
        out = self.owl(**inp)
        # OWLv2 pads the image to a square; boxes are relative to the padded size.
        side = max(im.size)
        r = self.owl_p.post_process_object_detection(out, threshold=OWL_T, target_sizes=[(side, side)])[0]
        return r["boxes"].tolist(), r["scores"].tolist(), [prompts[int(l)][1] for l in r["labels"]]

    def multiscale(self, im, zooms=ZOOMS):
        """Detect on the full tile (all prompts) and on overlapping zoomed crops (small-object prompts only).

        A crop of side min(W, H) / z is upsampled by each detector's processor, so small objects get z x more pixels.
        Boxes touching an inner crop edge are dropped (the object is cut; a neighbouring crop sees it whole).
        Returns (gdino dets, owlv2 dets) as lists of (box, score, cat) in tile coordinates.
        """
        W, H = im.size
        gd = clean(*self.gdino(im), im.size)
        ow = clean(*self.owlv2(im), im.size)
        for z in zooms:
            if z <= 1:
                continue
            c = int(round(min(W, H) / z))
            for x0, y0 in crop_grid(W, H, c, CROP_OVERLAP):
                crop = im.crop((x0, y0, x0 + c, y0 + c))
                for out, dets in ((gd, self.gdino(crop, SMALL_PROMPTS)), (ow, self.owlv2(crop, SMALL_PROMPTS))):
                    for b, s_, k in zip(*dets):
                        if cut_by_crop(b, c, x0, y0, W, H):
                            continue
                        bb = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                        out.extend(clean([bb], [s_], [k], im.size))
        return gd, ow

    @torch.no_grad()
    def segment(self, im, boxes):
        """boxes [[x0,y0,x1,y1], ...] -> list of HxW bool masks."""
        masks = []
        for i in range(0, len(boxes), 32):
            inp = self.sam_p(images=im, input_boxes=[boxes[i:i + 32]], return_tensors="pt").to(self.dev)
            out = self.sam(**inp, multimask_output=False)
            m = self.sam_p.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
            masks += [x[0].numpy().astype(bool) for x in m]
        return masks

    @torch.no_grad()
    def segment_points(self, im, points, labels):
        """Click-to-segment for the GUI: points [[x,y],...], labels 1=fg / 0=bg -> one HxW bool mask."""
        inp = self.sam_p(images=im, input_points=[[points]], input_labels=[[labels]], return_tensors="pt").to(self.dev)
        out = self.sam(**inp, multimask_output=False)
        return self.sam_p.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0][0].numpy().astype(bool)


def clean(boxes, scores, cats, size):
    w, h = size
    keep = []
    for b, s, c in zip(boxes, scores, cats):
        x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
        if x1 - x0 >= MIN_SIDE and y1 - y0 >= MIN_SIDE and (x1 - x0) * (y1 - y0) <= MAX_AREA * w * h:
            keep.append(([x0, y0, x1, y1], s, c))
    return keep


def merge(gd, owl):
    """Fuse both detectors' (box, score, cat) lists -> list of dicts."""
    dets = [(b, s, c, "gdino") for b, s, c in gd] + [(b, s, c, "owlv2") for b, s, c in owl]
    if not dets:
        return []
    B = torch.tensor([d[0] for d in dets], dtype=torch.float32)
    S = torch.tensor([d[1] for d in dets])
    iou = box_iou(B, B)
    objs = []
    for c in sorted({d[2] for d in dets}):
        idx = torch.tensor([i for i, d in enumerate(dets) if d[2] == c])
        for k in idx[nms(B[idx], S[idx], 0.5)].tolist():
            same = [i for i in idx.tolist() if iou[k, i] >= 0.5]
            srcs = sorted({dets[i][3] for i in same})
            objs.append(dict(box=dets[k][0], score=round(dets[k][1], 4), category=c, detectors=srcs, agree=len(srcs) == 2))
    # class-agnostic de-duplication: same region, different labels -> keep the best, remember the others
    objs.sort(key=lambda o: (o["agree"], o["score"]), reverse=True)
    out = []
    for o in objs:
        dup = next((p for p in out if box_iou(torch.tensor([o["box"]]), torch.tensor([p["box"]]))[0, 0] >= 0.8), None)
        if dup:
            dup.setdefault("alt", []).append(o["category"])
        else:
            out.append(o)
    return out


def mask_geometry(m):
    """bool mask -> (tight hbb [x0,y0,x1,y1] or None, obb [[x,y]*4] or None, area)."""
    a = int(m.sum())
    if a < 10:
        return None, None, a
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    obb = cv2.boxPoints(cv2.minAreaRect(c)).round(1).tolist()
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], obb, a


def rle(m):
    r = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
    return dict(size=r["size"], counts=r["counts"].decode())


def box_to_obb(b):
    x0, y0, x1, y1 = b
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def finish(objs, masks):
    """Attach mask / OBB / final HBB to merged detections; returns spec-style object records."""
    res = []
    for i, (o, m) in enumerate(zip(objs, masks)):
        tight, obb, area = mask_geometry(m)
        b = o["box"]
        use_mask = tight is not None and float(box_iou(torch.tensor([tight], dtype=torch.float32),
                                                       torch.tensor([b], dtype=torch.float32))[0, 0]) >= 0.5
        hb = tight if use_mask else [round(v, 1) for v in b]
        res.append(dict(obj_id=i + 1, category=o["category"], cat_level=VOCAB[o["category"]][0], score=o["score"],
                        detectors=o["detectors"], agree=o["agree"], alt=o.get("alt", []),
                        hbb=[hb[0], hb[1], round(hb[2] - hb[0], 1), round(hb[3] - hb[1], 1)],
                        obb=obb if use_mask else box_to_obb(hb), mask=rle(m) if use_mask else None,
                        mask_ok=use_mask, mask_area=area, det_box=[round(v, 1) for v in b]))
    return res


def run_tile(M, rec):
    im = Image.open(os.path.join(TILES, rec["file"])).convert("RGB")
    t0 = time.time()
    gd, ow = M.multiscale(im)
    objs = merge(gd, ow)
    masks = M.segment(im, [o["box"] for o in objs]) if objs else []
    objects = finish(objs, masks)
    return dict(image_id=rec["id"], source=rec["source"], region=rec["region"], file=rec["file"], gsd_m=rec["gsd_m"],
                date=rec.get("date"), size=list(im.size), objects=objects, n_objects=len(objects),
                gate2_det=len(objects) >= quality.MIN_OBJECTS, n_gdino=len(gd), n_owlv2=len(ow),
                models=dict(gdino=GDINO, owlv2=OWL, sam=SAM, thresholds=[GD_BOX_T, GD_TEXT_T, OWL_T]),
                seconds=round(time.time() - t0, 2), created=time.strftime("%F %T"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--per-source", type=int, default=0, help="spread --limit evenly: at most N tiles per source")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(TILES, "manifest.jsonl")) if l.strip()]
    recs = [r for r in recs if r["kept"]]
    if a.ids:
        want = set(a.ids.split(","))
        recs = [r for r in recs if r["id"] in want]
    if a.per_source:
        cnt = {}
        recs = [r for r in recs if cnt.setdefault(r["source"], 0) < a.per_source and not cnt.__setitem__(r["source"], cnt[r["source"]] + 1)]
    os.makedirs(OUT, exist_ok=True)
    todo = [r for r in recs if a.redo or not os.path.exists(os.path.join(OUT, r["id"] + ".json"))]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(todo)} tiles to box on cuda:{a.gpu}", flush=True)
    M = Models(f"cuda:{a.gpu}")
    for i, r in enumerate(todo):
        res = run_tile(M, r)
        json.dump(res, open(os.path.join(OUT, r["id"] + ".json"), "w"))
        cats = {}
        for o in res["objects"]:
            cats[o["category"]] = cats.get(o["category"], 0) + 1
        print(f"[{i + 1}/{len(todo)}] {r['id']:32s} {res['n_objects']:3d} obj ({res['n_gdino']} gd / {res['n_owlv2']} owl) "
              f"{res['seconds']}s  {cats}", flush=True)


if __name__ == "__main__":
    main()
