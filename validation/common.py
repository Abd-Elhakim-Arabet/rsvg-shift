"""Shared pieces of the box-stage validation: answer-key loaders (xView, FAIR1M), class maps, merging and matching.

Both answer keys are read straight from dataset/ (git-ignored; see validation/README.md for where to get them).
Only answer-key classes that map onto our vocabulary are scored; detections of other categories are ignored,
because the answer key does not label them.
"""
import glob, io, os, random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, "dataset")
CACHE = os.path.join(ROOT, "data", "validation")          # raw detections (git-ignored, large)
PUBLISH = os.path.dirname(os.path.abspath(__file__))       # validation/<dataset>/ : what we publish
IOU = 0.5
SCORE_T = 0.15                                             # detections kept down to this score for the threshold sweep
GRID = [round(0.05 * i, 2) for i in range(3, 19)]          # 0.15 ... 0.90
PASS_P, PASS_R = 0.90, 0.85                                # pass marks of the box stage (benchmark spec §4)

# ---------------- xView (WorldView-3, 0.3 m, upright boxes) ----------------
XV_DIR = os.path.join(DATASET, "xview_hf", "data")
XV_NAMES = ["Fixed-wing Aircraft", "Small Aircraft", "Cargo Plane", "Helicopter", "Passenger Vehicle", "Small Car", "Bus",
            "Pickup Truck", "Utility Truck", "Truck", "Cargo Truck", "Truck w/Box", "Truck Tractor", "Trailer", "Truck w/Flatbed",
            "Truck w/Liquid", "Crane Truck", "Railway Vehicle", "Passenger Car", "Cargo Car", "Flat Car", "Tank car", "Locomotive",
            "Maritime Vessel", "Motorboat", "Sailboat", "Tugboat", "Barge", "Fishing Vessel", "Ferry", "Yacht", "Container Ship",
            "Oil Tanker", "Engineering Vehicle", "Tower crane", "Container Crane", "Reach Stacker", "Straddle Carrier",
            "Mobile Crane", "Dump Truck", "Haul Truck", "Scraper/Tractor", "Front loader/Bulldozer", "Excavator", "Cement Mixer",
            "Ground Grader", "Hut/Tent", "Shed", "Building", "Aircraft Hangar", "Damaged Building", "Facility",
            "Construction Site", "Vehicle Lot", "Helipad", "Storage Tank", "Shipping container lot", "Shipping Container",
            "Pylon", "Tower"]
# xView class id -> our category (unmapped classes are neither scored nor penalised)
XV_MAP = {**{i: "airplane" for i in (0, 1, 2)},
          **{i: "vehicle" for i in (4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 39, 40, 44)},
          **{i: "train" for i in (17, 18, 19, 20, 21, 22)},
          **{i: "ship" for i in range(23, 33)},
          34: "crane", 35: "crane", 38: "crane", 43: "excavator", 41: "tractor",
          54: "helipad", 55: "storage tank", 57: "shipping container", 58: "transmission tower"}


def xview_ids(n, split="validation", seed=0):
    """The n image ids we score: the split shuffled with a fixed seed, first n."""
    import pyarrow.parquet as pq
    ids = pq.read_table(os.path.join(XV_DIR, f"{split}-00000-of-00001.parquet"), columns=["image_id"]).column(0).to_pylist()
    idx = list(range(len(ids)))
    random.Random(seed).shuffle(idx)
    return [ids[i] for i in idx[:n]]


def xview_load(ids, split="validation", with_image=True):
    """-> {image_id: (PIL image or None, [(xview class, category, hbb xyxy, None)])}"""
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(os.path.join(XV_DIR, f"{split}-00000-of-00001.parquet"),
                      columns=["image_id", "objects"] + (["image"] if with_image else []))
    want, out = set(ids), {}
    all_ids = t.column("image_id").to_pylist()
    for i, iid in enumerate(all_ids):
        if iid not in want:
            continue
        r = t.slice(i, 1).to_pylist()[0]
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") if with_image else None
        gt = [(XV_NAMES[c], XV_MAP[c], [x, y, x + w, y + h], None)
              for c, (x, y, w, h) in zip(r["objects"]["category"], r["objects"]["bbox"]) if c in XV_MAP]
        out[iid] = (im, gt)
    return out


# ---------------- FAIR1M (Gaofen-2 and Google Earth, 0.3-0.8 m, oriented boxes) ----------------
FAIR_DIR = os.path.join(DATASET, "fair1m", "part1")
FAIR_MAX_SIDE = 1500        # larger scenes are skipped (most part-1 images are 1000 x 1000)
AIR = ["Boeing737", "Boeing747", "Boeing777", "Boeing787", "C919", "A220", "A321", "A330", "A350", "ARJ21", "other-airplane"]
SHIP = ["Passenger Ship", "Motorboat", "Fishing Boat", "Tugboat", "Engineering Ship", "Liquid Cargo Ship", "Dry Cargo Ship",
        "Warship", "other-ship"]
VEH = ["Small Car", "Bus", "Cargo Truck", "Dump Truck", "Van", "Trailer", "Truck Tractor", "other-vehicle"]
FMAP = {**{k: "airplane" for k in AIR}, **{k: "ship" for k in SHIP}, **{k: "vehicle" for k in VEH},
        "Excavator": "excavator", "Tractor": "tractor", "Basketball Court": "basketball court", "Tennis Court": "tennis court",
        "Football Field": "soccer field", "Baseball Field": "baseball field", "Roundabout": "roundabout", "Bridge": "bridge"}
# "Intersection" has no counterpart in our vocabulary: not scored


def fair_xml(p):
    """-> image file name, [(fair1m class, category, hbb xyxy, obb 4x2)]."""
    r = ET.parse(p).getroot()
    objs = []
    for o in r.iter("object"):
        name = o.find("possibleresult/name").text.strip()
        pts = [[float(v) for v in t.text.split(",")] for t in o.iter("point")][:4]
        if name in FMAP and len(pts) == 4:
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            objs.append((name, FMAP[name], [min(xs), min(ys), max(xs), max(ys)], pts))
    return r.find("source/filename").text.strip(), objs


def fair_sample(n, seed=0):
    """The n images we score: label files shuffled with a fixed seed; keep images with a scored object and side <= 1500.
    -> [(file name, image path, gt)]"""
    from PIL import Image
    xs = sorted(glob.glob(os.path.join(FAIR_DIR, "labelXml", "*.xml")))
    random.Random(seed).shuffle(xs)
    out = []
    for p in xs:
        fn, objs = fair_xml(p)
        im = os.path.join(FAIR_DIR, "images", fn)
        if objs and os.path.exists(im) and max(Image.open(im).size) <= FAIR_MAX_SIDE:
            out.append((fn, im, objs))
        if len(out) == n:
            break
    return out


def fair_gt(fns):
    """-> {file name: gt} for the given image file names."""
    out = {}
    for fn in fns:
        _, objs = fair_xml(os.path.join(FAIR_DIR, "labelXml", fn.rsplit(".", 1)[0] + ".xml"))
        out[fn] = objs
    return out


# ---------------- merging / matching ----------------
def prf(tp, npred, ngt):
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def nmm(dets, thr=0.5):
    """Greedy non-maximum merging on intersection-over-smaller (SAHI GREEDYNMM): re-joins objects cut at crop seams.
    dets [(hbb, score, cat, obb)] -> merged list: union HBB, top score, OBB of the top-scoring member."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: -d[1])
    b = torch.tensor([d[0] for d in dets], dtype=torch.float32)
    lt = torch.max(b[:, None, :2], b[None, :, :2]); rb = torch.min(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ios = inter / torch.min(area[:, None], area[None, :]).clamp(min=1e-6)
    used, out = torch.zeros(len(dets), dtype=torch.bool), []
    for i in range(len(dets)):
        if used[i]:
            continue
        g = (~used) & (ios[i] >= thr); g[i] = True; used |= g
        gb = b[g]
        out.append((torch.cat([gb[:, :2].min(0).values, gb[:, 2:].max(0).values]).tolist(), dets[i][1], dets[i][2], dets[i][3]))
    return out


def match_hbb(pred, gt, thr=IOU):
    """Upright boxes, one-to-one, pairs taken in decreasing IoU -> (tp, pred tp flags, gt hit flags)."""
    tpf, hit = [False] * len(pred), [False] * len(gt)
    if len(pred) and len(gt):
        iou = box_iou(torch.tensor(pred, dtype=torch.float32).reshape(-1, 4), torch.tensor(gt, dtype=torch.float32).reshape(-1, 4))
        cand = (iou >= thr).nonzero().tolist()
        cand.sort(key=lambda ij: -float(iou[ij[0], ij[1]]))
        for i, j in cand:
            if not tpf[i] and not hit[j]:
                tpf[i] = hit[j] = True
    return sum(tpf), tpf, hit


def riou(p, q):
    """IoU of two convex quadrilaterals."""
    p, q = cv2.convexHull(np.float32(p)), cv2.convexHull(np.float32(q))
    inter, _ = cv2.intersectConvexConvex(p, q)
    u = cv2.contourArea(p) + cv2.contourArea(q) - inter
    return inter / u if u > 0 else 0.0


def match_obb(preds, gts, thr=IOU):
    """Oriented boxes (4x2 polygons), greedy in prediction order (already score-sorted) -> (tp, pred tp flags, gt hit flags).
    Only pairs whose upright boxes overlap are compared (rotated IoU is the slow part)."""
    hit, pt = [False] * len(gts), [False] * len(preds)
    if not preds or not gts:
        return 0, pt, hit
    P, G = np.float32(preds), np.float32(gts)
    pb = np.concatenate([P.min(1), P.max(1)], 1); gb = np.concatenate([G.min(1), G.max(1)], 1)
    ov = ((pb[:, None, 0] < gb[None, :, 2]) & (gb[None, :, 0] < pb[:, None, 2]) &
          (pb[:, None, 1] < gb[None, :, 3]) & (gb[None, :, 1] < pb[:, None, 3]))
    for i, p in enumerate(preds):
        best, j = thr, -1
        for k in np.nonzero(ov[i])[0]:
            if not hit[k]:
                v = riou(p, gts[k])
                if v >= best:
                    best, j = v, k
        if j >= 0:
            hit[j] = True; pt[i] = True
    return sum(pt), pt, hit


def match_image(dets, gt, cat, t, obb):
    """One image, one category, one score threshold -> (merged dets, gt of that category, pred tp flags, gt hit flags)."""
    d = nmm([x for x in dets if x[2] == cat and x[1] >= t])
    g = [o for o in gt if o[1] == cat]
    if obb:
        _, pt, hit = match_obb([x[3] for x in d], [o[3] for o in g])
    else:
        _, pt, hit = match_hbb([x[0] for x in d], [o[2] for o in g])
    return d, g, pt, hit
