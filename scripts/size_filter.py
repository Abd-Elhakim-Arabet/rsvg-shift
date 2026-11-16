"""Dismiss boxes that are far too big for their label.

Two rules, on the longest side of the box (of the rotated box when there is one):
  1. physical: longer than any real object of that category could be, using the tile's metres per pixel
     (a "vehicle" 60 m long is a car park, not a car);
  2. relative, for categories that come in a standard size: more than RATIO times the median length of the other
     boxes with the same label in the same image (needs at least MIN_PEERS of them).
Only too-big boxes are dismissed; small ones are left alone (small real objects are common and easy to lose).

Used by the review tool (dismissed boxes are hidden, with a button to bring them back) and measured on the
validation answer keys by validation/size_filter_check.py.
"""
import math
from statistics import median

# longest side in metres that a single object of the category can reach (generous); None = no limit
MAX_M = {
    "airplane": 90, "helicopter": 30, "ship": 450, "vehicle": 30, "storage tank": 120, "tennis court": 50, "basketball court": 50,
    "baseball field": 200, "ground track field": 260, "bridge": None, "chimney": 40, "windmill": 60, "stadium": 400,
    "wind turbine": 200, "solar panel": None, "roundabout": 250, "swimming pool": 70, "water tower": 40, "silo": 40,
    "greenhouse": None, "cooling tower": 200, "crane": 150, "excavator": 20, "tractor": 20, "shipping container": 20,
    "soccer field": 150, "helipad": 60, "train": 800, "transmission tower": 60, "clarifier tank": 120,
}
# categories whose instances all have about the same size. Not "vehicle": a bus or a truck is 4-5x a car, and on xView
# the relative rule removed 11 real trucks / buses for 5 false alarms; its physical limit (30 m, long trucks with trailers reach ~25 m) catches the absurd boxes.
STANDARD = {"shipping container", "tennis court", "basketball court", "excavator", "tractor", "helipad"}
RATIO, MIN_PEERS = 4.0, 4


def length_px(box=None, obb=None):
    """Longest side in pixels; box = [x0, y0, x1, y1], obb = 4 corner points."""
    if obb:
        return max(math.dist(obb[0], obb[1]), math.dist(obb[1], obb[2]))
    return max(box[2] - box[0], box[3] - box[1])


def reasons(items, gsd):
    """items: list of (category, length_px). gsd: metres per pixel, or None (physical rule skipped).
    -> list with None (keep) or a short reason (dismiss) for each item."""
    by_cat = {}
    for i, (c, L) in enumerate(items):
        by_cat.setdefault(c, []).append(i)
    out = [None] * len(items)
    for i, (c, L) in enumerate(items):
        lim = MAX_M.get(c)
        if gsd and lim and L * gsd > lim:
            out[i] = f"{L * gsd:.0f} m long, more than any {c} ({lim} m)"
            continue
        if c in STANDARD:
            peers = [items[j][1] for j in by_cat[c] if j != i]
            if len(peers) >= MIN_PEERS:
                m = median(peers)
                if m > 0 and L > RATIO * m:
                    out[i] = f"{L / m:.1f}x longer than the other {c} boxes in this image"
    return out
