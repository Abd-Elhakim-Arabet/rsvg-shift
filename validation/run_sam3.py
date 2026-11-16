"""Run our box-stage detector (SAM 3) on an answer key and cache every detection.

Detector, identical on both datasets:
  SAM 3 (facebook/sam3, text-prompted instance segmentation), one text prompt per vocabulary entry (scripts/boxes.py
  PROMPTS, 32 prompts), on the whole image and on overlapping 2x crops (half the short side, 25 % overlap); detections
  kept down to score 0.15. Each mask gives a tight upright box (HBB) and an oriented box (OBB, minAreaRect of the mask).
  Merging (greedy NMM) and the score threshold are applied later, in evaluate.py.

Output: data/validation/<dataset>/sam3_<n>.pkl: [dict(id, size, gt=[(class, category, hbb, obb|None)],
        dets=[(hbb, score, category, obb)])]
Runs in .venv-sam3 (transformers >= 5). Shards let both GPUs share a run:
  .venv-sam3/bin/python validation/run_sam3.py --dataset xview --n 1000 --shard 0/2 --gpu 0
  .venv-sam3/bin/python validation/run_sam3.py --dataset xview --n 1000 --shard 1/2 --gpu 1
  .venv-sam3/bin/python validation/run_sam3.py --dataset xview --n 1000 --merge
Add --no-crops for the whole-image-only run (sam3_<n>_whole.pkl); evaluate.py picks crops or not per category.
"""
import argparse, os, pickle, sys, time
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import common as C       # noqa: E402
import boxes as B        # noqa: E402  (crop grid, mask geometry)
import boxes_sam3 as BS  # noqa: E402  (SAM 3 wrapper)


def detect(S, im, crops=True):
    """-> [(hbb, score, category, obb)] in image coordinates (masks reduced to geometry right away)."""
    W, H = im.size
    out = []

    def add(dets, x0, y0, c=None):
        for b, s, k, m in dets:
            if c is not None and B.cut_by_crop(b, c, x0, y0, W, H):
                continue
            tight, obb, _ = B.mask_geometry(m)
            if tight is None or min(tight[2] - tight[0], tight[3] - tight[1]) < B.MIN_SIDE:
                continue
            out.append(([tight[0] + x0, tight[1] + y0, tight[2] + x0, tight[3] + y0], s, k, [[p[0] + x0, p[1] + y0] for p in obb]))
    add(S.run(im), 0, 0)
    if not crops:
        return out
    c = int(round(min(W, H) / 2))
    for x0, y0 in B.crop_grid(W, H, c, B.CROP_OVERLAP):
        add(S.run(im.crop((x0, y0, x0 + c, y0 + c))), x0, y0, c)
    return out


def items(ds, n):
    """-> [(id, loader() -> (PIL image, gt))] in the fixed sampling order."""
    if ds == "xview":
        ids, cache = C.xview_ids(n), {}

        def load(i):
            if i not in cache:      # one pass over the parquet for all images still to do (reading it per image is slow)
                cache.update(C.xview_load([j for j in ids if j not in DONE]))
            return cache.pop(i)
        return [(i, (lambda i=i: load(i))) for i in ids]
    return [(fn, (lambda p=p, gt=gt: (Image.open(p).convert("RGB"), gt))) for fn, p, gt in C.fair_sample(n)]


DONE = set()     # ids already done (or owned by another shard): never loaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["xview", "fair1m"], required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/k: this process does every k-th image starting at i")
    ap.add_argument("--merge", action="store_true", help="join the shard files into sam3_<n>.pkl")
    ap.add_argument("--no-crops", action="store_true", help="whole image only (no 2x crops) -> sam3_<n>_whole.pkl")
    a = ap.parse_args()
    out_dir = os.path.join(C.CACHE, a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"sam3_{a.n}_whole" if a.no_crops else f"sam3_{a.n}"
    final = os.path.join(out_dir, f"{tag}.pkl")
    todo = items(a.dataset, a.n)
    if a.merge:
        got = {}
        for f in sorted(os.listdir(out_dir)):
            if f.startswith(f"{tag}.shard"):
                got.update({r["id"]: r for r in pickle.load(open(os.path.join(out_dir, f), "rb"))})
        missing = [i for i, _ in todo if i not in got]
        assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
        pickle.dump([got[i] for i, _ in todo], open(final, "wb"))
        print(f"merged {len(todo)} images -> {final}")
        return
    si, sk = map(int, a.shard.split("/"))
    part = os.path.join(out_dir, f"{tag}.shard{si}of{sk}.pkl")
    res = pickle.load(open(part, "rb")) if os.path.exists(part) else []     # resumable
    done = {r["id"] for r in res}
    mine = [(i, f) for k, (i, f) in enumerate(todo) if k % sk == si and i not in done]
    DONE.update(i for i, _ in todo if i not in {j for j, _ in mine})
    BS.SCORE_T = C.SCORE_T
    S = BS.Sam3Seg(f"cuda:{a.gpu}")
    t0 = time.time()
    print(f"{a.dataset}: {len(mine)} images to do on cuda:{a.gpu} (shard {a.shard}, {len(done)} already done)", flush=True)
    for k, (iid, load) in enumerate(mine):
        im, gt = load()
        res.append(dict(id=iid, size=im.size, gt=gt, dets=detect(S, im, crops=not a.no_crops)))
        if k % 10 == 0 or k == len(mine) - 1:
            pickle.dump(res, open(part, "wb"))
            print(f"  {k + 1}/{len(mine)}  {time.time() - t0:.0f}s  {iid}: {len(gt)} GT, {len(res[-1]['dets'])} dets", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
