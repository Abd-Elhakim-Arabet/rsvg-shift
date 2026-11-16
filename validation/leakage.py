"""Leakage check (spec §5): none of our tiles may also appear in DIOR, DOTA, OPT-RSVG or VRSBench (any split).

Two tests per image view, against every image of those datasets (read straight from their parquet / tar / zip):
  pHash : 64-bit DCT perceptual hash; catches copies that are resized or re-encoded. Ours are hashed in all
          8 rotations / flips, since datasets often store rotated copies.
  CLIP  : ViT-L/14-336 image embedding, cosine similarity; also catches crops, colour shifts and recompression.
Large images (DOTA scenes) are also cut into 1024 px views with stride 768, so a copy of one part can match.
Candidates (CLIP top-5 per dataset + pHash near-matches) are verified with SIFT + RANSAC: a copy shares hundreds of
geometrically consistent keypoint matches, different images almost none. Positive controls: 200 of our tiles, altered
lightly (resize + JPEG) and heavily (+ 80 % crop + colour shift), must be found again among all our originals.
Our sources (PDOK, IGN, NAIP, swisstopo) differ from theirs (Google Earth, GF-2, JL-1), so zero hits is expected.
Output: data/validation/leakage/<dataset>.npz (cached features, git-ignored); validation/leakage/report.md, flagged.json.
Usage:  .venv/bin/python validation/leakage.py [--gpu 1] [--workers 16]
"""
import argparse, glob, io, json, os, random, sys, tarfile, time, zipfile
from multiprocessing import Pool
import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import boxes as B

Image.MAX_IMAGE_PIXELS = None
DS = os.path.join(B.ROOT, "dataset")
OUT = os.path.join(B.ROOT, "data", "validation", "leakage")      # feature caches
PUB = os.path.join(B.ROOT, "validation", "leakage")              # published report
CLIP = "openai/clip-vit-large-patch14-336"
SIDE, VIEW, STRIDE = 336, 1024, 768
TOPK = 5                # CLIP candidates per tile and dataset
HAM_EXACT = 4           # pHash distance (of 64 bits) that also makes a pair a candidate: resized / re-encoded copies
MIN_INLIERS = 40        # SIFT + RANSAC inliers that make a candidate pair a copy (calibrated by the controls)
MEAN = np.float32([0.48145466, 0.4578275, 0.40821073]); STD = np.float32([0.26862954, 0.26130258, 0.27577711])


# ---------------- image sources: yield (name, encoded bytes) ----------------
def ours():
    for l in open(os.path.join(B.TILES, "manifest.jsonl")):
        r = json.loads(l)
        if r["kept"]:
            yield r["id"], open(os.path.join(B.TILES, r["file"]), "rb").read()


def dior():
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(DS, "dior_full", "data", "*.parquet"))):
        split = os.path.basename(f).split("-")[0]
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image_id", "image"])
            for iid, im in zip(t.column("image_id").to_pylist(), t.column("image").to_pylist()):
                yield f"{split}/{iid}", im["bytes"]


def tar_images(*paths):
    def gen():
        for p in paths:
            with tarfile.open(p, "r|gz") as tf:
                for m in tf:
                    if m.isfile() and m.name.lower().endswith((".png", ".jpg", ".tif", ".bmp")):
                        yield m.name, tf.extractfile(m).read()
    return gen


def zip_images(*paths):
    def gen():
        for p in paths:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if "__MACOSX" not in n and n.lower().endswith((".png", ".jpg", ".tif", ".bmp")):
                        yield n, z.read(n)
    return gen


SOURCES = {
    "ours": ours,
    "dior": dior,
    "dota": tar_images(os.path.join(DS, "dota", "dotav1.0_images_train.tar.gz"), os.path.join(DS, "dota", "dotav1.0_images_val.tar.gz")),
    "opt_rsvg": zip_images(os.path.join(DS, "opt_rsvg", "Image.zip")),
    "vrsbench": zip_images(os.path.join(DS, "vrsbench", "Images_train.zip"), os.path.join(DS, "vrsbench", "Images_val.zip")),
}


# ---------------- per-view features ----------------
def phash(rgb):
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return np.packbits(d > np.median(d[1:]))          # 8 bytes


def clip_in(rgb):
    h, w = rgb.shape[:2]
    k = SIDE / min(h, w)
    r = cv2.resize(rgb, (max(SIDE, round(w * k)), max(SIDE, round(h * k))), interpolation=cv2.INTER_AREA)
    y, x = (r.shape[0] - SIDE) // 2, (r.shape[1] - SIDE) // 2
    return r[y:y + SIDE, x:x + SIDE]


def views(rgb):
    """Whole image, plus 1024 px windows for large scenes."""
    h, w = rgb.shape[:2]
    out = [((0, 0, w, h), rgb)]
    if max(h, w) > 1.5 * VIEW:
        for y in range(0, max(1, h - VIEW + STRIDE), STRIDE):
            for x in range(0, max(1, w - VIEW + STRIDE), STRIDE):
                out.append(((x, y, min(w, x + VIEW), min(h, y + VIEW)), rgb[y:y + VIEW, x:x + VIEW]))
    return out


def work(item):
    name, data, dihedral = item
    try:
        rgb = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    except Exception:   # noqa: BLE001
        return name, [], []
    hs, ims = [], []
    for box, v in views(rgb):
        if min(v.shape[:2]) < 64:
            continue
        if dihedral:   # 8 rotations / flips of our tiles, hash only
            hs.append(np.stack([phash(np.ascontiguousarray(np.rot90(f, k))) for f in (v, v[:, ::-1]) for k in range(4)]))
        else:
            hs.append(phash(v)[None])
        ims.append((box, clip_in(v)))
    return name, hs, ims


class Clip:
    def __init__(self, dev):
        from transformers import CLIPModel
        self.dev = dev
        self.M = CLIPModel.from_pretrained(CLIP, dtype=torch.float16).to(dev).eval()

    @torch.no_grad()
    def __call__(self, batch):
        x = (np.stack(batch).astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev, torch.float16)
        f = self.M.get_image_features(pixel_values=x)
        f = getattr(f, "pooler_output", f)
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16)


def featurize(name, C, pool, gen=None, dihedral=False):
    p = os.path.join(OUT, f"{name}.npz")
    if gen is None and os.path.exists(p):
        return dict(np.load(p, allow_pickle=True))
    gen = gen or SOURCES[name]
    names, boxes, hashes, embs, batch, t0 = [], [], [], [], [], time.time()
    def flush():
        if batch:
            embs.append(C([b for b in batch])); batch.clear()
    n = 0
    for iname, hs, ims in pool.imap(work, ((a, b, dihedral) for a, b in gen()), chunksize=4):
        n += 1
        for h, (box, im) in zip(hs, ims):
            names.append(iname); boxes.append(box); hashes.append(h); batch.append(im)
            if len(batch) == 256:
                flush()
        if n % 2000 == 0:
            print(f"  {name}: {n} images, {len(names)} views, {time.time() - t0:.0f}s", flush=True)
    flush()
    d = dict(names=np.array(names), boxes=np.array(boxes), hashes=np.stack(hashes), embs=np.concatenate(embs))
    if gen is SOURCES.get(name):
        np.savez(p, **d)
    print(f"  {name}: {n} images, {len(names)} views ({time.time() - t0:.0f}s)", flush=True)
    return d


# ---------------- stage 1: candidates (GPU) ----------------
def bits(h, dev):
    return torch.from_numpy(np.unpackbits(h, axis=-1).astype(np.float16)).to(dev)


@torch.no_grad()
def candidates(q, ref, dev, k=TOPK, chunk=4096):
    """Per query view: the k ref views with the highest CLIP cosine, and the min pHash Hamming (best of the query's
    rotations / flips) with its ref index. Global features only rank candidates; stage 2 decides."""
    qe = torch.from_numpy(q["embs"]).to(dev, torch.float16)
    qh = bits(q["hashes"], dev)
    Nq, V = qh.shape[:2]
    q2 = qh.reshape(-1, 64)
    best_c, best_i = torch.full((Nq, k), -2.0, device=dev), torch.zeros((Nq, k), dtype=torch.long, device=dev)
    ham, hi = torch.full((Nq,), 99.0, device=dev), torch.zeros(Nq, dtype=torch.long, device=dev)
    for s in range(0, len(ref["embs"]), chunk):
        e = torch.from_numpy(ref["embs"][s:s + chunk]).to(dev, torch.float16)
        r = bits(ref["hashes"][s:s + chunk, 0], dev)
        c = (qe @ e.T).float()
        allc = torch.cat([best_c, c], 1)
        alli = torch.cat([best_i, torch.arange(s, s + len(e), device=dev).expand(Nq, -1)], 1)
        best_c, j = allc.topk(k, 1)
        best_i = alli.gather(1, j)
        h = (q2 @ (1 - r).T + (1 - q2) @ r.T).float().reshape(Nq, V, -1).min(1).values
        v, i = h.min(1)
        upd = v < ham; ham[upd], hi[upd] = v[upd], i[upd] + s
    return best_c.cpu().numpy(), best_i.cpu().numpy(), ham.cpu().numpy(), hi.cpu().numpy()


# ---------------- stage 2: geometric verification (SIFT + RANSAC) ----------------
def sift(rgb, side=1024):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = side / max(g.shape)
    if k < 1:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    kp, d = cv2.SIFT_create(nfeatures=2000).detectAndCompute(g, None)
    return kp, d, g.shape


def inliers(a, b):
    """RANSAC homography inliers between two (keypoints, descriptors) sets after Lowe's ratio test."""
    (ka, da, sa), (kb, db, sb) = a, b
    SH = (sa, sb)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return 0
    pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
    # similarity (rotation + uniform scale + shift), not a homography: a homography can degenerate and squash the
    # whole image onto a point, making hundreds of "inliers" between unrelated images (seen in the first run)
    M, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M is None:
        return 0
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.1 <= scale <= 10:
        return 0
    m = mask.ravel().astype(bool)
    if m.sum() < 8:
        return 0
    spread = lambda pts, shape: cv2.contourArea(cv2.convexHull(pts)) / float(shape[0] * shape[1])
    if min(spread(pa[m], SH[0]), spread(pb[m], SH[1])) < 0.02:   # matches must cover >= 2 % of both images
        return 0
    return int(m.sum())


def our_rgb(tid, _files={}):
    if not _files:
        _files.update({json.loads(l)["id"]: json.loads(l)["file"] for l in open(os.path.join(B.TILES, "manifest.jsonl"))})
    return np.array(Image.open(os.path.join(B.TILES, _files[tid])).convert("RGB"))


def verify_job(job):
    """job: (pair numbers, their image bytes or our tile id, [(view box, our tile id or query bytes), ...])
    -> (pair numbers, [inliers, ...])."""
    ns, ref, pairs = job
    try:
        rgb = our_rgb(ref) if isinstance(ref, str) else np.array(Image.open(io.BytesIO(ref)).convert("RGB"))
    except Exception:   # noqa: BLE001
        return ns, [0] * len(pairs)
    out, cache = [], {}
    for box, q in pairs:
        key = tuple(box)
        if key not in cache:
            x0, y0, x1, y1 = box
            cache[key] = sift(rgb[y0:y1, x0:x1])
        qi = sift(our_rgb(q) if isinstance(q, str) else np.array(Image.open(io.BytesIO(q)).convert("RGB")))
        out.append(inliers(qi, cache[key]))
    return ns, out


def verify(pool, name, ref, pairs, gen=None):
    """pairs: [(query, ref view index)] -> inlier count per pair. Reads each needed ref image once, in source order."""
    need = {}
    for n, (q, j) in enumerate(pairs):
        need.setdefault(str(ref["names"][j]), []).append((n, ref["boxes"][j].tolist(), q))
    res = [0] * len(pairs)
    jobs = (([n for n, _, _ in need[iname]], data, [(b, q) for _, b, q in need[iname]])
            for iname, data in (gen or SOURCES[name])() if iname in need)
    for ns, out in pool.imap_unordered(verify_job, jobs, chunksize=1):
        for n, v in zip(ns, out):
            res[n] = v
    return res


def degrade(heavy, seed=0, n=200):
    """Positive control: altered copies of n of our tiles. light = resize + JPEG; heavy = crop 80 % + resize + JPEG +
    brightness/contrast shift. Deterministic: every call of the returned generator yields the same images."""
    def gen():
        rng = random.Random(seed)
        recs = [json.loads(l) for l in open(os.path.join(B.TILES, "manifest.jsonl"))]
        for r in rng.sample([r for r in recs if r["kept"]], n):
            im = Image.open(os.path.join(B.TILES, r["file"])).convert("RGB")
            W, H = im.size
            x, y = rng.randint(0, W // 5), rng.randint(0, H // 5)
            if heavy:
                im = im.crop((x, y, x + int(W * .8), y + int(H * .8)))
            im = im.resize((512, 512))
            a = np.asarray(im).astype(np.float32)
            if heavy:
                a = a * rng.uniform(.85, 1.15) + rng.uniform(-15, 15)
            buf = io.BytesIO(); Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=60)
            yield r["id"], buf.getvalue()
    return gen


def degraded_bytes(kind):
    return list(degrade(kind == "heavy")())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = f"cuda:{a.gpu}"
    C = Clip(dev)
    t0 = time.time()
    with Pool(a.workers) as pool:
        ours_f = featurize("ours", C, pool, dihedral=True)
        ctrl = {k: featurize("control_" + k, C, pool, gen=degrade(heavy=(k == "heavy"))) for k in ("light", "heavy")}
        theirs = {k: featurize(k, C, pool) for k in ("dior", "dota", "opt_rsvg", "vrsbench")}

        # positive controls: altered copies of 200 tiles searched among all our originals
        ref_ours = dict(names=ours_f["names"], boxes=ours_f["boxes"], hashes=ours_f["hashes"][:, :1], embs=ours_f["embs"])
        ours_gen = lambda: ((n, n) for n in ours_f["names"].tolist())   # our "images" are read by id inside the job
        ctl_rows, null = [], []
        for k, c in ctrl.items():
            bc, bi, ham, hi = candidates(dict(hashes=c["hashes"], embs=c["embs"]), ref_ours, dev)
            data = dict(degraded_bytes(k))
            pairs = [(data[c["names"][i]], int(j)) for i in range(len(c["names"])) for j in bi[i]]
            inl = np.array(verify(pool, "ours", ref_ours, pairs, gen=ours_gen)).reshape(len(c["names"]), -1)
            true = ref_ours["names"][bi] == c["names"][:, None]
            in_topk = true.any(1)
            inl_true = np.where(true, inl, -1).max(1)
            null += inl[~true].tolist()
            ctl_rows.append((k, in_topk.mean(), (ham <= HAM_EXACT).mean(), np.median(inl_true[in_topk]) if in_topk.any() else 0,
                             inl_true[in_topk].min() if in_topk.any() else 0, ((inl_true >= MIN_INLIERS)).mean()))
            print(f"control {k}: original in top-{TOPK} {in_topk.mean():.0%}, verified {(inl_true >= MIN_INLIERS).mean():.0%}, "
                  f"inliers median {ctl_rows[-1][3]}, min {ctl_rows[-1][4]}", flush=True)

        # our tiles vs each dataset
        rows, flagged, null_theirs = [], [], []
        qo = dict(hashes=ours_f["hashes"], embs=ours_f["embs"])
        for k, ref in theirs.items():
            bc, bi, ham, hi = candidates(qo, ref, dev)
            pairs = [(str(ours_f["names"][i]), int(j)) for i in range(len(bi)) for j in bi[i]]
            pairs += [(str(ours_f["names"][i]), int(hi[i])) for i in np.nonzero(ham <= HAM_EXACT)[0]]
            inl = np.array(verify(pool, k, ref, pairs))
            null_theirs += inl.tolist()
            best = {}
            for (q, j), v in zip(pairs, inl):
                if v > best.get(q, (-1,))[0]:
                    best[q] = (v, j)
            fl = {q: (v, j) for q, (v, j) in best.items() if v >= MIN_INLIERS}
            for q, (v, j) in fl.items():
                flagged.append(dict(ours=q, dataset=k, theirs=str(ref["names"][j]), box=ref["boxes"][j].tolist(), inliers=int(v)))
            uniq = len(set(ref["names"].tolist()))
            rows.append(f"| {k} | {uniq} | {len(ref['names'])} | {len(pairs)} | {int(ham.min())} | {int(inl.max())} | "
                        f"{np.percentile(inl, 99):.0f} | **{len(fl)}** |")
            print(k, rows[-1], f"({time.time() - t0:.0f}s)", flush=True)

    null_all = np.array(null + null_theirs)
    L = ["# Leakage check: our tiles vs DIOR, DOTA, OPT-RSVG, VRSBench (all splits)", "",
         "Two stages, the standard near-duplicate recipe:",
         f"1. **Candidates:** for every tile, the {TOPK} most similar images of each dataset by CLIP ViT-L/14 embedding "
         f"(+ any pHash match ≤ {HAM_EXACT}/64 bits over 8 rotations/flips). Large scenes are searched as 1024 px windows.",
         f"2. **Verification:** SIFT keypoints + RANSAC similarity transform (rotation, scale, shift; matches must cover ≥ 2 % of both images) between the tile and each candidate. A copy (even cropped, "
         f"rescaled, recompressed or recoloured) shares hundreds of geometrically consistent matches; different images share "
         f"almost none. Flag = **≥ {MIN_INLIERS} inliers**.", "",
         "## Positive controls (can the check find a copy?)", "",
         "200 of our tiles were altered and searched among all 3,877 of our originals.", "",
         f"| control | alteration | original in top-{TOPK} | pHash ≤ {HAM_EXACT} | inliers with the original (median / min) | verified |",
         "|---|---|---|---|---|---|"]
    desc = dict(light="resize to 512 + JPEG q60", heavy="crop to 80 % + resize to 512 + JPEG q60 + brightness/contrast shift")
    L += [f"| {k} | {desc[k]} | {a_:.0%} | {b_:.0%} | {c_:.0f} / {d_:.0f} | **{e_:.0%}** |" for k, a_, b_, c_, d_, e_ in ctl_rows]
    L += ["", f"Inliers between **different** images (all non-matching candidate pairs, n = {len(null_all)}): "
          f"median {np.median(null_all):.0f}, 99.9th percentile {np.percentile(null_all, 99.9):.0f}, max {null_all.max()}.", "",
          "## Our tiles vs each dataset", "", f"{len(ours_f['names'])} of our tiles (all kept after gate 1).", "",
          "| dataset | images | views searched | pairs verified | min pHash distance | max inliers | 99th pct inliers | flagged tiles |",
          "|---|---|---|---|---|---|---|---|"] + rows + [""]
    L += [f"**Flagged tiles: {len({f['ours'] for f in flagged})}** (flagged.json): look at them, drop true copies before release.", ""] if flagged else \
         ["**No tile flagged:** none of our tiles is a copy, whole or partial, of an image in these datasets.", ""]
    os.makedirs(PUB, exist_ok=True)
    open(os.path.join(PUB, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(flagged, open(os.path.join(PUB, "flagged.json"), "w"), indent=1)
    print("\n".join(L))
    print("LEAKAGE DONE")


if __name__ == "__main__":
    main()
