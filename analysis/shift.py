"""How different is the new imagery from DIOR, the training set? (the "source shift" the benchmark claims to contain)

  embed     CLIP ViT-L/14-336 embedding of every kept tile (same model and preprocessing as the leakage check),
            on the CPU; DIOR embeddings are reused from the leakage cache
  domain    (a) can a linear classifier tell DIOR from each source? control: DIOR half vs DIOR half (should be ~50 %)
            (b) similarity of each image to its nearest DIOR image, against DIOR images to their nearest other DIOR image
  objects   object size (longest side, pixels) per shared category and objects per image: DIOR (all annotated
            objects, dior_full) vs our tiles (SAM 3 >= 0.5)
  text      DIOR-RSVG expressions: words per expression, vocabulary, share of expressions built from the 50 commonest words
Output: analysis/results/shift_*.json
"""
import collections, glob, io, json, os, re, statistics, sys

import numpy as np

import engine as E
sys.path.insert(0, os.path.join(E.ROOT, "validation"))

TILES = os.path.join(E.ROOT, "data", "tiles")
LEAK = os.path.join(E.ROOT, "data", "validation", "leakage")
EMB = os.path.join(E.CACHE, "tiles_clip.npz")
DIOR_FULL = os.path.join(E.ROOT, "dataset", "dior_full", "data")
DIOR_RSVG = os.path.join(E.ROOT, "dataset", "dior_rsvg")
# DIOR class -> our category (only shared ones)
DIOR2OURS = {"Airplane": "airplane", "Baseball field": "baseball field", "Basketball court": "basketball court", "Bridge": "bridge",
             "Chimney": "chimney", "Ground track field": "ground track field", "Ship": "ship", "Stadium": "stadium",
             "Storage tank": "storage tank", "Tennis court": "tennis court", "Vehicle": "vehicle", "Windmill": "windmill"}


def kept():
    from sampling_gates import manifest
    return [m for m in manifest() if m.get("kept")]


def embed():
    import torch, cv2
    from PIL import Image
    import leakage as L
    from transformers import CLIPModel
    torch.set_num_threads(16)
    dev = "cuda:1" if torch.cuda.is_available() else "cpu"
    M = CLIPModel.from_pretrained(L.CLIP, dtype=torch.float16 if dev != "cpu" else torch.float32).to(dev).eval()
    K = kept()
    names, embs, batch = [], [], []

    def flush():
        x = (np.stack(batch).astype(np.float32) / 255 - L.MEAN) / L.STD
        with torch.no_grad():
            f = M.get_image_features(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2).to(dev, M.dtype))
        f = getattr(f, "pooler_output", f)
        embs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16)); batch.clear()

    for i, m in enumerate(K):
        rgb = np.array(Image.open(os.path.join(TILES, m["file"])).convert("RGB"))
        batch.append(L.clip_in(rgb)); names.append(m["id"])
        if len(batch) == 32:
            flush()
        if i % 500 == 0:
            print(i, flush=True)
    if batch:
        flush()
    np.savez(EMB, names=np.array(names), embs=np.concatenate(embs))
    print("saved", EMB)


def domain():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.default_rng(0)
    T = np.load(EMB)
    src = {m["id"]: m["source"] for m in kept()}
    tn, te = T["names"], T["embs"].astype(np.float32)
    D = np.load(os.path.join(LEAK, "dior.npz"), allow_pickle=True)
    de = D["embs"].astype(np.float32)
    out = dict(probe={}, nearest={})
    pick = lambda a, n: a[rng.choice(len(a), size=min(n, len(a)), replace=False)]
    clf = lambda: LogisticRegression(max_iter=2000, C=1.0)
    # control: two random halves of DIOR
    idx = rng.permutation(len(de))
    a, b = de[idx[:1000]], de[idx[1000:2000]]
    X = np.concatenate([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    out["probe"]["DIOR vs DIOR (control)"] = float(cross_val_score(clf(), X, y, cv=5).mean())
    for s in sorted(set(src.values())):
        ours = te[[src[n] == s for n in tn]]
        o = pick(ours, 900); d = pick(de, len(o))
        X = np.concatenate([d, o]); y = np.r_[np.zeros(len(d)), np.ones(len(o))]
        out["probe"][f"DIOR vs {s}"] = float(cross_val_score(clf(), X, y, cv=5).mean())
        print(s, out["probe"][f"DIOR vs {s}"], flush=True)
    print("control", out["probe"]["DIOR vs DIOR (control)"])
    # nearest-neighbour similarity to DIOR
    ref = de[idx[2000:]]
    q_d = de[idx[:2000]]
    nn_d = (q_d @ ref.T).max(1)
    out["nearest"]["DIOR (held-out DIOR images)"] = dict(median=float(np.median(nn_d)), q10=float(np.quantile(nn_d, .1)), q90=float(np.quantile(nn_d, .9)))
    for s in sorted(set(src.values())):
        ours = te[[src[n] == s for n in tn]]
        nn = (ours @ ref.T).max(1)
        out["nearest"][s] = dict(median=float(np.median(nn)), q10=float(np.quantile(nn, .1)), q90=float(np.quantile(nn, .9)),
                                 share_below_dior_q10=float((nn < np.quantile(nn_d, .1)).mean()))
    print(json.dumps(out, indent=1))
    E.save("shift_domain", out)


def objects():
    import pyarrow.parquet as pq
    meta = open(os.path.join(DIOR_FULL, "..", "README.md")).read()
    cls = re.findall(r"'(\d+)': (.+)", meta)
    cname = {int(k): v.strip() for k, v in cls}
    t = pq.read_table(sorted(glob.glob(os.path.join(DIOR_FULL, "*.parquet")))[0], columns=["objects"])
    sample = t.slice(0, 1).to_pylist()[0]["objects"]
    print("bbox example", sample["bbox"][:2], "-> treated as", "xywh" if all(b[2] < 800 for b in sample["bbox"]) else "?")
    sizes, per_img = collections.defaultdict(list), []
    for f in sorted(glob.glob(os.path.join(DIOR_FULL, "*.parquet"))):
        for r in pq.read_table(f, columns=["objects"]).to_pylist():
            ob = r["objects"]
            per_img.append(len(ob["category"]))
            for c, b in zip(ob["category"], ob["bbox"]):
                sizes[cname[c]].append(_long_dior(b))
    from sampling_gates import tile_rows, RAW
    ours, ours_img = collections.defaultdict(list), []
    for m in kept():
        p = os.path.join(RAW, m["id"] + ".json")
        if not os.path.exists(p):
            continue
        ob = [o for o in json.load(open(p))["objects"] if o["score"] >= 0.5]
        ours_img.append(len(ob))
        for o in ob:
            ours[o["category"]].append(max(o["hbb"][2], o["hbb"][3]))
    q = lambda v: dict(n=len(v), median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75))) if v else None
    out = dict(categories={}, per_image=dict(dior=q(per_img), ours=q(ours_img)), dior_bbox_format=DIOR_BBOX)
    for dc, oc in DIOR2OURS.items():
        out["categories"][oc] = dict(dior=q(sizes.get(dc, [])), ours=q(ours.get(oc, [])))
        d, o = out["categories"][oc]["dior"], out["categories"][oc]["ours"]
        if d and o:
            out["categories"][oc]["ratio_median"] = o["median"] / d["median"]
            print(f"{oc:20s} DIOR median {d['median']:6.0f} px ({d['n']})   ours {o['median']:6.0f} px ({o['n']})   ratio {o['median']/d['median']:.2f}")
    print("objects per image", out["per_image"])
    E.save("shift_objects", out)


DIOR_BBOX = "xywh"


def _long_dior(b):
    if DIOR_BBOX == "xyxy":
        return max(b[2] - b[0], b[3] - b[1])
    return max(b[2], b[3])


def text():
    import zipfile
    z = zipfile.ZipFile(os.path.join(DIOR_RSVG, "Annotations.zip"))
    exprs = []
    for n in z.namelist():
        if n.endswith(".xml"):
            exprs += re.findall(r"<description>(.*?)</description>", z.read(n).decode("utf8", "ignore"))
    toks = [re.findall(r"[a-z]+", e.lower()) for e in exprs]
    lens = [len(t) for t in toks]
    vocab = collections.Counter(w for t in toks for w in t)
    top50 = {w for w, _ in vocab.most_common(50)}
    full = sum(all(w in top50 for w in t) for t in toks) / len(toks)
    out = dict(n=len(exprs), words=dict(mean=statistics.mean(lens), median=statistics.median(lens), q90=sorted(lens)[int(.9 * len(lens))],
                                         max=max(lens)), vocabulary=len(vocab), vocabulary_ge5=sum(v >= 5 for v in vocab.values()),
               share_only_top50=full, share_ge15_words=sum(l >= 15 for l in lens) / len(lens), examples=exprs[:8],
               top20=vocab.most_common(20))
    print(json.dumps(out, indent=1))
    E.save("shift_text", out)


def sources():
    """Does SAM 3 behave the same on the four sources? Per source: objects per tile, vehicle length, how many proposals
    fall in the uncertain 0.35-0.5 band (a proxy for review effort), median vehicle score."""
    from sampling_gates import RAW
    by = collections.defaultdict(lambda: dict(tiles=0, objs=[], veh_len=[], veh_score=[], band=0, conf=0, gsd=set()))
    for m in kept():
        p = os.path.join(RAW, m["id"] + ".json")
        if not os.path.exists(p):
            continue
        ob = json.load(open(p))["objects"]
        b = by[m["source"]]
        b["tiles"] += 1; b["gsd"].add(m.get("gsd_m"))
        b["objs"].append(sum(o["score"] >= 0.5 for o in ob))
        for o in ob:
            if o["score"] >= 0.5:
                b["conf"] += 1
            elif o["score"] >= 0.35:
                b["band"] += 1
            if o["category"] == "vehicle" and o["score"] >= 0.5:
                b["veh_len"].append(max(o["hbb"][2], o["hbb"][3])); b["veh_score"].append(o["score"])
    out = {}
    for s, b in sorted(by.items()):
        out[s] = dict(tiles=b["tiles"], gsd=sorted(x for x in b["gsd"] if x), objects_per_tile_median=float(np.median(b["objs"])),
                      vehicle_length_px_median=float(np.median(b["veh_len"])), vehicle_score_median=float(np.median(b["veh_score"])),
                      uncertain_share=b["band"] / (b["band"] + b["conf"]))
        print(s, out[s])
    E.save("shift_sources", out)


if __name__ == "__main__":
    for t in sys.argv[1:] or ["text", "objects", "embed", "domain"]:
        print("=====", t, flush=True)
        globals()[t]()
