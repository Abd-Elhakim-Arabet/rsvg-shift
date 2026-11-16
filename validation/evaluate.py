"""Score the published SAM 3 predictions against an answer key and write the published results.

  --export : cached detections (data/validation/<ds>/sam3_<n>.pkl and sam3_<n>_whole.pkl, from run_sam3.py)
             -> validation/<ds>/predictions.json.gz (whole image + 2x crops), predictions_whole.json.gz (whole image only)
             and images.txt. Everything below is computed from the published predictions only, so anyone with the
             answer key can re-run it.
  score    : per category, for both tilings ("zoom" = whole image + 2x crops, "no zoom" = whole image only) and at every
             score threshold of the grid: greedy NMM merge, one-to-one matching at IoU >= 0.5
             (xView: upright boxes; FAIR1M: oriented boxes, with upright boxes as a reference).
             The tiling and the threshold are chosen per category, together:
               held-out (headline): images split in two halves (fixed seed); tiling + threshold picked on one half
                                    (best F1) and counted on the other, both ways; counts are summed over the two halves.
               in-sample          : best tiling + threshold picked and counted on all images (optimistic upper bound).
             Held-out F1 with each tiling fixed is reported too, so the gain from choosing is visible.
Output: validation/<ds>/results.json, results.md
Usage:  .venv/bin/python validation/evaluate.py --dataset fair1m --n 300 [--export]
"""
import argparse, gzip, json, os, pickle, random, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker: torch would otherwise start a full thread pool in each
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MODEL = dict(name="SAM 3", hf_id="facebook/sam3", revision="3c879f39826c281e95690f02c7821c4de09afae7",
             library="transformers 5.19.0 (Sam3Model, Sam3Processor), torch 2.11.0+cu128", gpu="NVIDIA RTX 5090",
             prompts="one text prompt per vocabulary entry (32, scripts/boxes.py PROMPTS)",
             tiling="chosen per category: whole image only (no zoom), or whole image + overlapping 2x crops "
                    "(zoom; crop side = half the short side, 25 % overlap)",
             boxes="tight upright box (HBB) and minAreaRect oriented box (OBB) of each predicted mask",
             merge="greedy NMM, intersection over smaller >= 0.5, per category", min_score_kept=C.SCORE_T)
META = dict(xview=dict(name="xView", split="validation", sampling="validation split shuffled with seed 0, first n images",
                       sensor="WorldView-3, 0.3 m", labels="upright boxes", metric="hbb",
                       source="https://huggingface.co/datasets (xView, parquet copy in dataset/xview_hf); original: https://xviewdataset.org"),
            fair1m=dict(name="FAIR1M", split="part 1 (train)", sampling="label files shuffled with seed 0; first n images with a scored "
                        "object and longest side <= 1500 px", sensor="Gaofen-2 / Google Earth, 0.3-0.8 m",
                        labels="oriented boxes (4 corners)", metric="obb", source="https://www.gaofen-challenge.com (FAIR1M-1.0)"))
FEW = 20          # fewer GT objects than this: shown, but too few to judge


MODES = {"zoom": ("", "whole image + overlapping 2x crops"), "no zoom": ("_whole", "whole image only")}


def export(ds, n):
    for mode, (suf, what) in MODES.items():
        _export(ds, n, suf, what)


def _export(ds, n, suf, what):
    raw = pickle.load(open(os.path.join(C.CACHE, ds, f"sam3_{n}{suf}.pkl"), "rb"))
    r1 = lambda v: round(float(v), 1)
    imgs = [dict(id=r["id"], size=list(r["size"]),
                 dets=[[k, round(float(s), 4)] + [r1(v) for v in b] + [r1(v) for p in o for v in p] for b, s, k, o in r["dets"]])
            for r in raw]
    out = os.path.join(C.PUBLISH, ds)
    os.makedirs(out, exist_ok=True)
    doc = dict(dataset=ds, n_images=len(imgs), model=MODEL, tiling=what,
               format="dets: [category, score, hbb x1, y1, x2, y2, obb x1, y1, x2, y2, x3, y3, x4, y4] in pixels, before merging",
               images=imgs)
    with gzip.open(os.path.join(out, f"predictions{suf}.json.gz"), "wt") as f:
        json.dump(doc, f, separators=(",", ":"))
    open(os.path.join(out, "images.txt"), "w").write("\n".join(str(r["id"]) for r in raw) + "\n")
    print(f"exported {len(imgs)} images, {sum(len(r['dets']) for r in imgs)} detections ({what}) -> {out}")


def load_preds(ds, suf=""):
    doc = json.load(gzip.open(os.path.join(C.PUBLISH, ds, f"predictions{suf}.json.gz"), "rt"))
    return [dict(id=r["id"], dets=[(d[2:6], d[1], d[0], [d[6:8], d[8:10], d[10:12], d[12:14]]) for d in r["dets"]]) for r in doc["images"]]


def load_gt(ds, ids):
    if ds == "xview":
        g = C.xview_load(ids, with_image=False)
        return {i: g[i][1] for i in ids}
    return C.fair_gt(ids)


def _init():
    import torch
    torch.set_num_threads(1)


def _counts(job):
    """One image -> {(category, threshold, metric): (tp, n_pred, n_gt, {subtype: [found, n]})}."""
    dets, gt, cats, metrics = job
    out = {}
    for c in cats:
        for t in C.GRID:
            for m in metrics:
                d, g, pt, hit = C.match_image(dets, gt, c, t, obb=(m == "obb"))
                sub = {}
                for o, h in zip(g, hit):
                    s = sub.setdefault(o[0], [0, 0]); s[0] += h; s[1] += 1
                out[(c, t, m)] = (sum(pt), len(d), len(g), sub)
    return out


def total(per_img, idx, c, t, m):
    tp = np_ = ng = 0
    sub = {}
    for i in idx:
        a, b, g, s = per_img[i][(c, t, m)]
        tp += a; np_ += b; ng += g
        for k, (f, n) in s.items():
            x = sub.setdefault(k, [0, 0]); x[0] += f; x[1] += n
    p, r, f1 = C.prf(tp, np_, ng)
    return dict(p=p, r=r, f1=f1, tp=tp, n_pred=np_, n_gt=ng, sub=sub)


def best_t(per_img, idx, c, m):
    return max(C.GRID, key=lambda t: (total(per_img, idx, c, t, m)["f1"], -t))


def best_mt(per, idx, c, m):
    """-> (tiling, threshold) with the best F1 on images idx; ties keep "zoom" (the original setting)."""
    return max(((md, best_t(per[md], idx, c, m)) for md in per),
               key=lambda x: total(per[x[0]], idx, c, x[1], m)["f1"])


def held_out(per, folds, c, m, modes):
    h, picks = dict(tp=0, n_pred=0, n_gt=0), []
    for k in (0, 1):
        md, t = best_mt({x: per[x] for x in modes}, folds[1 - k], c, m)
        picks.append(dict(tiling=md, thr=t))
        x = total(per[md], folds[k], c, t, m)
        for q in h:
            h[q] += x[q]
    h["p"], h["r"], h["f1"] = C.prf(h["tp"], h["n_pred"], h["n_gt"])
    return h, picks


def score(ds, workers):
    preds = {md: load_preds(ds, suf) for md, (suf, _) in MODES.items()}
    ids = [r["id"] for r in preds["zoom"]]
    assert [r["id"] for r in preds["no zoom"]] == ids, "the two prediction files must cover the same images"
    gt = load_gt(ds, ids)
    counts = {}
    for i in ids:
        for o in gt[i]:
            counts[o[1]] = counts.get(o[1], 0) + 1
    cats = sorted(counts, key=lambda c: -counts[c])
    main = META[ds]["metric"]
    metrics = ["obb", "hbb"] if main == "obb" else ["hbb"]
    t0 = time.time()
    per = {}
    with Pool(workers, initializer=_init) as pool:
        for md in MODES:
            per[md] = pool.map(_counts, [(r["dets"], gt[r["id"]], cats, metrics) for r in preds[md]], chunksize=4)
    print(f"matched {len(ids)} images x {len(MODES)} tilings in {time.time() - t0:.0f}s", flush=True)
    order = list(range(len(ids)))
    random.Random(0).shuffle(order)
    folds = [sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])]
    allidx = list(range(len(ids)))
    res = {}
    for c in cats:
        held, picks = held_out(per, folds, c, main, list(MODES))
        fixed = {md: {k: v for k, v in held_out(per, folds, c, main, [md])[0].items()} for md in MODES}
        md_in, t_in = best_mt(per, allidx, c, main)
        P = per[md_in]
        ins = total(P, allidx, c, t_in, main)
        curve = [dict(t=t, **{k: v for k, v in total(P, allidx, c, t, main).items() if k != "sub"}) for t in C.GRID]
        p90 = max([q["r"] for q in curve if q["p"] >= 0.9], default=None)
        row = dict(n_gt=counts[c], few=counts[c] < FEW, tiling=md_in, held_out=dict(**held, thresholds=[x["thr"] for x in picks],
                   tilings=[x["tiling"] for x in picks]), held_out_fixed_tiling=fixed,
                   in_sample={k: v for k, v in ins.items() if k != "sub"}, thr=t_in, r_at_p90=p90,
                   passes=held["p"] >= C.PASS_P and held["r"] >= C.PASS_R, subtypes=ins["sub"], curve=curve)
        if main == "obb":
            row["hbb_reference"] = {k: v for k, v in total(P, allidx, c, t_in, "hbb").items() if k != "sub"}
        res[c] = row
    tot = {}
    for key in ("held_out", "in_sample"):
        s = {q: sum(res[c][key][q] for c in cats) for q in ("tp", "n_pred", "n_gt")}
        s["p"], s["r"], s["f1"] = C.prf(s["tp"], s["n_pred"], s["n_gt"])
        tot[key] = s
    for md in MODES:
        s = {q: sum(res[c]["held_out_fixed_tiling"][md][q] for c in cats) for q in ("tp", "n_pred", "n_gt")}
        s["p"], s["r"], s["f1"] = C.prf(s["tp"], s["n_pred"], s["n_gt"])
        tot[f"held_out, always {md}"] = s
    doc = dict(dataset=META[ds], n_images=len(ids), iou=C.IOU, metric=main, grid=C.GRID, pass_marks=dict(p=C.PASS_P, r=C.PASS_R),
               model=MODEL, tilings={md: w for md, (_, w) in MODES.items()}, folds=dict(seed=0, sizes=[len(f) for f in folds]),
               overall=tot, categories=res, created=time.strftime("%F %T"))
    out = os.path.join(C.PUBLISH, ds)
    json.dump(doc, open(os.path.join(out, "results.json"), "w"), indent=1)
    open(os.path.join(out, "results.md"), "w").write(markdown(doc))
    print(markdown(doc))


def markdown(d):
    obb = d["metric"] == "obb"
    f = lambda x: f"{x['p']:.2f} / {x['r']:.2f} / **{x['f1']:.2f}**"
    g = lambda x: f"{x['p']:.2f} / {x['r']:.2f} / {x['f1']:.2f}"
    L = [f"# SAM 3 on {d['dataset']['name']}: {d['n_images']} images, {'oriented' if obb else 'upright'} boxes, IoU ≥ {d['iou']}", "",
         f"Sampling: {d['dataset']['sampling']}. Labels: {d['dataset']['labels']}.",
         "Tiling per category: *zoom* = whole image + 2x crops, *no zoom* = whole image only. "
         "Tiling and threshold are chosen together per category.",
         "Held-out = tiling + threshold picked on one half of the images, counted on the other (both ways). "
         "In-sample = best tiling + threshold on all images (optimistic).",
         f"Categories with fewer than {FEW} objects are marked *few*: too few to judge.", "",
         "| category | GT | tiling (halves) | threshold (halves) | held-out P / R / F1 | held-out F1, always zoom / always no zoom "
         "| in-sample P / R / F1 @ tiling, thr | R at P ≥ 0.9 |" + (" upright-box F1 (ref.) |" if obb else "") + " passes P ≥ 0.90 and R ≥ 0.85 |",
         "|---|---|---|---|---|---|---|---|" + ("---|" if obb else "") + "---|"]
    for c, x in d["categories"].items():
        h, fx = x["held_out"], x["held_out_fixed_tiling"]
        p90 = "never" if x["r_at_p90"] is None else f"{x['r_at_p90']:.2f}"
        L.append(f"| {c}{' *few*' if x['few'] else ''} | {x['n_gt']} | {h['tilings'][0]} / {h['tilings'][1]} | "
                 f"{h['thresholds'][0]} / {h['thresholds'][1]} | {f(h)} | {fx['zoom']['f1']:.2f} / {fx['no zoom']['f1']:.2f} | "
                 f"{g(x['in_sample'])} @ {x['tiling']}, {x['thr']} | {p90} |"
                 + (f" {x['hbb_reference']['f1']:.2f} |" if obb else "") + f" {'yes' if x['passes'] else 'no'} |")
    o = d["overall"]
    L += ["", "All scored categories together (micro):", "",
          f"- held-out, tiling chosen per category: {f(o['held_out'])}",
          f"- held-out, always zoom: {g(o['held_out, always zoom'])}",
          f"- held-out, always no zoom: {g(o['held_out, always no zoom'])}",
          f"- in-sample: {g(o['in_sample'])}", "",
          "## Recall per answer-key class (in-sample tiling and threshold)", "", "| class | our category | found / GT | recall |", "|---|---|---|---|"]
    for c, x in d["categories"].items():
        for k, (fd, n) in sorted(x["subtypes"].items(), key=lambda kv: -kv[1][1]):
            L.append(f"| {k} | {c} | {fd} / {n} | {fd / n:.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["xview", "fair1m"], required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.export:
        export(a.dataset, a.n)
    score(a.dataset, a.workers)
