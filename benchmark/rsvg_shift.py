"""Evaluate a visual grounding model on RSVG-Shift in a few lines.

    import sys; sys.path.insert(0, "benchmark")          # from the root of this repository
    import rsvg_shift

    def predict(image, text):                            # image: PIL.Image (RGB), text: str
        return [x1, y1, x2, y2]                          # or a list of boxes, or None for "nothing matches"

    results = rsvg_shift.evaluate(predict, out="my_model")

`evaluate` downloads the benchmark from the Hugging Face hub on first use (cached afterwards), runs `predict` on every
expression, writes the predictions to my_model.jsonl (an interrupted run resumes where it stopped), scores them with
the metrics of the paper (benchmark/evaluate.py) and writes my_model.results.json. It returns the results as a dict.

What `predict` may return (pixels of the original image, upright boxes in corner format x1, y1, x2, y2):
  - one box                       [x1, y1, x2, y2]
  - several boxes                 [[x1, y1, x2, y2], ...]            (first = best)
  - nothing matches               None or []
  - with scores / oriented boxes  {"boxes": [...], "scores": [...], "obbs": [[[x, y] x 4], ...], "masks": [RLE, ...]}
Scores matter only for block G and the "nothing matches" metrics: boxes scoring below `thr` (default 0.5) are dropped
there. A model that returns no scores always answers its boxes, so N-acc is not reported for it.

Block A (300 DIOR-RSVG test expressions) is not redistributed. Pass `dior_root=` (a DIOR-RSVG folder with
JPEGImages/ and Annotations/ or Annotations.zip, https://github.com/ZhanYang-nwpu/RSVG-pytorch) to include it; without
it blocks B, C and G are evaluated and the source gap A - B is not reported.

Command line, for predictions written by your own code (one JSON line per expression, see evaluate.py):
    python benchmark/rsvg_shift.py download [--dior PATH]          # fetch the data, print where it is
    python benchmark/rsvg_shift.py score my_model.jsonl [--dior PATH] [--blocks BC] [--out results.json]
"""
import argparse, json, os, sys, zipfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as _ev  # noqa: E402  (benchmark/evaluate.py: the metrics)

REPO = "HakimAr42/rsvg-shift"
GT_FILE = "benchmark/rsvg_shift_v1.0.jsonl"
BLOCK_A_FILE = "benchmark/block_a_refs.jsonl"


# ---------------- data ----------------
def download(cache_dir=None, revision=None):
    """Download the benchmark files and the 409 images they use (about 0.4 GB) from the hub; return the local folder."""
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                             allow_patterns=["benchmark/*"])
    files = sorted({json.loads(l)["file"] for l in open(os.path.join(root, GT_FILE)) if l.strip()})
    return snapshot_download(REPO, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                             allow_patterns=["benchmark/*"] + files)


def _dior_annotation(dior_root, stem):
    d = os.path.join(dior_root, "Annotations")
    if os.path.isdir(d):
        return ET.parse(os.path.join(d, stem + ".xml")).getroot()
    with zipfile.ZipFile(os.path.join(dior_root, "Annotations.zip")) as z:
        name = next(n for n in z.namelist() if n.endswith("/" + stem + ".xml") or n == stem + ".xml")
        return ET.fromstring(z.read(name))


def block_a(root, dior_root):
    """Block A records: the references on the hub + the original sentences and images of a local DIOR-RSVG copy."""
    out = []
    for line in open(os.path.join(root, BLOCK_A_FILE)):
        if not line.strip():
            continue
        r = json.loads(line)
        xml = _dior_annotation(dior_root, os.path.splitext(r["dior_file"])[0])
        found = {}
        for ob in xml.findall("object"):
            b = [float(ob.findtext(f"bndbox/{t}")) for t in ("xmin", "ymin", "xmax", "ymax")]
            found[tuple(round(v, 1) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1]))] = (ob.findtext("description") or "").strip()
        objs = {o["obj_id"]: o for o in r["objects"]}
        for e in r["expressions"]:
            key = tuple(round(v, 1) for v in objs[e["targets"][0]]["hbb"])
            if key not in found:
                raise ValueError(f"{r['dior_file']}: target box {key} not in the DIOR-RSVG annotation; is {dior_root} DIOR-RSVG?")
            e["text"] = found[key]
        r.update(source="dior", file=os.path.join(dior_root, "JPEGImages", r.pop("dior_file")), partial_objects=True)
        out.append(r)
    return out


def load(dior_root=None, root=None):
    """Ground-truth records (one per image). Downloads the data if `root` is not given; adds block A if `dior_root`."""
    root = root or download()
    recs = [json.loads(l) for l in open(os.path.join(root, GT_FILE)) if l.strip()]
    for r in recs:
        r["file"] = os.path.join(root, r["file"])
    if dior_root:
        recs = block_a(root, dior_root) + recs
    return recs


def expressions(recs, blocks=None):
    """Iterate (record, expression) pairs, optionally only some blocks, e.g. blocks="BC"."""
    for r in recs:
        for e in r["expressions"]:
            if blocks is None or e["block"] in blocks:
                yield r, e


# ---------------- predictions ----------------
def _is_box(x):
    return isinstance(x, (list, tuple)) and len(x) == 4 and all(isinstance(v, (int, float)) for v in x)


def normalise(ans):
    """Turn whatever `predict` returned into a prediction line (boxes, scores, obbs, masks)."""
    if ans is None:
        return {"boxes": []}
    if hasattr(ans, "tolist"):                       # numpy array / torch tensor
        ans = ans.tolist()
    if isinstance(ans, dict):
        p = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ans.items() if k in ("boxes", "scores", "obbs", "masks")}
        p.setdefault("boxes", [])
        if _is_box(p["boxes"]):
            p["boxes"] = [p["boxes"]]
        return p
    if _is_box(ans):
        return {"boxes": [[float(v) for v in ans]]}
    if isinstance(ans, (list, tuple)) and all(_is_box(b) for b in ans):
        return {"boxes": [[float(v) for v in b] for b in ans]}
    raise TypeError(f"predict() returned {ans!r}; expected [x1, y1, x2, y2], a list of boxes, None or a dict")


def predict_all(predict, recs, pred_path, blocks=None, limit=None, progress=True):
    """Run `predict(image, text)` on every expression and append to pred_path (resumes an interrupted run)."""
    from PIL import Image
    done = set()
    if os.path.exists(pred_path):
        for l in open(pred_path):
            if l.strip():
                p = json.loads(l); done.add((p["image_id"], p["expr_id"]))
    todo = [(r, e) for r, e in expressions(recs, blocks) if (r["image_id"], e["expr_id"]) not in done]
    if limit is not None:
        todo = todo[:max(0, limit - len(done))]
    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(todo), desc="RSVG-Shift", unit="expr")
        except ImportError:
            pass
    img_id, img = None, None
    with open(pred_path, "a") as f:
        for r, e in todo:
            if r["image_id"] != img_id:
                img_id, img = r["image_id"], Image.open(r["file"]).convert("RGB")
            p = normalise(predict(img, e["text"]))
            f.write(json.dumps(dict(image_id=r["image_id"], expr_id=e["expr_id"], **p)) + "\n"); f.flush()
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    return pred_path


# ---------------- scoring ----------------
def score(pred_path, recs, thr=0.5, blocks=None, out=None, verbose=True):
    """Score a prediction file against the records; return the results dict (and write it to `out`)."""
    keep = [dict(r, expressions=[e for e in r["expressions"] if blocks is None or e["block"] in blocks]) for r in recs]
    keep = [r for r in keep if r["expressions"]]
    preds = {}
    for l in open(pred_path):
        if l.strip():
            p = json.loads(l); preds[(p["image_id"], p["expr_id"])] = p
    rows, missing = [], 0
    for r in keep:
        for e in r["expressions"]:
            p = preds.get((r["image_id"], e["expr_id"]))
            if p is None:
                missing += 1; p = {"boxes": [], "scores": []}        # a missing answer counts as "nothing matches"
            rows.append(_ev.score_expression(r, e, p, thr))
    res = dict(pred=pred_path, expressions=len(rows), missing_predictions=missing, threshold=thr, **_ev.report(rows))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1, default=float)
    if verbose:
        summary(res)
    return res


def summary(res):
    pct = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    o, by = res["overall"], res["by"]
    print(f"\n{res['expressions']} expressions, {res['missing_predictions']} without prediction")
    ci = o.get("pr50_ci")
    print(f"Pr@0.5 overall {pct(o.get('pr50'))}" + (f"  [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else ""))
    print("block   Pr@0.5   95% CI         mIoU   N-acc  multi F1")
    for b, a in by.get("block", {}).items():
        c = a.get("pr50_ci")
        print(f"  {b}     {pct(a.get('pr50'))}   " + (f"[{100 * c[0]:4.1f}, {100 * c[1]:4.1f}]" if c else " " * 12)
              + f"   {pct(a.get('miou'))}  {pct(a.get('n_acc'))}  {pct(a.get('multi_f1'))}")
    for k, v in res.get("by", {}).get("complexity", {}).items():
        print(f"  {k:<8} Pr@0.5 {pct(v.get('pr50'))}")
    for k, v in res.get("gaps", {}).items():
        print(f"  gap {k}: {100 * v['pr50_gap']:+.1f} points  CI [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]")


# ---------------- one call ----------------
def evaluate(predict, out="predictions", dior_root=None, blocks=None, thr=0.5, limit=None, root=None):
    """Run `predict(image, text)` on RSVG-Shift and score it. Writes <out>.jsonl and <out>.results.json."""
    recs = load(dior_root=dior_root, root=root)
    pred_path = out if out.endswith(".jsonl") else out + ".jsonl"
    predict_all(predict, recs, pred_path, blocks=blocks, limit=limit)
    if limit is not None:                            # a trial run: score only what was predicted
        got = {(json.loads(l)["image_id"], json.loads(l)["expr_id"]) for l in open(pred_path) if l.strip()}
        recs = [dict(r, expressions=[e for e in r["expressions"] if (r["image_id"], e["expr_id"]) in got]) for r in recs]
    return score(pred_path, recs, thr=thr, blocks=blocks, out=pred_path[:-len(".jsonl")] + ".results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch the benchmark and print where it is")
    d.add_argument("--dior", help="DIOR-RSVG folder, to check that block A can be built")
    s = sub.add_parser("score", help="score a prediction file")
    s.add_argument("pred"); s.add_argument("--dior", help="DIOR-RSVG folder (adds block A)")
    s.add_argument("--blocks", help="only these blocks, e.g. BC"); s.add_argument("--thr", type=float, default=0.5)
    s.add_argument("--out", help="results JSON (default <pred>.results.json)")
    s.add_argument("--data", help="local copy of the hub dataset (default: download / use the cache)")
    a = ap.parse_args()
    if a.cmd == "download":
        root = download()
        recs = load(dior_root=a.dior, root=root)
        n = sum(len(r["expressions"]) for r in recs)
        print(f"RSVG-Shift in {root}: {len(recs)} images, {n} expressions" + (" (block A included)" if a.dior else ""))
    else:
        recs = load(dior_root=a.dior, root=a.data)
        score(a.pred, recs, thr=a.thr, blocks=a.blocks, out=a.out or a.pred.rsplit(".", 1)[0] + ".results.json")


if __name__ == "__main__":
    main()
