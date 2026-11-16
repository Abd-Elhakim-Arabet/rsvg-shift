"""Shared loop for the baseline runners: read benchmark files, call a model per sentence, write predictions.

Each runner defines predict(image: PIL.Image, text: str) -> dict(boxes=[[x1,y1,x2,y2],...], scores=[...] or None,
obbs=[...] optional, raw=str optional) in pixels of the ORIGINAL image. Output is the prediction format of
benchmark/evaluate.py, one line per sentence, appended as it goes, so an interrupted run resumes where it stopped.

Resuming: sentences already answered are skipped; rows with an "error" are run again (the newest line wins in the
evaluators). Out-of-memory stops the run instead of being recorded as an answer.

Score convention: a model that returns a SET of boxes without confidences (it can also return none) gets score 1.0
per box, so "says none" = empty set and N-acc is defined; a model that always returns exactly one box gets
scores = None (N-acc is then n/a, as the spec says).
"""
import argparse, json, os, sys, time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TILES = os.path.join(ROOT, "data", "tiles")


def image_path(rec):
    return rec.get("path") or os.path.join(TILES, rec["file"])


def args(name):
    ap = argparse.ArgumentParser(description=f"Run {name} on RSVG-Shift benchmark files.")
    ap.add_argument("--gt", nargs="+", required=True, help="benchmark .jsonl files")
    ap.add_argument("--out", required=True, help="predictions .jsonl (appended; resumes)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="first N sentences only (smoke test)")
    return ap.parse_args()


def run(a, predict, model_name):
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                p = json.loads(l)
                if not p.get("error"):                    # crashed sentences (e.g. out of memory) are retried
                    done.add((p["image_id"], p["expr_id"]))
    jobs = []
    for g in a.gt:
        for l in open(g):
            if l.strip():
                r = json.loads(l)
                for e in r["expressions"]:
                    if (r["image_id"], e["expr_id"]) not in done:
                        jobs.append((r, e))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{model_name}: {len(jobs)} sentences to run ({len(done)} already done)", flush=True)
    t0, cur, img = time.time(), None, None
    with open(a.out, "a") as fo:
        for i, (r, e) in enumerate(jobs, 1):
            if image_path(r) != cur:
                cur = image_path(r); img = Image.open(cur).convert("RGB")
            t = time.time()
            try:
                p = predict(img, e["text"])
                err = None
            except Exception as ex:                       # a crash on one sentence = "no answer", logged
                if "out of memory" in str(ex).lower():    # not the model's answer: stop, rerun later resumes here
                    raise
                p, err = dict(boxes=[], scores=[]), repr(ex)[:300]
            out = dict(image_id=r["image_id"], expr_id=e["expr_id"], model=model_name,
                       boxes=[[round(float(v), 1) for v in b] for b in p["boxes"]], scores=p.get("scores"),
                       sec=round(time.time() - t, 2))
            if p.get("obbs"):
                out["obbs"] = [[[round(float(x), 1), round(float(y), 1)] for x, y in q] for q in p["obbs"]]
            if p.get("raw") is not None:
                out["raw"] = p["raw"][:400]
            if err:
                out["error"] = err
            fo.write(json.dumps(out) + "\n"); fo.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {(time.time() - t0) / i:.2f} s/sentence", flush=True)
