#!/usr/bin/env python
"""A second multi-target sentence (m2) on tiles of the benchmark, to reach the 300 multi-target target of block G.

  prepare --n 100   pick tiles with a category of 2-6 objects other than m1's; write tasks/<tile>/multi2.json + images
                    and the list data/claude_writer/queue/multi2_all.txt
  ingest            add each answer as expression m2 to out/<tile>.json (then run the two checkers as usual)

Usage (.venv-sam3): scripts/extra_multi.py prepare --n 100 | ingest
"""
import argparse, collections, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import claude_writer as W  # noqa: E402
import sentences as S  # noqa: E402
import boxes as B  # noqa: E402

BENCH = os.path.join(S.ROOT, "data", "benchmark", "rsvg_shift_v1.0.jsonl")
QUEUE = os.path.join(W.D, "queue")


def prepare(a):
    rng = random.Random(a.seed)
    tiles = [json.loads(l)["image_id"] for l in open(BENCH)]
    cands = []
    for tid in tiles:
        rec = W.jl(os.path.join(W.OUT, tid + ".json"))
        if not rec or any(e["expr_id"] == "m2" for e in rec["expressions"]):
            continue
        used = {e["category"] for e in rec["expressions"] if e["n_type"] == "multi"}
        T = S.load_tile(tid)
        cnt = collections.Counter(o["category"] for o in T["objects"])
        cats = sorted(c for c, n in cnt.items() if 2 <= n <= 6 and c not in used)
        if cats:
            cands.append((tid, rng.choice(cats), T))
    rng.shuffle(cands)
    paths = []
    for tid, c, T in cands[:a.n]:
        objs = T["objects"]
        tg = sorted(o["obj_id"] for o in objs if o["category"] == c)
        m = dict(category=c, targets=tg, n_cat=len(tg))
        d = os.path.join(W.TASKS, tid)
        os.makedirs(d, exist_ok=True)
        im = S.Image.open(os.path.join(S.TILES, T["file"])).convert("RGB")
        S.marked(im, objs, set(tg), set()).save(os.path.join(d, "m2_scene.png"))
        S.zoom(im, objs, set(tg), factor=2.0)[0].save(os.path.join(d, "m2_zoom.png"))
        W.jw(os.path.join(d, "multi2.json"), dict(tile=tid, part="multi2", answers="answers_multi2.json", multi=m,
                                                  jobs=[dict(job="m2", images=["m2_scene.png", "m2_zoom.png"], prompt=W.p_multi(m))]))
        paths.append(f"{tid}/multi2.json")
    os.makedirs(QUEUE, exist_ok=True)
    open(os.path.join(QUEUE, "multi2_all.txt"), "w").write("\n".join(paths) + "\n")
    print(f"{len(cands)} candidate tiles, {len(paths)} tasks written")


def ingest(a):
    n = 0
    for tid in sorted(os.listdir(W.TASKS)):
        d = os.path.join(W.TASKS, tid)
        t, ans = W.jl(os.path.join(d, "multi2.json")), W.jl(os.path.join(d, "answers_multi2.json"))
        if not t or not ans:
            continue
        p = os.path.join(W.OUT, tid + ".json")
        rec = W.jl(p)
        if any(e["expr_id"] == "m2" for e in rec["expressions"]):
            continue
        m = t["multi"]
        e = dict(expr_id="m2", kind="multi", targets=m["targets"], n_type="multi", complexity="complex", category=m["category"],
                 cat_level=B.VOCAB[m["category"]][0], block="G", n_same_class=m["n_cat"], text=W.text_of(ans.get("m2")) or "",
                 pos_allowed=False, writer=W.WRITER, extra=True)
        e["problems"] = W.rules(e) if e["text"] else ["missing"]
        rec["expressions"].append(e)
        rec["n_expected"] = rec.get("n_expected", 0) + 1
        W.jw(p, rec)
        n += 1
    print(f"{n} m2 sentences ingested")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--n", type=int, default=100); p.add_argument("--seed", type=int, default=7)
    sp.add_parser("ingest")
    a = ap.parse_args()
    {"prepare": prepare, "ingest": ingest}[a.cmd](a)


if __name__ == "__main__":
    main()
