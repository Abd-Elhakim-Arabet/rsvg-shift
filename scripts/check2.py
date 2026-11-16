"""Second, independent checker for the sentences (decision of 2026-10-26: no full manual check of ~2,400 sentences).

Why. Qwen writes every sentence and Qwen checks it; a model checking its own work shares its own blind spots. Here a
model from another family (Gemma 4, Google: different vision encoder, different language model, different training
data) re-reads every sentence that passed Qwen's check, WITHOUT knowing the answer, and must find the same target:
  - single / zero-target (hard): the clean tile + the same numbered candidates as Qwen's check (objects of the target's
    category, at most 30 nearest); exactly one number, or none. Correct = the target, or none for a zero-target sentence;
  - multi-target: several numbers; correct = exactly the targets;
  - zero-target (easy, an absent category): "is there an object that fits?"; correct = no.
A sentence counts as auto-verified only when BOTH checkers are correct; the others are dropped from the benchmark
(there are ~3x more sentences than needed). The reviewer then audits a random sample (benchmark/audit.py) to estimate
the error rate of the auto-verified sentences.

Results go to data/expressions_check2/<tile>.json, {expr_id: {text, ok, picked, why, model, at}}, never into the
writer's files (the writer may be running). A result is redone when the sentence text or targets change.
Order: the sentences that can enter the benchmark first (planned objects, multi, zero), then all others.

Usage (.venv-sam3):
  scripts/check2.py run --gpu 1 [--watch]      check everything not yet checked (keep watching for new sentences)
  scripts/check2.py stats                      agreement between the two checkers
"""
import argparse, glob, hashlib, json, math, os, sys, time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sentences as S  # noqa: E402  (shares the candidate drawing and the prompts with the first check)

CHECKER = "google/gemma-4-12b-it"
OUT = os.path.join(S.ROOT, "data", "expressions_check2")
MAX_CAND = 30


def key(e):
    return hashlib.sha1(json.dumps([e["text"], sorted(e.get("targets") or [])]).encode()).hexdigest()[:12]


class Checker:
    def __init__(self, gpu):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.P = AutoProcessor.from_pretrained(CHECKER)
        self.M = AutoModelForImageTextToText.from_pretrained(CHECKER, dtype=torch.bfloat16, device_map={"": f"cuda:{gpu}"}).eval()
        self.calls = 0

    def ask(self, images, text, max_new_tokens=200):
        self.calls += 1
        msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]}]
        inp = self.P.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         return_tensors="pt", enable_thinking=False).to(self.M.device)
        with self.torch.no_grad():
            out = self.M.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.P.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def json(self, images, text, want):
        r = None
        for _ in range(2):
            r = S.parse_json(self.ask(images, text))
            if want in ("id", "ids") and isinstance(r, (list, int)):
                return {want: r}
            if isinstance(r, dict) and want in r:
                return r
        return r if isinstance(r, dict) else {}


def candidates(objs, e):
    same = [o for o in objs if o["category"] == e.get("category")]
    ref = e["targets"] or e.get("edited_from_targets") or []
    by = {o["obj_id"]: o for o in objs}
    if ref and len(same) > MAX_CAND and all(i in by for i in ref):
        c0 = np.mean([S.centre(by[i]) for i in ref], 0)
        same = sorted(same, key=lambda o: math.dist(S.centre(o), c0))[:MAX_CAND]
    return same


def check(C, im, objs, e):
    if e["kind"] == "zero_easy":
        r = C.json([im], S.p_exists(e["text"]), "exists")
        return dict(ok=r.get("exists") is False, picked=[] if r.get("exists") is False else None, exists=r.get("exists"), why=r.get("why"))
    same = candidates(objs, e)
    if not same:
        return dict(ok=e["n_type"] == "zero", picked=[], why="no candidates")
    m, num = S.numbered(im, objs, {o["obj_id"] for o in same})
    several = e["n_type"] == "multi"
    r = C.json([im, m], S.p_check(e["text"], len(num), several), "ids" if several else "id")
    if several:
        ids = r.get("ids") if isinstance(r.get("ids"), list) else None
    else:
        v = r.get("id")
        if isinstance(v, list):
            v = v[0] if len(v) == 1 else None
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v)
        ids = [v] if isinstance(v, int) else ([] if "id" in r and v is None else None)
    picked = sorted(num[k] for k in ids if isinstance(k, int) and k in num) if ids is not None else None
    return dict(ok=picked is not None and set(picked) == set(e["targets"]), picked=picked, why=r.get("why"), n_candidates=len(num))


def eligible(e):
    """only sentences that passed the writer's own rules and check can enter the benchmark"""
    return bool(e.get("check", {}).get("ok")) and not e.get("problems")


def todo():
    """(priority, tile, expr) for every eligible sentence without an up-to-date second check"""
    sel = S.selection()
    jobs = []
    for f in glob.glob(os.path.join(S.OUT, "*.json")):
        rec = json.load(open(f))
        if "complete" not in rec:
            continue
        tid = rec["image_id"]
        done = json.load(open(os.path.join(OUT, tid + ".json"))) if os.path.exists(os.path.join(OUT, tid + ".json")) else {}
        plan = sel.get(tid, {})
        for e in rec["expressions"]:
            if not eligible(e) or done.get(e["expr_id"], {}).get("key") == key(e):
                continue
            first = e["n_type"] != "single" or e.get("category") in plan
            jobs.append((0 if first else 1, rec["complete"], tid, e["expr_id"]))
    return sorted(jobs, key=lambda j: (j[0], j[1]), reverse=False)


def run(a):
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(S.ROOT, "data", "logs", "check2.log"), "a")
    say = lambda s: (print(s, flush=True), log.write(time.strftime("%F %T ") + s + "\n"), log.flush())
    C = Checker(a.gpu)
    say(f"checker {CHECKER} loaded on cuda:{a.gpu}")
    while True:
        jobs = todo()
        by_tile = {}
        for p, _, tid, xid in jobs:
            by_tile.setdefault((p, tid), []).append(xid)
        n = 0
        for (p, tid), xids in sorted(by_tile.items()):
            rec = json.load(open(os.path.join(S.OUT, tid + ".json")))
            rv = S.load_tile(tid)
            if rv["review"]["status"] != "done":
                continue
            im = Image.open(os.path.join(S.TILES, rv["file"])).convert("RGB")
            ex = {e["expr_id"]: e for e in rec["expressions"]}
            path = os.path.join(OUT, tid + ".json")
            res = json.load(open(path)) if os.path.exists(path) else {}
            t0, good = time.time(), 0
            for xid in xids:
                e = ex.get(xid)
                if not e or any(t not in {o["obj_id"] for o in rv["objects"]} for t in e.get("targets") or []):
                    continue
                r = check(C, im, rv["objects"], e)
                res[xid] = dict(key=key(e), text=e["text"], model=CHECKER, at=time.strftime("%F %T"), **r)
                good += r["ok"]; n += 1
            json.dump(res, open(path + ".tmp", "w"), indent=1); os.replace(path + ".tmp", path)
            say(f"{tid} [{'benchmark first' if p == 0 else 'rest'}]: {good}/{len(xids)} confirmed, {time.time() - t0:.0f}s")
        if not a.watch:
            break
        if not n:
            time.sleep(a.every)
    say("done")


def stats():
    tot = dict(both=0, only_writer=0, n=0)
    by = {}
    for f in glob.glob(os.path.join(OUT, "*.json")):
        tid = os.path.basename(f)[:-5]
        rec = json.load(open(os.path.join(S.OUT, tid + ".json")))
        ex = {e["expr_id"]: e for e in rec["expressions"]}
        for xid, r in json.load(open(f)).items():
            e = ex.get(xid)
            if not e or r.get("key") != key(e):
                continue
            k = e["kind"]
            b = by.setdefault(k, [0, 0])
            b[0] += r["ok"]; b[1] += 1
            tot["n"] += 1; tot["both" if r["ok"] else "only_writer"] += 1
    print(json.dumps(dict(total=tot, confirmed_share=round(tot["both"] / max(tot["n"], 1), 3),
                          by_kind={k: dict(confirmed=v[0], checked=v[1], share=round(v[0] / v[1], 3)) for k, v in by.items()}), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--gpu", type=int, default=1); r.add_argument("--watch", action="store_true")
    r.add_argument("--every", type=int, default=60)
    sp.add_parser("stats")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else stats()


if __name__ == "__main__":
    main()
