"""Writer test (2026-10-26): Claude Sonnet vs Qwen as the sentence writer, on the same 20 benchmark tiles.

Sonnet writes, for the SAME targets Qwen had, with the SAME instructions (prompts of scripts/sentences.py, plus the stricter rules
of STRICT below, v2 of 2026-10-26), one try, no
repairs (Qwen had up to 2 repairs, so the comparison favours Qwen):
  - simple + complex sentence for each planned object (same complex type as Qwen's);
  - the multi-target sentence for Qwen's group; the zero-target sentence of the same kind (hard: one detail of Sonnet's own
    complex sentence changed; easy: an absent category).
Each Sonnet sentence then goes through the writer's rules, Gemma's blind check and Qwen's blind check (the same checks
the Qwen sentences went through). The Sonnet helpers run inside Claude Code (Agent tool, model sonnet); they only see the
task folder (images + instructions), never Qwen's sentences.

  prepare   pick the tiles, write data/writer_test/tasks/<tile>/ (task.json + images)
  ingest    answers_<writer>.json of each task -> data/writer_test/<writer>/<tile>.json (expression format) + rules
  check     --model gemma|qwen --gpu N: blind check of the Sonnet sentences, and Gemma of the Qwen ones not yet checked
  compare   data/writer_test/compare.json (shown at /compare in the review tool) + summary
"""
import argparse, collections, glob, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sentences as S  # noqa: E402
import boxes as B  # noqa: E402

WT = os.path.join(S.ROOT, "data", "writer_test")
TASKS = os.path.join(WT, "tasks")
WRITERS = ("sonnet",)      # Claude Sonnet, run as Claude Code subagents (strict prompt, v2); answers_sonnet.json in each task folder
C2 = os.path.join(S.ROOT, "data", "expressions_check2")
N_TILES, SEED = 20, 7
WRITER_ID = {w: f"claude-{w} (Claude Code subagent)" for w in WRITERS}
wdir = lambda w: os.path.join(WT, w)
# v2: stricter writing rules given to the Sonnet helpers on top of each job's prompt (v1 = job prompt only, results kept in
# data/writer_test/sonnet_v1 and compare_sonnet_v1.json: 68/120 rules + Gemma; main losses: simple sentences of 11-12 words,
# zero-target hard sentences that still fit another object).
STRICT = """Hard rules (a sentence that breaks one is thrown away):
- Word limits are exact: count every word including "the", "of", "a": simple 5-10, complex 15-30, multi 6-30, zero-target 6-25 (hard
  zero-target: 15-30). Count before you write; if over, shorten.
- Start with "the". Use the required object word exactly as given.
- Never use: outline(d), highlighted, marked, box, frame, cyan, red outline, image, picture, photo, tile, scene, crop.
- The reader sees only the clean scene. Before you answer, check EVERY cyan object of the same kind in image 1: if your phrase could
  also fit one of them, add a detail that rules it out (a named landmark next to the target, its size compared with the others, its
  place in a row). Use only details clearly visible at this resolution; do not guess.
- Multi-target: the phrase must fit all red objects and none of the cyan ones; give the count when it helps.
- Hard zero-target: change ONE clearly visible detail so the phrase fits NO object of that kind in the scene, red or cyan (check each
  one); for example a colour that none of them has, or a landmark that is next to none of them. Keep everything else identical.
- Easy zero-target: use only one of the listed absent categories."""


def jl(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d


def bench(rec):
    """the sentences of a tile that can enter the benchmark: planned single-target, multi, zero"""
    return [e for e in rec["expressions"] if e["n_type"] != "single" or e.get("planned")]


# ---------------------------------------------------------------- prepare
def prepare(a):
    sel = S.selection()
    cand = []
    for f in sorted(glob.glob(os.path.join(S.OUT, "*.json"))):
        r = json.load(open(f))
        if "complete" in r and r["image_id"] in sel and sum(bool(e.get("planned")) for e in r["expressions"]) >= 2:
            cand.append(r)
    by = collections.defaultdict(list)
    for r in cand:
        by[r["source"]].append(r)
    rng, pick = random.Random(SEED), []
    srcs = sorted(by)
    for v in by.values():
        rng.shuffle(v)
    while len(pick) < a.n and any(by.values()):          # round-robin over sources
        for s in srcs:
            if by[s] and len(pick) < a.n:
                pick.append(by[s].pop())
    os.makedirs(TASKS, exist_ok=True)
    for r in pick:
        tid = r["image_id"]
        T = S.load_tile(tid)
        objs, im = T["objects"], S.Image.open(os.path.join(S.TILES, T["file"])).convert("RGB")
        by_id = {o["obj_id"]: o for o in objs}
        d = os.path.join(TASKS, tid)
        os.makedirs(d, exist_ok=True)
        jobs = []
        im.save(os.path.join(d, "tile.png"))
        E = bench(r)
        done_obj = set()
        for e in E:
            if e["n_type"] != "single" or not all(t in by_id for t in e["targets"]):
                continue
            oid = e["targets"][0]
            cat = e["category"]
            others = {o["obj_id"] for o in objs if o["category"] == cat and o["obj_id"] != oid}
            if oid not in done_obj:
                S.marked(im, objs, {oid}, others).save(os.path.join(d, f"obj{oid}_tile.png"))
                S.zoom(im, objs, {oid})[0].save(os.path.join(d, f"obj{oid}_zoom.png"))
                done_obj.add(oid)
            name = e.get("fine_name") or S.PROMPT_WORD.get(cat, cat)
            nosee = dict(name_match=False)
            p = S.p_simple(cat, name, len(others), nosee) if e["kind"] == "simple" else S.p_complex(cat, name, len(others), nosee, e["expr_type"])
            jobs.append(dict(job=e["expr_id"], images=[f"obj{oid}_tile.png", f"obj{oid}_zoom.png"], prompt=p))
        m = next((e for e in E if e["kind"] == "multi"), None)
        if m and all(t in by_id for t in m["targets"]):
            tg = set(m["targets"])
            others = {o["obj_id"] for o in objs if o["category"] == m["category"] and o["obj_id"] not in tg}
            S.marked(im, objs, tg, others).save(os.path.join(d, "multi_tile.png"))
            S.zoom(im, objs, tg, factor=2.0)[0].save(os.path.join(d, "multi_zoom.png"))
            jobs.append(dict(job="m1", images=["multi_tile.png", "multi_zoom.png"],
                             prompt=S.p_multi(m["category"], len(tg), sum(o["category"] == m["category"] for o in objs))))
        z = next((e for e in E if e["n_type"] == "zero"), None)
        if z and z["kind"] == "zero_hard":
            src = z["edited_from_targets"][0]
            src_job = f"{src}c"
            if src_job not in {j["job"] for j in jobs}:        # Qwen's source sentence was not a planned object: write its complex first
                cat = by_id[src]["category"]
                others = {o["obj_id"] for o in objs if o["category"] == cat and o["obj_id"] != src}
                S.marked(im, objs, {src}, others).save(os.path.join(d, f"obj{src}_tile.png"))
                S.zoom(im, objs, {src})[0].save(os.path.join(d, f"obj{src}_zoom.png"))
                typ = next((e.get("expr_type") for e in r["expressions"] if e["expr_id"] == src_job), "attribute")
                jobs.append(dict(job=src_job, images=[f"obj{src}_tile.png", f"obj{src}_zoom.png"], helper=True,
                                 prompt=S.p_complex(cat, S.PROMPT_WORD.get(cat, cat), len(others), dict(name_match=False), typ)))
            S.marked(im, objs, {src}, set()).save(os.path.join(d, "zero_tile.png"))
            jobs.append(dict(job="z1", images=["zero_tile.png", f"obj{src}_zoom.png"], source_job=src_job,
                             prompt=S.p_zero_hard("{SOURCE}")))
        elif z:
            absent = [c for c in B.VOCAB if c not in {o["category"] for o in objs}]
            jobs.append(dict(job="z1", images=["tile.png"], prompt=S.p_zero_easy(absent)))
        json.dump(dict(tile=tid, jobs=jobs), open(os.path.join(d, "task.json"), "w"), indent=1)
        print(f"{tid} ({r['source']}): {len(jobs)} jobs")
    print(f"{len(pick)} tiles -> {TASKS}")


def prepare_extra(a):
    """the other objects of the test tiles (not planned for the benchmark): simple + complex for each, so every sentence
    Qwen wrote has a Sonnet counterpart. Split in task_extra_<k>.json of at most --per objects (one helper each)."""
    n_tasks = 0
    for d in sorted(glob.glob(os.path.join(TASKS, "*"))):
        tid = os.path.basename(d)
        for f in glob.glob(os.path.join(d, "task_extra_*.json")):
            os.remove(f)
        q = json.load(open(os.path.join(S.OUT, tid + ".json")))
        T = S.load_tile(tid)
        objs, by_id = T["objects"], {o["obj_id"]: o for o in T["objects"]}
        im = None
        E = [e for e in q["expressions"] if e["n_type"] == "single" and not e.get("planned") and all(t in by_id for t in e["targets"])]
        oids = sorted({e["targets"][0] for e in E})
        for k in range(0, len(oids), a.per):
            chunk, jobs = set(oids[k:k + a.per]), []
            for e in E:
                oid = e["targets"][0]
                if oid not in chunk:
                    continue
                cat = e["category"]
                others = {o["obj_id"] for o in objs if o["category"] == cat and o["obj_id"] != oid}
                if not os.path.exists(os.path.join(d, f"obj{oid}_zoom.png")):
                    im = im or S.Image.open(os.path.join(S.TILES, T["file"])).convert("RGB")
                    S.marked(im, objs, {oid}, others).save(os.path.join(d, f"obj{oid}_tile.png"))
                    S.zoom(im, objs, {oid})[0].save(os.path.join(d, f"obj{oid}_zoom.png"))
                name = e.get("fine_name") or S.PROMPT_WORD.get(cat, cat)
                nosee = dict(name_match=False)
                p = S.p_simple(cat, name, len(others), nosee) if e["kind"] == "simple" else S.p_complex(cat, name, len(others), nosee, e["expr_type"])
                jobs.append(dict(job=e["expr_id"], images=[f"obj{oid}_tile.png", f"obj{oid}_zoom.png"], prompt=p))
            kk = k // a.per + 1
            json.dump(dict(tile=tid, part=kk, jobs=jobs), open(os.path.join(d, f"task_extra_{kk}.json"), "w"), indent=1)
            n_tasks += 1
            print(f"{tid} part {kk}: {len(jobs)} jobs")
    print(f"{n_tasks} extra tasks")


# ---------------------------------------------------------------- ingest
def ingest(a):
    for w in a.writer or WRITERS:
        ingest_one(w)


def ingest_one(w):
    HAIKU = wdir(w)
    os.makedirs(HAIKU, exist_ok=True)
    n = 0
    for d in sorted(glob.glob(os.path.join(TASKS, "*"))):
        tid = os.path.basename(d)
        ans = dict(jl(os.path.join(d, f"answers_{w}.json"), {}) or {})
        for f in sorted(glob.glob(os.path.join(d, f"answers_{w}_extra_*.json"))):
            ans.update(jl(f, {}) or {})
        if not ans:
            print(f"{w} {tid}: no answers yet"); continue
        q = json.load(open(os.path.join(S.OUT, tid + ".json")))
        qx = {e["expr_id"]: e for e in q["expressions"]}
        task = json.load(open(os.path.join(d, "task.json")))
        for f in sorted(glob.glob(os.path.join(d, "task_extra_*.json"))):
            task["jobs"] += json.load(open(f))["jobs"]
        old = {e["expr_id"]: e for e in (jl(os.path.join(HAIKU, tid + ".json"), {}) or {}).get("expressions", [])}
        out = []
        for j in task["jobs"]:
            r = ans.get(j["job"])
            t = r.get("text") if isinstance(r, dict) else r if isinstance(r, str) else None
            if not t or not t.strip():
                continue
            src = qx.get(j["job"]) or qx.get("z1")
            keep = ("targets", "n_type", "category", "cat_level", "fine_name", "block", "n_same_class", "planned", "kind",
                    "complexity", "expr_type", "zero_kind", "edited_from_targets")
            e = {k: src[k] for k in keep if k in src}
            if j["job"] == "z1":
                e = {k: qx["z1"][k] for k in keep if k in qx["z1"]}
                if e["kind"] == "zero_hard":
                    e["edited_from"] = (ans.get(j["source_job"]) or {}).get("text")
                    e.update(changed=r.get("changed"), what=r.get("what"))
                else:
                    e["category"] = r.get("category")
            elif j.get("helper"):
                e = dict(targets=[int(j["job"][:-1])], n_type="single", kind="complex", complexity="complex", helper=True,
                         category=next(o["category"] for o in S.load_tile(tid)["objects"] if o["obj_id"] == int(j["job"][:-1])))
            e.update(expr_id=j["job"], text=t.strip(), writer=WRITER_ID[w])
            fine = e.get("fine_name") if e["kind"] in ("simple", "complex") else None
            e["problems"] = S.filters(e, e.get("category"), fine)
            if e["kind"] == "zero_hard" and e.get("edited_from") and e["text"].lower() == e["edited_from"].lower():
                e["problems"].append("identical to the source sentence")
            if e["kind"] == "zero_easy":
                absent = [c for c in B.VOCAB if c not in {o["category"] for o in S.load_tile(tid)["objects"]}]
                if e.get("category") not in absent:
                    e["problems"].append(f"category '{e.get('category')}' is not one of the absent ones")
            o = old.get(j["job"])
            if o and o["text"] == e["text"]:                       # keep checks already done
                for k in ("check", "check2"):
                    if k in o:
                        e[k] = o[k]
            out.append(e)
        json.dump(dict(image_id=tid, writer=WRITER_ID[w], expressions=out), open(os.path.join(HAIKU, tid + ".json"), "w"), indent=1)
        n += 1
        print(f"{w} {tid}: {len(out)}/{len(task['jobs'])} sentences, {sum(not e['problems'] for e in out)} pass the rules")
    print(f"{w}: {n} tiles ingested")


# ---------------------------------------------------------------- check
class QwenChecker:
    def __init__(self):
        self.V = S.VLM(S.WRITER)

    def json(self, images, text, want):
        return self.V.json(images, text, max_new_tokens=200, want=want) or {}


def check(a):
    import check2 as K
    if a.model == "gemma":
        C = K.Checker(a.gpu)
        model = K.CHECKER
    else:
        C = QwenChecker()
        model = S.WRITER
    field = "check2" if a.model == "gemma" else "check"
    files = [f for w in (a.writer or WRITERS) for f in sorted(glob.glob(os.path.join(wdir(w), "*.json")))]
    for f in files:
        rec = json.load(open(f))
        tid = rec["image_id"]
        T = S.load_tile(tid)
        im = S.Image.open(os.path.join(S.TILES, T["file"])).convert("RGB")
        n = 0
        for e in rec["expressions"]:
            if e.get(field) or e.get("helper"):
                continue
            e[field] = dict(K.check(C, im, T["objects"], e), model=model, at=time.strftime("%F %T")); n += 1
        json.dump(rec, open(f, "w"), indent=1)
        # Gemma on the Qwen sentences of the test tiles that the main run skipped (they had failed Qwen's rules or check)
        if a.model == "gemma":
            q = json.load(open(os.path.join(S.OUT, tid + ".json")))
            p = os.path.join(WT, "qwen_gemma", tid + ".json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            res = jl(p, {})
            main = jl(os.path.join(C2, tid + ".json"), {})
            for e in q["expressions"]:
                if e["expr_id"] in res or main.get(e["expr_id"], {}).get("key") == K.key(e):
                    continue
                if not all(t in {o["obj_id"] for o in T["objects"]} for t in e["targets"]):
                    continue
                res[e["expr_id"]] = dict(K.check(C, im, T["objects"], e), key=K.key(e), model=model); n += 1
            json.dump(res, open(p, "w"), indent=1)
        print(f"{tid}: {n} checks", flush=True)


# ---------------------------------------------------------------- compare
def compare(a):
    import check2 as K
    ws = [w for w in WRITERS if glob.glob(os.path.join(wdir(w), "*.json"))]
    tiles, rows = [], []
    for f in sorted(glob.glob(os.path.join(TASKS, "*", "task.json"))):
        tid = os.path.basename(os.path.dirname(f))
        q = json.load(open(os.path.join(S.OUT, tid + ".json")))
        T = S.load_tile(tid)
        g_main, g_test = jl(os.path.join(C2, tid + ".json"), {}), jl(os.path.join(WT, "qwen_gemma", tid + ".json"), {})
        wx = {w: {e["expr_id"]: e for e in (jl(os.path.join(wdir(w), tid + ".json"), {}) or {}).get("expressions", []) if not e.get("helper")} for w in ws}
        pairs = []
        bset = {e["expr_id"] for e in bench(q)}
        for e in q["expressions"]:
            g = g_main.get(e["expr_id"]) if g_main.get(e["expr_id"], {}).get("key") == K.key(e) else g_test.get(e["expr_id"])
            row = dict(expr_id=e["expr_id"], kind=e["kind"], expr_type=e.get("expr_type"), targets=e["targets"] or e.get("edited_from_targets") or [],
                       zero=e["n_type"] == "zero", category=e.get("category"), benchmark=e["expr_id"] in bset,
                       qwen_s=dict(text=e["text"], rules=not e["problems"], problems=e["problems"], qwen=(e.get("check") or {}).get("ok"),
                                   gemma=(g or {}).get("ok"), repairs=len(e.get("attempts", []))))
            for w in ws:
                x = wx[w].get(e["expr_id"])
                row[w + "_s"] = None if x is None else dict(text=x["text"], rules=not x["problems"], problems=x["problems"],
                                                            qwen=(x.get("check") or {}).get("ok"), gemma=(x.get("check2") or {}).get("ok"),
                                                            repairs=0, edited_from=x.get("edited_from"))
            for w in ["qwen"] + ws:
                s_ = row[w + "_s"]
                if s_:
                    s_["pass"] = bool(s_["rules"] and s_["qwen"] and s_["gemma"])
            pairs.append(row)
        tiles.append(dict(id=tid, source=q["source"], file=T["file"], size=T.get("size"), qwen_total=len(q["expressions"]),
                          objects=[dict(obj_id=o["obj_id"], category=o["category"], hbb=o["hbb"], obb=o.get("obb")) for o in T["objects"]],
                          pairs=pairs))
        rows += pairs
    tot = lambda f, ss: sum(bool(f(s)) for s in ss)
    summ = {}
    for w in ["qwen"] + ws:
        S_ = [p[w + "_s"] for p in rows if p[w + "_s"]]
        by = collections.defaultdict(list)
        for p in rows:
            if p[w + "_s"]:
                by[p["kind"]].append(p[w + "_s"])
        summ[w] = dict(n=len(S_), rules=tot(lambda s: s["rules"], S_), qwen_found=tot(lambda s: s["qwen"], S_),
                       gemma_found=tot(lambda s: s["gemma"], S_), pass_all=tot(lambda s: s["pass"], S_),
                       rules_gemma=tot(lambda s: s["rules"] and s["gemma"], S_), qwen_checked=tot(lambda s: s["qwen"] is not None, S_),
                       gemma_checked=tot(lambda s: s["gemma"] is not None, S_),
                       by_kind={kk: dict(n=len(v), pass_all=tot(lambda s: s["pass"], v), rules_gemma=tot(lambda s: s["rules"] and s["gemma"], v))
                                for kk, v in sorted(by.items())})
        B_ = [p[w + "_s"] for p in rows if p[w + "_s"] and p["benchmark"]]
        summ[w]["benchmark"] = dict(n=len(B_), pass_all=tot(lambda s: s["pass"], B_), rules_gemma=tot(lambda s: s["rules"] and s["gemma"], B_))
    out = dict(created=time.strftime("%F %T"), writers=["qwen"] + ws, total_pairs=len(rows), summary=summ, tiles=tiles)
    json.dump(out, open(os.path.join(WT, "compare.json"), "w"), indent=1)
    print(json.dumps({w: {k: v for k, v in x.items() if k != "by_kind"} for w, x in summ.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--n", type=int, default=N_TILES)
    i = sp.add_parser("ingest"); i.add_argument("--writer", nargs="*", choices=WRITERS)
    c = sp.add_parser("check"); c.add_argument("--model", choices=["gemma", "qwen"], required=True); c.add_argument("--gpu", type=int, default=1)
    c.add_argument("--writer", nargs="*", choices=WRITERS)
    sp.add_parser("compare")
    x = sp.add_parser("prepare-extra"); x.add_argument("--per", type=int, default=12, help="objects per helper task")
    a = ap.parse_args()
    {"prepare": prepare, "ingest": ingest, "check": check, "compare": compare, "prepare-extra": prepare_extra}[a.cmd](a)


if __name__ == "__main__":
    main()
