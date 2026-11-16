"""Sentence stage v4 (2026-10-28): Claude Haiku writes every sentence, run as Claude Code subagents (no API on this plan).

Exact counts. A tile with n reviewed objects gets exactly 2n + 2 sentences:
  - every object: one simple (5-10 words) and one complex (15-30 words) sentence, written together in one job, so an
    object can never get two of one kind or none;
  - one multi-target sentence (2-6 objects of one category) and one zero-target sentence. A tile with no category of
    two or more objects cannot have a multi-target sentence; it gets a second zero-target sentence instead (z2).
  `status` checks this for every tile; a sentence that still breaks a rule after the repairs is kept with its problems
  listed (the count never changes, the export drops it).

Proportions, assigned by the code over the whole set (running tallies, so they hold globally and for new tiles):
  - simple : complex = 1 : 1 (by construction);
  - complex types attribute / relational / comparative / implicit = 30 / 35 / 20 / 15 % (comparative only when the
    tile has other objects of the kind; the others make up the share);
  - zero-target: hard (one detail of a complex sentence changed so nothing fits) 70 %, easy (absent category) 30 %;
  - image-position words (left, top, north, corner, westernmost...): allowed in at most POS_SHARE of the simple and of
    the complex sentences, given to crowded objects first; forbidden elsewhere (a rule, checked).
The plan (data/claude_writer/plan.json) is fixed once written; new done tiles are appended with the tallies continued.

Stages (Haiku runs between them, as Claude Code subagents reading data/claude_writer/INSTRUCTIONS.md):
  prepare   plan new done tiles, write tasks/<tile>/part<k>.json (<= PER_PART objects; part 1 also multi + zero) + images
  ingest    answers -> out/<tile>.json (expression format of the review tool / export) + rule problems
  repair    tasks/<tile>/repair<r>.json for every sentence with a problem (rules, or a failed blind check)
  check     --model gemma|qwen --gpu N: blind checks (same as scripts/check2.py / sentences.py), stored inline
  status    counts per tile, proportions, pass rates; `todo` lists task files without answers
Never touches the review files, data/expressions*, or any reviewer decision.
Usage (.venv-sam3): scripts/claude_writer.py prepare | todo | ingest | repair | check --model gemma --gpu 1 | status
"""
import argparse, collections, glob, json, math, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sentences as S  # noqa: E402
import boxes as B  # noqa: E402

D = os.path.join(S.ROOT, "data", "claude_writer")
TASKS, OUT, PLAN = os.path.join(D, "tasks"), os.path.join(D, "out"), os.path.join(D, "plan.json")
WRITER = "claude-haiku (Claude Code subagent)"
PER_PART = 10
TYPE_MIX = S.TYPE_MIX                     # 30 / 35 / 20 / 15
P_ZERO_HARD = S.P_ZERO_HARD               # 0.7
POS_SHARE = 0.25                          # spec cap is 30 %; 25 % leaves room
MAX_REPAIRS = 2
POS = re.compile(r"\b(top|bottom|left|right|upper|lower|corner|cent(?:er|re)|middle|edge|leftmost|rightmost|topmost|uppermost|"
                 r"lowermost|bottommost|(?:north|south)(?:east|west)?(?:ern)?(?:most)?|(?:east|west)(?:ern)?(?:most)?)\b", re.I)
FINE_CATS = set(S.FINE_EX)
ALT = {"vehicle": ' or "vehicle" (or "truck", "van", "bus" if that is what it is: never call a truck a car)',
       "ship": ' or "boat"', "airplane": ' or "plane" / "aircraft"'}   # all accepted by the category-word rule                # airplane, ship, vehicle: a recognisable specific type moves the object to block C


def jl(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d


def jw(p, x):
    json.dump(x, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- plan
def new_tally():
    return dict(types={t: 0 for t in TYPE_MIX}, zero=dict(hard=0, easy=0), pos=dict(simple=[0, 0], complex=[0, 0]))


def pick_type(tl, n_same):
    ok = [t for t in TYPE_MIX if t != "comparative" or n_same >= 1]
    tot = sum(tl["types"].values()) + 1
    t = max(ok, key=lambda t: TYPE_MIX[t] - tl["types"][t] / tot)
    tl["types"][t] += 1
    return t


def pos_ok(tl, kind, n_same):
    """position words allowed? crowded objects (>= 2 others of the kind) first, up to POS_SHARE of the kind."""
    used, n = tl["pos"][kind]
    allow = n_same >= 2 and used < POS_SHARE * (n + 1)
    tl["pos"][kind] = [used + allow, n + 1]
    return allow


def plan_tile(a, plan_cats, tl, rng):
    objs = a["objects"]
    cnt = collections.Counter(o["category"] for o in objs)
    same = lambda o: cnt[o["category"]] - 1
    # planned objects: per planned category, the largest object of it (block from the selection)
    planned = {}
    for c, blk in plan_cats.items():
        os_ = sorted([o for o in objs if o["category"] == c], key=lambda o: -o["hbb"][2] * o["hbb"][3])
        if os_:
            planned[os_[0]["obj_id"]] = blk
    order = sorted(objs, key=lambda o: (o["obj_id"] not in planned, o["obj_id"]))
    O = []
    for o in order:
        oid, c = o["obj_id"], o["category"]
        fine = c in FINE_CATS and planned.get(oid) != "B"
        O.append(dict(obj_id=oid, category=c, n_same=same(o), planned=oid in planned, plan_block=planned.get(oid),
                      ask_fine=fine, type=pick_type(tl, same(o)), pos_simple=pos_ok(tl, "simple", same(o)),
                      pos_complex=pos_ok(tl, "complex", same(o))))
    # multi: a planned category with >= 2 objects if possible; the whole category if 2-6, else a cluster of 2-4
    groups = sorted([c for c, n in cnt.items() if n >= 2], key=lambda c: (c not in plan_cats, c))
    multi = None
    if groups:
        pref = [c for c in groups if c in plan_cats] or groups
        c = rng.choice(pref)
        os_ = [o for o in objs if o["category"] == c]
        if len(os_) <= 6 and rng.random() < 0.7:
            tg = os_
        else:
            seed = rng.choice(os_)
            tg = sorted(os_, key=lambda o: math.dist(S.centre(o), S.centre(seed)))[:rng.randint(2, min(4, len(os_)))]
        multi = dict(category=c, targets=sorted(o["obj_id"] for o in tg), n_cat=len(os_))
    # zero: hard 70 % (running tally); the source is a planned object's complex sentence (else the largest object's)
    zeros = []
    for k in ([1] if multi else [1, 2]):
        tot = tl["zero"]["hard"] + tl["zero"]["easy"] + 1
        hard = tl["zero"]["hard"] / tot < P_ZERO_HARD and objs and not any(z["kind"] == "hard" for z in zeros)
        if hard:
            src = next((x for x in O if x["planned"]), None) or max(O, key=lambda x: next(o["hbb"][2] * o["hbb"][3] for o in objs if o["obj_id"] == x["obj_id"]))
            zeros.append(dict(id=f"z{k}", kind="hard", source=src["obj_id"], category=src["category"]))
        else:
            zeros.append(dict(id=f"z{k}", kind="easy", absent=[c for c in B.VOCAB if c not in cnt]))
        tl["zero"][zeros[-1]["kind"]] += 1
    return dict(tile=a["image_id"], source=a.get("source"), review_updated=a["review"].get("updated"), objects=O,
                multi=multi, zeros=zeros, n_expected=2 * len(O) + 2)


# ---------------------------------------------------------------- prompts
INTRO = ("Overhead aerial image (orthophoto, north is up). Image 1 is the whole scene with the target outlined in red "
         "(other objects of the same kind, if any, in thin cyan). Image 2 is a zoomed view of the target. ")


def pos_rule(allowed):
    return ("You may use at most one image-position word (left, right, top, bottom, corner, centre, north, south, east, west, "
            "westernmost...) if a landmark cannot do the job. " if allowed else
            "Do NOT use any image-position or compass word (left, right, top, bottom, upper, lower, corner, centre, middle, edge, "
            "north, south, east, west, northern, westernmost, ...): use landmarks, attributes, size or order in a row instead. ")


def p_object(x):
    word = S.PROMPT_WORD.get(x["category"], x["category"])
    uniq = (f"There are {x['n_same']} other {x['category']} objects in the scene (cyan): each phrase must fit ONLY the red one. "
            if x["n_same"] else f"It is the only {x['category']} in the scene. ")
    fine = (f"First decide fine_name: the specific type of this {x['category']} if it is clearly recognisable from above (e.g. "
            f"{S.FINE_EX[x['category']]}), else null; do not guess. If you give one, use the fine name INSTEAD of \"{word}\" in both "
            f"phrases (never the general word). " if x["ask_fine"] else "fine_name is always null for this object. ")
    return (INTRO + uniq + fine +
            f"Then write two referring phrases (noun phrases starting with \"the\", the way a person would point it out to someone "
            f"looking at the same clean scene), each containing the word \"{word}\"{ALT.get(x['category'], '')} (or the fine name):\n"
            f"  simple: 5-10 words, one distinguishing detail. " + pos_rule(x["pos_simple"]) + "\n"
            f"  complex: 15-30 words, of type {x['type'].upper()}: {S.TYPE_HELP[x['type']]}. "
            + ("Compare it explicitly with the other objects of its kind. " if x["type"] == "comparative" else "")
            + pos_rule(x["pos_complex"]) + "\n"
            'Answer: {"fine_name": null or "1-3 words", "simple": "...", "complex": "..."}')


def p_multi(m):
    extra = f" The other {m['n_cat'] - len(m['targets'])} {m['category']} objects (cyan) are NOT part of the group." if m["n_cat"] > len(m["targets"]) else ""
    return (f"Overhead aerial image (north is up). Image 1: a group of {len(m['targets'])} {m['category']} objects outlined in red; "
            f"image 2: zoomed view of the group.{extra} Write ONE plural referring phrase (6-30 words, starting with \"the\") that "
            f"fits exactly these {len(m['targets'])} objects together and no other object: a count, a shared attribute or a shared "
            "location (a landmark). " + pos_rule(False) + 'Answer: {"text": "..."}')


def p_zero(z):
    if z["kind"] == "hard":
        return (f"Overhead aerial image (north is up). Image 1: the object of job obj{z['source']} in red, other {z['category']} objects "
                f"in cyan; image 2: zoomed view. Take YOUR OWN complex phrase for obj{z['source']} and change exactly ONE clearly "
                "visible detail (a colour, size, shape or state, or which landmark it is next to) so that the new phrase fits NO "
                f"object in the scene, red or cyan (check every {z['category']}), while staying plausible. Keep everything else "
                "identical, 15-30 words. " + 'Answer: {"text": "...", "changed": "attribute" or "relation", "what": "old -> new"}')
    return ("Overhead aerial image (north is up), image 1 is the clean scene. Write ONE plausible referring phrase (6-25 words, "
            "starting with \"the\") for an object that is NOT in the scene, so a careful reader would answer that nothing matches. "
            "Use exactly one of these categories, none of which appears here: " + ", ".join(z["absent"]) + ". Anchor it to something "
            "that IS visible (a road, a building, a field...). " + pos_rule(False) +
            'Answer: {"text": "...", "category": "the category you used, exactly as listed"}')


# ---------------------------------------------------------------- prepare
def prepare(a):
    plan = jl(PLAN) or dict(created=time.strftime("%F %T"), tally=new_tally(), tiles={})
    sel = S.selection()
    tiles = S.done_tiles()
    if a.tiles:
        tiles = [t for t in tiles if t["image_id"] in a.tiles]
    n_new = 0
    for t in tiles:
        tid = t["image_id"]
        if tid in plan["tiles"] or not t["objects"]:
            continue
        if a.limit and n_new >= a.limit:
            break
        P = plan_tile(t, sel.get(tid, {}), plan["tally"], random.Random(tid))
        plan["tiles"][tid] = P
        write_tasks(t, P)
        n_new += 1
    plan["updated"] = time.strftime("%F %T")
    jw(PLAN, plan)
    print(f"{n_new} new tiles planned ({len(plan['tiles'])} in total) -> {TASKS}")
    show_tally(plan["tally"])


def write_tasks(t, P):
    tid, d = t["image_id"], os.path.join(TASKS, t["image_id"])
    os.makedirs(d, exist_ok=True)
    im = S.Image.open(os.path.join(S.TILES, t["file"])).convert("RGB")
    objs = t["objects"]
    same = lambda c, ex: {o["obj_id"] for o in objs if o["category"] == c and o["obj_id"] not in ex}
    im.save(os.path.join(d, "scene.png"))
    srcs = {z["source"] for z in P["zeros"] if z["kind"] == "hard"}
    P["objects"].sort(key=lambda x: x["obj_id"] not in srcs)   # hard-zero sources go in part 1 (stable sort)
    O = P["objects"]
    parts = [O[i:i + PER_PART] for i in range(0, len(O), PER_PART)]
    for k, chunk in enumerate(parts, 1):
        jobs = []
        for x in chunk:
            oid = x["obj_id"]
            S.marked(im, objs, {oid}, same(x["category"], {oid})).save(os.path.join(d, f"obj{oid}_scene.png"))
            S.zoom(im, objs, {oid})[0].save(os.path.join(d, f"obj{oid}_zoom.png"))
            jobs.append(dict(job=f"obj{oid}", images=[f"obj{oid}_scene.png", f"obj{oid}_zoom.png"], prompt=p_object(x)))
        if k == 1:
            m = P["multi"]
            if m:
                tg = set(m["targets"])
                S.marked(im, objs, tg, same(m["category"], tg)).save(os.path.join(d, "multi_scene.png"))
                S.zoom(im, objs, tg, factor=2.0)[0].save(os.path.join(d, "multi_zoom.png"))
                jobs.append(dict(job="m1", images=["multi_scene.png", "multi_zoom.png"], prompt=p_multi(m)))
            for z in P["zeros"]:
                if z["kind"] == "hard":
                    s = z["source"]
                    if f"obj{s}" not in {j["job"] for j in jobs}:      # source is in part 1 by construction (planned first)
                        raise RuntimeError(f"{tid}: zero source obj{s} not in part 1")
                    jobs.append(dict(job=z["id"], images=[f"obj{s}_scene.png", f"obj{s}_zoom.png"], prompt=p_zero(z)))
                else:
                    jobs.append(dict(job=z["id"], images=["scene.png"], prompt=p_zero(z)))
        jw(os.path.join(d, f"part{k}.json"), dict(tile=tid, part=k, answers=f"answers_part{k}.json", jobs=jobs))


def show_tally(tl):
    tot = sum(tl["types"].values()) or 1
    z = tl["zero"]; zt = z["hard"] + z["easy"] or 1
    print("complex types:", {k: f"{v} ({100 * v / tot:.1f}%)" for k, v in tl["types"].items()})
    print(f"zero: hard {z['hard']} ({100 * z['hard'] / zt:.0f}%), easy {z['easy']}")
    print("position words allowed:", {k: f"{u}/{n} ({100 * u / max(n, 1):.0f}%)" for k, (u, n) in tl["pos"].items()})


# ---------------------------------------------------------------- todo
def todo(a):
    left = []
    for f in sorted(glob.glob(os.path.join(TASKS, "*", "*.json"))):
        if os.path.basename(f).startswith("answers"):
            continue
        t = json.load(open(f))
        if not os.path.exists(os.path.join(os.path.dirname(f), t["answers"])):
            left.append((os.path.relpath(f, S.ROOT), len(t["jobs"])))
    for f, n in left[:a.n] if a.n else left:
        print(f, n)
    print(f"{len(left)} task files without answers ({sum(n for _, n in left)} jobs)", file=sys.stderr)


# ---------------------------------------------------------------- ingest
def text_of(r, k="text"):
    v = r.get(k) if isinstance(r, dict) else None
    return v.strip() if isinstance(v, str) and v.strip() else None


def rules(e, x=None):
    """the writer's rules (sentences.py filters) + the position-word allowance + the zero-target specifics"""
    fine = e.get("fine_name") if e["kind"] in ("simple", "complex") else None
    cat = e.get("category") if e["kind"] != "zero_easy" or e.get("category") in B.VOCAB else None
    p = S.filters(e, cat, fine)
    e["abs_pos"] = bool(POS.search(e["text"]))
    if e["abs_pos"] and not e.get("pos_allowed"):
        p.append("uses an image-position word (not allowed for this sentence)")
    if e["abs_pos"] and e.get("pos_allowed") and len(POS.findall(e["text"])) > 1:
        p.append("more than one image-position word")
    if e["kind"] == "zero_hard":
        if e.get("edited_from") and e["text"].lower() == e["edited_from"].lower():
            p.append("identical to the source sentence")
        if not e.get("edited_from"):
            p.append("no source sentence")
    if e["kind"] == "zero_easy" and e.get("category") not in e.get("absent", []):
        p.append(f"category '{e.get('category')}' is not one of the absent ones")
    return p


def ingest(a):
    plan = jl(PLAN)
    os.makedirs(OUT, exist_ok=True)
    n_t = 0
    for tid, P in plan["tiles"].items():
        d = os.path.join(TASKS, tid)
        ans = {}
        # first answers, then the rewrites after the label fixes (scripts/label_fixes.py), which replace them
        for f in sorted(glob.glob(os.path.join(d, "answers_part*.json"))) + sorted(glob.glob(os.path.join(d, "answers_fix*.json"))):
            try:
                ans.update(json.load(open(f)))
            except json.JSONDecodeError as ex:
                print(f"BAD JSON {f}: {ex}")
        if not ans:
            continue
        old = {e["expr_id"]: e for e in (jl(os.path.join(OUT, tid + ".json"), {}) or {}).get("expressions", [])}
        E = []
        for x in P["objects"]:
            r = ans.get(f"obj{x['obj_id']}") or {}
            fine = text_of(r, "fine_name") if x["ask_fine"] else None
            fine = None if fine and fine.lower() in ("null", "none", *S.PARENT.get(x["category"], [])) else (fine.lower() if fine else None)
            lvl = "fine" if fine else B.VOCAB[x["category"]][0]
            base = dict(targets=[x["obj_id"]], n_type="single", category=x["category"], cat_level=lvl, fine_name=fine,
                        block=x["plan_block"] or ("C" if lvl in ("fine", "novel") else "B"), n_same_class=x["n_same"], planned=x["planned"])
            if fine and x["plan_block"] == "B":
                base["block"] = "C"
            for kind in ("simple", "complex"):
                e = dict(base, expr_id=f"{x['obj_id']}{kind[0]}", kind=kind, complexity=kind, text=text_of(r, kind) or "",
                         pos_allowed=x["pos_" + kind])
                if kind == "complex":
                    e["expr_type"] = x["type"]
                E.append(e)
        m = P["multi"]
        if m:
            E.append(dict(expr_id="m1", kind="multi", targets=m["targets"], n_type="multi", complexity="complex", category=m["category"],
                          cat_level=B.VOCAB[m["category"]][0], block="G", n_same_class=m["n_cat"], text=text_of(ans.get("m1")) or "",
                          pos_allowed=False))
        for z in P["zeros"]:
            r = ans.get(z["id"]) or {}
            if z["kind"] == "hard":
                src = next(e for e in E if e["expr_id"] == f"{z['source']}c")
                E.append(dict(expr_id=z["id"], kind="zero_hard", targets=[], n_type="zero", zero_kind="hard", complexity="complex",
                              category=z["category"], block="G", text=text_of(r) or "", edited_from=src["text"],
                              edited_from_targets=[z["source"]], changed=r.get("changed"), what=r.get("what"), fine_name=src.get("fine_name"),
                              pos_allowed=src["pos_allowed"]))
            else:
                E.append(dict(expr_id=z["id"], kind="zero_easy", targets=[], n_type="zero", zero_kind="easy", complexity="simple",
                              category=(r.get("category") or "").strip().lower() or None, absent=z["absent"], block="G",
                              text=text_of(r) or "", pos_allowed=False))
        E += [o for o in old.values() if o.get("extra")]   # second multi-target sentences (scripts/extra_multi.py)
        for e in E:
            e["writer"] = WRITER
            o = old.get(e["expr_id"])
            if o and o.get("repairs"):                 # a repaired sentence replaces the first answer
                for k in ("text", "repairs", "category", "changed", "what", "fine_name"):
                    if k in o:
                        e[k] = o[k]
            e["problems"] = rules(e) if e["text"] else ["missing"]
            if o and o["text"] == e["text"]:          # keep checks already done for this exact text
                for k in ("check", "check2"):
                    if k in o:
                        e[k] = o[k]
        jw(os.path.join(OUT, tid + ".json"), dict(image_id=tid, source=P["source"], writer=WRITER, plan="data/claude_writer/plan.json",
                                                  review_updated=P["review_updated"], n_expected=P["n_expected"] + sum(bool(e.get("extra")) for e in E),
                                                  expressions=E))
        n_t += 1
    print(f"{n_t} tiles ingested -> {OUT}")


# ---------------------------------------------------------------- repair
def failed_check(e):
    for k in ("check", "check2"):
        c = e.get(k)
        if c and c.get("ok") is False:
            return f"a reader looking for it picked {c.get('why') or 'another object'}"
    return None


def repair(a):
    """one repair task per tile for the sentences that break a rule (or, with --checks, failed a blind check);
    at most MAX_REPAIRS per sentence. The answer replaces the text and is checked again."""
    plan = jl(PLAN)
    n_jobs = n_files = 0
    for tid, P in plan["tiles"].items():
        rec = jl(os.path.join(OUT, tid + ".json"))
        if not rec:
            continue
        d = os.path.join(TASKS, tid)
        r_no = len(glob.glob(os.path.join(d, "repair*.json"))) + 1
        if os.path.exists(os.path.join(d, f"repair{r_no - 1}.json")) and not os.path.exists(os.path.join(d, f"answers_repair{r_no - 1}.json")):
            continue                                   # previous repair still open
        jobs = []
        allow = planned_targets(tid, rec) if a.planned else None
        for e in rec["expressions"]:
            if len(e.get("repairs", [])) >= MAX_REPAIRS:
                continue
            why = "; ".join(e["problems"]) or (failed_check(e) if a.checks else None)
            if not why:
                continue
            if allow is not None:
                if e["kind"] == "zero_hard":
                    continue                           # hard zero-target sentences are verified by hand instead
                if e["kind"] in ("simple", "complex") and e["targets"][0] not in allow:
                    continue
            tg = e["targets"] or e.get("edited_from_targets") or []
            if e["kind"] == "zero_easy":
                imgs = ["scene.png"]
            elif e["kind"] == "multi":
                imgs = ["m2_scene.png", "m2_zoom.png"] if e["expr_id"] == "m2" else ["multi_scene.png", "multi_zoom.png"]
            else:
                imgs = [f"obj{tg[0]}_scene.png", f"obj{tg[0]}_zoom.png"]
            jobs.append(dict(job=e["expr_id"], images=imgs, prompt=p_repair(e, why)))
        if jobs:
            jw(os.path.join(d, f"repair{r_no}.json"), dict(tile=tid, part=f"repair{r_no}", answers=f"answers_repair{r_no}.json", jobs=jobs))
            n_jobs += len(jobs); n_files += 1
    print(f"{n_files} repair tasks, {n_jobs} sentences")


def planned_targets(tid, rec, per_tile=3):
    """objects worth repairing for the benchmark (export --planned keeps at most per_tile objects of the tile's planned
    categories): if fewer than per_tile planned objects have both sentences passing (or not yet checked by Qwen), the
    planned objects closest to passing (fewest failed sentences) fill the gap."""
    sel = {t["id"]: {p["category"] for p in t.get("plan", [])}
           for t in (jl(os.path.join(S.ROOT, "data", "selection", "benchmark_tiles.json")) or {"tiles": []})["tiles"]}
    plan = sel.get(tid, set())
    cat = {o["obj_id"]: o["category"] for o in S.load_tile(tid)["objects"]}
    fails = collections.Counter(); objs = set()
    for e in rec["expressions"]:
        if e["kind"] in ("simple", "complex") and cat.get(e["targets"][0]) in plan:
            o = e["targets"][0]; objs.add(o)
            if e["problems"] or failed_check(e):
                fails[o] += 1
    good = [o for o in objs if not fails[o]]
    need = max(0, per_tile - len(good))
    return set(sorted((o for o in objs if fails[o]), key=lambda o: (fails[o], o))[:need])


def p_repair(e, why):
    k = e["kind"]
    lo, hi = S.LEN["complex" if k == "zero_hard" else k]
    word = e.get("fine_name") or S.PROMPT_WORD.get(e.get("category"), e.get("category"))
    head = (INTRO + f"An earlier phrase was: \"{e['text']}\". It does not work: {why}. Write ONE new phrase, clearly different where "
            f"needed, {lo}-{hi} words, starting with \"the\". " + pos_rule(e.get("pos_allowed")))
    if k in ("simple", "complex"):
        t = f"Type {e['expr_type'].upper()}: {S.TYPE_HELP[e['expr_type']]}. " if k == "complex" else "One distinguishing detail. "
        return head + t + f"It must contain \"{word}\" and fit ONLY the red object. " + 'Answer: {"text": "..."}'
    if k == "multi":
        return head + f"Plural; it must fit exactly the red {e['category']} objects together and none of the cyan ones. " + 'Answer: {"text": "..."}'
    if k == "zero_hard":
        return (head + f"Start again from the true phrase \"{e['edited_from']}\" and change exactly ONE clearly visible detail so that NO "
                f"object in the scene fits (check every {e['category']}). " +
                'Answer: {"text": "...", "changed": "attribute" or "relation", "what": "old -> new"}')
    return (head + "It must describe an object that is NOT in the scene, of one of these categories: " + ", ".join(e["absent"]) +
            ", anchored to something visible. " + 'Answer: {"text": "...", "category": "..."}')


def fix_times(d):
    """expr_id -> mtime of the newest label-fix answer file (scripts/label_fixes.py) that rewrote it"""
    out = {}
    for f in glob.glob(os.path.join(d, "answers_fix*.json")):
        for job in jl(f, {}):
            ids = [f"{job[3:]}s", f"{job[3:]}c"] if job.startswith("obj") else [job]
            for i in ids:
                out[i] = max(out.get(i, 0), os.path.getmtime(f))
    return out


def ingest_repairs(a):
    n = 0
    for tid in jl(PLAN)["tiles"]:
        p = os.path.join(OUT, tid + ".json")
        rec = jl(p)
        if not rec:
            continue
        d = os.path.join(TASKS, tid)
        ch = False
        fix_t = fix_times(d)
        for f in sorted(glob.glob(os.path.join(d, "answers_repair*.json")), key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0])):
            tag = os.path.basename(f)
            ans = jl(f, {})
            for e in rec["expressions"]:
                r = ans.get(e["expr_id"])
                if os.path.getmtime(f) <= fix_t.get(e["expr_id"], 0):
                    continue                           # a repair of the text before a label-fix rewrite: obsolete
                t = text_of(r)
                if not t or any(x.get("from") == tag for x in e.get("repairs", [])):
                    continue
                e.setdefault("repairs", []).append(dict(from_=None, text=e["text"], problems=e["problems"],
                                                        check=e.get("check"), check2=e.get("check2")))
                e["repairs"][-1]["from"] = tag; e["repairs"][-1].pop("from_")
                e["text"] = t
                for k in ("changed", "what"):
                    if r.get(k):
                        e[k] = r[k]
                if e["kind"] == "zero_easy" and r.get("category"):
                    e["category"] = r["category"].strip().lower()
                e.pop("check", None); e.pop("check2", None)
                e["problems"] = rules(e)
                ch = True; n += 1
        if ch:
            jw(p, rec)
    print(f"{n} repaired sentences ingested")


# ---------------------------------------------------------------- check
def check(a):
    import check2 as K
    if a.model == "gemma":
        C, model, field = K.Checker(a.gpu), K.CHECKER, "check2"
    else:
        V = S.VLM(S.WRITER)                        # spread over both GPUs (35B FP8); run it when Gemma is not loaded
        C = type("Q", (), {"json": lambda self, images, text, want: V.json(images, text, max_new_tokens=200, want=want) or {}})()
        model, field = S.WRITER, "check"
    while True:
        did = 0
        for f in sorted(glob.glob(os.path.join(OUT, "*.json"))):
            if not os.path.exists(f):                  # removed meanwhile (tile left the set after a label fix)
                continue
            rec = json.load(open(f))
            E = [e for e in rec["expressions"] if e["text"] and not e["problems"] and not e.get(field)]
            if not E:
                continue
            T = S.load_tile(rec["image_id"])
            im = S.Image.open(os.path.join(S.TILES, T["file"])).convert("RGB")
            res = {e["expr_id"]: dict(K.check(C, im, T["objects"], e), model=model, at=time.strftime("%F %T"), text=e["text"]) for e in E}
            rec = json.load(open(f))                   # re-read: ingest may have run meanwhile
            for e in rec["expressions"]:
                r = res.get(e["expr_id"])
                if r and r.pop("text") == e["text"]:
                    e[field] = r
            jw(f, rec)
            did += len(E)
            print(f"{rec['image_id']}: {len(E)} checked ({sum(r['ok'] for r in res.values())} found)", flush=True)
        if not a.watch:
            break
        if not did:
            time.sleep(60)


# ---------------------------------------------------------------- status
def status(a):
    plan = jl(PLAN) or {"tiles": {}}
    recs = [jl(os.path.join(OUT, t + ".json")) for t in plan["tiles"]]
    recs = [r for r in recs if r]
    bad = [(r["image_id"], len(r["expressions"]), r["n_expected"]) for r in recs if len(r["expressions"]) != r["n_expected"]]
    E = [e for r in recs for e in r["expressions"]]
    print(f"{len(plan['tiles'])} tiles planned, {len(recs)} ingested; {len(E)} sentences; count rule broken on {len(bad)} tiles {bad[:5]}")
    missing = sum(e["text"] == "" for e in E)
    ok = lambda e: e["text"] and not e["problems"]
    ver = lambda e: ok(e) and (e.get("check") or {}).get("ok") and (e.get("check2") or {}).get("ok")
    print(f"missing {missing}; pass rules {sum(map(bool, map(ok, E)))}; checked by Gemma {sum('check2' in e for e in E)}, Qwen "
          f"{sum('check' in e for e in E)}; verified (rules + both checks) {sum(bool(ver(e)) for e in E)}")
    for k in ("simple", "complex", "multi", "zero_hard", "zero_easy"):
        x = [e for e in E if e["kind"] == k]
        if x:
            print(f"  {k:9s} {len(x):5d}  rules {sum(bool(ok(e)) for e in x):5d}  verified {sum(bool(ver(e)) for e in x):5d}  "
                  f"position words {100 * sum(e.get('abs_pos', False) for e in x) / len(x):.0f}%")
    cx = [e for e in E if e["kind"] == "complex"]
    if cx:
        c = collections.Counter(e["expr_type"] for e in cx)
        print("  complex types:", {t: f"{100 * c[t] / len(cx):.1f}%" for t in TYPE_MIX})
    print("  problems:", collections.Counter(p.split(" (")[0].split(" '")[0] for e in E for p in e["problems"]).most_common(8))
    if plan.get("tally"):
        show_tally(plan["tally"])


def refresh_prompts(a):
    """rewrite the prompts of task files that have no answers yet (after a prompt fix); images and plan unchanged"""
    plan, n = jl(PLAN), 0
    for tid, P in plan["tiles"].items():
        X = {f"obj{x['obj_id']}": x for x in P["objects"]}
        for f in glob.glob(os.path.join(TASKS, tid, "part*.json")):
            t = json.load(open(f))
            if os.path.exists(os.path.join(TASKS, tid, t["answers"])):
                continue
            for j in t["jobs"]:
                if j["job"] in X:
                    j["prompt"] = p_object(X[j["job"]])
            jw(f, t); n += 1
    print(f"{n} task files refreshed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--tiles", nargs="*"); p.add_argument("--limit", type=int, default=0)
    t = sp.add_parser("todo"); t.add_argument("--n", type=int, default=0)
    sp.add_parser("ingest")
    r = sp.add_parser("repair"); r.add_argument("--checks", action="store_true", help="also sentences that failed a blind check")
    r.add_argument("--planned", action="store_true", help="only what the benchmark needs: up to 3 planned objects per tile, multi, easy zero")
    sp.add_parser("ingest-repairs")
    c = sp.add_parser("check"); c.add_argument("--model", choices=["gemma", "qwen"], required=True); c.add_argument("--gpu", type=int, default=1)
    c.add_argument("--watch", action="store_true")
    sp.add_parser("status")
    sp.add_parser("refresh-prompts")
    a = ap.parse_args()
    dict(**{"refresh-prompts": refresh_prompts}, prepare=prepare, todo=todo, ingest=ingest, repair=repair, check=check, status=status,
         **{"ingest-repairs": ingest_repairs})[a.cmd](a)


if __name__ == "__main__":
    main()
