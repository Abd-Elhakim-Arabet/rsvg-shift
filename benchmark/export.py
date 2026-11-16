"""Assemble the benchmark file (blocks B, C, G) from the human-reviewed tiles and the human-checked sentences.

Input:  data/review_boxes_sam3/<id>.json (tiles marked done: every object with HBB, OBB, mask),
        data/expressions/<id>.json (Qwen sentences + Qwen's blind check), data/expressions_check2/<id>.json (the second,
        independent checker, scripts/check2.py), data/expressions_verified/<id>.json (keep / edit / reject),
        data/selection/benchmark_tiles.json (the planned categories of each tile).
Output: data/benchmark/rsvg_shift_<version>.jsonl, one record per image in the format of benchmark_spec.md Sec. 3b,
        and <same>.summary.json with the counts against the spec targets and rules.

Rules.
  - A sentence enters if a human kept or edited it (edited text replaces the original), or, since 2026-10-26, if it
    passed the writer's rules and BOTH blind checkers found its target (verified_by = "two models"); a human reject
    always wins. The error rate of the "two models" sentences is estimated by a human audit (benchmark/audit.py).
    --include-unverified adds the others, marked verified = false, for dry runs of the evaluation only.
  - Every reviewed object of the tile is listed (needed to score multi-target and zero-target sentences).
  - --planned: single-target sentences only for objects of the tile's planned categories, at most PER_TILE objects per
    tile (design effect, journey report Sec. 3). Multi-target and zero-target sentences are all kept.
  - Block A (DIOR-RSVG test) is added separately, from DIOR ids (DIOR images cannot be redistributed).

  - --writer sonnet: sentences written by Claude Sonnet (data/writer_test/sonnet/<id>.json, second check stored inline);
    only tiles Sonnet has written enter. Human decisions in expressions_verified/ belong to the Qwen sentences and are
    not applied to Sonnet's.

  - --writer haiku (v4, 2026-10-31): sentences of scripts/claude_writer.py (data/claude_writer/out/<id>.json, Qwen check
    = "check", Gemma check = "check2", both inline); reviewer decisions from data/expressions_verified_v4/.

Usage:  python benchmark/export.py [--planned] [--include-unverified] [--writer qwen|sonnet] [--version v0]
"""
import argparse, ast, collections, hashlib, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, "data", *p)
PER_TILE = 3
TARGET = {"B": dict(objects=400, expressions=800), "C": dict(objects=500, expressions=1000), "G": dict(multi=300, zero=300)}
CAP_SHARE, DISTRACTOR_MIN, ABS_POS_MAX = 0.15, 0.60, 0.30
MIX = dict(attribute=0.30, relational=0.35, comparative=0.20, implicit=0.15)
PASS = ("targets", "n_type", "complexity", "expr_type", "block", "category", "cat_level", "fine_name", "zero_kind",
        "n_same_class", "abs_pos", "cues", "edited_from", "edited_from_targets")


def check_key(e):        # same as scripts/check2.py key(): a second check is valid only for this text and these targets
    return hashlib.sha1(json.dumps([e["text"], sorted(e.get("targets") or [])]).encode()).hexdigest()[:12]


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def mask_of(o):
    m = o.get("mask")
    return ast.literal_eval(m) if isinstance(m, str) else m


def build(planned, unverified, writer="qwen"):
    sel = {t["id"]: t for t in (jload(D("selection", "benchmark_tiles.json")) or {"tiles": []})["tiles"]}
    recs, dropped = [], collections.Counter()
    for f in sorted(os.listdir(D("review_boxes_sam3"))):
        tid = f[:-5]
        rv = jload(D("review_boxes_sam3", f))
        if (rv.get("review") or {}).get("status") != "done":
            continue
        ex = jload(D("expressions", f)) if writer == "qwen" else jload(D("claude_writer", "out", f)) if writer == "haiku" \
            else jload(D("writer_test", writer, f))
        if not ex:
            dropped["tile without sentences yet"] += 1
            continue
        ver = (jload(D("expressions_verified", f)) or {}) if writer == "qwen" else \
            (jload(D("expressions_verified_v4", f)) or {}) if writer == "haiku" else {}
        c2 = (jload(D("expressions_check2", f)) or {}) if writer == "qwen" else \
            {e["expr_id"]: dict(e.get("check2") or {}, key=check_key(e)) for e in ex["expressions"]}
        plan = {p["category"] for p in sel.get(tid, {}).get("plan", [])}
        objs = {o["obj_id"]: o for o in rv["objects"]}
        exprs, single_objs = [], []
        for e in ex["expressions"]:
            v = ver.get(e["expr_id"])
            if v and v["decision"] == "reject":
                dropped["rejected by reviewer"] += 1
                continue
            auto = (not v and not e.get("problems") and (e.get("check") or {}).get("ok")
                    and (c2.get(e["expr_id"]) or {}).get("ok") and c2[e["expr_id"]].get("key") == check_key(e))
            if not v and not auto and not unverified:
                dropped["not confirmed by both checkers" if (e.get("check") or {}).get("ok") and not e.get("problems")
                        else "failed the writer's rules or check"] += 1
                continue
            if any(t not in objs for t in e.get("targets") or []):
                dropped["target no longer in the reviewed tile"] += 1
                continue
            if planned and e["n_type"] == "single":
                t = e["targets"][0]
                if objs[t]["category"] not in plan:
                    dropped["single-target, category not planned for this tile"] += 1
                    continue
                if t not in single_objs:
                    if len(single_objs) >= PER_TILE:
                        dropped[f"single-target, over {PER_TILE} objects on the tile"] += 1
                        continue
                    single_objs.append(t)
            out = dict(expr_id=e["expr_id"], text=(v or {}).get("text") or e["text"], verified=bool(v or auto),
                       verified_by="human" if v else "two models" if auto else None,
                       edited=bool(v and v["decision"] == "edit"), **{k: e[k] for k in PASS if k in e})
            if out["n_type"] == "single":
                out["category"] = objs[out["targets"][0]]["category"]           # the reviewer's category wins
                out["cat_level"] = objs[out["targets"][0]].get("cat_level", out.get("cat_level"))
            exprs.append(out)
        if not exprs:
            continue
        recs.append(dict(image_id=tid, source=rv.get("source"), region=rv.get("region"), gsd_m=rv.get("gsd_m"), date=rv.get("date"),
                         size=rv.get("size"), file=rv.get("file"),
                         objects=[dict(obj_id=o["obj_id"], category=o["category"], cat_level=o.get("cat_level"), hbb=o["hbb"],
                                       obb=o.get("obb"), mask=mask_of(o)) for o in rv["objects"]],
                         expressions=exprs, verified=all(x["verified"] for x in exprs)))
    return recs, dropped


def summarize(recs, dropped):
    ex = [(r, e) for r in recs for e in r["expressions"]]
    s = dict(images=len(recs), expressions=len(ex), verified=sum(e["verified"] for _, e in ex),
             verified_by=dict(collections.Counter(e.get("verified_by") or "none" for _, e in ex)),
             edited=sum(e["edited"] for _, e in ex), dropped=dict(dropped), blocks={})
    for b in ("B", "C"):
        single = [(r, e) for r, e in ex if e.get("block") == b and e["n_type"] == "single"]
        objs = {(r["image_id"], e["targets"][0]) for r, e in single}
        cat = collections.Counter(e["category"] for r, e in single if e["complexity"] == "simple")
        comp = [e for _, e in single if e["complexity"] == "complex"]
        n_obj = max(len(objs), 1)
        obj_cat = collections.Counter()
        distr = set()
        for r, e in single:
            obj_cat[(r["image_id"], e["targets"][0])] = e["category"]
            if (e.get("n_same_class") or 0) >= 1:     # n_same_class counts the OTHER objects of the class (was >= 2 before 2026-10-31)
                distr.add((r["image_id"], e["targets"][0]))
        cats = collections.Counter(obj_cat.values())
        s["blocks"][b] = dict(
            objects=len(objs), target_objects=TARGET[b]["objects"], expressions=len(single), target_expressions=TARGET[b]["expressions"],
            paired_objects=sum(1 for o in objs if {e["complexity"] for r, e in single if (r["image_id"], e["targets"][0]) == o} == {"simple", "complex"}),
            max_category_share=round(max(cats.values()) / n_obj, 3) if cats else None,
            categories_over_cap=sorted(c for c, n in cats.items() if n / n_obj > CAP_SHARE),
            distractor_share=round(len(distr) / n_obj, 3), distractor_ok=len(distr) / n_obj >= DISTRACTOR_MIN,
            abs_pos_share_complex=round(sum(bool(e.get("abs_pos")) for e in comp) / max(len(comp), 1), 3),
            complex_mix={k: round(sum(e.get("expr_type") == k for e in comp) / max(len(comp), 1), 3) for k in MIX}, complex_mix_target=MIX,
            categories=dict(cats.most_common()))
    g = [e for _, e in ex if e.get("block") == "G"]
    s["blocks"]["G"] = dict(multi=sum(e["n_type"] == "multi" for e in g), zero=sum(e["n_type"] == "zero" for e in g),
                            zero_hard=sum(e.get("zero_kind") == "hard" for e in g), zero_easy=sum(e.get("zero_kind") == "easy" for e in g),
                            target=TARGET["G"], zero_hard_share_target=0.70)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planned", action="store_true"); ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--version", default="v0"); ap.add_argument("--writer", default="qwen", choices=("qwen", "sonnet", "haiku"))
    a = ap.parse_args()
    recs, dropped = build(a.planned, a.include_unverified, a.writer)
    s = summarize(recs, dropped)
    s.update(created=time.strftime("%F %T"), planned=a.planned, include_unverified=a.include_unverified, writer=a.writer)
    os.makedirs(D("benchmark"), exist_ok=True)
    name = f"rsvg_shift_{a.version}" + ("_unverified" if a.include_unverified else "")
    with open(D("benchmark", name + ".jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(s, open(D("benchmark", name + ".summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "blocks"}, indent=1))
    for b, v in s["blocks"].items():
        print(b, json.dumps({k: x for k, x in v.items() if k not in ("categories", "complex_mix_target")}))
    print("written", D("benchmark", name + ".jsonl"))


if __name__ == "__main__":
    main()
