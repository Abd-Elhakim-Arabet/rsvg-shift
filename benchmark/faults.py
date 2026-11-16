"""Score every model of a run (benchmark/evaluate.py) and label WHERE each one fails, sentence by sentence.

Fault labels (top box of a single-target sentence, IoU with the annotated objects of the image):
  correct            IoU >= 0.5 with the target
  no box             the model gave nothing
  same-kind object   IoU >= 0.5 with ANOTHER object of the target's category (the sentence did not pick it out)
  other-kind object  IoU >= 0.5 with an object of another category (the category word was not understood)
  group box          one box around the target and other objects of the image (at least 2 object centres inside)
  loose box          0.1 <= IoU < 0.5 with the target (right object, wrong extent)
  elsewhere          none of the above: background or an object we did not annotate
  Block A (DIOR-RSVG) annotates only the referred objects, so there "same-kind" and "other-kind" cannot be told apart
  from "elsewhere" and are reported as "elsewhere".
Multi-target: all found / some missed / extra boxes / no box.   Zero-target: said none (correct) / box on same-kind
object / box on another object / box elsewhere (any box at or above --thr counts as an answer).

Outputs in the run folder: results.json (metrics + fault counts per benchmark file and model), faults_<model>.jsonl (one
label per sentence, with the text), results.md, and the LaTeX fragments used by the journey report
(--tex-dir, default projects-reports/rsvg-shift/journey/gen/): baselines_main.tex, baselines_faults.tex,
baselines_by.tex, baselines_blocks.tex (every block and tag), baselines_faults_blocks.tex,
baselines_cats.tex and baselines_macros.tex. Re-running on the full benchmark only changes the numbers.

Usage: python benchmark/faults.py --run data/benchmark/runs/t20 --gt a.jsonl b.jsonl [--subset planned.jsonl] [--thr 0.35]
"""
import argparse, collections, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as E

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
TEX = os.path.join(PFE, "projects-reports/rsvg-shift/journey/gen")
MODELS = [("grounding-dino-base", "Grounding DINO-B", "open-set detector"),
          ("rex-omni", "Rex-Omni 3B", "detection MLLM"),
          ("locateanything-3b", "LocateAnything-3B", "grounding MLLM"),
          ("o2-vg", "O$^2$-VG (AVVG)", "RS grounding, wrong-domain checkpoint"),
          # remote-sensing grounding models, run by benchmark/rsvg_models/pipeline.py (claims re-tested first)
          ("lpqr-dvg_dior", "LPQR-DVG", "RS specialist (diffusion)"),
          ("lqvg_dior", "LQVG", "RS specialist (DETR)"),
          ("o2-vg_dior", "O$^2$-VG (DIOR-R)", "RS grounding MLLM"),
          ("geochat", "GeoChat-7B", "RS MLLM"),
          ("earthdial", "EarthDial-4B", "RS MLLM"),
          ("geoground", "GeoGround-7B", "RS grounding MLLM")]
SINGLE = ["correct", "same-kind object", "other-kind object", "group box", "loose box", "elsewhere", "no box"]
MULTI = ["all found", "some missed", "extra boxes", "no box"]
ZERO = ["said none (correct)", "box on same-kind object", "box on another object", "box elsewhere"]


def center_in(o, b):
    x, y, w, h = o["hbb"]; cx, cy = x + w / 2, y + h / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def kept_boxes(p, thr):
    boxes, sc = p.get("boxes") or [], p.get("scores")
    if sc is None:
        return boxes
    order = np.argsort(-np.asarray(sc)) if sc else []
    return [boxes[i] for i in order if sc[i] >= thr]


def size_bin(o):
    a = (o["hbb"][2] * o["hbb"][3]) ** 0.5
    return "small (<32 px)" if a < 32 else "medium (32-96 px)" if a < 96 else "large (>96 px)"


def label(rec, e, p, thr):
    objs = {o["obj_id"]: o for o in rec["objects"]}
    partial = rec.get("partial_objects")
    tg = e.get("targets") or []
    if e["n_type"] == "single":
        t = objs[tg[0]]
        boxes, sc = p.get("boxes") or [], p.get("scores")
        if not boxes:
            return "no box"
        top = boxes[int(np.argmax(sc))] if sc else boxes[0]
        tb = E.xywh2xyxy(t["hbb"])
        iou = E.iou_xyxy(top, tb)[0]
        if iou >= 0.5:
            return "correct"
        if not partial:
            best = max(((E.iou_xyxy(top, E.xywh2xyxy(o["hbb"]))[0], o) for o in rec["objects"] if o["obj_id"] != t["obj_id"]),
                       key=lambda z: z[0], default=(0, None))
            if best[0] >= 0.5:
                return "same-kind object" if best[1]["category"] == t["category"] else "other-kind object"
            inter = E.iou_xyxy(top, tb)[1]
            if inter >= 0.9 * t["hbb"][2] * t["hbb"][3] and sum(center_in(o, top) for o in rec["objects"]) >= 2:
                return "group box"
        if iou >= 0.1:
            return "loose box"
        return "elsewhere"
    kb = kept_boxes(p, thr)
    if e["n_type"] == "multi":
        if not kb:
            return "no box"
        tp = E.hungarian_tp(kb, [E.xywh2xyxy(objs[i]["hbb"]) for i in tg])
        return "all found" if tp == len(tg) and len(kb) == len(tg) else "some missed" if tp < len(tg) else "extra boxes"
    if not kb:
        return "said none (correct)"
    cat = e.get("category")
    for b in kb:
        hit = [o for o in rec["objects"] if E.iou_xyxy(b, E.xywh2xyxy(o["hbb"]))[0] >= 0.5]
        if any(o["category"] == cat for o in hit):
            return "box on same-kind object"
    if any(E.iou_xyxy(b, E.xywh2xyxy(o["hbb"]))[0] >= 0.5 for b in kb for o in rec["objects"]):
        return "box on another object"
    return "box elsewhere"


def load(paths):
    return [json.loads(l) for g in paths for l in open(g) if l.strip()]


def preds_of(path):
    return {(p["image_id"], p["expr_id"]): p for p in (json.loads(l) for l in open(path) if l.strip())}


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def ci_txt(c):
    return "" if not c else f"[{100 * c[0]:.0f}, {100 * c[1]:.0f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--gt", nargs="+", required=True)
    ap.add_argument("--subset", default=None, help="a benchmark file whose sentences are a subset (e.g. --planned)")
    ap.add_argument("--thr", type=float, default=0.35, help="score threshold for sets (Grounding DINO); others score 1.0")
    ap.add_argument("--tex-dir", default=TEX)
    a = ap.parse_args()
    recs = load(a.gt)
    keep = None
    if a.subset:
        keep = {(r["image_id"], e["expr_id"]) for r in load([a.subset]) for e in r["expressions"]}
    # one merged ground-truth file so evaluate.py sees all blocks at once (the source gap A - B needs both)
    merged = os.path.join(a.run, "gt_merged.jsonl")
    with open(merged, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    out = dict(gt=a.gt, subset=a.subset, thr=a.thr, models={})
    md = [f"# Baselines: {os.path.basename(a.run)}\n", f"Ground truth: {', '.join(a.gt)}; threshold {a.thr}.\n"]
    for key, name, kind in MODELS:
        pp = os.path.join(a.run, f"pred_{key}.jsonl")
        if not os.path.exists(pp):
            continue
        P = preds_of(pp)
        rows, missing = E.evaluate(merged, pp, a.thr)
        res = dict(expressions=len(rows), missing=missing, all=E.report(rows))
        flat = [(r, e) for r in recs for e in r["expressions"]]
        if keep:
            sub = [x for x, (r, e) in zip(rows, flat) if (r["image_id"], e["expr_id"]) in keep or e.get("block") == "A"]
            res["planned"] = E.report(sub)
        faults, lab_rows = collections.defaultdict(collections.Counter), []
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        with open(os.path.join(a.run, f"faults_{key}.jsonl"), "w") as fo:
            for r, e in flat:
                p = P.get((r["image_id"], e["expr_id"]), dict(boxes=[], scores=[]))
                lb = label(r, e, p, a.thr)
                grp = "A" if e.get("block") == "A" else e["n_type"] if e["n_type"] != "single" else e.get("block")
                faults[grp][lb] += 1
                if e["n_type"] == "single":
                    t = next(o for o in r["objects"] if o["obj_id"] == e["targets"][0])
                    ok = lb == "correct"
                    bk = e.get("block")
                    tags = [f"{bk} | all", f"{bk} | size: {size_bin(t)}"]
                    if bk != "A":
                        lvl = "fine" if e.get("fine_name") else e.get("cat_level")
                        tags += [f"{bk} | source: {r.get('source')}", f"{bk} | sentence: {e.get('complexity')}",
                                 f"{bk} | same-kind objects: " + ("none" if (e.get("n_same_class") or 1) <= 1 else "1 or more")]
                        if bk == "C":
                            tags.append(f"C | level: {lvl}")
                    for tg_ in tags:
                        by["block tags"][tg_].append(ok)
                    if bk != "A":
                        by["block category"][f"{bk} | {t['category']}" + (f" ({e['fine_name']})" if e.get("fine_name") else "")].append(ok)
                    if e.get("block") != "A":
                        by["size"][size_bin(t)].append(ok)
                        by["same-kind objects in tile"]["none (unique)" if (e.get("n_same_class") or 1) <= 1 else "1-3 others" if e["n_same_class"] <= 4 else "4+ others"].append(ok)
                        by["position words"]["yes" if e.get("abs_pos") else "no"].append(ok)
                        by["sentence"][e.get("complexity") + ("" if e.get("complexity") == "simple" else f" / {e.get('expr_type')}")].append(ok)
                        by["category"][t["category"]].append(ok)
                if e["n_type"] == "multi":
                    by["block tags"]["G | multi: all targets found"].append(lb == "all found")
                    by["block tags"][f"G | multi: {len(e['targets'])} targets" if len(e["targets"]) <= 3 else "G | multi: 4+ targets"].append(lb == "all found")
                if e["n_type"] == "zero" and p.get("scores") is not None:
                    by["block tags"]["G | zero: said none"].append(lb == "said none (correct)")
                    by["block tags"][f"G | zero ({e.get('zero_kind')}): said none"].append(lb == "said none (correct)")
                fo.write(json.dumps(dict(image_id=r["image_id"], expr_id=e["expr_id"], block=e.get("block"), n_type=e["n_type"],
                                         text=e["text"], targets=e.get("targets"), fault=lb, boxes=p.get("boxes"), scores=p.get("scores"))) + "\n")
        res["faults"] = {g: dict(c) for g, c in faults.items()}
        res["by"] = {k: {v: [int(sum(x)), len(x)] for v, x in d.items()} for k, d in by.items()}
        res["sec_per_sentence"] = float(np.mean([p.get("sec", 0) for p in P.values()])) if P else None
        out["models"][key] = dict(name=name, kind=kind, **res)
        o = res["all"]["by"]["block"]
        md.append(f"## {name} ({kind})\n")
        md.append("| block | n | Pr@0.5 | 95% CI | mIoU |\n|---|---|---|---|---|")
        for b, v in o.items():
            if "pr50" in v:
                md.append(f"| {b} | {v['n_single']} | {pct(v['pr50'])} | {ci_txt(v.get('pr50_ci'))} | {pct(v['miou'])} |")
        ov = res["all"]["overall"]
        md.append(f"\nmulti F1 {pct(ov.get('multi_f1'))}, N-acc {pct(ov.get('n_acc'))}, gaps: " +
                  ", ".join(f"{k} {100 * g['pr50_gap']:+.1f} {ci_txt(g['ci'])}" for k, g in res['all']['gaps'].items()) + "\n")
        for g, c in res["faults"].items():
            md.append(f"- faults {g}: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items(), key=lambda z: -z[1])))
        md.append("")
    json.dump(out, open(os.path.join(a.run, "results.json"), "w"), indent=1, default=float)
    open(os.path.join(a.run, "results.md"), "w").write("\n".join(md))
    write_tex(out, a.tex_dir, os.path.basename(a.run))
    print("\n".join(md))


# ---------------- LaTeX fragments for the journey report ----------------
def write_tex(out, d, run):
    os.makedirs(d, exist_ok=True)
    M = out["models"]
    def blk(m, b, sec="all"):
        return (M[m].get(sec) or M[m]["all"])["by"]["block"].get(b, {})
    # main table
    L = [r"% generated by benchmark/faults.py (run " + run + r") -- do not edit by hand",
         r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Model & Type & A$^\ast$ & B & C & multi F1 & N-acc & s/sent. \\ \midrule"]
    for k, m in M.items():
        ov = m["all"]["overall"]
        L.append(f"{m['name']} & {m['kind']} & {pct(blk(k, 'A').get('pr50'))} & {pct(blk(k, 'B').get('pr50'))} & "
                 f"{pct(blk(k, 'C').get('pr50'))} & {pct(ov.get('multi_f1'))} & {pct(ov.get('n_acc'))} & {m['sec_per_sentence']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(d, "baselines_main.tex"), "w").write("\n".join(L) + "\n")
    # fault table (single-target sentences of B + C together, and A)
    F = [r"% generated by benchmark/faults.py -- do not edit by hand", r"\begin{tabular}{l" + "r" * len(M) + "}", r"\toprule",
         "Outcome (single-target, B+C) & " + " & ".join(m["name"] for m in M.values()) + r" \\ \midrule"]
    tot = {k: sum(sum(m["faults"].get(b, {}).values()) for b in ("B", "C")) for k, m in M.items()}
    for lb in SINGLE:
        F.append(lb + " & " + " & ".join(
            f"{100 * sum(m['faults'].get(b, {}).get(lb, 0) for b in ('B', 'C')) / max(tot[k], 1):.0f}\\%" for k, m in M.items()) + r" \\")
    F.append(r"\midrule")
    for grp, labs in (("multi", MULTI), ("zero", ZERO)):
        for lb in labs:
            F.append(f"{grp}: {lb} & " + " & ".join(str(m["faults"].get(grp, {}).get(lb, 0)) for m in M.values()) + r" \\")
    F += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(d, "baselines_faults.tex"), "w").write("\n".join(F) + "\n")
    # breakdown table
    B = [r"% generated by benchmark/faults.py -- do not edit by hand", r"\begin{tabular}{ll" + "r" * len(M) + "}", r"\toprule",
         "Split & value & " + " & ".join(m["name"] for m in M.values()) + r" \\ \midrule"]
    first = next(iter(M.values()))
    for split in ("size", "same-kind objects in tile", "position words", "sentence"):
        for v in sorted(first["by"].get(split, {})):
            n = first["by"][split][v][1]
            B.append(f"{split} & {v} (n={n}) & " + " & ".join(
                pct(m["by"][split][v][0] / m["by"][split][v][1]) if v in m["by"].get(split, {}) else "--" for m in M.values()) + r" \\")
        B.append(r"\midrule")
    B[-1] = r"\bottomrule"; B.append(r"\end{tabular}")
    open(os.path.join(d, "baselines_by.tex"), "w").write("\n".join(B) + "\n")
    # every block with its tags (the shifts of the spec), and the categories
    order = ["A", "B", "C", "G"]
    keys = sorted({k for m in M.values() for k in m["by"].get("block tags", {})},
                  key=lambda k: (order.index(k.split(" | ")[0]) if k.split(" | ")[0] in order else 9, not k.endswith("| all"), k))
    T = [r"% generated by benchmark/faults.py -- do not edit by hand", r"\begin{tabular}{ll" + "r" * len(M) + "}", r"\toprule",
         "Block & tag (n) & " + " & ".join(m["name"] for m in M.values()) + r" \\ \midrule"]
    prev = None
    for k in keys:
        b_, tg_ = k.split(" | ", 1)
        if prev and b_ != prev:
            T.append(r"\midrule")
        prev = b_
        n = max(m["by"]["block tags"].get(k, [0, 0])[1] for m in M.values())
        cell = lambda m: ("--" if k not in m["by"]["block tags"] else
                          f"{m['by']['block tags'][k][0]}/{m['by']['block tags'][k][1]}" if b_ == "G" else
                          pct(m["by"]["block tags"][k][0] / m["by"]["block tags"][k][1]))
        T.append(f"{b_ if tg_ == 'all' or b_ == 'G' else ''} & {tg_.replace('<', '$<$').replace('>', '$>$')} ({n}) & " +
                 " & ".join(cell(m) for m in M.values()) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(d, "baselines_blocks.tex"), "w").write("\n".join(T) + "\n")
    FB = [r"% generated by benchmark/faults.py -- do not edit by hand", r"\begin{tabular}{ll" + "r" * len(SINGLE) + "}", r"\toprule",
          "Model & block & " + " & ".join(SINGLE) + r" \\ \midrule"]
    for k, m in M.items():
        for b_ in ("A", "B", "C"):
            c = m["faults"].get(b_, {}); n = max(sum(c.values()), 1)
            FB.append(f"{m['name'] if b_ == 'A' else ''} & {b_} & " + " & ".join(
                "--" if (b_ == "A" and lb in ("same-kind object", "other-kind object", "group box")) else f"{100 * c.get(lb, 0) / n:.0f}"
                for lb in SINGLE) + r" \\")
        FB.append(r"\midrule")
    FB[-1] = r"\bottomrule"; FB.append(r"\end{tabular}")
    open(os.path.join(d, "baselines_faults_blocks.tex"), "w").write("\n".join(FB) + "\n")
    cats = sorted({k for m in M.values() for k in m["by"].get("block category", {})})
    C = [r"% generated by benchmark/faults.py -- do not edit by hand", r"\begin{tabular}{ll" + "r" * len(M) + "}", r"\toprule",
         "Block & category (n) & " + " & ".join(m["name"] for m in M.values()) + r" \\ \midrule"]
    prev = None
    for k in cats:
        b_, c_ = k.split(" | ", 1)
        if prev and b_ != prev:
            C.append(r"\midrule")
        prev = b_
        n = first["by"]["block category"].get(k, [0, 0])[1]
        C.append(f"{b_} & {c_} ({n}) & " + " & ".join(
            pct(m["by"]["block category"][k][0] / m["by"]["block category"][k][1]) if k in m["by"]["block category"] else "--" for m in M.values()) + r" \\")
    C += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(d, "baselines_cats.tex"), "w").write("\n".join(C) + "\n")
    # macros for numbers quoted in the text
    Q = [r"% generated by benchmark/faults.py -- do not edit by hand"]
    def mac(name, val):
        Q.append(r"\newcommand{\BL" + name + "}{" + val + "}")
    first_rec = next(iter(M.values()))
    n_bc = sum(first_rec["all"]["by"]["block"].get(b, {}).get("n_single", 0) for b in ("B", "C"))
    mac("Run", run.replace("_", r"\_")); mac("NA", str(blk(next(iter(M)), "A").get("n_single", 0))); mac("NBC", str(n_bc))
    mac("NPB", str(blk(next(iter(M)), "B", "planned").get("n_single", 0))); mac("NPC", str(blk(next(iter(M)), "C", "planned").get("n_single", 0)))
    mac("NMulti", str(first_rec["all"]["overall"].get("n_multi", 0))); mac("NZero", str(first_rec["all"]["overall"].get("n_zero", 0) or sum(first_rec["faults"].get("zero", {}).values())))
    tag = {"grounding-dino-base": "GD", "rex-omni": "Rex", "locateanything-3b": "LA", "o2-vg": "OV", "lpqr-dvg_dior": "LP",
           "lqvg_dior": "LQ", "o2-vg_dior": "OD", "geochat": "GC", "earthdial": "ED", "geoground": "GG"}
    for k, m in M.items():
        t = tag[k]
        for b in ("A", "B", "C"):
            mac(t + b, pct(blk(k, b).get("pr50")))
        g = m["all"]["gaps"]
        mac(t + "GapSrc", "--" if "source (A - B)" not in g else f"{100 * g['source (A - B)']['pr50_gap']:+.1f}")
        mac(t + "GapCat", "--" if "category (B - C)" not in g else f"{100 * g['category (B - C)']['pr50_gap']:+.1f}")
        mac(t + "GapCatCI", "" if "category (B - C)" not in g else ci_txt(g["category (B - C)"]["ci"]))
        f = {lb: sum(m["faults"].get(b, {}).get(lb, 0) for b in ("B", "C")) for lb in SINGLE}
        tt = max(sum(f.values()), 1)
        wrong = max(tt - f["correct"], 1)
        mac(t + "SameKind", f"{100 * f['same-kind object'] / wrong:.0f}")
        mac(t + "Group", f"{100 * f['group box'] / wrong:.0f}")
        mac(t + "Else", f"{100 * f['elsewhere'] / wrong:.0f}")
        mac(t + "Small", pct(m["by"]["size"]["small (<32 px)"][0] / m["by"]["size"]["small (<32 px)"][1]) if "small (<32 px)" in m["by"]["size"] else "--")
        for b in ("B", "C"):
            mac(t + "P" + b, pct(blk(k, b, "planned").get("pr50")))
        mac(t + "Pair", pct(m["all"]["consistency"].get("both_correct")))
        mac(t + "PosYes", pct(m["by"]["position words"]["yes"][0] / max(m["by"]["position words"]["yes"][1], 1)) if "yes" in m["by"].get("position words", {}) else "--")
        mac(t + "PosNo", pct(m["by"]["position words"]["no"][0] / max(m["by"]["position words"]["no"][1], 1)) if "no" in m["by"].get("position words", {}) else "--")
        mac(t + "NoBox", f"{100 * f['no box'] / tt:.0f}")
        z = m["faults"].get("zero", {})
        mac(t + "Zero", f"{z.get('said none (correct)', 0)}/{sum(z.values())}")
    # every block tag as \BLv{<model tag>}{<slug>}, slug = the tag without spaces and punctuation, e.g. Csizesmall32px
    import re
    Q.append(r"\providecommand{\BLv}[2]{\csname BLv@#1@#2\endcsname}")
    for k, m in M.items():
        for key, (c, n) in m["by"].get("block tags", {}).items():
            v = f"{c}/{n}" if key.startswith("G") else pct(c / n)
            Q.append(r"\expandafter\def\csname BLv@" + tag[k] + "@" + re.sub(r"[^A-Za-z0-9]", "", key) + r"\endcsname{" + v + "}")
    open(os.path.join(d, "baselines_macros.tex"), "w").write("\n".join(Q) + "\n")


if __name__ == "__main__":
    main()
