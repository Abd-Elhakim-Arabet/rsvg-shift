"""Sentence stage v3: referring expressions for the tiles a human marked done, ONE object and ONE sentence per Qwen call.

Why v3 (2026-10-25). v2 asked for several things per call (category check + fine name + simple + complex), and the
writer sometimes merged two objects into one sentence, or wrote some objects twice and others not at all. Here the
code decides every call; Qwen answers exactly one question about exactly one object each time, and the results are
stored by (object, kind), so an object can never get two simple sentences or none.

Call plan for one object (CALL_PLAN below is also written into every output file):
  1. look         zoomed crop, target in a red box. "What is the object in the red box?" The category is NOT given:
                  name, colour, shape, state, surroundings. If the name fits the category, these facts are passed to the
                  writing calls. It never blocks writing: EVERY object gets its simple and complex sentence (user's
                  decision, 2026-10-25; the earlier visibility gate is in git history).
  2. fine_name    only for airplane / ship / vehicle: the specific type if recognisable from above (sailboat, bus...)
  3. simple       one sentence of 5-10 words; the facts Qwen gave in step 1 are passed back so the sentence is about
                  what it actually saw
  4. complex      one sentence of 15-30 words, of the type the code assigns (attribute / relational / comparative /
                  implicit, kept near the spec mix 30 / 35 / 20 / 15)
  5. check        for each sentence, in a fresh call: the clean tile + numbered candidates, the checker must pick the
                  target from the sentence alone (exactly one number or none; several only for multi-target sentences); on failure, up to 2 repair calls (each writes one new sentence) +
                  checks
Per tile, also one multi-target sentence (2-6 objects of one category, one call) and one zero-target sentence (hard:
one detail of a complex sentence changed so nothing matches, or easy: an absent category), each checked the same way
(block G of the spec; TILE_SENTENCES switches them off).

Order. Whole tiles, the most recently marked done first. Inside a tile: the planned objects
(data/selection/benchmark_tiles.json, at most 3) first, then EVERY other object, then the multi and zero sentences (last,
so the hard zero-target sentence can be made from any good complex sentence: aim 70 % hard); then the tile is marked
"complete", and only complete tiles appear in the review tool's Sentences tab. No fine name is asked for objects the
selection planned for block B (a fine name moves an object to block C and would empty block B).

Watching. `run --watch` checks for newly done tiles every --every seconds (default 20) and runs in the background
(tool/start_sentences.sh). When the human changes a tile after it was written, only the objects whose category or box
changed (and the multi / zero sentences that use them) are redone.

Output: data/expressions/<tile>.json (same expression fields as v2, so the review tool's Sentences tab works);
expression ids are stable: "<obj>s" simple, "<obj>c" complex, "m1" multi, "z1" zero.
Usage (.venv-sam3):
  scripts/sentences.py run --watch          all done tiles, keep watching
  scripts/sentences.py run --tiles <id> ... specific tiles (for testing)
  scripts/sentences.py stats
"""
import argparse, gc, glob, json, math, os, random, re, sys, time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import boxes as B  # noqa: E402

TILES = os.path.join(ROOT, "data", "tiles")
REVIEW = os.path.join(ROOT, "data", "review_boxes_sam3")
OUT = os.path.join(ROOT, "data", "expressions")
SELECTION = os.path.join(ROOT, "data", "selection", "benchmark_tiles.json")
WRITER = "Qwen/Qwen3.6-35B-A3B-FP8"
PLAN_VERSION = 3
PER_TILE = 3
TYPE_MIX = {"attribute": 0.30, "relational": 0.35, "comparative": 0.20, "implicit": 0.15}
P_ZERO_HARD = 0.7
LEN = {"simple": (5, 10), "complex": (15, 30), "multi": (6, 30), "zero_easy": (6, 25)}
REPAIRS = 2
TILE_SENTENCES = True        # one multi-target and one zero-target sentence per tile (block G)
MAX_TRIES = 4                # objects tried per planned category before giving up on it
LOCATE_IOU = 0.5
PARENT = {"airplane": ["airplane", "airplanes", "plane", "planes", "aircraft"],
          "ship": ["ship", "ships", "boat", "boats", "vessel", "vessels"],
          "vehicle": ["vehicle", "vehicles", "car", "cars"]}
FINE_EX = {"ship": "sailboat, motorboat, yacht, barge, ferry, tugboat",
           "vehicle": "bus, pickup truck, semi-trailer, van, minibus, tractor-trailer",
           "airplane": "airliner, turboprop, business jet, glider, biplane"}
ABS_POS = r"\b(top|bottom|left|right|upper|lower|corner|cent(?:er|re)|middle|north|south|east|west|northern|southern|eastern|western|edge)\b"
MARKER = r"\b(outlined|outline|highlighted|bounding box|red (?:box|frame|outline)|cyan|marked)\b"
IMAGE_REF = r"\b(?:of|in|on) the (?:image|picture|photo|tile|scene|crop)\b"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
CALL_PLAN = dict(
    object=["look (blind: what is in the red box? facts for the writer; never blocks)", "fine_name (airplane / ship / vehicle only)",
            "simple (1 sentence)", "complex (1 sentence, assigned type)", "check each sentence (blind pick) + up to 2 repairs each"],
    tile=["multi (1 sentence for one group) + check + repairs", "zero (1 sentence, hard or easy) + check (+ repairs for hard)"],
    order="whole tiles, newest done first: planned objects + multi + zero, then every other object; then complete")
PROMPT_WORD = {}
for _p, _c in B.PROMPTS:
    PROMPT_WORD.setdefault(_c, _p)


# ---------------------------------------------------------------- tiles
def done_tiles():
    out = []
    for f in sorted(glob.glob(os.path.join(REVIEW, "*.json"))):
        if os.path.basename(f).startswith("."):
            continue
        a = json.load(open(f))
        if a["review"]["status"] == "done":
            out.append(a)
    return sorted(out, key=lambda a: a["review"].get("done_at") or a["review"].get("updated") or "")


def load_tile(tid):
    p = os.path.join(REVIEW, tid + ".json")
    if os.path.exists(p):
        return json.load(open(p))
    a = json.load(open(os.path.join(ROOT, "data", "boxes_sam3", tid + ".json")))
    a["objects"] = [o for o in a["objects"] if o["score"] >= 0.5]
    a["review"] = dict(status="unreviewed", updated="")
    return a


def selection():
    if not os.path.exists(SELECTION):
        return {}
    return {t["id"]: {p["category"]: p["block"] for p in t.get("plan", [])} for t in json.load(open(SELECTION))["tiles"]}


def xyxy(o):
    x, y, w, h = o["hbb"]
    return [x, y, x + w, y + h]


def centre(o):
    x0, y0, x1, y1 = xyxy(o)
    return (x0 + x1) / 2, (y0 + y1) / 2


def sig(o):
    return [o["category"]] + [round(v) for v in o["hbb"]]


def cat_words(c):
    ws = {c, c + "s", c + "es"} | set(B.VOCAB[c][1]) | {w + "s" for w in B.VOCAB[c][1]}
    ws |= {w for x in list(ws) for w in x.split()} if c in ("storage tank", "clarifier tank", "water tower", "cooling tower", "wind turbine",
                                                           "solar panel", "swimming pool", "shipping container", "transmission tower") else set()
    if c == "ship":
        ws |= {"vessel", "vessels", "boats", "sailboat", "yacht", "barge"}
    if c == "vehicle":
        ws |= {"cars", "truck", "trucks", "bus", "buses", "van", "vans", "pickup", "lorry"}
    if c == "airplane":
        ws |= {"plane", "planes", "aircraft", "jet", "airliner"}
    return {w.lower() for w in ws}


# ---------------------------------------------------------------- images
def poly(o):
    return [tuple(p) for p in o["obb"]] if o.get("obb") else None


def outline(d, o, col, w, off=(0, 0), z=1.0, pad=0):
    p = poly(o)
    if p:
        cx, cy = np.mean(p, 0)
        pts = [((x - off[0]) * z + (pad * np.sign(x - cx) if pad else 0), (y - off[1]) * z + (pad * np.sign(y - cy) if pad else 0)) for x, y in p]
        d.polygon(pts, outline=col, width=w)
    else:
        x0, y0, x1, y1 = xyxy(o)
        d.rectangle([(x0 - off[0]) * z - pad, (y0 - off[1]) * z - pad, (x1 - off[0]) * z + pad, (y1 - off[1]) * z + pad], outline=col, width=w)


def marked(im, objs, targets, others):
    m = im.copy()
    d = ImageDraw.Draw(m)
    for o in objs:
        if o["obj_id"] in others:
            outline(d, o, (0, 230, 255), 1)
    for o in objs:
        if o["obj_id"] in targets:
            outline(d, o, (255, 0, 0), 3)
    return m


def crop_box(im, objs, targets, factor=4.0, min_side=160):
    bs = np.array([xyxy(o) for o in objs if o["obj_id"] in targets])
    x0, y0 = bs[:, :2].min(0); x1, y1 = bs[:, 2:].max(0)
    W, H = im.size
    s = min(max(min_side, factor * max(x1 - x0, y1 - y0)), W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    l, t = int(max(0, min(W - s, cx - s / 2))), int(max(0, min(H - s, cy - s / 2)))
    return l, t, int(s)


def zoom(im, objs, targets, factor=4.0, red=True, size=512):
    """Square crop around the target(s), upscaled to `size`; red outline drawn after upscaling, slightly outside the
    object so it does not hide it. -> image, (left, top, side)."""
    l, t, s = crop_box(im, objs, targets, factor)
    c = im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS)
    if red:
        d = ImageDraw.Draw(c)
        for o in objs:
            if o["obj_id"] in targets:
                outline(d, o, (255, 0, 0), 3, off=(l, t), z=size / s, pad=3)
    return c, (l, t, s)


def numbered(im, objs, cand_ids):
    m = im.copy()
    d = ImageDraw.Draw(m)
    num = {}
    for k, o in enumerate([o for o in objs if o["obj_id"] in cand_ids], 1):
        outline(d, o, (255, 230, 0), 1)
        x0, y0, x1, y1 = xyxy(o)
        tw = d.textlength(str(k), font=FONT)
        if min(x1 - x0, y1 - y0) > 40:
            tx, ty = (x0 + x1) / 2 - tw / 2 - 2, (y0 + y1) / 2 - 8
        else:
            tx, ty = max(0, x0), max(0, y0 - 15)
        d.rectangle([tx, ty, tx + tw + 4, ty + 15], fill=(0, 0, 0))
        d.text((tx + 2, ty), str(k), fill=(255, 230, 0), font=FONT)
        num[k] = o["obj_id"]
    return m, num


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


# ---------------------------------------------------------------- model
class VLM:
    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.id, self.calls = torch, model_id, 0
        self.P = AutoProcessor.from_pretrained(model_id)
        mem = {i: f"{int(torch.cuda.mem_get_info(i)[0] / 2**30) - 3}GiB" for i in range(torch.cuda.device_count())}
        self.M = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto", max_memory=mem).eval()

    def ask(self, images, text, max_new_tokens=300):
        self.calls += 1
        msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]}]
        inp = self.P.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         return_tensors="pt", enable_thinking=False).to(self.M.device)
        with self.torch.no_grad():
            out = self.M.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.P.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def json(self, images, text, max_new_tokens=300, want=None):
        """ask, parse JSON; one retry when the answer cannot be read or lacks the wanted key."""
        r = None
        for _ in range(2):
            r = parse_json(self.ask(images, text, max_new_tokens))
            if want == list and isinstance(r, list):
                return r
            if want == "ids" and isinstance(r, list):          # a bare list of numbers is an answer too
                return dict(ids=r)
            if want == "id" and isinstance(r, (list, int)):
                return dict(id=r)
            if isinstance(r, dict) and (want is None or want in r):
                return r
        return [] if want == list else (r if isinstance(r, dict) else None)


def parse_json(s):
    s = re.sub(r"```(?:json)?", "", s)
    for pat in (r"\[.*\]", r"\{.*\}") if s.strip().startswith("[") else (r"\{.*\}", r"\[.*\]"):
        m = re.search(pat, s, re.S)
        if m:
            for txt in (m.group(0), re.sub(r",\s*([}\]])", r"\1", m.group(0))):
                try:
                    return json.loads(txt)
                except json.JSONDecodeError:
                    pass
    return None


# ---------------------------------------------------------------- prompts (one question each)
AERIAL = "This is an overhead aerial image (orthophoto, north is up). "
NO_MARK = ("The red outline is only there to show you the object: never mention outlines, boxes, colours of the outline, "
           "or the image / photo itself. ")
PHRASE = ("Write a referring phrase: a noun phrase starting with \"the\" that points at this one object the way a person would "
          "point it out to someone looking at the same scene (e.g. \"the white sailboat moored at the end of the long pier\"), "
          "not a full sentence. Describe only what you can actually see. ")
TYPE_HELP = {
    "attribute": "identify it by what it looks like (colour, shape, size, material, roof, state such as parked / moving / under construction)",
    "relational": "identify it by where it is relative to other named things you can see (a road, a building, a car park, another object, the shoreline...)",
    "comparative": "identify it by comparing it with the other objects of its kind (largest, smallest, longest, the second one along the row, darker than the others...)",
    "implicit": "identify it through what it is doing or used for, or what you can infer about it (e.g. the truck loading at the warehouse dock)",
}


def p_see_name():
    return (AERIAL + "Look at the single object inside the red outline (only that one object). "
            'Answer with JSON only: {"name": "what the object is, 1-3 words", "colour": "...", "shape": "...", '
            '"state": "e.g. parked, moving, empty, under construction, or null", "surroundings": "what is right next to it", '
            '"clear": true/false (is it clearly visible, not too small or blurry to describe?)}')


def p_locate(word):
    return (AERIAL + f"Detect every {word} in this image. If there is none, answer []. "
            'Answer with JSON only: [{"bbox_2d": [x1, y1, x2, y2]}, ...] with coordinates from 0 to 1000.')


def p_confirm(cat, name):
    return (AERIAL + f"Look at the single object inside the red outline. An automatic detector says it is a {cat}; you first called it "
            f"\"{name}\". Is it really a {cat}? Look carefully. "
            'Answer with JSON only: {"answer": "yes" or "no" or "unsure", "why": "a few words"}')


def p_fine(cat):
    return (AERIAL + f"The object inside the red outline is a {cat}. If its specific type is clearly recognisable from above "
            f"(e.g. {FINE_EX[cat]}), give it; otherwise null. Do not guess. "
            'Answer with JSON only: {"fine_name": null or "1-3 words"}')


def facts(see):
    if not see.get("name_match"):
        return ""
    f = [f"{k}: {see[k]}" for k in ("colour", "shape", "state", "surroundings") if see.get(k) not in (None, "", "null")]
    return ("When you looked at it closely you noted - " + "; ".join(f) + ". ") if f else ""


def p_simple(cat, name, n_same, see):
    uniq = (f"There are {n_same} other {cat} object(s) in the tile (thin cyan in image 1); the phrase must fit ONLY the red one. "
            if n_same else f"It is the only {cat} in the tile. ")
    return (AERIAL + "Image 1 is the whole tile with ONE object outlined in red; image 2 is a zoomed view of that same object. "
            + NO_MARK + uniq + facts(see) + PHRASE +
            f"Write ONE short phrase of 5 to 10 words (count them) with one distinguishing detail. It must contain the word \"{name}\". "
            "Avoid image-position words (top, bottom, left, right, corner, centre) unless nothing else works. "
            'Answer with JSON only: {"text": "..."}')


def p_complex(cat, name, n_same, see, typ):
    uniq = (f"There are {n_same} other {cat} object(s) in the tile (thin cyan in image 1); the phrase must fit ONLY the red one. "
            if n_same else f"It is the only {cat} in the tile. ")
    return (AERIAL + "Image 1 is the whole tile with ONE object outlined in red; image 2 is a zoomed view of that same object. "
            + NO_MARK + uniq + facts(see) + PHRASE +
            f"Write ONE detailed phrase of 15 to 30 words that {TYPE_HELP[typ]}. It must contain the word \"{name}\" and refer to "
            "this one object only. Prefer real landmarks to image-position words (top, bottom, left, right, corner, centre). "
            'Answer with JSON only: {"text": "..."}')


def p_multi(cat, n, n_same):
    extra = f" Other {cat} objects that are NOT part of the group are in thin cyan." if n_same > n else ""
    return (AERIAL + f"Image 1 is the whole tile with a group of {n} {cat} objects outlined in red; image 2 is a zoomed view of the group.{extra} "
            + NO_MARK + f"Write ONE referring phrase (6-30 words, starting with \"the\", plural) that refers to exactly these {n} objects "
            "together and to no other object, using a count, a shared attribute or a shared location. "
            'Answer with JSON only: {"text": "...", "possible": true/false (false if no natural phrase can single out exactly this group)}')


def p_zero_hard(src):
    return (AERIAL + "Image 1 is the whole tile with one object outlined in red; image 2 is a zoomed view of it. " + NO_MARK +
            f'This phrase describes the red object: "{src}". Rewrite it by changing exactly ONE detail, an attribute (colour, size, '
            "shape, state) or a relation (which landmark it is next to, which side), so that the new phrase fits NO object in the tile, "
            "while staying plausible and keeping the object word and everything else. "
            'Answer with JSON only: {"text": "...", "changed": "attribute" or "relation", "what": "old -> new"}')


def p_zero_easy(absent):
    return (AERIAL + "Write ONE plausible referring phrase (6-25 words, a noun phrase starting with \"the\") for an object that is NOT in this "
            "image, so that a careful reader would answer that nothing matches. Use one of these categories, none of which appears here: "
            + ", ".join(absent) + ". Anchor it to something that IS visible (a road, a building, a field...). "
            'Answer with JSON only: {"text": "...", "category": "the category you used"}')


def p_exists(text):
    return (AERIAL + f"Read this referring phrase: \"{text}\". Is there an object in the image that fits it? Look carefully. "
            'Answer with JSON only: {"exists": true/false, "why": "a few words"}')


def p_check(text, n, several):
    head = ("These are overhead aerial images. Image 1 is the clean scene. Image 2 is the same scene with " + str(n) +
            " candidate objects outlined in yellow and numbered. Read this referring phrase: \"" + text + "\". ")
    if several:     # multi-target sentences
        return (head + "Which numbered objects does it refer to? It may refer to several objects, to one, or to none "
                "(answer none if nothing in the scene fits every detail). " + 'Answer with JSON only: {"ids": [numbers], "why": "a few words"}')
    return (head + "It refers to ONE single object. Which number is it? Pick exactly one number, the object that fits every detail best, "
            "or answer none if no object fits every detail. " + 'Answer with JSON only: {"id": a number or null, "why": "a few words"}')


def p_repair(e, why, typ=None, name=None):
    k = e["kind"]
    lo, hi = LEN["complex" if k == "zero_hard" else k]
    if k == "zero_hard":
        task = (f"Change a DIFFERENT single detail of the original phrase \"{e['edited_from']}\" so that NOTHING in the tile fits, keeping "
                'the object word. Answer with JSON only: {"text": "...", "changed": "attribute" or "relation", "what": "old -> new"}')
    elif k == "multi":
        task = (f"Write ONE better phrase ({lo}-{hi} words, a noun phrase starting with \"the\") for exactly the red objects together and no "
                'other object. Answer with JSON only: {"text": "..."}')
    elif k == "zero_easy":
        return (AERIAL + f"Your earlier phrase was: \"{e['text']}\". It does not work: {why}. Write ONE new referring phrase ({lo}-{hi} words, "
                f"a noun phrase starting with \"the\") for a {e.get('category')} that is NOT in this image, anchored to something that is visible. "
                "Never mention the image itself. " + 'Answer with JSON only: {"text": "..."}')
    else:
        t = f" It must {TYPE_HELP[typ]}." if typ else ""
        task = (f"Write ONE better referring phrase ({lo}-{hi} words, starting with \"the\", containing the word \"{name}\") that fits ONLY the "
                f"red object.{t} " + 'Answer with JSON only: {"text": "..."}')
    return (AERIAL + "Image 1 shows the target(s) outlined in red (other objects of the same kind in thin cyan), image 2 is a zoomed view. "
            + NO_MARK + f"Your earlier phrase was: \"{e['text']}\". It does not work: {why}. The new phrase must be clearly different. " + task)


# ---------------------------------------------------------------- rules
def words(s):
    return re.findall(r"[A-Za-z0-9'-]+", s.lower())


def filters(e, cat, fine=None):
    probs, w, kind = [], words(e["text"]), e["kind"]
    lo, hi = LEN.get("complex" if kind == "zero_hard" else kind, (5, 40))
    if not lo <= len(w) <= hi:
        probs.append(f"length {len(w)} words (want {lo}-{hi})")
    txt = " " + " ".join(w) + " "
    if cat:
        if fine:
            if not all(f" {x} " in txt for x in words(fine)):
                probs.append(f"fine name '{fine}' missing")
            par = [p for p in PARENT.get(cat, []) if f" {p} " in txt]
            if par:
                probs.append(f"uses the general word '{par[0]}' with a fine name")
        elif not any(f" {x} " in txt for x in cat_words(cat)):
            probs.append(f"category word '{cat}' missing")
    if re.search(MARKER, e["text"], re.I):
        probs.append("mentions the outline / box")
    if re.search(IMAGE_REF, e["text"], re.I):
        probs.append("mentions the image itself")
    if not re.match(r"\s*the\b", e["text"], re.I):
        probs.append("does not start with 'the'")
    e["abs_pos"] = bool(re.search(ABS_POS, e["text"], re.I))
    return probs


def name_matches(name, cat):
    w = set(words(name or ""))
    return bool(w & cat_words(cat)) or any(x in (name or "").lower() for x in cat_words(cat) if len(x) > 4)


# ---------------------------------------------------------------- the worker
class Tile:
    def __init__(self, a, plan_cats):
        self.a, self.tid = a, a["image_id"]
        self._im = None
        self.objs = a["objects"]
        self.by_id = {o["obj_id"]: o for o in self.objs}
        self.plan_cats = plan_cats
        p = os.path.join(OUT, self.tid + ".json")
        self.rec = json.load(open(p)) if os.path.exists(p) else None
        if not self.rec or self.rec.get("plan_version") != PLAN_VERSION:
            self.rec = dict(image_id=self.tid, source=a.get("source"), gsd_m=a.get("gsd_m"), plan_version=PLAN_VERSION, writer=WRITER,
                            call_plan=CALL_PLAN, objects={}, expressions=[], tile_tasks={})
        self.sync()

    @property
    def im(self):
        if self._im is None:
            self._im = Image.open(os.path.join(TILES, self.a["file"])).convert("RGB")
        return self._im

    # keep what is still valid after a human edit of the tile
    def sync(self):
        r = self.rec
        if r.get("review_updated") == self.a["review"].get("updated"):
            return
        if not r["objects"] and not r["expressions"]:          # nothing written yet: no file until there is work
            r["review_updated"] = self.a["review"].get("updated")
            return
        cur = {str(o["obj_id"]): sig(o) for o in self.objs}
        changed = {k for k, v in r["objects"].items() if cur.get(k) != v.get("sig")}
        for k in changed:
            r["objects"].pop(k, None)
        bad = lambda e: any(str(t) in changed or str(t) not in cur for t in (e.get("targets") or []) + (e.get("edited_from_targets") or []))
        r["expressions"] = [e for e in r["expressions"] if not bad(e)]
        for k in ("multi", "zero"):
            if k in r["tile_tasks"] and not any(e["expr_id"] == ("m1" if k == "multi" else "z1") for e in r["expressions"]):
                r["tile_tasks"].pop(k)
        r["review_updated"] = self.a["review"].get("updated")
        r.pop("complete", None); r.pop("phase1_done", None)   # the tile changed: finish it again
        self.save()

    def save(self):
        p = os.path.join(OUT, self.tid + ".json")
        self.rec["written"] = time.strftime("%F %T")
        json.dump(self.rec, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)

    def same_cat(self, c, excl):
        return {o["obj_id"] for o in self.objs if o["category"] == c and o["obj_id"] not in excl}

    # which objects are planned (phase 1): per planned category, the first object that is SEEN, largest first
    def planned_queue(self):
        cats = list(self.plan_cats or {})
        if not cats:   # tile not in the selection: up to PER_TILE distinct categories, rarest in the tile first
            cnt = {}
            for o in self.objs:
                cnt[o["category"]] = cnt.get(o["category"], 0) + 1
            cats = sorted(cnt, key=lambda c: (cnt[c], c))[:PER_TILE]
        return cats[:PER_TILE]

    def phase1_left(self):
        r = self.rec
        for c in self.planned_queue():
            tried = [v for v in r["objects"].values() if v.get("planned") and v["category"] == c]
            if not any(v.get("status") == "seen" for v in tried) and len(tried) < MAX_TRIES and \
               any(o["category"] == c and str(o["obj_id"]) not in r["objects"] for o in self.objs):
                return True
        return False

    def tile_left(self):
        return TILE_SENTENCES and ("multi" not in self.rec["tile_tasks"] or "zero" not in self.rec["tile_tasks"])

    def phase2_left(self):
        return [o for o in self.objs if str(o["obj_id"]) not in self.rec["objects"]]


class Writer:
    def __init__(self, log):
        self.V = VLM(WRITER)
        self.log = log
        self.types = self.type_counts()

    @staticmethod
    def type_counts():
        c = {t: 0 for t in TYPE_MIX}
        for f in glob.glob(os.path.join(OUT, "*.json")):
            for e in json.load(open(f)).get("expressions", []):
                if e.get("kind") == "complex" and e.get("expr_type") in c:
                    c[e["expr_type"]] += 1
        return c

    def pick_type(self, n_same):
        types = [t for t in TYPE_MIX if t != "comparative" or n_same >= 1]
        tot = sum(self.types.values()) + 1
        t = max(types, key=lambda t: TYPE_MIX[t] - self.types[t] / tot)
        self.types[t] += 1
        return t

    # ---- step 1-3: does Qwen see the object?
    def see(self, T, o):
        """One blind look at the object (no category given): its colour, shape, state and surroundings are passed to the
        writing calls as facts. This never blocks writing: every object gets its two sentences. When the blind name does
        not fit the category, the facts are not passed on (they may be about something else)."""
        red, _ = zoom(T.im, T.objs, {o["obj_id"]})
        s = self.V.json([red], p_see_name(), want="name") or {}
        res = dict(name=s.get("name"), colour=s.get("colour"), shape=s.get("shape"), state=s.get("state"),
                   surroundings=s.get("surroundings"), clear=s.get("clear") is not False)
        res["name_match"] = name_matches(res["name"], o["category"])
        res["seen"], res["why_not"] = True, None
        return res

    # ---- check + repair of one sentence
    def check(self, T, e):
        cat = e.get("category")
        if e["kind"] == "zero_easy":
            r = self.V.json([T.im], p_exists(e["text"]), max_new_tokens=200, want="exists") or {}
            ok = r.get("exists") is False
            e["check"] = dict(ok=ok, picked=[] if ok else None, exists=r.get("exists"), why=r.get("why"), model=WRITER)
            return
        same = [o for o in T.objs if o["category"] == cat]
        ref = e["targets"] or e.get("edited_from_targets") or []
        if ref and len(same) > 30:
            c0 = np.mean([centre(T.by_id[i]) for i in ref], 0)
            same = sorted(same, key=lambda o: math.dist(centre(o), c0))[:30]
        if not same:
            e["check"] = dict(ok=e["n_type"] == "zero", picked=[], why="no candidates", model=WRITER)
            return
        m, num = numbered(T.im, T.objs, {o["obj_id"] for o in same})
        several = e["n_type"] == "multi"
        if several:
            r = self.V.json([T.im, m], p_check(e["text"], len(num), True), max_new_tokens=200, want="ids") or {}
            ids = r.get("ids") if isinstance(r.get("ids"), list) else None
        else:           # single and zero-target: one number or none
            r = self.V.json([T.im, m], p_check(e["text"], len(num), False), max_new_tokens=200, want="id") or {}
            v = r.get("id")
            if isinstance(v, list):
                v = v[0] if len(v) == 1 else None
            if isinstance(v, str) and v.strip().isdigit():
                v = int(v)
            ids = [v] if isinstance(v, int) else ([] if "id" in r and v is None else None)
        picked = sorted(num[k] for k in ids if isinstance(k, int) and k in num) if ids is not None else None
        e["check"] = dict(ok=picked is not None and set(picked) == set(e["targets"]), picked=picked, why=r.get("why"), model=WRITER,
                          n_candidates=len(num), one_pick=not several)

    @staticmethod
    def failure(e):
        c = e["check"]
        if e["problems"]:
            return "it breaks these rules: " + "; ".join(e["problems"])
        if e["n_type"] == "zero":
            return "a careful reader still found an object in the tile that fits it"
        if c.get("picked") is None:
            return "a reader could not tell which object it means"
        if not c["picked"]:
            return "a reader found nothing in the tile that fits it"
        extra, miss = len(set(c["picked"]) - set(e["targets"])), len(set(e["targets"]) - set(c["picked"]))
        return ("a reader who did not know the answer picked " + (f"{extra} other object(s) as well" if extra else "") +
                (" and " if extra and miss else "") + (f"missed {miss} of the targets" if miss else "")).strip()

    def finish(self, T, e, imgs, typ=None, name=None, fine=None):
        """rules + check, then up to REPAIRS one-sentence repairs."""
        e["problems"] = filters(e, e.get("category"), fine)
        self.check(T, e)
        for _ in range(REPAIRS):
            if e["check"]["ok"] and not e["problems"]:
                break
            r = self.V.json(imgs, p_repair(e, self.failure(e), typ, name), want="text") or {}
            new = (r.get("text") or "").strip() if isinstance(r.get("text"), str) else ""
            if not new or new.lower() in {e["text"].lower()} | {x["text"].lower() for x in e.get("attempts", [])}:
                break
            e.setdefault("attempts", []).append(dict(text=e["text"], problems=e["problems"], check=e["check"]))
            e["text"] = new
            if e["kind"] == "zero_hard":
                e.update(changed=r.get("changed"), what=r.get("what"))
            e["problems"] = filters(e, e.get("category"), fine)
            if e["kind"] == "zero_hard" and e["text"].lower() == e["edited_from"].lower():
                e["problems"].append("identical to the source sentence")
            self.check(T, e)
        return e

    def recheck(self, T):
        """sentences about one object (or none) checked before the one-pick rule: check again, repair if needed."""
        n = 0
        vp = os.path.join(ROOT, "data", "expressions_verified", T.tid + ".json")
        decided = set(json.load(open(vp))) if os.path.exists(vp) else set()
        for e in T.rec["expressions"]:
            if e["n_type"] == "multi" or e.get("check", {}).get("one_pick") or e["kind"] == "zero_easy":
                continue
            if e["expr_id"] in decided:          # never change a sentence the human already kept / edited / rejected
                e["check"]["one_pick"] = "kept: decided by the reviewer"
                continue
            tg = set(e["targets"] or e.get("edited_from_targets") or [])
            if not tg or not all(t in T.by_id for t in tg):
                continue
            cat = e.get("category")
            imgs = [marked(T.im, T.objs, tg, T.same_cat(cat, tg) if e["targets"] else set()), zoom(T.im, T.objs, tg)[0]]
            name = e.get("fine_name") or PROMPT_WORD.get(cat, cat)
            self.finish(T, e, imgs, e.get("expr_type"), name, e.get("fine_name"))
            n += 1
        if n:
            T.save()
            self.log(f"  {T.tid}: {n} sentences checked again with the one-pick rule")

    def put(self, T, e):
        T.rec["expressions"] = [x for x in T.rec["expressions"] if x["expr_id"] != e["expr_id"]] + [e]

    # ---- one object: see, fine name, simple, complex (each one call), checks
    def do_object(self, T, o, planned):
        t0, c0 = time.time(), self.V.calls
        oid, cat = o["obj_id"], o["category"]
        see = self.see(T, o)
        st = dict(sig=sig(o), category=cat, planned=planned, see=see, status="seen" if see["seen"] else "not_seen")
        T.rec["objects"][str(oid)] = st
        if not see["seen"]:
            st["calls"] = self.V.calls - c0
            T.save()
            self.log(f"  {T.tid} obj {oid} ({cat}): NOT SEEN ({see['why_not']}; called it '{see['name']}'), {st['calls']} calls")
            return
        tg = {oid}
        others = T.same_cat(cat, tg)
        imgs = [marked(T.im, T.objs, tg, others), zoom(T.im, T.objs, tg)[0]]
        fine = None
        if cat in PARENT and not (planned and T.plan_cats.get(cat) == "B"):
            f = (self.V.json([imgs[1]], p_fine(cat), want="fine_name") or {}).get("fine_name")
            if isinstance(f, str) and f.strip() and f.strip().lower() not in PARENT[cat] and f.strip().lower() not in ("null", "none"):
                fine = f.strip().lower()
        st["fine_name"] = fine
        lvl = "fine" if fine else B.VOCAB[cat][0]
        name = fine or PROMPT_WORD.get(cat, cat)
        base = dict(targets=[oid], n_type="single", category=cat, cat_level=lvl, fine_name=fine, block="C" if lvl in ("fine", "novel") else "B",
                    n_same_class=len(others), planned=planned, seen=see)
        for kind in ("simple", "complex"):
            typ = self.pick_type(len(others)) if kind == "complex" else None
            p = p_simple(cat, name, len(others), see) if kind == "simple" else p_complex(cat, name, len(others), see, typ)
            r = self.V.json(imgs, p, want="text") or {}
            if not isinstance(r.get("text"), str) or not r["text"].strip():
                continue
            e = dict(base, expr_id=f"{oid}{kind[0]}", kind=kind, complexity=kind, text=r["text"].strip())
            if typ:
                e["expr_type"] = typ
            self.finish(T, e, imgs, typ, name, fine)
            if fine and any("general word" in p_ or "fine name" in p_ for p_ in e["problems"]):
                e.update(fine_dropped=fine)        # the fine name did not stick: the human decides
            self.put(T, e)
        st["calls"] = self.V.calls - c0
        T.save()
        E = [x for x in T.rec["expressions"] if x["targets"] == [oid]]
        self.log(f"  {T.tid} obj {oid} ({cat}{', ' + fine if fine else ''}): {sum(x['check']['ok'] and not x['problems'] for x in E)}/{len(E)} "
                 f"sentences pass, {st['calls']} calls, {time.time() - t0:.0f}s")

    # ---- tile-level: multi and zero
    def do_multi(self, T, rng):
        groups = []
        W, H = T.a["size"]
        for c in sorted({o["category"] for o in T.objs}):
            os_ = [o for o in T.objs if o["category"] == c]
            seen = [o for o in os_ if T.rec["objects"].get(str(o["obj_id"]), {}).get("status") != "not_seen"]
            if len(os_) >= 2 and len(seen) >= 2:
                groups.append((c, os_, seen))
        T.rec["tile_tasks"]["multi"] = dict(done=True)
        if not groups:
            T.save(); return
        c, os_, us = rng.choice(groups)
        if 2 <= len(os_) <= 6 and rng.random() < 0.7:
            tg = os_
        else:
            seed = rng.choice(us)
            tg = sorted(us, key=lambda o: math.dist(centre(o), centre(seed)))[:rng.randint(2, min(4, len(us)))]
        ids = sorted(o["obj_id"] for o in tg)
        others = T.same_cat(c, set(ids))
        imgs = [marked(T.im, T.objs, set(ids), others), zoom(T.im, T.objs, set(ids), factor=2.0)[0]]
        r = self.V.json(imgs, p_multi(c, len(ids), len(os_)), want="text") or {}
        if isinstance(r.get("text"), str) and r["text"].strip() and r.get("possible", True):
            e = dict(expr_id="m1", kind="multi", targets=ids, n_type="multi", complexity="complex", category=c, cat_level=B.VOCAB[c][0],
                     block="G", text=r["text"].strip(), n_same_class=len(os_))
            self.finish(T, e, imgs)
            self.put(T, e)
        T.save()

    def do_zero(self, T, rng):
        T.rec["tile_tasks"]["zero"] = dict(done=True)
        good = [e for e in T.rec["expressions"] if e["kind"] == "complex" and e["check"]["ok"] and not e["problems"]]
        srcs = [e for e in good if e.get("planned")] or good
        if srcs and rng.random() < P_ZERO_HARD:
            src = rng.choice(srcs)
            tg = set(src["targets"])
            imgs = [marked(T.im, T.objs, tg, set()), zoom(T.im, T.objs, tg)[0]]
            r = self.V.json(imgs, p_zero_hard(src["text"]), want="text") or {}
            if isinstance(r.get("text"), str) and r["text"].strip():
                e = dict(expr_id="z1", kind="zero_hard", targets=[], n_type="zero", zero_kind="hard", complexity="complex",
                         category=src["category"], block="G", text=r["text"].strip(), edited_from=src["text"],
                         edited_from_targets=src["targets"], changed=r.get("changed"), what=r.get("what"))
                self.finish(T, e, imgs, fine=src.get("fine_name"))
                if e["text"].lower() == src["text"].lower():
                    e["problems"].append("identical to the source sentence")
                self.put(T, e)
        else:
            absent = [c for c in B.VOCAB if c not in {o["category"] for o in T.objs}]
            r = self.V.json([T.im], p_zero_easy(absent), want="text") or {}
            if isinstance(r.get("text"), str) and r["text"].strip():
                c = r.get("category")
                e = dict(expr_id="z1", kind="zero_easy", targets=[], n_type="zero", zero_kind="easy", complexity="simple",
                         category=c, block="G", text=r["text"].strip())
                self.finish(T, e, [T.im])
                if c not in absent:
                    e["problems"].append(f"category '{c}' is not one of the absent ones")
                self.put(T, e)
        T.save()

    def tile_sentences(self, T):
        rng = random.Random(T.tid)
        if TILE_SENTENCES and "multi" not in T.rec["tile_tasks"]:
            self.do_multi(T, rng)
        if TILE_SENTENCES and "zero" not in T.rec["tile_tasks"]:
            self.do_zero(T, rng)

    # ---- phase 1 for one tile
    def phase1(self, T):
        t0, c0 = time.time(), self.V.calls
        rng = random.Random(T.tid)
        for c in T.planned_queue():
            if any(v.get("planned") and v["category"] == c and v.get("status") == "seen" for v in T.rec["objects"].values()):
                continue
            cand = sorted([o for o in T.objs if o["category"] == c and str(o["obj_id"]) not in T.rec["objects"]],
                          key=lambda o: -(o["hbb"][2] * o["hbb"][3]))
            n_tried = sum(1 for v in T.rec["objects"].values() if v.get("planned") and v["category"] == c)
            for o in cand[:max(0, MAX_TRIES - n_tried)]:   # try objects of the category, largest first, until one is seen
                self.do_object(T, o, planned=True)
                if T.rec["objects"][str(o["obj_id"])]["status"] == "seen":
                    break
        T.rec["phase1_done"] = time.strftime("%F %T")
        T.save()
        E = T.rec["expressions"]
        self.log(f"PHASE 1 {T.tid}: {len(E)} sentences, {sum(e['check']['ok'] and not e['problems'] for e in E)} pass rules + check, "
                 f"{self.V.calls - c0} calls, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- driver
def run(a, log):
    """Whole tiles, the most recently marked done first (so a tile you just finished is next), every object of it,
    then the tile is marked complete and appears in the review tool."""
    W = Writer(log)
    failed = set()
    while True:
        sel = selection()
        tiles = [load_tile(t) for t in a.tiles] if a.tiles else done_tiles()[::-1]
        did = False
        for x in tiles:
            if x["image_id"] in failed:
                continue
            T = Tile(x, sel.get(x["image_id"], {}))
            if T.rec.get("complete") and not T.phase1_left() and not T.tile_left() and all(e["n_type"] == "multi" or e["kind"] == "zero_easy" or e.get("check", {}).get("one_pick")
                                             for e in T.rec["expressions"]):
                continue
            try:
                t0, c0 = time.time(), W.V.calls
                if T.phase1_left():
                    W.phase1(T)
                if not a.phase1_only:
                    for o in T.phase2_left():
                        W.do_object(T, o, planned=False)
                    W.tile_sentences(T)           # multi + zero last, so every object's sentences can be used
                    W.recheck(T)
                    T.rec["complete"] = time.strftime("%F %T")
                    T.save()
                    E = T.rec["expressions"]; O = T.rec["objects"].values()
                    log(f"COMPLETE {T.tid}: {len(T.objs)} objects ({sum(v['status'] == 'seen' for v in O)} seen), {len(E)} sentences, "
                        f"{sum(e['check']['ok'] and not e['problems'] for e in E)} pass rules + check, {W.V.calls - c0} calls, {time.time() - t0:.0f}s")
            except Exception as ex:                         # one bad tile must not stop the watcher
                import traceback
                failed.add(x["image_id"]); log(f"ERROR on {x['image_id']} (skipped until restart): {ex!r}\n{traceback.format_exc()}")
            did = True
            break                                           # look again: a newer done tile goes next
        if did and not (a.phase1_only and a.tiles):
            continue
        if not a.watch:
            break
        time.sleep(a.every)


def stats():
    from collections import Counter
    R = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "*.json"))]
    E = [e for r in R for e in r["expressions"]]
    O = [v for r in R for v in r["objects"].values()]
    print(f"{len(R)} tiles, {sum('phase1_done' in r for r in R)} with phase 1 done; objects looked at {len(O)}, seen {sum(v['status'] == 'seen' for v in O)}")
    print("not seen because:", Counter(v["see"]["why_not"] for v in O if v["status"] != "seen").most_common(5))
    print(f"{len(E)} sentences; by kind {dict(Counter(e['kind'] for e in E))}")
    ok = [e for e in E if e["check"]["ok"] and not e["problems"]]
    print(f"pass rules + check: {len(ok)}/{len(E)}; planned objects only: "
          f"{sum(1 for e in ok if e.get('planned'))}/{sum(1 for e in E if e.get('planned'))}")
    for k in ("simple", "complex", "multi", "zero_hard", "zero_easy"):
        x = [e for e in E if e["kind"] == k]
        if x:
            print(f"  {k}: {sum(e['check']['ok'] and not e['problems'] for e in x)}/{len(x)}")
    cx = [e for e in E if e["kind"] == "complex"]
    if cx:
        print("complex types:", dict(Counter(e.get("expr_type") for e in cx)), f"abs-position {sum(e['abs_pos'] for e in cx)}/{len(cx)}")
    print("problems:", Counter(p.split(" (")[0].split(" '")[0] for e in E for p in e["problems"]).most_common(6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "stats"])
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--phase1-only", action="store_true", help="skip the non-planned objects (testing)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "stats":
        return stats()
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)  # noqa: E731
    open(os.path.join(ROOT, "data", "logs", "sentences.pid"), "w").write(str(os.getpid()))
    run(a, log)


if __name__ == "__main__":
    main()
