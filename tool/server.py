"""RSVG-Shift review tool: a human checks every tile's annotations (category, upright box, rotated box, mask) and marks
the tile "done" when satisfied. Also runs the SAM vs manual comparison (tool/study.py).

Reads  : data/tiles/manifest.jsonl, data/boxes_sam3/<id>.json (SAM 3 output, never modified)
Writes : data/review_boxes_sam3/<id>.json (the human-reviewed copy), data/thumbs/, data/export/
SAM 2 click-to-segment is loaded on the first use (GPU --gpu); it is switched off on the "manual" comparison tiles.
The old all-in-one tool (dashboard, map, validation tab) is in tool/archive/.

Run:  tool/start.sh   ->  http://127.0.0.1:8765
"""
import argparse, base64, glob, hashlib, io, json, os, sys, threading, time
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pycocotools import mask as mask_util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
import boxes as B  # noqa: E402  (VOCAB, mask_geometry, rle, SAM 2 wrapper)
import study as S  # noqa: E402
import size_filter as SF  # noqa: E402  (boxes far too big for their label)
from map_context import context_of  # noqa: E402

TILES = os.path.join(ROOT, "data", "tiles")
BOXES = os.path.join(ROOT, "data", "boxes_sam3")
REVIEW, THUMBS, EXPORT = (os.path.join(ROOT, "data", d) for d in ("review_boxes_sam3", "thumbs", "export"))
for d in (REVIEW, THUMBS, EXPORT):
    os.makedirs(d, exist_ok=True)
SHOW_T = 0.5          # SAM 3 objects at or above this score open as objects; 0.35-0.5 open as dashed suggestions
STATUSES = ("to review", "in progress", "done", "rejected")

app = FastAPI()
ARGS = None

# Access from other machines (--host 0.0.0.0): HTTP Basic login from TOOL_AUTH="user:password" (never in the repo);
# requests from this machine (incl. Tailscale serve) need none. The reviewer name comes from the page (X-Reviewer header).
import base64 as _b64, contextvars, secrets, urllib.parse
from fastapi import Request
from fastapi.responses import Response
_reviewer = contextvars.ContextVar("reviewer", default=None)
_second = contextvars.ContextVar("second", default=None)   # login name of a second annotator (agreement study), else None


@app.middleware("http")
async def _auth(request: Request, call_next):
    cred = os.environ.get("TOOL_AUTH")
    local = (request.client.host if request.client else "") in ("127.0.0.1", "::1")
    if ARGS and ARGS.second_port and request.scope.get("server", (None, None))[1] == ARGS.second_port:
        local = False   # the second annotator's port (e.g. his own Tailscale serve link): always login + second-annotator mode
    main = False
    if cred and not local:
        h, ok, given = request.headers.get("authorization", ""), False, ""
        if h.lower().startswith("basic "):
            try:
                given = _b64.b64decode(h[6:]).decode()
            except Exception:
                given = ""
        mcred = os.environ.get("TOOL_AUTH_MAIN")   # the main reviewer's own login (full view) from other machines
        on_second = bool(ARGS and ARGS.second_port and request.scope.get("server", (None, None))[1] == ARGS.second_port)
        if mcred and given and not on_second and secrets.compare_digest(given, mcred):
            ok = main = True
        elif given:
            ok = secrets.compare_digest(given, cred)
        if not ok:
            return Response("login required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="RSVG review"'})
    name = urllib.parse.unquote(request.headers.get("x-reviewer", "")).strip()[:40]
    _reviewer.set(name or None)
    _second.set(cred.split(":", 1)[0] if cred and not local and not main else None)
    if _second.get() and request.method == "POST" and not (request.url.path.endswith(("/save", "/reset"))
                                                            or request.url.path in ("/api/sam", "/api/fit")):
        return Response("not available to the second annotator", status_code=403)
    return await call_next(request)


def reviewer():
    return _second.get() or _reviewer.get() or os.environ.get("USER", "?")


def rdir():
    """where reviews are read and written: the main copy, or data/review_boxes_<name> for a second annotator, who
    re-annotates the main reviewer's done tiles from the SAM proposals and never sees or changes the main copy"""
    n = _second.get()
    if not n:
        return REVIEW
    d = os.path.join(ROOT, "data", f"review_boxes_{n}")
    os.makedirs(d, exist_ok=True)
    return d
_cache = {}


def cached(path, loader):
    """Re-load a file only when its mtime changes."""
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    hit = _cache.get(path)
    if hit and hit[0] == mt:
        return hit[1]
    v = loader(path)
    _cache[path] = (mt, v)
    return v


def jload(p):
    return json.load(open(p))


_man = {}


def manifest():
    """Tiles that have SAM 3 boxes. Rebuilt only when the manifest or the boxes folder changes (it is called per tile)."""
    key = tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (os.path.join(TILES, "manifest.jsonl"), BOXES))
    if _man.get("key") != key:
        rows = cached(os.path.join(TILES, "manifest.jsonl"), lambda p: [json.loads(l) for l in open(p) if l.strip()]) or []
        have = set(os.listdir(BOXES))
        _man.update(key=key, rows=[r for r in rows if r["id"] + ".json" in have])
        _man["by_id"] = {r["id"]: r for r in _man["rows"]}
    return _man["rows"]


def rec_of(tid):
    manifest()
    r = _man["by_id"].get(tid)
    if r is None:
        raise HTTPException(404, "unknown tile")
    return r


def raw(tid):
    return jload(os.path.join(BOXES, tid + ".json"))


def review(tid):
    p = os.path.join(rdir(), tid + ".json")
    return jload(p) if os.path.exists(p) else None


def gsd_of(tid):
    manifest()
    r = _man["by_id"].get(tid)
    return r and r.get("gsd_m")


def dismissed(a, gsd):
    """SAM 3 objects (score >= 0.35) that are far too big for their label -> {obj_id: reason}."""
    objs = a["objects"]
    why = SF.reasons([(o["category"], SF.length_px(box=xyxy_of(o), obb=o.get("obb"))) for o in objs], gsd)
    return {o["obj_id"]: w for o, w in zip(objs, why) if w}


def xyxy_of(o):
    x, y, w, h = o["hbb"]
    return [x, y, x + w, y + h]


def _summ(p):
    a = jload(p)
    if "review" in a:
        objs = a["objects"]
    else:
        gone = dismissed(a, gsd_of(a["image_id"]))
        objs = [o for o in a["objects"] if o["score"] >= SHOW_T and o["obj_id"] not in gone]
    cats = {}
    for o in objs:
        cats[o["category"]] = cats.get(o["category"], 0) + 1
    return dict(n=len(objs), cats=cats, few=not a.get("gate2_det", True), review=a.get("review"), bv=a.get("boxes_version", 1))


def summ(tid):
    """Small cached summary: the review copy if there is one, else the SAM 3 output."""
    return cached(os.path.join(rdir(), tid + ".json"), _summ) or cached(os.path.join(BOXES, tid + ".json"), _summ)


def study():
    return cached(S.OUT, lambda p: S.load(BOXES)) or S.load(BOXES)


def arm(tid):
    return S.arms(study()).get(tid)


# ---------------- masks: full-size bool <-> cropped PNG {x, y, png} ----------------
def rle_mask(r):
    return mask_util.decode(dict(size=r["size"], counts=r["counts"].encode())).astype(bool)


def mask_crop_png(m):
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    a = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    a[m[y0:y1, x0:x1]] = 255
    buf = io.BytesIO()
    Image.fromarray(a, "RGBA").save(buf, "PNG", optimize=True)
    return dict(x=int(x0), y=int(y0), png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())


def png_crop_mask(d, W, H):
    full = np.zeros((H, W), bool)
    if not d:
        return full
    a = np.array(Image.open(io.BytesIO(base64.b64decode(d["png"].split(",", 1)[1]))).convert("RGBA"))[..., 3] > 127
    x, y = int(round(d["x"])), int(round(d["y"]))
    sx0, sy0 = max(0, -x), max(0, -y)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + a.shape[1]), min(H, y + a.shape[0])
    if x1 > x0 and y1 > y0:
        full[y0:y1, x0:x1] = a[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    return full


def obj_out(o, src_id, suggested=False):
    m = rle_mask(o["mask"]) if o.get("mask") else None
    return dict(obj_id=o.get("obj_id"), src_id=src_id, category=o["category"], score=o.get("score"), hbb=o["hbb"], obb=o.get("obb"),
                mask=mask_crop_png(m) if m is not None else None, suggested=suggested)


# ---------------- benchmark selection (scripts/select_tiles.py) ----------------
SELECTION = os.path.join(ROOT, "data", "selection", "benchmark_tiles.json")


def selection():
    d = cached(SELECTION, jload) or {"tiles": []}
    return {t["id"]: t for t in d["tiles"]}


# ---------------- tile status ----------------
def tile_row(r):
    s, ar = summ(r["id"]), arm(r["id"])
    rv = s["review"]
    hide = ar == "manual" and not rv          # a manual comparison tile shows nothing of SAM before it is annotated
    return dict(id=r["id"], source=r["source"], region=r["region"], status=rv["status"] if rv else "to review",
                n_objects=0 if hide else s["n"], seconds=round(rv.get("active_seconds", 0)) if rv else 0,
                cats={} if hide else s["cats"], arm=ar, few=cached(os.path.join(BOXES, r["id"] + ".json"), _summ)["few"],
                zoom=cached(os.path.join(BOXES, r["id"] + ".json"), _summ)["bv"] >= 2,
                bench=(selection().get(r["id"]) or {}).get("rank"),
                plan=[p["category"] for p in (selection().get(r["id"]) or {}).get("plan", [])])


# ---------------- pages and API ----------------
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(open(os.path.join(HERE, "index.html")).read(), headers={"Cache-Control": "no-cache"})   # always the latest page


@app.get("/api/vocab")
def vocab():
    return [dict(name=c, level=lvl, also=[w for w in ps if w != c]) for c, (lvl, ps) in B.VOCAB.items()]


def main_done(tid):
    a = cached(os.path.join(REVIEW, tid + ".json"), _summ)      # same loader as summ(): the cache is keyed by path
    return bool(a) and (a.get("review") or {}).get("status") == "done"


@app.get("/api/tiles")
def tiles():
    sec = _second.get()
    rows = [tile_row(r) for r in manifest() if not sec or main_done(r["id"])]
    if sec:
        for r in rows:
            r.update(main_by="hakim", by=sec if r["status"] == "done" else None)
    count = {s: 0 for s in STATUSES}
    for r in rows:
        count[r["status"]] = count.get(r["status"], 0) + 1
    return dict(rows=rows, count=count, total=len(rows), map_context=not sec)


OPENED = os.path.join(ROOT, "data", "logs", "opened_tiles")


@app.get("/api/tile/{tid}/context")
def tile_context(tid: str):
    # Read provenance only: opening the map must not touch review state or models.
    rec = rec_of(tid)
    if _second.get():   # agreement study: the second annotator works under the main reviewer's conditions (no map)
        raise HTTPException(403, "map context is off for the second annotator")
    return dict(id=tid, source=rec.get("source"), region=rec.get("region"),
                date=rec.get("date"), location=context_of(rec))


@app.get("/api/tile/{tid}")
def tile(tid: str):
    rec = rec_of(tid)
    if _second.get() and not main_done(tid):
        raise HTTPException(403, "only tiles the main reviewer finished")
    try:   # tells scripts/boxes_sam3.py --zoom not to replace the proposals of a tile someone has open
        os.makedirs(OPENED, exist_ok=True); open(os.path.join(OPENED, tid), "w").close()
    except OSError:
        pass
    a, rv, ar = raw(tid), review(tid), arm(tid)
    gone = {}
    if rv:
        objs = [obj_out(o, o.get("src_id")) for o in rv["objects"]]
        info = rv["review"]
        # Autosave keeps unaccepted proposals separate from reviewed objects.
        # Reload their original SAM masks; never turn them into accepted labels.
        if ar != "manual" and info["status"] not in ("done", "rejected"):
            pending = set(rv.get("suggestion_ids", []))
            accepted = {o.get("src_id") for o in rv["objects"]}
            objs.extend(obj_out(o, o["obj_id"], True) for o in a["objects"]
                        if o["obj_id"] in pending and o["obj_id"] not in accepted)
    elif ar == "manual":
        objs, info = [], dict(status="to review", note="", active_seconds=0)
    else:
        gone = dismissed(a, rec["gsd_m"])
        objs = [obj_out(o, o["obj_id"], o["score"] < SHOW_T) for o in a["objects"] if o["obj_id"] not in gone]
        info = dict(status="to review", note="", active_seconds=0)
    dis = [dict(obj_out(o, o["obj_id"], True), reason=gone[o["obj_id"]]) for o in a["objects"] if o["obj_id"] in gone]
    W, H = a.get("size", [800, 800])
    return dict(id=tid, image=f"/img/{rec['file']}", size=[W, H], source=rec["source"], region=rec["region"],
                gsd_m=rec["gsd_m"], arm=ar, sam_allowed=ar != "manual", objects=objs, review=info, dismissed=dis)


def same(a, b, tol=0.6):
    return a is not None and b is not None and len(a) == len(b) and all(
        abs(x - y) <= tol for x, y in zip(np.ravel(a), np.ravel(b)))


@app.post("/api/tile/{tid}/save")
def save(tid: str, body: dict):
    rec, a = rec_of(tid), raw(tid)
    W, H = a.get("size", [800, 800])
    by_id = {o["obj_id"]: o for o in a["objects"]}
    objs, diff = [], dict(unchanged=0, edited=0, added=0)
    for o in body.get("objects", []):
        if o["category"] not in B.VOCAB:
            raise HTTPException(400, f"unknown category {o['category']}")
        m = png_crop_mask(o.get("mask"), W, H)
        r = B.rle(m) if m.any() else None
        src = by_id.get(o.get("src_id"))
        if src is None:
            change = "added"
        elif (src["category"] == o["category"] and same(src["hbb"], o["hbb"]) and same(src["obb"], o["obb"])
              and (src.get("mask") or {}).get("counts") == (r or {}).get("counts")):
            change = "unchanged"
        else:
            change = "edited"
        diff[change] += 1
        objs.append(dict(obj_id=len(objs) + 1, src_id=o.get("src_id") if src else None, category=o["category"],
                         cat_level=B.VOCAB[o["category"]][0], score=src["score"] if src else None,
                         hbb=[round(float(v), 1) for v in o["hbb"]], obb=[[round(float(x), 1), round(float(y), 1)] for x, y in o["obb"]],
                         mask=r, mask_area=int(m.sum()), change=change))
    shown = {o.get("src_id") for o in body.get("objects", [])}
    sam_start = 0 if arm(tid) == "manual" else sum(o["score"] >= SHOW_T for o in a["objects"]) - sum(
        1 for o in a["objects"] if o["score"] >= SHOW_T and o["obj_id"] in dismissed(a, rec["gsd_m"]))
    gone = dismissed(a, rec["gsd_m"])
    diff["deleted"] = sum(1 for o in a["objects"] if o["score"] >= SHOW_T and o["obj_id"] not in shown and o["obj_id"] not in gone) if sam_start else 0
    diff["dismissed_by_size"] = sum(1 for o in a["objects"] if o["score"] >= SHOW_T and o["obj_id"] in gone)
    diff["suggestions_accepted"] = sum(1 for o in objs if o["score"] is not None and o["score"] < SHOW_T)
    prev = (review(tid) or {}).get("review", {})
    st = body.get("status", "in progress")
    if st not in STATUSES:
        raise HTTPException(400, "bad status")
    # IDs are enough: suggestions are immutable until accepted. Their full
    # geometry remains in the raw SAM file, outside reviewed/exported objects.
    pending = set(body.get("suggestion_ids", [])) - shown
    suggestion_ids = [o["obj_id"] for o in a["objects"] if o["obj_id"] in pending]
    if st in ("done", "rejected") or arm(tid) == "manual":
        suggestion_ids = []
    now = time.strftime("%F %T")
    out = dict(image_id=tid, source=rec["source"], region=rec["region"], file=rec["file"], gsd_m=rec["gsd_m"],
               date=rec.get("date"), size=[W, H], objects=objs, n_objects=len(objs), suggestion_ids=suggestion_ids,
               review=dict(status=st, note=body.get("note", ""), arm=arm(tid), reviewer=reviewer(),
                           active_seconds=round(prev.get("active_seconds", 0) + max(0, float(body.get("active_delta", 0))), 1),
                           first_opened=prev.get("first_opened", now), updated=now,
                           done_at=now if st == "done" else prev.get("done_at") if st == prev.get("status") else None,
                           n_saves=prev.get("n_saves", 0) + 1, sam_objects_at_start=sam_start, changes=diff))
    p = os.path.join(rdir(), tid + ".json")
    json.dump(out, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return dict(ok=True, status=st, changes=diff, active_seconds=out["review"]["active_seconds"])


@app.post("/api/tile/{tid}/reset")
def reset(tid: str):
    """Throw away the review and start again from the SAM 3 output (or from empty on a manual comparison tile)."""
    p = os.path.join(rdir(), tid + ".json")
    if os.path.exists(p):
        os.replace(p, os.path.join(rdir(), f".{tid}.reset_{time.strftime('%Y%m%d_%H%M%S')}.json"))  # kept, hidden
    return dict(ok=True)


# ---------------- SAM 2 click / box segmentation, mask -> boxes ----------------
_sam = {"M": None, "lock": threading.Lock()}


def sam():
    with _sam["lock"]:
        if _sam["M"] is None:
            _sam["M"] = B.Models(f"cuda:{ARGS.gpu}", sam=True, detectors=False)
    return _sam["M"]


def geom(m):
    tight, obb, area = B.mask_geometry(m)
    if tight is None:
        return None
    return dict(hbb=[tight[0], tight[1], tight[2] - tight[0], tight[3] - tight[1]], obb=obb, mask_area=area)


@app.post("/api/sam")
def sam_segment(body: dict):
    if arm(body["id"]) == "manual":
        raise HTTPException(403, "SAM is switched off on manual comparison tiles")
    rec = rec_of(body["id"])
    im = Image.open(os.path.join(TILES, rec["file"])).convert("RGB")
    M = sam()
    with _sam["lock"]:
        m = M.segment(im, [body["box"]])[0] if body.get("box") else M.segment_points(im, body["points"], body["labels"])
    if body.get("box") and body.get("clip"):   # mask made from a drawn box stays inside that box (2 px slack)
        x0, y0, x1, y1 = (int(round(v)) for v in body["box"])
        keep = np.zeros_like(m)
        keep[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = True
        m = m & keep
    g = geom(m)
    return dict(ok=g is not None, mask=mask_crop_png(m) if g else None, **(g or {}))


@app.post("/api/fit")
def fit(body: dict):
    """Upright and rotated box that fit a mask."""
    g = geom(png_crop_mask(body["mask"], *body["size"]))
    return dict(ok=g is not None, **(g or {}))


# ---------------- comparison study ----------------
@app.get("/api/study")
def study_view():
    s = study()
    def info(t):
        rv = review(t["id"])
        r = (rv or {}).get("review", {})
        return dict(id=t["id"], n_sam=t["n"], cats=t["cats"], status=r.get("status", "to review"),
                    seconds=r.get("active_seconds", 0), n_final=len(rv["objects"]) if rv else None, changes=r.get("changes"))
    pairs = [dict(pair=p["pair"], source=p["source"], sam=info(p["sam"]), manual=info(p["manual"])) for p in s["pairs"]]
    summ = {}
    for k in ("sam", "manual"):
        done = [p[k] for p in pairs if p[k]["status"] == "done"]
        sec, n = sum(d["seconds"] for d in done), sum(d["n_final"] for d in done)
        summ[k] = dict(tiles_done=len(done), seconds=round(sec), objects=n,
                       sec_per_tile=round(sec / len(done), 1) if done else None,
                       sec_per_object=round(sec / n, 1) if n else None)
        if k == "sam" and done:
            ch = {c: sum((d["changes"] or {}).get(c, 0) for d in done) for c in ("unchanged", "edited", "added", "deleted")}
            summ[k]["changes"] = ch
    both = [p for p in pairs if p["sam"]["status"] == "done" and p["manual"]["status"] == "done"]
    if both and summ["sam"]["sec_per_object"] and summ["manual"]["sec_per_object"]:
        summ["speedup_per_object"] = round(summ["manual"]["sec_per_object"] / summ["sam"]["sec_per_object"], 2)
        summ["pairs_complete"] = len(both)
    return dict(rule=s["rule"], order=s["order"], pairs=pairs, summary=summ)


# ---------------- sentences: human check of the generated referring expressions ----------------
# v4 (2026-10-31): the sentences shown are the Claude Haiku ones, data/claude_writer/out/<id>.json (scripts/claude_writer.py),
# with both blind checks inline (check = Qwen, check2 = Gemma); never modified here. Decisions go to
# data/expressions_verified_v4/<id>.json as {expr_id: {decision, text, original, updated}}. The v3 (Qwen-written) sentences and
# their decisions stay in data/expressions and data/expressions_verified, untouched.
EXPR = os.path.join(ROOT, "data", "claude_writer", "out")
EXPR_OK = os.path.join(ROOT, "data", "expressions_verified_v4")
EXPR_C2 = os.path.join(ROOT, "data", "expressions_check2")      # second, independent checker (scripts/check2.py)
AUDIT = os.path.join(ROOT, "data", "audit")                      # random audit sample (benchmark/audit.py)
os.makedirs(EXPR_OK, exist_ok=True)


def c2_key(x):
    return hashlib.sha1(json.dumps([x["text"], sorted(x.get("targets") or [])]).encode()).hexdigest()[:12]


def expr_c2(tid):
    p = os.path.join(EXPR_C2, tid + ".json")
    return cached(p, jload) if os.path.exists(p) else {}


def c2_of(tid, x):
    if "check2" in x or EXPR.endswith("out"):          # v4: the Gemma check is stored with the sentence
        return x.get("check2")
    r = expr_c2(tid).get(x["expr_id"])
    return r if r and r.get("key") == c2_key(x) else None


def audit_set():
    p = os.path.join(AUDIT, "current.json")
    if not os.path.exists(p):
        return set()
    smp = cached(os.path.join(AUDIT, jload(p)["file"]), jload)
    return {(i["tile"], i["expr_id"]) for i in smp["items"]}


def expr_file(tid):
    return cached(os.path.join(EXPR, tid + ".json"), jload)


def finished(e):
    """a tile is listed only once the writer has done every object of it (and its multi / zero sentences)."""
    if e and "n_expected" in e:                         # v4: every planned sentence has a text
        return len(e["expressions"]) == e["n_expected"] and all(x["text"] for x in e["expressions"])
    return bool(e) and "complete" in e


def shown(e):
    return e["expressions"]


def expr_dec(tid):
    p = os.path.join(EXPR_OK, tid + ".json")
    return jload(p) if os.path.exists(p) else {}


def expr_row(tid, aud=None):
    aud = audit_set() if aud is None else aud
    e = expr_file(tid)
    d = expr_dec(tid)
    ex = shown(e)
    cur = [x for x in ex if d.get(x["expr_id"], {}).get("text_was") in (None, x["text"])]
    return dict(id=tid, source=e.get("source"), n=len(ex), decided=sum(x["expr_id"] in d for x in ex),
                kept=sum(d.get(x["expr_id"], {}).get("decision") == "keep" for x in ex),
                edited=sum(d.get(x["expr_id"], {}).get("decision") == "edit" for x in ex),
                rejected=sum(d.get(x["expr_id"], {}).get("decision") == "reject" for x in ex),
                flagged=sum(bool(x["problems"]) or not x.get("check", {}).get("ok", True) for x in ex),
                checked=finished(e) or "checked" in e, written=e.get("written"),
                items=[dict(id=x["expr_id"], kind=x["kind"], rules=not x["problems"], found=(x.get("check") or {}).get("ok"),
                            c2=(c2_of(tid, x) or {}).get("ok"), audit=(tid, x["expr_id"]) in aud,
                            dec=d.get(x["expr_id"], {}).get("decision")) for x in ex], stale=(review(tid) or {}).get("review", {}).get("updated") != e.get("review_updated") and review(tid) is not None)


@app.get("/api/expr/tiles")
def expr_tiles():
    tids = [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(EXPR, "*.json")))]
    tids = [t for t in tids if finished(expr_file(t))]
    aud = audit_set()
    rows = [expr_row(t, aud) for t in tids]
    tot = {k: sum(r[k] for r in rows) for k in ("n", "decided", "kept", "edited", "rejected")}
    tot["audit"] = len(aud)
    tot["accept_no_edit"] = round(tot["kept"] / tot["decided"], 3) if tot["decided"] else None
    E = [x for t in tids for x in shown(expr_file(t))]
    by = {}
    for x in E:
        by[x["kind"]] = by.get(x["kind"], 0) + 1
    tot["by_kind"] = by
    return dict(rows=rows, total=tot)


@app.get("/api/expr/{tid}")
def expr_tile(tid: str):
    e = expr_file(tid)
    if not finished(e):
        raise HTTPException(404, "the sentences of this tile are not finished yet")
    aud = audit_set()
    return dict(record=dict(e, expressions=[dict(x, check2=c2_of(tid, x), audit=(tid, x["expr_id"]) in aud) for x in shown(e)]),
                decisions=expr_dec(tid))


@app.post("/api/expr/{tid}/decide")
def expr_decide(tid: str, body: dict):
    e = expr_file(tid)
    x = next((x for x in (e or {}).get("expressions", []) if x["expr_id"] == body.get("expr_id")), None)
    if x is None:
        raise HTTPException(404)
    d = expr_dec(tid)
    dec = body.get("decision")
    if dec == "undo":
        d.pop(x["expr_id"], None)
    else:
        text = (body.get("text") or x["text"]).strip()
        if dec == "keep" and text != x["text"]:
            dec = "edit"
        if dec not in ("keep", "edit", "reject"):
            raise HTTPException(400, "bad decision")
        d[x["expr_id"]] = dict(decision=dec, text=text, original=x["text"], text_was=x["text"], reason=body.get("reason", ""),
                               reviewer=reviewer(), updated=time.strftime("%F %T"))
    p = os.path.join(EXPR_OK, tid + ".json")
    json.dump(d, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)
    return dict(ok=True, row=expr_row(tid))


# ---------------- images, export ----------------
@app.get("/thumb/{tid}")
def thumb(tid: str):
    p = os.path.join(THUMBS, tid + ".jpg")
    if not os.path.exists(p):
        im = Image.open(os.path.join(TILES, rec_of(tid)["file"])).convert("RGB")
        im.thumbnail((128, 128))
        im.save(p, quality=80)
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


@app.post("/api/export")
def export():
    """Tiles marked done -> one JSON in the spec record format (expressions still empty)."""
    out = []
    for f in sorted(glob.glob(os.path.join(REVIEW, "*.json"))):
        if os.path.basename(f).startswith("."):
            continue
        a = jload(f)
        if a["review"]["status"] != "done":
            continue
        out.append(dict(image_id=a["image_id"], source=a["source"], gsd_m=a["gsd_m"], date=a.get("date"), file=a["file"],
                        objects=[dict(obj_id=o["obj_id"], category=o["category"], cat_level=o["cat_level"], hbb=o["hbb"],
                                      obb=o["obb"], mask=o["mask"]) for o in a["objects"]],
                        expressions=[], verified=True))
    p = os.path.join(EXPORT, f"objects_{time.strftime('%Y%m%d_%H%M')}.json")
    json.dump(out, open(p, "w"))
    return dict(ok=True, path=os.path.relpath(p, ROOT), images=len(out), objects=sum(len(x["objects"]) for x in out))


# ---------------- writer test (scripts/writer_test.py) ----------------
@app.get("/compare")
def compare_page():
    return FileResponse(os.path.join(HERE, "compare.html"))


@app.get("/api/compare")
def compare_data():
    p = os.path.join(ROOT, "data", "writer_test", "compare.json")
    if not os.path.exists(p):
        raise HTTPException(404, "run scripts/writer_test.py compare first")
    return cached(p, jload)




app.mount("/img", StaticFiles(directory=TILES), name="img")

if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve the local network (set TOOL_AUTH first)")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--no-sam", action="store_true", help="do not pre-load SAM 2 at start-up")
    ap.add_argument("--second-port", type=int, default=0,
                    help="also listen on 127.0.0.1:PORT, where every request is the second annotator (login required)")
    ARGS = ap.parse_args()
    if not ARGS.no_sam:   # load now, so the first click on a SAM tile does not count model loading as review time
        threading.Thread(target=sam, daemon=True).start()
    threading.Thread(target=tiles, daemon=True).start()   # warm the tile-list cache so the first page load is fast
    if (ARGS.host not in ("127.0.0.1", "localhost") or ARGS.second_port) and not os.environ.get("TOOL_AUTH"):
        sys.exit("refusing to serve the network or a second-annotator port without TOOL_AUTH=user:password")
    import asyncio
    cfgs = [uvicorn.Config(app, host=ARGS.host, port=ARGS.port, log_level="warning")]
    if ARGS.second_port:
        cfgs.append(uvicorn.Config(app, host="127.0.0.1", port=ARGS.second_port, log_level="warning"))

    async def _serve():
        await asyncio.gather(*(uvicorn.Server(c).serve() for c in cfgs))
    asyncio.run(_serve())
