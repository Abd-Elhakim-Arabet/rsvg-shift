"""Box stage with SAM 3: text-prompted instance segmentation for every VOCAB category on our tiles.

SAM 3 was the best method on xView (vehicle F1 0.71 vs 0.45 for OWLv2+GDINO; see data/xview_eval/compare/).
It returns masks directly, so HBB / OBB come from each mask exactly as in boxes.py.
Runs in .venv-sam3. Output: data/boxes_sam3/<tile id>.json in the boxes.py schema (detectors = ["sam3"]),
so the review tool can show it. Raw scores are kept (threshold SCORE_T is low on purpose; filter later).
Usage:  .venv-sam3/bin/python scripts/boxes_sam3.py [--gpu 0] [--limit N] [--redo]

--zoom: the validated configuration (journey report, Secs. 9.6 and 9.10): whole tile + 2x crops (half side, 25 %
overlap), keeping a crop detection only if it is not cut by the crop edge and its long side is < SIZE_RULE x crop side.
Tiles are done in the benchmark review order (data/selection/benchmark_tiles.json), then all others. The new output
always goes to data/boxes_sam3_zoom/; it replaces data/boxes_sam3/<id>.json (old copy kept in data/boxes_sam3_v1/) only
for tiles with no review file, not opened in the review tool in the last OPEN_HOURS, and not in the comparison study.
--zoom --ckpt <head.pt>: same, with SAM 3 fine-tuned on the reviewed tiles (scripts/sam3_finetune.py); output in
data/boxes_sam3_ft/, box version 3; each replaced file is kept in data/boxes_sam3_v<its version>/.
"""
import argparse, json, os, sys, time
import torch
from PIL import Image
from torchvision.ops import box_iou, nms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boxes as B
import quality

ROOT = B.ROOT
OUT = os.path.join(ROOT, "data", "boxes_sam3")
SCORE_T = 0.35        # keep candidates; vehicle's best-F1 threshold on xView was 0.5
SAM3 = "facebook/sam3"
SIZE_RULE = 0.3
ZOOM_OUT, V1 = os.path.join(ROOT, "data", "boxes_sam3_zoom"), os.path.join(ROOT, "data", "boxes_sam3_v1")
REVIEW = os.path.join(ROOT, "data", "review_boxes_sam3")
OPENED = os.path.join(ROOT, "data", "logs", "opened_tiles")
OPEN_HOURS = 6


class Sam3Seg:
    def __init__(self, dev, ckpt=None):
        """ckpt: weights from scripts/sam3_finetune.py; the tuned model runs with one prompt per category, as trained."""
        from transformers import Sam3Model, Sam3Processor
        self.dev, self.ckpt = dev, ckpt
        if ckpt:
            import sam3_finetune as FT
            self.P, self.M = FT.load_model(dev, ckpt)
            self.M.eval()
            self.prompts = [(p, c) for c, p in FT.CANON.items()]
            kw = dict(padding="max_length", max_length=32)
        else:
            self.P = Sam3Processor.from_pretrained(SAM3)
            self.M = Sam3Model.from_pretrained(SAM3).to(dev).eval()
            self.prompts, kw = B.PROMPTS, {}
        with torch.no_grad():
            self.text = {p: self.P(text=p, return_tensors="pt", **kw).to(dev) for p, _ in self.prompts}

    @torch.no_grad()
    def run(self, im):
        """-> list of (box xyxy, score, category, bool mask HxW)."""
        inp = self.P(images=im, return_tensors="pt").to(self.dev)
        ve = self.M.get_vision_features(pixel_values=inp.pixel_values)
        out = []
        for p, c in self.prompts:
            t = self.text[p]
            o = self.M(vision_embeds=ve, input_ids=t.input_ids, attention_mask=t.attention_mask)
            r = self.P.post_process_instance_segmentation(o, threshold=SCORE_T, mask_threshold=0.5,
                                                          target_sizes=[im.size[::-1]])[0]
            for b, s, m in zip(r["boxes"].tolist(), r["scores"].tolist(), r["masks"]):
                out.append((b, float(s), c, m.cpu().numpy().astype(bool)))
        return out


def dedup(dets):
    """Per-category NMS (prompts like car / truck / bus map to one category), then class-agnostic IoU >= 0.8."""
    if not dets:
        return []
    keep = []
    for c in sorted({d[2] for d in dets}):
        idx = [i for i, d in enumerate(dets) if d[2] == c]
        b = torch.tensor([dets[i][0] for i in idx], dtype=torch.float32)
        s = torch.tensor([dets[i][1] for i in idx])
        keep += [idx[k] for k in nms(b, s, 0.5).tolist()]
    keep.sort(key=lambda i: -dets[i][1])
    out = []
    for i in keep:
        bi = torch.tensor([dets[i][0]], dtype=torch.float32)
        dup = next((o for o in out if float(box_iou(bi, torch.tensor([o["box"]], dtype=torch.float32))[0, 0]) >= 0.8), None)
        if dup:
            dup["alt"].append(dets[i][2])
        else:
            out.append(dict(box=dets[i][0], score=dets[i][1], category=dets[i][2], mask=dets[i][3], alt=[]))
    return out


def zoom_dets(S, im):
    """whole tile + 2x crops; crop detections kept if not cut by the crop edge and shorter than SIZE_RULE x crop side."""
    import numpy as np
    W, H = im.size
    dets = S.run(im)
    c = int(round(min(W, H) / 2))
    for x0, y0 in B.crop_grid(W, H, c, B.CROP_OVERLAP):
        for b, sc, k, m in S.run(im.crop((x0, y0, x0 + c, y0 + c))):
            if B.cut_by_crop(b, c, x0, y0, W, H) or max(b[2] - b[0], b[3] - b[1]) >= SIZE_RULE * c:
                continue
            full = np.zeros((H, W), bool)
            h, w = min(m.shape[0], H - y0), min(m.shape[1], W - x0)
            full[y0:y0 + h, x0:x0 + w] = m[:h, :w]
            dets.append(([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], sc, k, full))
    return dets


def run_tile(S, rec, zoom=False):
    im = Image.open(os.path.join(B.TILES, rec["file"])).convert("RGB")
    t0 = time.time()
    raw_dets = zoom_dets(S, im) if zoom else S.run(im)
    objs = dedup([d for d in raw_dets if (d[0][2] - d[0][0]) >= B.MIN_SIDE and (d[0][3] - d[0][1]) >= B.MIN_SIDE])
    res = []
    for i, o in enumerate(objs):
        tight, obb, area = B.mask_geometry(o["mask"])
        ok = tight is not None
        hb = tight if ok else [round(v, 1) for v in o["box"]]
        res.append(dict(obj_id=i + 1, category=o["category"], cat_level=B.VOCAB[o["category"]][0], score=round(o["score"], 4),
                        detectors=["sam3"], agree=False, alt=o["alt"], hbb=[hb[0], hb[1], round(hb[2] - hb[0], 1), round(hb[3] - hb[1], 1)],
                        obb=obb if ok else B.box_to_obb(hb), mask=B.rle(o["mask"]) if ok else None, mask_ok=ok, mask_area=area,
                        det_box=[round(v, 1) for v in o["box"]]))
    return dict(image_id=rec["id"], source=rec["source"], region=rec["region"], file=rec["file"], gsd_m=rec["gsd_m"],
                date=rec.get("date"), size=list(im.size), objects=res, n_objects=len(res),
                gate2_det=sum(o["score"] >= 0.5 for o in res) >= quality.MIN_OBJECTS,
                models=dict(sam3=SAM3, score_threshold=SCORE_T, tiling=f"zoom, crop size rule {SIZE_RULE}" if zoom else "whole tile",
                            finetuned=S.ckpt),
                boxes_version=3 if S.ckpt else 2 if zoom else 1, seconds=round(time.time() - t0, 2), created=time.strftime("%F %T"))


def untouched(tid, manual):
    if tid in manual or os.path.exists(os.path.join(REVIEW, tid + ".json")):
        return False
    p = os.path.join(OPENED, tid)
    return not (os.path.exists(p) and time.time() - os.path.getmtime(p) < OPEN_HOURS * 3600)


def main_zoom(a):
    import shutil
    zoom_out = os.path.join(ROOT, "data", "boxes_sam3_ft") if a.ckpt else ZOOM_OUT
    os.makedirs(zoom_out, exist_ok=True)
    recs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(B.TILES, "manifest.jsonl")) if l.strip()}
    sel = os.path.join(ROOT, "data", "selection", "benchmark_tiles.json")
    first = [t["id"] for t in json.load(open(sel))["tiles"]] if os.path.exists(sel) else []
    study = os.path.join(ROOT, "data", "study", "study_set.json")
    manual = {x for p in json.load(open(study))["pairs"] for x in (p["sam"]["id"], p["manual"]["id"])} if os.path.exists(study) else set()
    order = first + sorted(t for t in recs if t not in set(first))
    todo = [t for t in order if recs.get(t, {}).get("kept") and os.path.exists(os.path.join(OUT, t + ".json"))
            and not os.path.exists(os.path.join(zoom_out, t + ".json")) and untouched(t, manual)]
    todo = todo[:a.limit] if a.limit else todo
    S = Sam3Seg(f"cuda:{a.gpu}", ckpt=a.ckpt)
    print(f"{len(todo)} tiles to redo with zoom on cuda:{a.gpu} ({len([t for t in todo if t in set(first)])} benchmark tiles first)", flush=True)
    swapped = kept_old = 0
    for i, tid in enumerate(todo):
        res = run_tile(S, recs[tid], zoom=True)
        tmp = os.path.join(zoom_out, tid + ".json.tmp")
        json.dump(res, open(tmp, "w")); os.replace(tmp, os.path.join(zoom_out, tid + ".json"))
        if untouched(tid, manual):       # checked again: the reviewer may have opened it meanwhile
            cur = os.path.join(OUT, tid + ".json")
            bak = os.path.join(ROOT, "data", f"boxes_sam3_v{json.load(open(cur)).get('boxes_version', 1)}")   # keep every older version
            os.makedirs(bak, exist_ok=True)
            if not os.path.exists(os.path.join(bak, tid + ".json")):
                shutil.copy2(cur, os.path.join(bak, tid + ".json"))
            tmp = os.path.join(OUT, tid + ".json.tmp")
            json.dump(res, open(tmp, "w")); os.replace(tmp, os.path.join(OUT, tid + ".json"))
            swapped += 1
        else:
            kept_old += 1
        if i % 10 == 0:
            old = json.load(open(os.path.join(V1, tid + ".json"))) if os.path.exists(os.path.join(V1, tid + ".json")) else None
            n_old = sum(o["score"] >= 0.5 for o in old["objects"]) if old else None
            print(f"[{i + 1}/{len(todo)}] {tid:32s} objects >= 0.5: {n_old} -> {sum(o['score'] >= 0.5 for o in res['objects'])}  "
                  f"{res['seconds']}s  (swapped {swapped}, left as is {kept_old})", flush=True)
    print(f"ZOOM DONE: swapped {swapped}, left as is {kept_old}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--zoom", action="store_true", help="redo the tiles with the validated zoom + size rule configuration")
    ap.add_argument("--ckpt", default=None, help="with --zoom: fine-tuned weights from scripts/sam3_finetune.py (box version 3)")
    a = ap.parse_args()
    assert not a.ckpt or a.zoom, "--ckpt is used with --zoom"
    if a.zoom:
        return main_zoom(a)
    os.makedirs(OUT, exist_ok=True)
    S = Sam3Seg(f"cuda:{a.gpu}")
    done_any = True
    while done_any:   # loop so tiles that arrive while we run (the Swiss download) are picked up too
        recs = [json.loads(l) for l in open(os.path.join(B.TILES, "manifest.jsonl")) if l.strip()]
        todo = [r for r in recs if r["kept"] and (a.redo or not os.path.exists(os.path.join(OUT, r["id"] + ".json")))]
        todo = todo[:a.limit] if a.limit else todo
        done_any = bool(todo) and not a.limit
        print(f"{len(todo)} tiles to box with SAM 3 on cuda:{a.gpu}", flush=True)
        for i, r in enumerate(todo):
            res = run_tile(S, r)
            json.dump(res, open(os.path.join(OUT, r["id"] + ".json"), "w"))
            if i % 25 == 0:
                cats = {}
                for o in res["objects"]:
                    cats[o["category"]] = cats.get(o["category"], 0) + 1
                print(f"[{i + 1}/{len(todo)}] {r['id']:32s} {res['n_objects']:3d} obj  {res['seconds']}s  {cats}", flush=True)
        a.redo = False
    print("SAM3 BOXES DONE", flush=True)


if __name__ == "__main__":
    main()
