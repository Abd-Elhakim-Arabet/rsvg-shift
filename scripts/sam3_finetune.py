"""Fine-tune SAM 3 on the human-reviewed tiles, then use it to pre-label the rest (the Roboflow "train on your labels,
then Label Assist" loop, done locally). Plan and reasons: docs/annotation_plan.md, Sec. 4.

What is trained. The HF transformers SAM 3 has no training code, so this script adds the DETR-style loss of Meta's
reference fine-tune (sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml: box L1 + GIoU, query
classification, presence head). Differences, chosen for a few hundred images and shared GPUs:
  - the image encoder (ViT) and the text encoder stay FROZEN; we train the DETR encoder + decoder, the scoring head
    and the mask decoder (Meta trains everything, backbones at 10x lower learning rate);
  - masks ARE supervised (BCE + dice), because our upright and rotated boxes are derived from the masks;
  - query classification is supervised only for prompts whose category is present, the presence head for all prompts
    (negatives = categories the reviewer did not keep on that tile), which follows SAM 3's split of "is it here" vs
    "where is it";
  - one prompt per category (the first prompt of boxes.VOCAB), so the tuned model is also run with these prompts.
Hyper-parameters follow Meta's config where they apply: AdamW, lr 8e-5 for the transformer, weight decay 0.1,
gradient clip 0.1, bfloat16, 1008 px input, ~20 epochs.

Data. Tiles marked done in the review tool (data/review_boxes_sam3/), as the whole tile plus the 2x crops used at
inference (journey report Sec. 9.10), with random 90-degree rotations and flips (aerial images have no "up").
A fixed ~11 % of tiles, chosen by a hash of the tile id, is HELD OUT and never trained on; it measures the gain.

Commands (run from the repo root, in .venv-sam3):
  scripts/sam3_finetune.py data                         training set summary, no GPU
  scripts/sam3_finetune.py train --gpu 1                refuses to start before MIN_TILES reviewed tiles (--force)
  scripts/sam3_finetune.py train --smoke --device cpu   2 steps on 1 sample, saves nothing (code check)
  scripts/sam3_finetune.py eval --gpu 1 [--ckpt data/sam3_ft/<run>/head.pt]
                                                        held-out tiles: base vs tuned SAM 3, plus per-category thresholds
Pre-labelling with the tuned model: scripts/boxes_sam3.py --zoom --ckpt data/sam3_ft/<run>/head.pt (box version 3).
"""
import argparse, hashlib, json, math, os, random, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boxes as B  # noqa: E402

ROOT = B.ROOT
REVIEW = os.path.join(ROOT, "data", "review_boxes_sam3")
OUT = os.path.join(ROOT, "data", "sam3_ft")
SAM3 = "facebook/sam3"
MIN_TILES = 400                 # the review quota; training before that is refused unless --force
VAL_MOD = 9                     # tile is held out if sha1(id) % 9 == 0  (~11 %)
MAX_PROMPTS = 8                 # categories per training step (present ones first, then sampled absent ones)
MIN_NEG = 2
MASK_HW = 288
W_CLS, W_L1, W_GIOU, W_PRES, W_MBCE, W_DICE = 2.0, 5.0, 2.0, 2.0, 5.0, 5.0
TRAINED = ("detr_encoder", "detr_decoder", "dot_product_scoring", "mask_decoder")

# one prompt per category: the first one listed in boxes.VOCAB
CANON = {}
for _p, _c in B.PROMPTS:
    CANON.setdefault(_c, _p)
CATS = list(CANON)


def held_out(tid):
    return int(hashlib.sha1(tid.encode()).hexdigest(), 16) % VAL_MOD == 0


# ---------------- data ----------------
def manifest():
    return {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(B.TILES, "manifest.jsonl")) if l.strip()}


def done_tiles():
    out = []
    for f in sorted(os.listdir(REVIEW)):
        if f.endswith(".json"):
            rv = json.load(open(os.path.join(REVIEW, f)))
            if rv.get("review", {}).get("status") == "done":
                out.append((f[:-5], rv))
    return out


def decode_mask(m, H, W):
    if not m:
        return None
    from pycocotools import mask as mu
    if isinstance(m, str):
        import ast
        m = ast.literal_eval(m)
    r = dict(size=m["size"], counts=m["counts"].encode() if isinstance(m["counts"], str) else m["counts"])
    a = mu.decode(r).astype(bool)
    return a if a.shape == (H, W) else None


def tile_objects(rv, H, W):
    """reviewed objects -> list of (category, [x1, y1, x2, y2], mask or None); categories outside VOCAB are skipped."""
    objs = []
    for o in rv["objects"]:
        if o["category"] not in CANON:
            continue
        x, y, w, h = o["hbb"]
        objs.append((o["category"], [x, y, x + w, y + h], decode_mask(o.get("mask"), H, W)))
    return objs


def samples(tiles, man):
    """-> list of (tile id, crop or None): the whole tile, plus every 2x crop that holds at least one object."""
    out = []
    for tid, rv in tiles:
        W, H = rv["size"] if "size" in rv else man[tid]["size"]
        out.append((tid, None))
        c = int(round(min(W, H) / 2))
        for x0, y0 in B.crop_grid(W, H, c, B.CROP_OVERLAP):
            if any(x0 <= (o["hbb"][0] + o["hbb"][2] / 2) < x0 + c and y0 <= (o["hbb"][1] + o["hbb"][3] / 2) < y0 + c
                   for o in rv["objects"]):
                out.append((tid, (x0, y0, c)))
    return out


class TileSet:
    """One item = image (PIL), boxes normalised xyxy (N, 4), categories, masks (N, 288, 288) or None per object."""

    def __init__(self, tiles, man, augment):
        self.rv = dict(tiles)
        self.man = man
        self.items = samples(tiles, man)
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def load(self, tid):
        if tid not in self.cache:
            from PIL import Image
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
            im = Image.open(os.path.join(B.TILES, self.man[tid]["file"])).convert("RGB")
            W, H = im.size
            self.cache[tid] = (im, tile_objects(self.rv[tid], H, W))
        return self.cache[tid]

    def get(self, i):
        import torch
        import torch.nn.functional as F
        tid, crop = self.items[i]
        im, objs = self.load(tid)
        W, H = im.size
        x0, y0, cw, ch = (0, 0, W, H) if crop is None else (crop[0], crop[1], crop[2], crop[2])
        sub = im.crop((x0, y0, x0 + cw, y0 + ch))
        boxes, cats, masks = [], [], []
        for c, b, m in objs:
            cb = [max(b[0] - x0, 0), max(b[1] - y0, 0), min(b[2] - x0, cw), min(b[3] - y0, ch)]
            if cb[2] - cb[0] < 2 or cb[3] - cb[1] < 2:
                continue
            area = (b[2] - b[0]) * (b[3] - b[1])
            if crop is not None and (cb[2] - cb[0]) * (cb[3] - cb[1]) < 0.25 * area:   # mostly outside the crop
                continue
            boxes.append(cb); cats.append(c)
            masks.append(None if m is None else m[y0:y0 + ch, x0:x0 + cw])
        img = np.asarray(sub)
        bx = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        if self.augment:   # k x 90 degrees, then maybe a horizontal flip; boxes and masks follow
            k, flip = random.randrange(4), random.random() < 0.5
            for _ in range(k):
                h_, w_ = img.shape[:2]
                img = np.rot90(img)                                    # counter-clockwise
                bx = np.stack([bx[:, 1], w_ - bx[:, 2], bx[:, 3], w_ - bx[:, 0]], 1) if len(bx) else bx
                masks = [None if m is None else np.rot90(m) for m in masks]
            if flip:
                w_ = img.shape[1]
                img = img[:, ::-1]
                bx = np.stack([w_ - bx[:, 2], bx[:, 1], w_ - bx[:, 0], bx[:, 3]], 1) if len(bx) else bx
                masks = [None if m is None else m[:, ::-1] for m in masks]
        h_, w_ = img.shape[:2]
        nb = torch.tensor(bx / np.array([w_, h_, w_, h_], dtype=np.float32)).clamp(0, 1)
        mt = []
        for m in masks:
            if m is None:
                mt.append(None)
            else:
                t = torch.from_numpy(np.ascontiguousarray(m)).float()[None, None]
                mt.append(F.interpolate(t, size=(MASK_HW, MASK_HW), mode="bilinear", align_corners=False)[0, 0] > 0.5)
        from PIL import Image
        return dict(image=Image.fromarray(np.ascontiguousarray(img)), boxes=nb, cats=cats, masks=mt, tid=tid, crop=crop)


def summary():
    man = manifest()
    tiles = done_tiles()
    tr = [t for t in tiles if not held_out(t[0])]
    va = [t for t in tiles if held_out(t[0])]
    cnt = {}
    for _, rv in tr:
        for o in rv["objects"]:
            cnt[o["category"]] = cnt.get(o["category"], 0) + 1
    unknown = sorted(c for c in cnt if c not in CANON)
    return dict(reviewed_tiles=len(tiles), train_tiles=len(tr), held_out_tiles=len(va),
                train_samples=len(samples(tr, man)), held_out_samples=len(samples(va, man)),
                train_objects_by_category=dict(sorted(cnt.items(), key=lambda x: -x[1])), not_in_vocab=unknown,
                prompts=CANON, ready=len(tiles) >= MIN_TILES, min_tiles=MIN_TILES)


# ---------------- model ----------------
def load_model(dev, ckpt=None):
    import torch
    from transformers import Sam3Model, Sam3Processor
    P = Sam3Processor.from_pretrained(SAM3)
    M = Sam3Model.from_pretrained(SAM3).to(dev)
    if ckpt:
        sd = torch.load(ckpt, map_location=dev)
        bad = [k for k in sd if not k.startswith(TRAINED)]
        assert not bad, f"unexpected keys in {ckpt}: {bad[:3]}"
        missing, unexpected = M.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:3]
    return P, M


def text_bank(P, M, dev):
    """category -> (features (1, T, 256), mask (1, T) bool), from the frozen text encoder."""
    import torch
    bank = {}
    with torch.no_grad():
        for c, p in CANON.items():
            t = P(text=p, return_tensors="pt", padding="max_length", max_length=32).to(dev)
            f = M.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask).pooler_output
            bank[c] = (f, t.attention_mask.bool())
    return bank


def head_forward(M, ve, feats, mask):
    """Same computation as Sam3Model.forward (text prompts only) but returning all decoder layers.
    ve: vision features of ONE image; feats (K, T, 256), mask (K, T): K prompts -> dict of tensors."""
    from transformers.models.sam3.modeling_sam3 import box_cxcywh_to_xyxy, inverse_sigmoid
    K = feats.shape[0]
    fpn = [f.expand(K, -1, -1, -1) for f in ve.fpn_hidden_states[:-1]]
    pos = [p.expand(K, -1, -1, -1) for p in ve.fpn_position_encoding[:-1]]
    enc = M.detr_encoder(vision_features=[fpn[-1]], text_features=feats, vision_pos_embeds=[pos[-1]], text_mask=mask)
    dec = M.detr_decoder(vision_features=enc.last_hidden_state, text_features=enc.text_features,
                         vision_pos_encoding=enc.pos_embeds_flattened, text_mask=mask, spatial_shapes=enc.spatial_shapes)
    offs = M.detr_decoder.box_head(dec.intermediate_hidden_states)
    boxes = box_cxcywh_to_xyxy((inverse_sigmoid(dec.reference_boxes) + offs).sigmoid())            # (L, K, Q, 4)
    logits = M.dot_product_scoring(decoder_hidden_states=dec.intermediate_hidden_states,
                                   text_features=enc.text_features, text_mask=mask).squeeze(-1)    # (L, K, Q)
    masks = M.mask_decoder(decoder_queries=dec.intermediate_hidden_states[-1], backbone_features=fpn,
                           encoder_hidden_states=enc.last_hidden_state, prompt_features=feats,
                           prompt_mask=mask).pred_masks                                            # (K, Q, h, w)
    return dict(boxes=boxes, logits=logits, presence=dec.presence_logits, masks=masks)


# ---------------- loss ----------------
def match(logit, box, gt):
    """Hungarian matching, DETR cost: focal classification + L1 + GIoU. -> (query idx, gt idx)."""
    import torch
    from scipy.optimize import linear_sum_assignment
    from torchvision.ops import generalized_box_iou
    with torch.no_grad():
        p = logit.float().sigmoid()
        pos = 0.25 * (1 - p) ** 2 * -(p + 1e-8).log()
        neg = 0.75 * p ** 2 * -(1 - p + 1e-8).log()
        C = W_CLS * (pos - neg)[:, None] + W_L1 * torch.cdist(box.float(), gt, p=1) - W_GIOU * generalized_box_iou(box.float(), gt)
        r, c = linear_sum_assignment(C.cpu().numpy())
    return torch.as_tensor(r, device=box.device), torch.as_tensor(c, device=box.device)


def dice_loss(x, y):
    x = x.sigmoid().flatten(1); y = y.flatten(1)
    return (1 - (2 * (x * y).sum(1) + 1) / (x.sum(1) + y.sum(1) + 1)).sum()


def loss_fn(out, targets):
    """targets: list over the K prompts of (boxes (G, 4), masks list of (288, 288) or None). -> total, parts."""
    import torch
    import torch.nn.functional as F
    from torchvision.ops import generalized_box_iou, sigmoid_focal_loss
    L, K, Q = out["logits"].shape
    n_gt = max(1, sum(len(t[0]) for t in targets))
    parts = dict(cls=0.0, l1=0.0, giou=0.0, pres=0.0, mbce=0.0, dice=0.0)
    for l in range(L):
        for k, (gt, gmasks) in enumerate(targets):
            has = len(gt) > 0
            parts["pres"] = parts["pres"] + F.binary_cross_entropy_with_logits(
                out["presence"][l, k].float().view(1), torch.tensor([float(has)], device=gt.device)) / K
            if not has:
                continue
            qi, gi = match(out["logits"][l, k], out["boxes"][l, k], gt)
            tgt = torch.zeros(Q, device=gt.device); tgt[qi] = 1
            parts["cls"] = parts["cls"] + sigmoid_focal_loss(out["logits"][l, k].float(), tgt, reduction="sum") / n_gt
            pb, tb = out["boxes"][l, k][qi].float(), gt[gi]
            parts["l1"] = parts["l1"] + F.l1_loss(pb, tb, reduction="sum") / n_gt
            parts["giou"] = parts["giou"] + (1 - torch.diag(generalized_box_iou(pb, tb))).sum() / n_gt
            if l == L - 1:
                sel = [(q, g) for q, g in zip(qi.tolist(), gi.tolist()) if gmasks[g] is not None]
                if sel:
                    pm = out["masks"][k][[q for q, _ in sel]].float()
                    if pm.shape[-1] != MASK_HW:
                        pm = F.interpolate(pm[None], size=(MASK_HW, MASK_HW), mode="bilinear", align_corners=False)[0]
                    tm = torch.stack([gmasks[g] for _, g in sel]).float().to(pm.device)
                    parts["mbce"] = parts["mbce"] + F.binary_cross_entropy_with_logits(pm, tm, reduction="none").mean((1, 2)).sum() / n_gt
                    parts["dice"] = parts["dice"] + dice_loss(pm, tm) / n_gt
    w = dict(cls=W_CLS, l1=W_L1, giou=W_GIOU, pres=W_PRES, mbce=W_MBCE, dice=W_DICE)
    total = sum(w[k] * parts[k] for k in parts) / L
    return total, {k: float(v) / L for k, v in parts.items()}


def step_inputs(item, bank, dev, rng):
    """prompts for one image: all present categories (up to MAX_PROMPTS), then absent ones sampled as negatives."""
    import torch
    present = sorted(set(item["cats"]))
    rng.shuffle(present)
    present = present[:MAX_PROMPTS - MIN_NEG] if len(present) > MAX_PROMPTS - MIN_NEG else present
    absent = [c for c in CATS if c not in item["cats"]]
    rng.shuffle(absent)
    cats = present + absent[:max(MIN_NEG, MAX_PROMPTS - len(present))]
    feats = torch.cat([bank[c][0] for c in cats]); mask = torch.cat([bank[c][1] for c in cats])
    targets = []
    for c in cats:
        idx = [i for i, x in enumerate(item["cats"]) if x == c]
        targets.append((item["boxes"][idx].to(dev) if idx else torch.zeros(0, 4, device=dev), [item["masks"][i] for i in idx]))
    return cats, feats, mask, targets


# ---------------- train ----------------
def train(a):
    import torch
    s = summary()
    if not (a.smoke or a.force or s["ready"]):
        sys.exit(f"{s['reviewed_tiles']} reviewed tiles, training waits for {MIN_TILES} (the review quota). Use --force to override.")
    dev = a.device or f"cuda:{a.gpu}"
    man = manifest()
    tiles = done_tiles()
    tr = TileSet([t for t in tiles if not held_out(t[0])], man, augment=True)
    va = TileSet([t for t in tiles if held_out(t[0])], man, augment=False)
    P, M = load_model(dev)
    bank = text_bank(P, M, dev)
    for n, p in M.named_parameters():
        p.requires_grad = n.startswith(TRAINED)
    params = [p for p in M.parameters() if p.requires_grad]
    print(f"train samples {len(tr)} ({len(tr.rv)} tiles), held out {len(va)} ({len(va.rv)} tiles); "
          f"trained parameters {sum(p.numel() for p in params) / 1e6:.1f} M of {sum(p.numel() for p in M.parameters()) / 1e6:.0f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.1)
    steps = 2 if a.smoke else a.epochs * len(tr)
    warm = min(200, max(1, steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps))))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else dict(device_type="cpu", dtype=torch.bfloat16, enabled=False)
    rng = random.Random(123); random.seed(123); torch.manual_seed(123)
    run = None if a.smoke else os.path.join(OUT, a.name or time.strftime("run_%Y%m%d_%H%M"))
    if run:
        os.makedirs(run, exist_ok=True)
        json.dump(dict(args=vars(a), prompts=CANON, train_tiles=sorted(tr.rv), held_out_tiles=sorted(va.rv), trained=TRAINED,
                       weights=dict(cls=W_CLS, l1=W_L1, giou=W_GIOU, pres=W_PRES, mbce=W_MBCE, dice=W_DICE), started=time.strftime("%F %T")),
                  open(os.path.join(run, "meta.json"), "w"), indent=1)
    log = open(os.path.join(run, "log.jsonl"), "a") if run else None

    def one(item, train_mode):
        cats, feats, mask, targets = step_inputs(item, bank, dev, rng)
        with torch.no_grad(), torch.autocast(**amp):
            inp = P(images=item["image"], return_tensors="pt").to(dev)
            ve = M.get_vision_features(pixel_values=inp.pixel_values)
        with torch.set_grad_enabled(train_mode), torch.autocast(**amp):
            out = head_forward(M, ve, feats, mask)
        return loss_fn(out, targets)

    def validate():
        M.eval(); tot, n = 0.0, 0
        vr = random.Random(7)
        for i in range(len(va)):
            item = va.get(i)
            cats, feats, mask, targets = step_inputs(item, bank, dev, vr)
            with torch.no_grad(), torch.autocast(**amp):
                ve = M.get_vision_features(pixel_values=P(images=item["image"], return_tensors="pt").to(dev).pixel_values)
                l, _ = loss_fn(head_forward(M, ve, feats, mask), targets)
            tot += float(l); n += 1
        return tot / max(n, 1)

    best, step, t0 = float("inf"), 0, time.time()
    order = list(range(len(tr)))
    while step < steps:
        rng.shuffle(order)
        for i in order:
            if step >= steps:
                break
            M.train(); M.vision_encoder.eval(); M.text_encoder.eval()
            l, parts = one(tr.get(i), True)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.1)
            opt.step(); sched.step(); step += 1
            if a.smoke or step % 50 == 0:
                rec = dict(step=step, loss=round(float(l), 4), **{k: round(v, 4) for k, v in parts.items()},
                           lr=sched.get_last_lr()[0], s_per_step=round((time.time() - t0) / step, 2))
                print(json.dumps(rec), flush=True)
                if log:
                    log.write(json.dumps(rec) + "\n"); log.flush()
            if run and (step % len(tr) == 0 or step == steps):
                vl = validate()
                rec = dict(step=step, epoch=round(step / len(tr), 2), held_out_loss=round(vl, 4))
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                sd = {k: v.detach().cpu() for k, v in M.state_dict().items() if k.startswith(TRAINED)}
                torch.save(sd, os.path.join(run, "last.pt"))
                if vl < best:
                    best = vl
                    torch.save(sd, os.path.join(run, "head.pt"))
    if a.smoke:
        print("smoke test ok: 2 steps ran, nothing saved")
    else:
        print(f"done. best held-out loss {best:.4f}; weights {os.path.join(run, 'head.pt')}")


# ---------------- eval ----------------
def match_eval(pred, gt, thr):
    """category-aware greedy matching at IoU >= 0.5 -> (tp, fp, fn); pred = [(cat, xyxy, score)], gt = [(cat, xyxy)]."""
    from torchvision.ops import box_iou
    import torch
    pred = sorted([p for p in pred if p[2] >= thr], key=lambda p: -p[2])
    used, tp = set(), 0
    for c, b, _ in pred:
        cand = [(j, g) for j, g in enumerate(gt) if g[0] == c and j not in used]
        if not cand:
            continue
        ious = box_iou(torch.tensor([b], dtype=torch.float32), torch.tensor([g[1] for _, g in cand], dtype=torch.float32))[0]
        k = int(ious.argmax())
        if float(ious[k]) >= 0.5:
            used.add(cand[k][0]); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def evaluate(a):
    """Re-run the zoom pipeline on the held-out reviewed tiles with the base model (and the tuned one if --ckpt),
    compare with the human-reviewed boxes. Note: the reviewer started from the base model's proposals on these tiles,
    so the comparison is biased in favour of the base model (anchoring); a gain here is a conservative estimate."""
    import boxes_sam3 as BS
    man = manifest()
    tiles = [t for t in done_tiles() if held_out(t[0])]
    if not tiles:
        sys.exit("no held-out reviewed tiles yet")
    res = {}
    models = [("base", None)] + ([("tuned", a.ckpt)] if a.ckpt else [])
    for name, ck in models:
        S = BS.Sam3Seg(f"cuda:{a.gpu}", ckpt=ck)
        preds = {}
        for tid, rv in tiles:
            r = BS.run_tile(S, man[tid], zoom=True)
            preds[tid] = [(o["category"], [o["hbb"][0], o["hbb"][1], o["hbb"][0] + o["hbb"][2], o["hbb"][1] + o["hbb"][3]], o["score"]) for o in r["objects"]]
        gts = {tid: [(o["category"], [o["hbb"][0], o["hbb"][1], o["hbb"][0] + o["hbb"][2], o["hbb"][1] + o["hbb"][3]]) for o in rv["objects"]] for tid, rv in tiles}
        curve = []
        for thr in [round(x, 2) for x in np.arange(0.35, 0.96, 0.05)]:
            tp = fp = fn = 0
            for tid in gts:
                t_, f_, n_ = match_eval(preds[tid], gts[tid], thr); tp += t_; fp += f_; fn += n_
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            curve.append(dict(threshold=thr, precision=round(p, 3), recall=round(r, 3), f1=round(2 * p * r / max(p + r, 1e-9), 3),
                              fixes_per_tile=round((fp + fn) / len(gts), 2)))
        # per-category best-F1 threshold (the "calibration" step of the plan)
        per_cat = {}
        for c in sorted({g[0] for v in gts.values() for g in v}):
            best = None
            for thr in [round(x, 2) for x in np.arange(0.35, 0.96, 0.05)]:
                tp = fp = fn = 0
                for tid in gts:
                    t_, f_, n_ = match_eval([p for p in preds[tid] if p[0] == c], [g for g in gts[tid] if g[0] == c], thr)
                    tp += t_; fp += f_; fn += n_
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if best is None or f1 > best["f1"]:
                    best = dict(threshold=thr, f1=round(f1, 3), tp=tp, fp=fp, fn=fn)
            per_cat[c] = best
        res[name] = dict(curve=curve, best=max(curve, key=lambda x: x["f1"]), per_category=per_cat)
        del S
        import torch; torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    out = dict(held_out_tiles=len(tiles), ckpt=a.ckpt, results=res, created=time.strftime("%F %T"),
               note="reviewer started from base proposals on these tiles: comparison favours the base model")
    path = os.path.join(OUT, "eval_" + (os.path.basename(os.path.dirname(a.ckpt)) if a.ckpt else "base") + ".json")
    json.dump(out, open(path, "w"), indent=1)
    if not a.ckpt:
        json.dump({c: v["threshold"] for c, v in res["base"]["per_category"].items()}, open(os.path.join(OUT, "thresholds_base.json"), "w"), indent=1)
    for name in res:
        print(name, "best:", res[name]["best"])
    print("written", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    t = sub.add_parser("train")
    t.add_argument("--gpu", type=int, default=1); t.add_argument("--device", default=None)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--lr", type=float, default=8e-5)
    t.add_argument("--name", default=None); t.add_argument("--force", action="store_true"); t.add_argument("--smoke", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--gpu", type=int, default=1); e.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(summary(), indent=1))
    elif a.cmd == "train":
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
