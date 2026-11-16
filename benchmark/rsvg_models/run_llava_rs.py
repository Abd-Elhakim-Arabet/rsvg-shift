"""LLaVA-1.5-based remote-sensing models, run exactly as their authors' evaluation scripts (one box per sentence,
scores = None).

  --model geoground  GeoGround (Zhou et al. 2024), weights erenzhou/GeoGround, LLaVA code (haotian-liu/LLaVA).
                     Authors' inference_hbb.py: prompt "[refer] output the bounding box of the <ref>{q}</ref> in the
                     image.", image squashed to 336x336, llava_v1 template, greedy. Answer: Text-HBB on a 0-1000 grid.
  --model geochat    GeoChat (Kuckreja et al., CVPR 2024), weights MBZUAI/geochat-7B, GeoChat code.
                     Authors' batch_geochat_grounding.py: prompt "[refer] Give me the location of <p> {q} </p>", CLIP
                     processor at 504 (shortest edge + centre crop), greedy. Answer {<x1><y1><x2><y2>|<angle>} on a
                     0-100 grid; the rotated box is converted to its enclosing upright box (as GeoGround did).
The 7B model is split over the GPUs (--max-mem, GiB per GPU) so it can run next to other jobs.
Env: rsvg-code/.venv-llava (transformers 4.37.2; torch borrowed).  Usage: python run_llava_rs.py --model geoground --gt ... --out ...
"""
import math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import common  # noqa: E402

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
CODE = {"geoground": os.path.join(PFE, "rsvg-code/LLaVA"),
        "geochat": os.path.join(PFE, "rsvg-code/GeoChat")}
W = {"geoground": os.path.join(PFE, "rsvg-weights/geoground/llava-v1.5-7b-task-lora-geoground"),
     "geochat": os.path.join(PFE, "rsvg-weights/geochat")}


def pop(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    return default


def parse_geoground(ans, W0, H0):
    m = re.search(r"\[\s*\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", ans)
    if not m:
        return []
    v = [float(x) for x in m.groups()]
    s = 1.0 if max(v) <= 1.0 else 1000.0
    return [[v[0] / s * W0, v[1] / s * H0, v[2] / s * W0, v[3] / s * H0]]


def parse_geochat(ans, W0, H0, crop):
    m = re.search(r"\{<(-?\d+)><(-?\d+)><(-?\d+)><(-?\d+)>(?:\|<(-?\d+)>)?\}", ans)
    if not m:
        return [], []
    x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
    ang = float(m.group(5) or 0)
    # 0-100 grid over the centre crop the processor fed the model (the whole image when it is square)
    S = min(W0, H0); ox, oy = (W0 - S) / 2, (H0 - S) / 2
    x1, x2 = (ox + x / 100 * S for x in (x1, x2)); y1, y2 = (oy + y / 100 * S for y in (y1, y2))
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    t = math.radians(ang); c, s = math.cos(t), math.sin(t)
    q = [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
    return [[min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)]], [q]


def main():
    name = pop("--model"); mem = pop("--max-mem", "11,9")
    a = common.args(name)
    sys.path.insert(0, CODE[name])
    import torch, transformers
    # spread the 7B model over the GPUs within the given budget (the authors' loaders do not expose max_memory)
    budget = {i: f"{g}GiB" for i, g in enumerate(mem.split(","))}
    _fp = transformers.PreTrainedModel.from_pretrained.__func__
    transformers.PreTrainedModel.from_pretrained = classmethod(
        lambda c, *x, **k: _fp(c, *x, **({**k, "max_memory": budget} if k.get("device_map") == "auto" else k)))
    pkg = "llava" if name == "geoground" else "geochat"
    if name == "geochat":   # its unused MPT variant needs a transformers 4.31 private symbol: stub it out
        import types
        sys.modules["geochat.model.language_model.geochat_mpt"] = types.SimpleNamespace(GeoChatMPTForCausalLM=None, GeoChatMPTConfig=None)
        # The checkpoint stores the 336-px CLIP tower, the model is built for 504 px, and the authors' loader reloads
        # CLIP (interpolated to 504) right after loading anyway. Make the deferred tower truly lazy so its stored
        # weights are simply ignored instead of clashing with the 504-px shapes.
        import torch.nn as nn
        import geochat.model.multimodal_encoder.clip_encoder as ce

        def lazy(self, vt, args, delay_load=False):
            nn.Module.__init__(self)
            self.is_loaded, self.vision_tower_name = False, vt
            self.select_layer, self.select_feature = args.mm_vision_select_layer, getattr(args, "mm_vision_select_feature", "patch")
            if not delay_load:
                self.load_model()
        ce.CLIPVisionTower.__init__ = lazy
    C = __import__(f"{pkg}.constants", fromlist=["x"])
    conv_templates = __import__(f"{pkg}.conversation", fromlist=["x"]).conv_templates
    load_pretrained_model = __import__(f"{pkg}.model.builder", fromlist=["x"]).load_pretrained_model
    tokenizer_image_token = __import__(f"{pkg}.mm_utils", fromlist=["x"]).tokenizer_image_token
    tok, model, proc, _ = load_pretrained_model(W[name], None, "llava_" + name, device_map="auto")
    model.eval()
    dev = model.get_input_embeddings().weight.device
    side = 336 if name == "geoground" else 504

    @torch.no_grad()
    def predict(img, text):
        q = text.strip()
        qs = (f"[refer] output the bounding box of the <ref>{q}</ref> in the image." if name == "geoground"
              else f"[refer] Give me the location of <p> {q} </p>")
        qs = (C.DEFAULT_IM_START_TOKEN + C.DEFAULT_IMAGE_TOKEN + C.DEFAULT_IM_END_TOKEN if model.config.mm_use_im_start_end
              else C.DEFAULT_IMAGE_TOKEN) + "\n" + qs
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], qs); conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tok, C.IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(dev)
        im = img.resize((336, 336)) if name == "geoground" else img
        px = proc.preprocess([im], crop_size={"height": side, "width": side}, size={"shortest_edge": side},
                             return_tensors="pt")["pixel_values"].half().to(dev)
        out = model.generate(ids, images=px, do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True)
        # GeoChat's (older LLaVA) generate echoes the prompt; current LLaVA returns only the new tokens
        ans = tok.batch_decode(out[:, ids.shape[1]:] if name == "geochat" else out, skip_special_tokens=True)[0].strip()
        ans = ans[:-4].strip() if ans.endswith("</s>") else ans
        W0, H0 = img.size
        if name == "geoground":
            return dict(boxes=parse_geoground(ans, W0, H0), scores=None, raw=ans)
        b, q4 = parse_geochat(ans, W0, H0, side)
        return dict(boxes=b, scores=None, obbs=q4, raw=ans)

    common.run(a, predict, name)


if __name__ == "__main__":
    main()
