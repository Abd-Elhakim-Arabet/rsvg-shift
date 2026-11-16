"""EarthDial 4B RGB (Soni et al., CVPR 2025; InternVL2-4B based), run as its authors' referred-object-detection eval
(src/earthdial/eval/rs_detection/detection_test.py): prompt "[refer] [hr_rgb_0.5] <image> \\n Give me the location of
<ref>{q}</ref>", dynamic 448-px tiles (max 6, thumbnail as in the model config), 2 beams, greedy, 100 new tokens.
Answer [[x1, y1, x2, y2, angle]] on a 0-100 grid of the whole image (possibly several boxes); every box is returned in
order (scores = None, first box = single-target answer), rotated boxes as obbs.
The vision encoder's flash-attention is switched off (not installed); same maths. The model is split over the GPUs
(SPLIT_LAYER env: LLM layers below it on GPU 0, default 12) so it runs next to other jobs.
Env: rsvg-code/.venv-llava.  Usage: python run_earthdial.py --gt ... --out ...
"""
import math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import common  # noqa: E402

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
CODE = os.path.join(PFE, "rsvg-code/EarthDial/src")
W = os.path.join(PFE, "rsvg-weights/earthdial")


def parse(ans, W0, H0):
    boxes, obbs = [], []
    for m in re.finditer(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*(-?\d+(?:\.\d+)?))?\s*\]", ans):
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5)); ang = float(m.group(5) or 0)
        x1, x2 = x1 / 100 * W0, x2 / 100 * W0; y1, y2 = y1 / 100 * H0, y2 / 100 * H0
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        t = math.radians(ang); c, s = math.cos(t), math.sin(t)
        q = [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
        boxes.append([min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)]); obbs.append(q)
    return boxes, obbs


def main():
    a = common.args("EarthDial")
    sys.path.insert(0, CODE)
    import torch
    from transformers import AutoTokenizer
    from earthdial.model.internvl_chat import InternVLChatConfig, InternVLChatModel
    from earthdial.train.dataset import build_transform, dynamic_preprocess
    cfg = InternVLChatConfig.from_pretrained(W)
    cfg.vision_config.use_flash_attn = False
    cfg.llm_config.attn_implementation = "eager"
    tok = AutoTokenizer.from_pretrained(W, trust_remote_code=True, use_fast=False)
    # split over the GPUs (it shares them with other jobs); the authors' script offers the same with --auto
    # vision encoder, projector, embeddings and output head on GPU 0, the 32 LLM layers split (InternVL's recipe)
    split = int(os.environ.get("SPLIT_LAYER", "12"))
    dmap = {"vision_model": 0, "mlp1": 0, "language_model.model.embed_tokens": 0, "language_model.model.norm": 0,
            "language_model.lm_head": 0, **{f"language_model.model.layers.{i}": 0 if i < split else 1 for i in range(32)}}
    model = InternVLChatModel.from_pretrained(W, config=cfg, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
                                              device_map=dmap).eval()
    dev = next(model.vision_model.parameters()).device
    size = model.config.force_image_size or model.config.vision_config.image_size
    tf = build_transform(is_train=False, input_size=size, normalize_type="imagenet")
    gen = dict(num_beams=2, max_new_tokens=100, min_new_tokens=1, do_sample=False, temperature=0.0)

    @torch.no_grad()
    def predict(img, text):
        tiles = dynamic_preprocess(img, image_size=size, use_thumbnail=model.config.use_thumbnail, max_num=6)
        px = torch.stack([tf(t) for t in tiles]).to(torch.bfloat16).to(dev)
        q = f"[refer] [hr_rgb_0.5] <image> \n Give me the location of <ref>{text.strip()}</ref>"
        ans = model.chat(tokenizer=tok, pixel_values=px, question=q, generation_config=gen, verbose=False)
        b, o = parse(ans, *img.size)
        return dict(boxes=b, scores=None, obbs=o, raw=ans)

    common.run(a, predict, "earthdial")


if __name__ == "__main__":
    main()
