"""LQVG (Lan et al., TGRS 2024): language-query DETR-style RSVG specialist, one box per sentence (scores = None).

Released weights: DIOR-RSVG/checkpoint.pth and RSVG-HR/checkpoint.pth (authors' Google Drive); args come from the
checkpoint. Pre-processing as the authors' inference_rsvg.py: lower-cased, whitespace-normalised caption, RGB
letterbox to 800 px, ImageNet normalisation; the answer is the query with the highest score.
Runtime patches: the deformable-attention CUDA op shipped with the repo is built for py3.7, so the repo's own PyTorch
reference implementation is used instead (same maths, slower); 'roberta-base' -> FacebookAI/roberta-base (cached).
Env: rsvg-code/.venv-spec.  Usage: python run_lqvg.py --weights dior|hr --gt ... --out ...
"""
import os, sys, types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import common  # noqa: E402

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
CODE = os.path.join(PFE, "rsvg-code/LQVG")
W = os.path.join(PFE, "rsvg-weights/lqvg")
CKPT = {"dior": "DIOR-RSVG/checkpoint.pth", "hr": "RSVG-HR/checkpoint.pth"}


def main():
    weights = sys.argv[sys.argv.index("--weights") + 1]
    del sys.argv[sys.argv.index("--weights"):sys.argv.index("--weights") + 2]
    a = common.args(f"LQVG ({weights})")
    sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "models", "ops"))
    import numpy as np, torch, torchvision, transformers
    import torchvision.transforms as T
    fake = types.SimpleNamespace()
    sys.modules["MultiScaleDeformableAttention"] = fake          # must exist before the repo's ops are imported
    from functions.ms_deform_attn_func import ms_deform_attn_core_pytorch
    fake.ms_deform_attn_forward = lambda v, s, lsi, loc, w, step: ms_deform_attn_core_pytorch(v, s, loc, w)
    _rn = torchvision.models.resnet50
    torchvision.models.resnet50 = lambda *x, **k: _rn(*x, **{**k, "pretrained": False})
    for cls in (transformers.RobertaModel, transformers.RobertaTokenizerFast):
        _fp = cls.from_pretrained.__func__
        cls.from_pretrained = classmethod(lambda c, n, *x, _f=_fp, **k: _f(c, "FacebookAI/roberta-base" if n == "roberta-base" else n, *x, **k))
    from models import build_model
    from util.box_ops import box_cxcywh_to_xyxy
    from util.transforms import letterbox

    ck = torch.load(os.path.join(W, CKPT[weights]), map_location="cpu", weights_only=False)
    args = ck["args"]; args.device = a.device; args.masks = False; args.distributed = False
    model, _, _ = build_model(args)
    miss, unexp = model.load_state_dict(ck["model"], strict=False); del ck
    if miss:
        print("missing keys:", miss[:5], flush=True)
    model.to(a.device).eval()
    tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def predict(img, text):
        im, _, ratio, dw, dh = letterbox(np.asarray(img), np.zeros_like(np.asarray(img)), 800)
        x = tf(im)[None][None].to(a.device)                      # [B=1, T=1, 3, H, W] as the authors' loader
        h, w = x.shape[-2:]
        out = model(x, [" ".join(text.lower().split())], [{"size": torch.as_tensor([h, w]).to(a.device)}])
        score = out["pred_logits"][0].sigmoid().squeeze(0).max(-1)[0]
        b = box_cxcywh_to_xyxy(out["pred_boxes"][0][0, score.argmax()]).cpu() * torch.tensor([w, h, w, h])
        W0, H0 = img.size
        box = [float((b[0] - dw) / ratio), float((b[1] - dh) / ratio), float((b[2] - dw) / ratio), float((b[3] - dh) / ratio)]
        return dict(boxes=[[max(0., box[0]), max(0., box[1]), min(W0, box[2]), min(H0, box[3])]], scores=None)

    common.run(a, predict, f"lqvg_{weights}")


if __name__ == "__main__":
    main()
