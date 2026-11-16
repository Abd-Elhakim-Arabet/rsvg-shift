"""LPQR-DVG (Tang et al., TGRS 2025): diffusion-based RSVG specialist, one box per sentence (scores = None).

Released weights: best_checkpoint_DIOR-RSVG.pth and best_checkpoint_OPT-RSVG.pth (authors' Google Drive).
Pre-processing exactly as the authors' test.py: lower-cased phrase, BERT tokens (max 40), letterbox to 800 px
(BGR, ImageNet normalisation, padding mask), diffusion sampler with the test defaults (sample_T 5, cfg 7.5).
The sampler starts from Gaussian noise; the noise is seeded per sentence so runs are repeatable.
Env: rsvg-code/.venv-spec.  Usage: python run_lpqr_dvg.py --weights dior|opt --gt ... --out ...
"""
import os, sys, zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import common  # noqa: E402

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
CODE = os.path.join(PFE, "rsvg-code/LPQR-DVG/LPQR-DVG")
W = os.path.join(PFE, "rsvg-weights/lpqr_dvg")
CKPT = {"dior": "best_checkpoint_DIOR-RSVG.pth", "opt": "best_checkpoint_OPT-RSVG.pth"}


def main():
    weights = sys.argv[sys.argv.index("--weights") + 1]
    del sys.argv[sys.argv.index("--weights"):sys.argv.index("--weights") + 2]
    a = common.args(f"LPQR-DVG ({weights})")
    sys.path.insert(0, CODE)
    import cv2, numpy as np, torch, torchvision
    from einops import rearrange
    from torchvision.transforms import Compose, Normalize, ToTensor
    # the checkpoint holds every weight: skip the ImageNet / DETR initialisations the constructor would fetch
    _rn = torchvision.models.resnet50
    torchvision.models.resnet50 = lambda *x, **k: _rn(*x, **{**k, "pretrained": False})
    import importlib
    ff = importlib.import_module("models.unet_generate.feature_fusion.feature_fusion")
    ff.load_weights = lambda m, p: m
    from data_loader import convert_examples_to_features, read_examples
    from models import build_unet_generate_model
    from models.diffusion import GaussianDiffusionSampler
    from pytorch_pretrained_bert import BertTokenizer
    from utils.transforms import letterbox

    ck = torch.load(os.path.join(W, CKPT[weights]), map_location="cpu", weights_only=False)
    args = ck["args"]
    args.bert_model = args.bert_token_mode = os.path.join(W, "bert-base-uncased")
    args.sample_T = 5                                          # authors' test.py default
    dev = torch.device(a.device)
    model = build_unet_generate_model(args).to(dev).eval()
    model.load_state_dict(ck["diffusion_unet_model"]); del ck
    sampler = GaussianDiffusionSampler(model, args.beta_1, args.beta_T, args.sample_T, 2, args.mean_type,
                                       args.var_type, args.cfg_scale_factor).to(dev)
    tok = BertTokenizer.from_pretrained(args.bert_token_mode)
    tf = Compose([ToTensor(), Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    S = args.size

    @torch.no_grad()
    def predict(img, text):
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        im, mask, ratio, dw, dh = letterbox(bgr, np.zeros_like(bgr), S)
        f = convert_examples_to_features(read_examples(text.lower(), 0), seq_length=args.max_query_len, tokenizer=tok)[0]
        x = tf(im)[None].to(dev)
        m = (torch.from_numpy(mask)[None, :, :, 0] == 255).to(dev)
        wid = torch.tensor([f.input_ids], device=dev); wm = torch.tensor([f.input_mask], device=dev)
        g = torch.Generator().manual_seed(zlib.crc32(text.encode()))
        x_T = ((torch.randn(1, 1, 2, 2, generator=g) * 2 - 1.) * 2.0).to(dev)
        x0 = torch.clamp(sampler(x_T, x, m, wid, wm), -2.0, 2.0)
        p = rearrange(((x0 / 2.0) + 1) / 2., "b d h w -> b (d h w)")[0].cpu()
        b = torch.cat([p[:2] - p[2:] / 2, p[:2] + p[2:] / 2]) * (S - 1)
        W0, H0 = img.size
        box = [float((b[0] - dw) / ratio), float((b[1] - dh) / ratio), float((b[2] - dw) / ratio), float((b[3] - dh) / ratio)]
        box = [max(0., box[0]), max(0., box[1]), min(W0, box[2]), min(H0, box[3])]
        return dict(boxes=[box], scores=None)

    common.run(a, predict, f"lpqr-dvg_{weights}")


if __name__ == "__main__":
    main()
