"""LocateAnything-3B (NVIDIA, general grounding) and O2-VG (the same model fine-tuned on remote-sensing grounding:
DIOR-R-RSVG, VRSBench, AVVG; rotated boxes).

  --weights base : LocateAnything-3B, prompt "Locate all the instances that match ..." -> a SET of boxes (may be empty;
                   score 1.0 each, first box = single-target answer).
  --weights o2vg | o2vg_dior : O2-VG (AVVG or DIOR-R-RSVG checkpoint), prompt "Locate a single instance ..." (the only prompt it was trained on) -> exactly one rotated
                   box; scores = None (it cannot say "none").
Images are downscaled to fit 1024 px (native-resolution ViT); outputs are normalized (0-1000) so they map back exactly.
Env: o2vg-demo/.venv.  Usage: python run_locateanything.py --weights base|o2vg --gt ... --out ...
"""
import math, os, sys

import common

sys.argv, _w = [x for x in sys.argv], None
PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
W = {"base": os.path.join(PFE, "o2vg-demo/weights/LocateAnything-3B"),
     "o2vg": os.path.join(PFE, "o2vg-demo/weights/avvg_1024x576_lr4e-5_grad_acc16_ep2"),
     "o2vg_dior": os.path.join(PFE, "rsvg-weights/o2vg_dior_r_rsvg/dior_r_rsvg_lr4e-5_grad_acc16_ep2")}


def corners(cx, cy, w, h, ang):
    t = math.radians(ang); c, s = math.cos(t), math.sin(t)
    return [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


def main():
    weights = sys.argv[sys.argv.index("--weights") + 1]
    del sys.argv[sys.argv.index("--weights"):sys.argv.index("--weights") + 2]
    a = common.args(f"LocateAnything ({weights})")
    sys.path.insert(0, os.path.join(PFE, "Eagle_o2_vg/Embodied"))
    import torch
    from locateanything_worker import LocateAnythingWorker
    wk = LocateAnythingWorker(W[weights], device=a.device, dtype=torch.bfloat16)

    def predict(img, text):
        W0, H0 = img.size
        small = img.copy(); small.thumbnail((1024, 1024))
        phrase = text.strip().rstrip(".")
        if weights.startswith("o2vg"):
            r = wk.ground_single(small, phrase, generation_mode="hybrid")
            bs = LocateAnythingWorker.parse_rotated_boxes(r["answer"], W0, H0)
            obbs = [corners(b["cx"], b["cy"], b["w"], b["h"], b["angle"]) for b in bs][:1]
            boxes = [[min(x for x, _ in q), min(y for _, y in q), max(x for x, _ in q), max(y for _, y in q)] for q in obbs]
            return dict(boxes=boxes, scores=None, obbs=obbs, raw=r["answer"])
        r = wk.ground_multi(small, phrase, generation_mode="hybrid", max_new_tokens=512)
        bs = LocateAnythingWorker.parse_boxes(r["answer"], W0, H0)
        boxes = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in bs]
        return dict(boxes=boxes, scores=[1.0] * len(boxes), raw=r["answer"])

    common.run(a, predict, {"base": "locateanything-3b", "o2vg": "o2-vg", "o2vg_dior": "o2-vg_dior"}[weights])


if __name__ == "__main__":
    main()
