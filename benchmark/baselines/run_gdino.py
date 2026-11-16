"""Grounding DINO (base), open-set detector: the full sentence is the text query.

All boxes above the detector's own thresholds (box 0.25, text 0.25) are returned with their scores; the top box is the
single-target answer, and evaluate.py's --thr decides "says none" / multi-target sets.
Env: rsvg-shift/.venv-sam3 (transformers 5).  Usage: python run_gdino.py --gt ... --out ...
"""
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

import common

MODEL = "IDEA-Research/grounding-dino-base"


def main():
    a = common.args("Grounding DINO")
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(a.device).eval()

    @torch.no_grad()
    def predict(img, text):
        q = text.strip().lower().rstrip(".") + "."
        inp = proc(images=img, text=q, return_tensors="pt").to(a.device)
        out = model(**inp)
        res = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.25, text_threshold=0.25,
                                                          target_sizes=[img.size[::-1]])[0]
        order = res["scores"].argsort(descending=True)
        return dict(boxes=res["boxes"][order].tolist(), scores=[round(float(s), 4) for s in res["scores"][order]])

    common.run(a, predict, "grounding-dino-base")


if __name__ == "__main__":
    main()
