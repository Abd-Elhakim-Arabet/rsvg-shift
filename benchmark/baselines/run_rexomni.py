"""Rex-Omni (IDEA, 3B, Qwen2.5-VL based detector-MLLM): the sentence is given as the one "category" of its detection
task, which is how its referring examples work. Returns a SET of boxes (possibly empty), score 1.0 each, first box =
single-target answer.
Env: rsvg-shift/.venv (rex_omni installed).  Usage: python run_rexomni.py --gt ... --out ...
"""
import common


def main():
    a = common.args("Rex-Omni")
    from rex_omni import RexOmniWrapper
    m = RexOmniWrapper(model_path="IDEA-Research/Rex-Omni", backend="transformers", max_tokens=2048, temperature=0.0,
                       top_p=0.05, top_k=1, repetition_penalty=1.05, attn_implementation="sdpa", device_map=a.device)

    def predict(img, text):
        q = text.strip().rstrip(".")
        r = m.inference(images=img, task="detection", categories=[q])[0]
        if not r.get("success"):
            raise RuntimeError(r.get("error"))
        boxes = []
        for v in (r.get("extracted_predictions") or {}).values():
            for p in v:
                if p.get("type") == "box":
                    boxes.append(list(p["coords"]))
        return dict(boxes=boxes, scores=[1.0] * len(boxes), raw=r.get("raw_output"))

    common.run(a, predict, "rex-omni")


if __name__ == "__main__":
    main()
