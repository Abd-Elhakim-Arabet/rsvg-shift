# Model selection (box stage), xView validation, 100 tiles

Run on 2026-10-13, before the validation in [README.md](README.md). Every method was reduced to its final boxes and scored with the same
one-to-one matcher at IoU ≥ 0.5 on the same 100 xView validation tiles (the first 100 of the 1,000 used in the validation).
Thresholds were picked on these same tiles (best F1), so absolute numbers are optimistic; only the ranking was used.
Only vehicles have enough objects here (1,603) to rank methods; the other categories have 0 to 13 objects on these tiles.
The SAM 3 rows used SAM 3's detection boxes and 14 prompts; the validated pipeline uses all 32 prompts and boxes taken from the masks.
Code: `scripts/archive/compare.py` (and the per-method scripts next to it). Raw runs: `data/archive/xview_eval/` (not published).

| method | vehicle P / R / F1 | all categories F1 (micro) |
|---|---|---|
| OWLv2+GDINO full (tuned on 1500 val) | 0.43 / 0.47 / **0.45** | 0.44 |
| OWLv2+GDINO sliced 2x · NMS | 0.55 / 0.48 / **0.51** | 0.44 |
| OWLv2+GDINO sliced 2x · NMM | 0.53 / 0.36 / **0.43** | 0.37 |
| OWLv2+GDINO sliced 2x+3x · NMS | 0.50 / 0.54 / **0.52** | 0.44 |
| OWLv2+GDINO sliced 2x+3x · NMM | 0.49 / 0.41 / **0.45** | 0.38 |
| Rex-Omni 1x | 0.54 / 0.34 / **0.42** | 0.42 |
| Rex-Omni 2x | 0.70 / 0.53 / **0.60** | 0.60 |
| Rex-Omni 3x | 0.65 / 0.51 / **0.57** | 0.57 |
| Rex-Omni SAHI crops · NMS | 0.64 / 0.66 / **0.65** | 0.63 |
| Rex-Omni SAHI crops · NMM | 0.64 / 0.59 / **0.62** | 0.60 |
| SAM 3 full · NMS | 0.72 / 0.70 / **0.71** | 0.68 |
| SAM 3 +2x crops · NMS | 0.74 / 0.71 / **0.72** | 0.69 |
| SAM 3 +2x crops · NMM | 0.76 / 0.72 / **0.74** | 0.71 |
| WBF[SAM 3 +2x crops · NMM + Rex-Omni SAHI crops · NMS] vote≥1 | 0.62 / 0.76 / **0.68** | 0.65 |
| WBF[SAM 3 +2x crops · NMM + Rex-Omni SAHI crops · NMS] vote≥2 | 0.82 / 0.61 / **0.70** | 0.69 |
| WBF[SAM 3 +2x crops · NMM + Rex-Omni SAHI crops · NMS + OWLv2+GDINO sliced 2x+3x · NMS] vote≥1 | 0.47 / 0.77 / **0.59** | 0.50 |
| WBF[SAM 3 +2x crops · NMM + Rex-Omni SAHI crops · NMS + OWLv2+GDINO sliced 2x+3x · NMS] vote≥2 | 0.77 / 0.68 / **0.72** | 0.70 |
| WBF[SAM 3 +2x crops · NMM + Rex-Omni SAHI crops · NMS + OWLv2+GDINO sliced 2x+3x · NMS] vote≥3 | 0.88 / 0.47 / **0.61** | 0.60 |

OWLv2 + Grounding DINO = both open-vocabulary detectors with per-category thresholds tuned on 1,500 other xView validation tiles; 
sliced = SAHI (whole tile + overlapping crops). Rex-Omni = Qwen2.5-VL-3B-based detector, on the upscaled tile or on crops. 
WBF = weighted boxes fusion of the best methods (vote = how many methods must agree).

**Decision:** SAM 3 with 2x crops and NMM merging was best on vehicles (F1 0.74) and overall, and fusing it with other methods did not help. 
It also returns masks directly, which the benchmark needs for every target.

**Qwen3.6-35B-A3B as a detector** was also tried (asked to list every instance as JSON boxes). It was stopped after 2 tiles: it found the real objects 
but also listed many objects that are not there, and took minutes per tile. Two tiles are too few to score, so it has no row above. 
Qwen3.6 is kept for writing the referring expressions, not for boxes.
