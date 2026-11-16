# Validation of the box stage (RSVG-Shift, Stage 1)

**What this checks:** RSVG-Shift's candidate boxes come from an automatic box stage, and humans then verify them.
Before trusting that stage, we measured it on two public datasets whose labels act as an answer key: **xView** and **FAIR1M**.
This folder holds everything needed to check these numbers: the predictions, the image lists, the scores and the code.

**Model:** SAM 3 ([`facebook/sam3`](https://huggingface.co/facebook/sam3), revision `3c879f39826c281e95690f02c7821c4de09afae7`), used zero-shot.
It was not fine-tuned on either dataset.

## 1. Summary

Precision / recall / F1 at IoU ≥ 0.5. Per category, the tiling (*zoom* = whole image + 2x crops, *no zoom* = whole image only)
and the score threshold are picked together on one half of the images and counted on the other half (see §4).
Pass marks set in the benchmark spec (§4): precision ≥ 0.90 **and** recall ≥ 0.85.

| category | xView: GT | xView: tiling | xView: P / R / F1 (upright boxes) | FAIR1M: GT | FAIR1M: tiling | FAIR1M: P / R / F1 (oriented boxes) |
|---|---|---|---|---|---|---|
| vehicle | 15,686 | zoom | 0.75 / 0.70 / **0.72** | 13,555 | zoom | 0.85 / 0.84 / **0.84** |
| airplane | 46 | no zoom | 0.89 / 0.91 / **0.90** | 264 | mixed | 0.88 / 0.92 / **0.90** |
| ship | 755 | zoom | 0.66 / 0.60 / **0.63** | 1,313 | zoom | 0.71 / 0.39 / **0.50** |
| storage tank | 106 | mixed | 0.72 / 0.55 / **0.62** | – | – | – |
| excavator | 71 | mixed | 0.43 / 0.41 / **0.42** | 69 | mixed | 0.04 / 0.12 / **0.06** |
| crane | 45 | mixed | 0.27 / 0.42 / **0.33** | – | – | – |
| tennis court | – | – | – | 65 | zoom | 0.60 / 0.40 / **0.48** |
| soccer field | – | – | – | 24 | no zoom | 0.39 / 0.54 / **0.46** |
| basketball court | – | – | – | 26 | no zoom | 0.05 / 0.12 / **0.07** |
| bridge | – | – | – | 33 | mixed | 0.13 / 0.09 / **0.11** |
| train (railway cars) | 220 | mixed | 0.08 / 0.07 / **0.07** | – | – | – |
| shipping container | 93 | no zoom | 0.07 / 0.23 / **0.11** | – | – | – |
| transmission tower | 44 | zoom | 0.01 / 0.02 / **0.01** | – | – | – |
| baseball field | – | – | – | 20 | zoom | 0.00 / 0.00 / **0.00** |
| **all scored categories (micro)** | 17,077 | | 0.70 / 0.68 / **0.69** | 15,378 | | 0.78 / 0.79 / **0.79** |

*mixed* = the two halves chose different tilings (each half is counted with the tiling picked on the other).
Categories with fewer than 20 objects are omitted from this table: tractor and helipad (xView), tractor and roundabout (FAIR1M).
They are listed in the full tables: [xview/results.md](xview/results.md) and [fair1m/results.md](fair1m/results.md), which also give
held-out F1 with the tiling fixed (always zoom / always no zoom).

**What it means:**
- **No category meets the pass marks.** The box stage therefore cannot be trusted alone. Every box in the benchmark is checked by a person, and this validation is why.
- **The box stage is a good proposal generator for the common categories.**
  - Vehicles score 0.72–0.84 F1 on two sensors.
  - Airplanes score 0.90 on both.
  - Ships score 0.50–0.63; small boats are the main misses.
  - Storage tanks score 0.62 (0.69 if no zoom were fixed in advance, see 5.1).
- **Some categories are weak and need extra care during verification, or a different source of boxes:**
  - Courts, fields and bridges (FAIR1M).
  - Railway cars, shipping containers, cranes and transmission towers (xView).
  - Excavators: 0.42 on xView, 0.06 on FAIR1M.

## 2. The detector

The same detector configuration was used on both datasets (`run_sam3.py`):

| setting | value |
|---|---|
| model | SAM 3, `facebook/sam3` @ `3c879f3…`, through `transformers` 5.19.0 (`Sam3Model`, `Sam3Processor`), torch 2.11.0+cu128, on an NVIDIA RTX 5090 |
| prompts | one text prompt per vocabulary entry, 32 prompts (`scripts/boxes.py`, `PROMPTS`). Several prompts can map to one category, e.g. car / truck / bus → vehicle |
| tiling | chosen per category (§4) between **no zoom** (the whole image only) and **zoom** (the whole image plus overlapping crops at 2x; crop side = half the short side, 25 % overlap). In zoom, a box cut by a crop edge is dropped, because the neighbouring crop or the whole image covers that object. Both runs are published: `predictions.json.gz` (zoom), `predictions_whole.json.gz` (no zoom) |
| boxes | from each predicted mask: the tight upright box (HBB), and the oriented box (OBB) from OpenCV `minAreaRect` |
| kept | all detections with score ≥ 0.15 and both sides ≥ 4 px (published in `predictions.json.gz`) |
| merging | greedy non-maximum merging per category: intersection over the smaller box ≥ 0.5; union HBB, top score, OBB of the top-scoring member. This re-joins objects cut at crop seams |
| threshold | one score threshold per category, chosen together with the tiling (§4) |

**Difference from the production run (stated so nobody is misled).** The boxes already produced for our 3,877 tiles
(`scripts/boxes_sam3.py`, `data/boxes_sam3/`) differ from the validated setup in two ways:
- They ran on the **whole tile only**, without 2x crops, for every category.
- They used a different de-duplication: NMS and IoU instead of NMM.

On the 100-tile model-selection run, adding the crops plus NMM raised vehicle F1 from 0.71 to 0.74 ([model_selection.md](model_selection.md)).
We will either re-run the production boxes with the validated setup or report the production setup separately.

## 3. Answer keys and sampling

| | xView | FAIR1M |
|---|---|---|
| sensor, resolution | WorldView-3, 0.3 m | Gaofen-2 and Google Earth, 0.3–0.8 m |
| labels | upright boxes, 60 classes | oriented boxes (4 corners), 37 classes with subtypes (Boeing737, Van, Tugboat, …) |
| images used | **1,000** from the validation split. We used the Hugging Face parquet copy (512 px tiles), shuffled with seed 0, and took the first 1,000 | **300** from part 1 of the train set (the test labels are not public). Label files were shuffled with seed 0. We kept the first 300 images that have at least one scored object and a longest side ≤ 1,500 px (most are 1,000 × 1,000) |
| image list | [xview/images.txt](xview/images.txt) (image ids) | [fair1m/images.txt](fair1m/images.txt) (file names) |
| scored on | upright boxes (that is all xView has) | **oriented boxes** (rotated IoU), with upright boxes as a reference |

**Class maps** (`common.py`: `XV_MAP`, `FMAP`):
- Only answer-key classes that match one of our categories are scored. For example, xView *Small Car*, *Bus* and *Pickup Truck* all count as **vehicle**.
- Detections of categories the answer key does not label (swimming pool, greenhouse, …) are ignored, never counted as false.
- Classes with no counterpart are not scored at all. Examples: buildings and *Shipping container lot* in xView, *Intersection* in FAIR1M.
- Two mapping choices to be aware of:
  - xView *Trailer* is **not** mapped to vehicle; FAIR1M *Trailer* **is**.
  - xView *Pylon* is mapped to transmission tower.

The labels are not redistributed here, because both datasets have their own licences. `evaluate.py` reads them from the original datasets placed under `dataset/`:
- `dataset/xview_hf/data/validation-00000-of-00001.parquet`
- `dataset/fair1m/part1/{images,labelXml}/`

## 4. Protocol

1. **Matching.** For each category and score threshold, the detections above the threshold are merged (NMM) and then matched one-to-one to the labels at IoU ≥ 0.5.
   - xView: upright boxes; pairs are taken in decreasing IoU.
   - FAIR1M: oriented boxes; predictions are taken in decreasing score, each to its best free label (rotated IoU via `cv2.intersectConvexConvex`).
   - Precision = TP / predictions; recall = TP / labels; F1 is their harmonic mean.
   - "All categories" sums TP, predictions and labels over the scored categories (micro average).
2. **Tiling and threshold choice: held-out (the headline numbers).**
   - The images are split into two halves (seed 0).
   - Per category, the best-F1 pair (tiling: zoom or no zoom; threshold: 0.15–0.90 grid in steps of 0.05) is picked on one half and counted on the other, in both directions; the counts are then summed.
   - This way no image is scored with a tiling or threshold chosen on it.
   - The two picks are listed in the results tables; when they differ, the category is unstable. Held-out F1 with the tiling fixed is listed too.
3. **In-sample (an upper bound, shown next to it).** The best tiling and threshold are picked and counted on all the images. It is optimistic and only shown for comparison.
4. **R at P ≥ 0.9.** The best recall reachable while precision stays ≥ 0.9, over the grid.
5. **Why FAIR1M uses oriented boxes.** FAIR1M labels are rotated rectangles. Turning a label into an upright box makes it much larger than the object when the object is diagonal and not rectangular.
   - An airplane at 45° fills only a small part of its upright box, while SAM 3's mask-based box stays tight.
   - On upright boxes, airplane F1 is about 0.2; on oriented boxes, the way FAIR1M is labelled, it is 0.91.
   - We checked that the merge method is not the cause: NMS, NMM and no merging all give about 0.2 on upright boxes.
   - Upright-box F1 is kept in the FAIR1M table as a reference.

## 5. Results in detail and known weaknesses

Full tables, including recall per answer-key class: [xview/results.md](xview/results.md), [fair1m/results.md](fair1m/results.md).
Machine-readable versions, with precision/recall curves over the threshold: `xview/results.json`, `fair1m/results.json`.

- **Vehicles.**
  - FAIR1M (0.84) scores better than xView (0.72). xView's 512 px tiles at 0.3 m hold dense parking lots, and SAM 3 misses part of the small cars there (recall 0.68 on *Small Car*).
  - Large and unusual trucks are found less often on both datasets: FAIR1M *Truck Tractor* 0.08, xView *Haul Truck* 0.17.
- **Ships.** Large ships are found (FAIR1M *Dry Cargo Ship* 0.69, *Tugboat* 0.79; xView *Container Ship* 0.92). Small boats are missed (FAIR1M *Fishing Boat* 0.31, *Motorboat* 0.23; xView *Sailboat* 0.52).
- **Courts, fields, bridges (FAIR1M).** Recall is low (tennis 0.55, basketball 0.12, baseball 0). See 5.1 for the follow-up.
- **Railway cars, shipping containers, transmission towers (xView).** Very low precision and recall. Not yet inspected.
  - A likely cause is again extent: xView labels each railway car and each container separately, and a pylon is a thin structure whose mask is hard to box.
  - This has not been verified yet. Either way, verifiers will have to split or redraw these boxes.
- **Excavators.** 0.42 F1 on xView and 0.06 on FAIR1M. The two datasets disagree, so this category is unreliable.

### 5.1 Zoom or no zoom, per category

A 2x crop can cut a large object (objects touching a crop edge are dropped, so only the whole-image pass can find them),
and the crop pieces can add false boxes. Small objects, on the other hand, need the zoom. So we ran SAM 3 a second time on
the whole image only (all 32 prompts, same images) and let each category use whichever tiling works best, chosen on held-out halves
together with the threshold. Held-out F1:

| category | dataset | GT | always zoom | always no zoom | chosen per half (headline) |
|---|---|---|---|---|---|
| soccer field | FAIR1M | 24 | 0.29 | 0.46 | **0.46** |
| crane | xView | 45 | 0.22 | 0.35 | **0.33** |
| airplane | xView | 46 | 0.86 | 0.90 | **0.90** |
| airplane | FAIR1M | 264 | 0.90 | 0.91 | **0.90** |
| storage tank | xView | 106 | 0.63 | 0.69 | **0.62** |
| shipping container | xView | 93 | 0.07 | 0.11 | **0.11** |
| tennis court | FAIR1M | 65 | 0.48 | 0.23 | **0.48** |
| basketball court | FAIR1M | 26 | 0.15 | 0.07 | **0.07** |
| bridge | FAIR1M | 33 | 0.14 | 0.13 | **0.11** |
| vehicle | xView / FAIR1M | 15,686 / 13,555 | 0.72 / 0.84 | 0.69 / 0.61 | **0.72 / 0.84** |
| all (micro) | xView / FAIR1M | | 0.68 / 0.79 | 0.66 / 0.58 | **0.69 / 0.79** |

- **Large objects** (soccer fields, cranes, airplanes, storage tanks) do better without zoom; **small ones** (vehicles, ships, tennis courts) need it.
- **Choosing on 20–100 objects is noisy.** For storage tanks, bridges and basketball courts the two halves disagree or pick the
  worse tiling, so the held-out number falls below the better fixed tiling. Overall (micro) the gain is small, because vehicles
  dominate the counts and keep the zoom.
- **A rule fixed in advance from object size** (no zoom when the objects are typically larger than about half a crop) would avoid
  this selection noise. We will use that rule for the production box stage; it is not what the headline numbers above measure.
- **Baseball fields are an extent mismatch (checked).** SAM 3 finds 90 % of them (a box overlaps the label), but its box is a median 5x
  the labelled area: FAIR1M labels the diamond, SAM 3 outlines the whole field. Only 15 % reach IoU 0.5. No tiling helps.
- **Bridges are partly missed, partly over-extended (checked).** 45 % have no overlapping box at score ≥ 0.3 (no zoom); the boxes
  that do overlap are a median 2x the labelled area (approach roads included).

### 5.2 Dismissing boxes far too big for their label

`scripts/size_filter.py` drops a box when its longest side is longer than any real object of its category could be
(using the tile's metres per pixel; e.g. 30 m for a vehicle, 150 m for a soccer field), or, for standard-size categories
(courts, containers, excavators, tractors, helipads), more than 4x the median of the other boxes with that label in the
image. Measured on both answer keys at the published thresholds (`validation/size_filter_check.py`, full table in
[`size_filter.md`](size_filter.md)): it removes 55 false alarms and 2 true objects. Biggest gains: FAIR1M tennis court F1
0.56 → 0.61 and soccer field 0.46 → 0.52; xView excavator 0.47 → 0.49. Vehicles are only checked against the physical
limit: comparing them with the other vehicles in the image removed real trucks and buses parked among cars (11 true
objects for 5 false alarms on xView). The published numbers above do not include this filter; the review tool applies it
to the boxes it pre-fills (dismissed boxes can be brought back as suggestions).

## 6. Caveats

- **Precision is a lower bound.** Both answer keys miss some objects (unlabelled parked cars are common in xView). A correct box on an unlabelled object counts as a false positive.
- **FAIR1M may be in SAM 3's training data.** We have not been able to rule this out. If it is, the FAIR1M numbers are flattering. xView is less likely to be in it, but this is not confirmed either.
- **Model selection overlaps with the xView evaluation.** SAM 3 was chosen on the first 100 of the 1,000 xView tiles ([model_selection.md](model_selection.md)). This affects 10 % of the xView images, and only the choice of method, not its settings.
- **Small counts.** Several categories have 20–100 objects, so their F1 can move by ±0.1 on another sample.
- **Different matching order.** Matching order differs slightly between upright boxes (by IoU) and oriented boxes (by score). Both are standard one-to-one greedy matchers.
- **xView resolution.** The xView copy used here is 512 px tiles, while our tiles are 800 px. Objects sit at the same ground resolution (0.3 m), but there is less context per tile.

## 7. Related check: no overlap with existing datasets

None of our 3,877 tiles is a copy, whole or partial, of an image in DIOR, DOTA, OPT-RSVG or VRSBench (any split).
The check found 0 flagged tiles.
- **Candidate search:** CLIP ViT-L/14 top-5 candidates plus pHash.
- **Verification:** SIFT and a RANSAC similarity transform.
- **Positive controls:** altered copies of 200 of our tiles were all found again, light and heavy alterations alike.

Full report: [leakage/report.md](leakage/report.md); flagged list (empty): `leakage/flagged.json`; code: `leakage.py`.

## 8. Reproduce

```bash
# 1. detections (GPU, ~10 s per image; shards let two GPUs share a run)
.venv-sam3/bin/python validation/run_sam3.py --dataset xview  --n 1000 --shard 0/2 --gpu 0   # and --shard 1/2 --gpu 1
.venv-sam3/bin/python validation/run_sam3.py --dataset xview  --n 1000 --merge
.venv-sam3/bin/python validation/run_sam3.py --dataset fair1m --n 300
# 1b. the same without crops (no zoom): add --no-crops to each command above (-> sam3_<n>_whole.pkl)
# 2. export the predictions and score (CPU, seconds)
.venv/bin/python validation/evaluate.py --dataset xview  --n 1000 --export
.venv/bin/python validation/evaluate.py --dataset fair1m --n 300  --export
# re-score from the published predictions only (no GPU, no SAM 3 needed):
.venv/bin/python validation/evaluate.py --dataset fair1m --n 300
```

**Prediction file format** (`<dataset>/predictions.json.gz`):
- `predictions.json.gz` is the zoom run, `predictions_whole.json.gz` the no-zoom run; same images, same format.
- One entry per image: `{id, size, dets}`.
- Each detection is `[category, score, hbb x1, y1, x2, y2, obb x1, y1, …, x4, y4]` in pixels.
- The file holds every detection kept at score ≥ 0.15, before merging, for all 32 prompts' categories.
- The model and its settings are stored in the file header.

**Check:** re-scoring FAIR1M from the published predictions reproduces the first FAIR1M run exactly. For example, vehicle OBB 0.85 / 0.84 / 0.84 and *Small Car* 5,579 / 6,363.

## 9. Files

| file | content |
|---|---|
| `README.md` | this report |
| `common.py` | answer-key loaders, class maps, merging (NMM), upright and oriented matching |
| `run_sam3.py` | runs the detector on an answer key (with or without crops) and caches every detection (`data/validation/`, not published) |
| `evaluate.py` | exports predictions, chooses tiling + threshold per category, scores, writes `results.json` / `results.md` |
| `xview/`, `fair1m/` | `predictions.json.gz` (zoom), `predictions_whole.json.gz` (no zoom), `images.txt`, `results.json`, `results.md` |
| `leakage.py`, `leakage/` | overlap check against DIOR, DOTA, OPT-RSVG, VRSBench |
| `model_selection.md` | how SAM 3 was chosen over OWLv2 + Grounding DINO, Rex-Omni and box fusion, and why Qwen3.6 was dropped as a detector |

The review tool's **Validation** tab (`tool/start.sh`, http://127.0.0.1:8765) shows the same numbers. It draws, for every image, the labels next to SAM 3's boxes, and has a threshold slider.
