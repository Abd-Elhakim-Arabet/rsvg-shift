# RSVG-Shift

**RSVG-Shift** is a test-only benchmark for remote sensing visual grounding (RSVG): given an aerial image and a
referring expression, a model must locate the object(s) the expression describes, or answer that nothing matches.

Current RSVG benchmarks take their test images from the same few collections as the training data. RSVG-Shift uses new
aerial imagery from four national mapping agencies, which none of the evaluated models was trained on. It is organised
in blocks that change one factor at a time (image source, object category, number of targets). The gap between two
blocks therefore measures the cost of a single shift.

| | |
|---|---|
| **Dataset** | [huggingface.co/datasets/HakimAr42/rsvg-shift](https://huggingface.co/datasets/HakimAr42/rsvg-shift) |
| **Paper** | *RSVG-Shift: A Benchmark for Evaluating Generalisation in Remote Sensing Visual Grounding* (link when available) |
| **Evaluate your model** | [`benchmark/rsvg_shift.py`](benchmark/rsvg_shift.py), one function call, see [below](#evaluate-your-model) |
| **Review tool** | [`tool/`](tool/), the annotation and sentence-review tool used to build the benchmark |

## The benchmark at a glance

| block | images | what changes compared with DIOR-RSVG | expressions |
|---|---|---|---|
| A | DIOR-RSVG test (references only) | nothing: original DIOR-RSVG sentences, the in-distribution reference | 300 |
| B | new sources | image source, seen categories | 808 |
| C | new sources | image source and fine-grained or novel categories | 1,037 |
| G | new sources | number of targets: several (2–6) or none | 319 multi + 413 zero |

- 409 new images from IGN (France), PDOK (Netherlands), swisstopo (Switzerland) and NAIP (USA), at 0.2–0.6 m.
- 6,098 objects in 30 categories. **Every** instance of the 30 categories is annotated on each image, with a
  horizontal box, an oriented box and a mask.
- Paired simple and complex expressions on the same object, and multi- and zero-target expressions. Each expression is
  tagged with its block, category level, expression type and target count.
- Boxes proposed by SAM 3 and corrected by a human on every image. Expressions are admitted only if two independent
  vision-language models, not told the target, pick the intended object. A random human audit puts the remaining
  expression error at 5.2% (95% CI 2.3–10.0%).

On this benchmark, RSVG models that score 80–85% Pr@0.5 on DIOR-RSVG test images (block A) fall to 19–38% on the new
imagery (block B). The general-purpose model Rex-Omni loses less, from 67.0% to 42.7%, and is the most accurate model on
the new imagery.

## Evaluate your model

**1. Install** (Python 3.10+):

```bash
git clone https://github.com/Abd-Elhakim-Arabet/rsvg-shift && cd rsvg-shift
pip install -r requirements.txt
```

**2. Wrap your model** in a function that takes a PIL image and a sentence and returns a box:

```python
def predict(image, text):          # image: PIL.Image (RGB), text: str
    box = my_model(image, text)    # your model here
    return box                     # [x1, y1, x2, y2] in pixels, or None for "nothing matches"
```

**3. Run the benchmark** from the root of the repository:

```python
import sys; sys.path.insert(0, "benchmark")
import rsvg_shift

results = rsvg_shift.evaluate(predict, out="my_model", dior_root="path/to/DIOR-RSVG")
```

That is all. The first call downloads the benchmark (409 images, about 0.4 GB, cached afterwards). `evaluate` runs
`predict` on every expression, saves the answers to `my_model.jsonl` (an interrupted run resumes where it stopped) and
prints the scores:

```text
2877 expressions, 0 without prediction
Pr@0.5 overall  26.9  [24.6, 29.3]
block   Pr@0.5   95% CI         mIoU   N-acc  multi F1
  A      82.7   [78.3, 86.7]    75.4    -      -
  B      26.2   [22.2, 30.4]    25.0    -      -
  C      11.3   [ 9.1, 13.7]    11.6    -      -
  G       -                      -      -     16.9
  gap source (A - B): +56.4 points  CI [50.6, 62.2]
  gap category (B - C): +15.0 points  CI [10.5, 19.2]
```

(here LQVG, a specialist trained on DIOR-RSVG). All metrics are also written to `my_model.results.json`.

**Options**

| argument | what it does |
|---|---|
| `dior_root=` | your copy of the [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch) dataset (folder with `JPEGImages/` and `Annotations/`). Block A is DIOR-RSVG test data, which cannot be redistributed; leave it out and blocks B, C and G are still scored. |
| `limit=50` | a quick trial on the first 50 expressions, to check that boxes come back in the right format |
| `blocks="BC"` | score only some blocks |
| `thr=0.5` | score threshold for block G and "nothing matches" (only used when `predict` returns scores) |

**What `predict` may return**

| return value | meaning |
|---|---|
| `[x1, y1, x2, y2]` | one box (pixels of the original image, upright, corner format) |
| `[[x1, y1, x2, y2], ...]` | several boxes, best first (needed for multi-target expressions) |
| `None` or `[]` | nothing matches |
| `{"boxes": [...], "scores": [...]}` | boxes with confidence scores; optional `"obbs"` (4 corner points) and `"masks"` (COCO RLE) are scored too |

**Already have predictions?** Write one JSON line per expression and score the file from the command line:

```json
{"image_id": "ign_ile-de-france_0034", "expr_id": "e1", "boxes": [[x1, y1, x2, y2]], "scores": [0.9]}
```

```bash
python benchmark/rsvg_shift.py score my_model.jsonl --dior path/to/DIOR-RSVG
```

The metrics are Pr@0.5 (main), Pr@0.7, mIoU and cumIoU for single targets, plus N-acc, T-acc and multi-target F1 for
block G, with 95% bootstrap intervals over images, because expressions on the same image are not independent.
`benchmark/baselines/` holds the runners of the ten models in the paper, as complete examples.

## Exploring the data

Open [`notebooks/explore_rsvg_shift.ipynb`](notebooks/explore_rsvg_shift.ipynb) for a guided tour: it downloads the
benchmark and walks through the images, annotations and expressions. To read the records yourself:

```python
from datasets import load_dataset
bench = load_dataset("HakimAr42/rsvg-shift", "benchmark", split="test")   # one record per image
```

Each record holds the image's `objects` (`hbb`, `obb`, `mask`) and its `expressions` (`text`, `targets`, tags). The
format is described in the [dataset card](https://huggingface.co/datasets/HakimAr42/rsvg-shift).

## Repository layout

| path | what |
|---|---|
| `benchmark/` | `rsvg_shift.py` (one-call evaluation), `evaluate.py` (metrics), `export.py` (assembles the benchmark from reviewed tiles and checked expressions), `audit.py` (human audit), `block_a.py`, the model runners in `baselines/` and `rsvg_models/`, and `run_baselines.sh` |
| `scripts/` | construction pipeline: tile locations from OpenStreetMap, tile download and quality gates, SAM 3 box stage, tile selection, expression writing and checking, hub upload |
| `tool/` | review tool: correct boxes and masks tile by tile (with SAM assistance), and keep, edit or reject expressions |
| `validation/` | validation of the box stage against xView and FAIR1M, and the near-duplicate (leakage) check |
| `analysis/` | the statistics and figures behind the reported numbers |
| `notebooks/` | `explore_rsvg_shift.ipynb`, a first look at the data |
| `samples/` | the tile location lists |

## Reproducing the pipeline and the baselines

The scripts expect third-party datasets, model code and weights in one workspace folder, by default the folder that
contains this repository:

```
<workspace>/
  rsvg-shift/      this repository
  dataset/         DIOR-RSVG, DOTA, OPT-RSVG, VRSBench, xView, FAIR1M, ... (downloaded separately)
  rsvg-code/       code of the evaluated RSVG models
  rsvg-weights/    their weights (benchmark/rsvg_models/download.sh)
```

Set `RSVG_WORKSPACE=/path/to/workspace` to use another location. Our tiles, raw box output and reviews go to `data/`
(not in git). Run every script from the repository root. Each script explains its options in its docstring
(`python <script> --help`). `requirements-pipeline.txt` lists the extra packages for the pipeline. SAM 3 needs
`transformers>=5`, and the model runners need each model's own environment.

## Review tool

```bash
bash tool/start.sh            # http://127.0.0.1:8765, press ? for the keys
```

The tool lists the tiles to review. For each tile, the reviewer checks every object's category, upright box, rotated
box and mask, fixes what is wrong, and marks the tile done. Edits go to `data/review_boxes_sam3/`, with the active time
and the changes against the SAM 3 proposals. The raw proposals are never modified. The **Sentences** tab is where
expressions are kept, edited or rejected. To serve other machines, set `TOOL_AUTH=user:password` (and optionally
`TOOL_AUTH_MAIN`) and start it with `--host 0.0.0.0`. `--second-port` opens a separate view for a second annotator
(agreement studies). See [`tool/README.md`](tool/README.md).

## Licence

- **Code** (this repository): MIT, see [`LICENSE`](LICENSE).
- **Annotations** (boxes, masks, expressions): CC BY 4.0.
- **Images** keep the licence of their source: IGN (Licence Ouverte / Etalab 2.0), PDOK (CC BY 4.0), swisstopo (open
  government data terms) and NAIP (public domain). Attribution requirements are listed on the dataset card.

## Citation

The citation will be added when the paper is available.
