# SAM 3 on FAIR1M: 300 images, oriented boxes, IoU ≥ 0.5

Sampling: label files shuffled with seed 0; first n images with a scored object and longest side <= 1500 px. Labels: oriented boxes (4 corners).
Tiling per category: *zoom* = whole image + 2x crops, *no zoom* = whole image only. Tiling and threshold are chosen together per category.
Held-out = tiling + threshold picked on one half of the images, counted on the other (both ways). In-sample = best tiling + threshold on all images (optimistic).
Categories with fewer than 20 objects are marked *few*: too few to judge.

| category | GT | tiling (halves) | threshold (halves) | held-out P / R / F1 | held-out F1, always zoom / always no zoom | in-sample P / R / F1 @ tiling, thr | R at P ≥ 0.9 | upright-box F1 (ref.) | passes P ≥ 0.90 and R ≥ 0.85 |
|---|---|---|---|---|---|---|---|---|---|
| vehicle | 13555 | zoom / zoom | 0.65 / 0.65 | 0.85 / 0.84 / **0.84** | 0.84 / 0.61 | 0.85 / 0.84 / 0.84 @ zoom, 0.65 | 0.75 | 0.81 | no |
| ship | 1313 | zoom / zoom | 0.45 / 0.7 | 0.71 / 0.39 / **0.50** | 0.50 / 0.43 | 0.64 / 0.46 / 0.53 @ zoom, 0.5 | 0.15 | 0.55 | no |
| airplane | 264 | zoom / no zoom | 0.75 / 0.7 | 0.88 / 0.92 / **0.90** | 0.90 / 0.91 | 0.90 / 0.92 / 0.91 @ no zoom, 0.7 | 0.82 | 0.21 | no |
| excavator | 69 | no zoom / zoom | 0.5 / 0.3 | 0.04 / 0.12 / **0.06** | 0.06 / 0.04 | 0.14 / 0.09 / 0.11 @ zoom, 0.7 | never | 0.09 | no |
| tennis court | 65 | zoom / zoom | 0.9 / 0.85 | 0.60 / 0.40 / **0.48** | 0.48 / 0.23 | 0.56 / 0.55 / 0.56 @ zoom, 0.85 | never | 0.54 | no |
| bridge | 33 | no zoom / zoom | 0.65 / 0.6 | 0.13 / 0.09 / **0.11** | 0.14 / 0.13 | 0.31 / 0.12 / 0.17 @ no zoom, 0.6 | never | 0.17 | no |
| basketball court | 26 | no zoom / no zoom | 0.8 / 0.35 | 0.05 / 0.12 / **0.07** | 0.15 / 0.07 | 0.30 / 0.12 / 0.17 @ no zoom, 0.8 | never | 0.22 | no |
| soccer field | 24 | no zoom / no zoom | 0.8 / 0.8 | 0.39 / 0.54 / **0.46** | 0.29 / 0.46 | 0.39 / 0.54 / 0.46 @ no zoom, 0.8 | never | 0.49 | no |
| baseball field | 20 | zoom / zoom | 0.15 / 0.15 | 0.00 / 0.00 / **0.00** | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 @ zoom, 0.15 | never | 0.00 | no |
| tractor *few* | 5 | zoom / zoom | 0.15 / 0.15 | 0.00 / 0.00 / **0.00** | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 @ zoom, 0.15 | never | 0.00 | no |
| roundabout *few* | 4 | zoom / zoom | 0.5 / 0.15 | 0.00 / 0.50 / **0.01** | 0.01 / 0.01 | 0.02 / 0.50 / 0.03 @ zoom, 0.5 | never | 0.02 | no |

All scored categories together (micro):

- held-out, tiling chosen per category: 0.78 / 0.79 / **0.79**
- held-out, always zoom: 0.78 / 0.79 / 0.79
- held-out, always no zoom: 0.65 / 0.52 / 0.58
- in-sample: 0.81 / 0.80 / 0.80

## Recall per answer-key class (in-sample tiling and threshold)

| class | our category | found / GT | recall |
|---|---|---|---|
| Small Car | vehicle | 5579 / 6363 | 0.88 |
| Van | vehicle | 4638 / 5614 | 0.83 |
| Dump Truck | vehicle | 752 / 921 | 0.82 |
| Cargo Truck | vehicle | 246 / 352 | 0.70 |
| other-vehicle | vehicle | 111 / 158 | 0.70 |
| Bus | vehicle | 33 / 56 | 0.59 |
| Truck Tractor | vehicle | 4 / 49 | 0.08 |
| Trailer | vehicle | 22 / 42 | 0.52 |
| Fishing Boat | ship | 128 / 415 | 0.31 |
| Dry Cargo Ship | ship | 203 / 293 | 0.69 |
| Motorboat | ship | 52 / 223 | 0.23 |
| other-ship | ship | 35 / 134 | 0.26 |
| Tugboat | ship | 80 / 101 | 0.79 |
| Engineering Ship | ship | 28 / 47 | 0.60 |
| Warship | ship | 30 / 43 | 0.70 |
| Liquid Cargo Ship | ship | 30 / 38 | 0.79 |
| Passenger Ship | ship | 16 / 19 | 0.84 |
| A220 | airplane | 76 / 81 | 0.94 |
| Boeing737 | airplane | 59 / 67 | 0.88 |
| other-airplane | airplane | 54 / 59 | 0.92 |
| A321 | airplane | 42 / 46 | 0.91 |
| Boeing777 | airplane | 4 / 4 | 1.00 |
| Boeing747 | airplane | 3 / 3 | 1.00 |
| A330 | airplane | 2 / 2 | 1.00 |
| ARJ21 | airplane | 1 / 1 | 1.00 |
| Boeing787 | airplane | 1 / 1 | 1.00 |
| Excavator | excavator | 6 / 69 | 0.09 |
| Tennis Court | tennis court | 36 / 65 | 0.55 |
| Bridge | bridge | 4 / 33 | 0.12 |
| Basketball Court | basketball court | 3 / 26 | 0.12 |
| Football Field | soccer field | 13 / 24 | 0.54 |
| Baseball Field | baseball field | 0 / 20 | 0.00 |
| Tractor | tractor | 0 / 5 | 0.00 |
| Roundabout | roundabout | 2 / 4 | 0.50 |
