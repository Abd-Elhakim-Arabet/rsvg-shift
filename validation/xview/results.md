# SAM 3 on xView: 1000 images, upright boxes, IoU ≥ 0.5

Sampling: validation split shuffled with seed 0, first n images. Labels: upright boxes.
Tiling per category: *zoom* = whole image + 2x crops, *no zoom* = whole image only. Tiling and threshold are chosen together per category.
Held-out = tiling + threshold picked on one half of the images, counted on the other (both ways). In-sample = best tiling + threshold on all images (optimistic).
Categories with fewer than 20 objects are marked *few*: too few to judge.

| category | GT | tiling (halves) | threshold (halves) | held-out P / R / F1 | held-out F1, always zoom / always no zoom | in-sample P / R / F1 @ tiling, thr | R at P ≥ 0.9 | passes P ≥ 0.90 and R ≥ 0.85 |
|---|---|---|---|---|---|---|---|---|
| vehicle | 15686 | zoom / zoom | 0.65 / 0.6 | 0.75 / 0.70 / **0.72** | 0.72 / 0.69 | 0.77 / 0.68 / 0.72 @ zoom, 0.65 | 0.29 | no |
| ship | 755 | zoom / zoom | 0.55 / 0.5 | 0.66 / 0.60 / **0.63** | 0.63 / 0.53 | 0.65 / 0.62 / 0.63 @ zoom, 0.45 | never | no |
| train | 220 | no zoom / zoom | 0.2 / 0.4 | 0.08 / 0.07 / **0.07** | 0.07 / 0.05 | 0.20 / 0.17 / 0.18 @ zoom, 0.4 | never | no |
| storage tank | 106 | zoom / no zoom | 0.85 / 0.75 | 0.72 / 0.55 / **0.62** | 0.63 / 0.69 | 0.73 / 0.65 / 0.69 @ no zoom, 0.75 | never | no |
| shipping container | 93 | no zoom / no zoom | 0.75 / 0.7 | 0.07 / 0.23 / **0.11** | 0.07 / 0.11 | 0.08 / 0.18 / 0.11 @ no zoom, 0.75 | never | no |
| excavator | 71 | zoom / no zoom | 0.7 / 0.65 | 0.43 / 0.41 / **0.42** | 0.45 / 0.42 | 0.54 / 0.42 / 0.47 @ zoom, 0.75 | never | no |
| airplane | 46 | no zoom / no zoom | 0.85 / 0.85 | 0.89 / 0.91 / **0.90** | 0.86 / 0.90 | 0.89 / 0.91 / 0.90 @ no zoom, 0.85 | 0.80 | no |
| crane | 45 | no zoom / zoom | 0.55 / 0.65 | 0.27 / 0.42 / **0.33** | 0.22 / 0.35 | 0.27 / 0.49 / 0.35 @ no zoom, 0.55 | never | no |
| transmission tower | 44 | zoom / zoom | 0.15 / 0.15 | 0.01 / 0.02 / **0.01** | 0.01 / 0.00 | 0.01 / 0.02 / 0.01 @ zoom, 0.15 | never | no |
| tractor *few* | 9 | no zoom / no zoom | 0.25 / 0.3 | 0.08 / 0.11 / **0.10** | 0.04 / 0.10 | 0.15 / 0.22 / 0.18 @ no zoom, 0.25 | never | no |
| helipad *few* | 2 | zoom / zoom | 0.15 / 0.8 | 0.00 / 1.00 / **0.01** | 0.01 / 0.03 | 0.50 / 1.00 / 0.67 @ zoom, 0.8 | never | no |

All scored categories together (micro):

- held-out, tiling chosen per category: 0.70 / 0.68 / **0.69**
- held-out, always zoom: 0.69 / 0.68 / 0.68
- held-out, always no zoom: 0.69 / 0.63 / 0.66
- in-sample: 0.74 / 0.67 / 0.70

## Recall per answer-key class (in-sample tiling and threshold)

| class | our category | found / GT | recall |
|---|---|---|---|
| Small Car | vehicle | 9224 / 13488 | 0.68 |
| Truck | vehicle | 317 / 520 | 0.61 |
| Bus | vehicle | 323 / 416 | 0.78 |
| Passenger Vehicle | vehicle | 225 / 301 | 0.75 |
| Cargo Truck | vehicle | 126 / 236 | 0.53 |
| Utility Truck | vehicle | 135 / 231 | 0.58 |
| Truck w/Box | vehicle | 134 / 205 | 0.65 |
| Pickup Truck | vehicle | 95 / 112 | 0.85 |
| Truck w/Flatbed | vehicle | 38 / 59 | 0.64 |
| Dump Truck | vehicle | 34 / 55 | 0.62 |
| Haul Truck | vehicle | 3 / 18 | 0.17 |
| Crane Truck | vehicle | 4 / 16 | 0.25 |
| Truck Tractor | vehicle | 11 / 16 | 0.69 |
| Truck w/Liquid | vehicle | 3 / 8 | 0.38 |
| Cement Mixer | vehicle | 4 / 5 | 0.80 |
| Motorboat | ship | 171 / 282 | 0.61 |
| Sailboat | ship | 101 / 196 | 0.52 |
| Maritime Vessel | ship | 91 / 136 | 0.67 |
| Fishing Vessel | ship | 72 / 103 | 0.70 |
| Ferry | ship | 10 / 15 | 0.67 |
| Container Ship | ship | 12 / 13 | 0.92 |
| Yacht | ship | 3 / 5 | 0.60 |
| Barge | ship | 3 / 3 | 1.00 |
| Tugboat | ship | 2 / 2 | 1.00 |
| Cargo Car | train | 35 / 158 | 0.22 |
| Passenger Car | train | 1 / 33 | 0.03 |
| Tank car | train | 0 / 23 | 0.00 |
| Flat Car | train | 0 / 4 | 0.00 |
| Locomotive | train | 1 / 2 | 0.50 |
| Storage Tank | storage tank | 69 / 106 | 0.65 |
| Shipping Container | shipping container | 17 / 93 | 0.18 |
| Excavator | excavator | 30 / 71 | 0.42 |
| Cargo Plane | airplane | 30 / 33 | 0.91 |
| Small Aircraft | airplane | 12 / 13 | 0.92 |
| Container Crane | crane | 12 / 19 | 0.63 |
| Mobile Crane | crane | 6 / 15 | 0.40 |
| Tower crane | crane | 4 / 11 | 0.36 |
| Pylon | transmission tower | 1 / 44 | 0.02 |
| Scraper/Tractor | tractor | 2 / 9 | 0.22 |
| Helipad | helipad | 2 / 2 | 1.00 |
