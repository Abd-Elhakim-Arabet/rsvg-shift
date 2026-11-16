# Dismissing too-big boxes: effect on the answer keys

Rules from `scripts/size_filter.py`: longest side above a per-category physical limit (metres), or, for standard-size categories (basketball court, excavator, helipad, shipping container, tennis court, tractor), more than 4x the median of the other boxes with the same label in the image (at least 4 of them). Applied after merging, at each category's published threshold and tiling; in-sample counts. Metres per pixel: xView 0.3, FAIR1M 0.3 (its finest, so the physical rule is as lenient as possible).

## xview

| category | answer-key objects | dismissed: false alarms | dismissed: true objects | P before → after | R before → after | F1 before → after |
|---|---|---|---|---|---|---|
| vehicle | 15686 | 2 | 0 | 0.770 → 0.770 | 0.681 → 0.681 | 0.722 → 0.723 |
| ship | 755 | 0 | 0 | 0.650 → 0.650 | 0.616 → 0.616 | 0.633 → 0.633 |
| train | 220 | 0 | 0 | 0.202 → 0.202 | 0.168 → 0.168 | 0.184 → 0.184 |
| storage tank | 106 | 0 | 0 | 0.734 → 0.734 | 0.651 → 0.651 | 0.690 → 0.690 |
| shipping container | 93 | 0 | 0 | 0.077 → 0.077 | 0.183 → 0.183 | 0.108 → 0.108 |
| excavator | 71 | 8 | 1 | 0.536 → 0.617 | 0.423 → 0.408 | 0.472 → 0.492 |
| airplane | 46 | 0 | 0 | 0.894 → 0.894 | 0.913 → 0.913 | 0.903 → 0.903 |
| crane | 45 | 0 | 0 | 0.272 → 0.272 | 0.489 → 0.489 | 0.349 → 0.349 |
| transmission tower | 44 | 6 | 0 | 0.010 → 0.011 | 0.023 → 0.023 | 0.014 → 0.015 |
| tractor | 9 | 0 | 0 | 0.154 → 0.154 | 0.222 → 0.222 | 0.182 → 0.182 |
| helipad | 2 | 1 | 0 | 0.667 → 1.000 | 1.000 → 1.000 | 0.800 → 1.000 |

## fair1m

| category | answer-key objects | dismissed: false alarms | dismissed: true objects | P before → after | R before → after | F1 before → after |
|---|---|---|---|---|---|---|
| vehicle | 13555 | 0 | 0 | 0.850 → 0.850 | 0.840 → 0.840 | 0.845 → 0.845 |
| ship | 1313 | 0 | 0 | 0.641 → 0.641 | 0.458 → 0.458 | 0.535 → 0.535 |
| airplane | 264 | 0 | 0 | 0.896 → 0.896 | 0.917 → 0.917 | 0.906 → 0.906 |
| excavator | 69 | 3 | 0 | 0.143 → 0.154 | 0.087 → 0.087 | 0.108 → 0.111 |
| tennis court | 65 | 10 | 0 | 0.562 → 0.667 | 0.554 → 0.554 | 0.558 → 0.605 |
| bridge | 33 | 0 | 0 | 0.308 → 0.308 | 0.121 → 0.121 | 0.174 → 0.174 |
| basketball court | 26 | 3 | 0 | 0.300 → 0.429 | 0.115 → 0.115 | 0.167 → 0.182 |
| soccer field | 24 | 10 | 1 | 0.394 → 0.545 | 0.542 → 0.500 | 0.456 → 0.522 |
| baseball field | 20 | 10 | 0 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 |
| tractor | 5 | 0 | 0 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 |
| roundabout | 4 | 2 | 0 | 0.017 → 0.017 | 0.500 → 0.500 | 0.033 → 0.034 |

