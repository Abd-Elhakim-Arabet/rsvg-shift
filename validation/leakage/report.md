# Leakage check: our tiles vs DIOR, DOTA, OPT-RSVG, VRSBench (all splits)

Two stages, the standard near-duplicate recipe:
1. **Candidates:** for every tile, the 5 most similar images of each dataset by CLIP ViT-L/14 embedding (+ any pHash match ≤ 4/64 bits over 8 rotations/flips). Large scenes are searched as 1024 px windows.
2. **Verification:** SIFT keypoints + RANSAC similarity transform (rotation, scale, shift; matches must cover ≥ 2 % of both images) between the tile and each candidate. A copy (even cropped, rescaled, recompressed or recoloured) shares hundreds of geometrically consistent matches; different images share almost none. Flag = **≥ 40 inliers**.

## Positive controls (can the check find a copy?)

200 of our tiles were altered and searched among all 3,877 of our originals.

| control | alteration | original in top-5 | pHash ≤ 4 | inliers with the original (median / min) | verified |
|---|---|---|---|---|---|
| light | resize to 512 + JPEG q60 | 100% | 100% | 714 / 46 | **100%** |
| heavy | crop to 80 % + resize to 512 + JPEG q60 + brightness/contrast shift | 100% | 0% | 642 / 81 | **100%** |

Inliers between **different** images (all non-matching candidate pairs, n = 79142): median 0, 99.9th percentile 0, max 29.

## Our tiles vs each dataset

3877 of our tiles (all kept after gate 1).

| dataset | images | views searched | pairs verified | min pHash distance | max inliers | 99th pct inliers | flagged tiles |
|---|---|---|---|---|---|---|---|
| dior | 23463 | 23463 | 19385 | 6 | 29 | 0 | **0** |
| dota | 1869 | 23155 | 19385 | 6 | 0 | 0 | **0** |
| opt_rsvg | 25452 | 48652 | 19386 | 2 | 29 | 0 | **0** |
| vrsbench | 29614 | 29614 | 19385 | 6 | 8 | 0 | **0** |

**No tile flagged:** none of our tiles is a copy, whole or partial, of an image in these datasets.


Note: the smallest pHash distance (2/64, naip_illinois_0439 vs OPT-RSVG 006616.jpg) was checked by eye: an almost
uniform crop field vs almost uniform dark water. pHash collides on featureless images, which is why it is only used
to propose candidates; SIFT found no consistent matches. The first run of this check (kept in data/archive/leakage_v1_wrong/, not published) used a
CLIP cosine / pHash ≤ 10 rule that failed its own positive control, and a homography that can degenerate; both fixed.
