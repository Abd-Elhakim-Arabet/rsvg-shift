"""Per-source "is this tile interesting?" checks for newly collected imagery.

Established datasets (DIOR / DIOR-RSVG, FAIR1M, xView) are not filtered here: their images were already
curated around labelled objects.

Each source has a profile = generic checks + thresholds + source-specific extras. `check(tile, source)`
returns (passed, scores, reasons). All checks are cheap pixel statistics (numpy only), so they can run on
thousands of candidate windows before any detector or VLM is called.
"""
import numpy as np
from PIL import Image


# ---------------- pixel statistics ----------------
def _arr(im):
    return np.asarray(im.convert("RGB")).astype(np.float32) / 255.0


def nodata_frac(a):
    """Share of pure black pixels (scene borders, drone footprints). Bright white is left to bright_frac,
    so white roofs and storage tanks are not mistaken for no-data."""
    return float((a.max(-1) < 0.02).mean())


def greyscale(a):
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) < 0.01


def edge_density(a):
    """Share of pixels on a strong gradient: high for buildings, vehicles, roads; low for water, sand, fields."""
    g = a.mean(-1)
    gx, gy = np.abs(np.diff(g, axis=1))[:-1], np.abs(np.diff(g, axis=0))[:, :-1]
    return float(((gx + gy) > 0.08).mean())


def sharpness(a):
    """Variance of a 4-neighbour Laplacian: low = blurred or out-of-focus tile."""
    g = a.mean(-1)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var() * 1e4)


def bright_frac(a):
    """Share of very bright, low-saturation pixels (clouds, haze, overexposure)."""
    mx, mn = a.max(-1), a.min(-1)
    return float(((mx > 0.85) & ((mx - mn) < 0.08)).mean())


def _block_texture(a, k=32):
    g = a.mean(-1)
    h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
    return g[:h, :w].reshape(h // k, k, w // k, k).std(axis=(1, 3))


def water_frac(a, k=32):
    """Share of 32x32 blocks that are blue-dominant and nearly uniform (open water)."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    m = a[:h, :w].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    blue = (m[..., 2] > m[..., 0] + 0.02) & (m[..., 2] >= m[..., 1] - 0.02)
    return float((blue & (_block_texture(a, k) < 0.05)).mean())


def flat_frac(a, k=32):
    """Share of 32x32 blocks with almost no texture (bare soil, desert, fields, uniform canopy)."""
    return float((_block_texture(a, k) < 0.025).mean())


def colour_cast(a):
    """Largest deviation of a channel mean from the grey mean: flags false-colour / badly stretched products."""
    m = a.reshape(-1, 3).mean(0)
    return float(np.abs(m - m.mean()).max())


# ---------------- profiles ----------------
BASE = dict(nodata_max=0.05, edge_min=0.04, water_max=0.35, flat_max=0.60, bright_max=0.30,
            sharp_min=2.0, cast_max=0.18, reject_grey=True)

PROFILES = {
    # national aerial orthophotos: clean 8-bit; main risk is landing on fields, forest or water
    "pdok": dict(BASE),
    "ign": dict(BASE),
    "swisstopo": dict(BASE, flat_max=0.65),          # alpine scenes are legitimately smoother
    "gsi_japan": dict(BASE),
    "naip": dict(BASE),
    "linz": dict(BASE, downsample_to=0.25),          # 6 cm: downsample before checks so tiles hold objects
    # satellite scenes: clouds, scene borders, sea, desert, odd stretches
    "maxar": dict(BASE, bright_max=0.20, osm_gate=True),   # cloud-prone disaster imagery; striped fields/terraces need the object gate
    "spacenet": dict(BASE, cast_max=0.14, osm_gate=True),  # 16-bit products; reject bad colour stretches
    # drone mosaics: irregular footprints (black borders), motion blur, very high resolution
    "openaerialmap": dict(BASE, nodata_max=0.10, sharp_min=3.0, downsample_to=0.25),
    "opencities": dict(BASE, nodata_max=0.10, sharp_min=3.0, downsample_to=0.25),
}


def downsample(im, gsd, target):
    """Resample a tile from `gsd` to `target` m/px (only ever downsamples)."""
    if not gsd or gsd >= target:
        return im
    s = gsd / target
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def scores(im):
    a = _arr(im)
    return dict(nodata=nodata_frac(a), grey=greyscale(a), edges=edge_density(a), sharp=sharpness(a),
                bright=bright_frac(a), water=water_frac(a), flat=flat_frac(a), cast=colour_cast(a))


def check(im, source, gsd=None):
    """Return (passed, scores, reasons) for a tile from `source`."""
    p = PROFILES[source]
    if p.get("downsample_to"):
        im = downsample(im, gsd, p["downsample_to"])
    s = scores(im)
    r = []
    if s["nodata"] > p["nodata_max"]: r.append(f"nodata {s['nodata']:.2f}")
    if p["reject_grey"] and s["grey"]: r.append("greyscale")
    if s["edges"] < p["edge_min"]: r.append(f"few edges {s['edges']:.3f}")
    if s["water"] > p["water_max"]: r.append(f"water {s['water']:.2f}")
    if s["flat"] > p["flat_max"]: r.append(f"flat {s['flat']:.2f}")
    if s["bright"] > p["bright_max"]: r.append(f"cloud/bright {s['bright']:.2f}")
    if s["sharp"] < p["sharp_min"]: r.append(f"blurry {s['sharp']:.1f}")
    if s["cast"] > p["cast_max"]: r.append(f"colour cast {s['cast']:.2f}")
    return (not r), s, r


# These pixel checks only reject obvious junk (borders, sea, desert, clouds, blur, bad stretches).
# They cannot tell a smooth airport apron with three aircraft from an empty car park. The second gate is
# object-based and runs later in the pipeline: keep a tile only if the detector (or OpenStreetMap) finds
# at least MIN_OBJECTS target-category objects in it.
MIN_OBJECTS = 3


def interest(s):
    """Ranking score among passing candidates: more edges, less flat area."""
    return s["edges"] * (1 - s["flat"]) * (1 - s["water"])
