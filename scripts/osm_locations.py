"""Pick candidate tile locations from a Geofabrik OSM extract (no imagery download, no Overpass).

  1. scan     : one pass over the .osm.pbf; every feature matching a benchmark category (CATS) is reduced to
                its centroid; buildings / aeroway / man_made / harbour features are also counted for gate 2.
  2. grid     : centroids are binned into TILE x TILE cells at the source's GSD (Web Mercator grid).
  3. select   : cells with >= quality.MIN_OBJECTS objects and >= 1 category are picked round-robin over
                categories (rarest first), so no category dominates; picks are kept >= SPACING cells apart.
                RANDOM_FRAC of the quota is drawn uniformly from the remaining eligible cells.

The OSM object count stored per location is the offline gate-2 value (replaces the Overpass query in
build_candidates.py). Categories are only seeds for where to look; the final labels come from the pipeline.

Output: samples/locations/<source>_<region>.json
Usage:  .venv/bin/python scripts/osm_locations.py dataset/osm/zuid-holland.osm.pbf --source pdok --n 350
"""
import argparse, json, math, os, random, sys, time
from collections import Counter, defaultdict
import osmium

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality
from fetch_samples import TILE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "samples", "locations")
R = 6378137.0
SPACING = 3          # min distance between picks, in cells (Chebyshev)
RANDOM_FRAC = 0.1

# Source -> ground resolution (m/px) used for the tile grid. swisstopo is z19 XYZ, so it depends on latitude.
GSD = dict(pdok=lambda lat: 0.25, ign=lambda lat: 0.25, naip=lambda lat: 0.6,
           swisstopo=lambda lat: 156543.03 * math.cos(math.radians(lat)) / 2 ** 19)

# Category -> (level, predicate on the tag dict). seen = DIOR-RSVG's 20 classes (or a proxy that implies them).
CATS = {
    "airport":            ("seen",  lambda t: t.get("aeroway") == "aerodrome"),
    "airplane":           ("seen",  lambda t: t.get("aeroway") == "apron"),
    "harbor":             ("seen",  lambda t: "harbour" in t or t.get("landuse") == "port" or t.get("leisure") == "marina"),
    "storage tank":       ("seen",  lambda t: t.get("man_made") in ("storage_tank", "tank")),
    "bridge":             ("seen",  lambda t: t.get("man_made") == "bridge" or (t.get("bridge") == "yes" and (
                                        t.get("highway") in ("motorway", "trunk", "primary") or t.get("railway") == "rail"))),
    "overpass":           ("seen",  lambda t: t.get("bridge") == "yes" and t.get("highway") in ("motorway_link", "trunk_link")),
    "chimney":            ("seen",  lambda t: t.get("man_made") == "chimney"),
    "dam":                ("seen",  lambda t: t.get("waterway") == "dam"),
    "service area":       ("seen",  lambda t: t.get("highway") in ("services", "rest_area")),
    "toll station":       ("seen",  lambda t: t.get("barrier") == "toll_booth"),
    "golf field":         ("seen",  lambda t: t.get("leisure") == "golf_course"),
    "ground track field": ("seen",  lambda t: t.get("leisure") == "track" and t.get("sport") in ("athletics", "running")),
    "stadium":            ("seen",  lambda t: t.get("leisure") == "stadium"),
    "tennis court":       ("seen",  lambda t: t.get("leisure") == "pitch" and t.get("sport") == "tennis"),
    "basketball court":   ("seen",  lambda t: t.get("leisure") == "pitch" and t.get("sport") == "basketball"),
    "baseball field":     ("seen",  lambda t: t.get("leisure") == "pitch" and t.get("sport") == "baseball"),
    "train station":      ("seen",  lambda t: t.get("railway") == "station"),
    "windmill":           ("seen",  lambda t: t.get("man_made") == "windmill"),
    "vehicle":            ("seen",  lambda t: t.get("amenity") == "parking" and t.get("parking") in (None, "surface")),
    "wind turbine":       ("novel", lambda t: t.get("generator:source") == "wind"),
    "solar panel":        ("novel", lambda t: t.get("generator:source") == "solar" or t.get("plant:source") == "solar"),
    "roundabout":         ("novel", lambda t: t.get("junction") == "roundabout"),
    "swimming pool":      ("novel", lambda t: t.get("leisure") == "swimming_pool"),
    "water tower":        ("novel", lambda t: t.get("man_made") == "water_tower"),
    "silo":               ("novel", lambda t: t.get("man_made") == "silo"),
    "greenhouse":         ("novel", lambda t: t.get("building") == "greenhouse" or t.get("landuse") == "greenhouse_horticulture"),
    "cooling tower":      ("novel", lambda t: t.get("tower:type") == "cooling"),
    "construction site":  ("novel", lambda t: t.get("landuse") == "construction"),
    "crane":              ("novel", lambda t: t.get("man_made") == "crane"),
    "wastewater plant":   ("novel", lambda t: t.get("man_made") == "wastewater_plant"),
    "soccer field":       ("novel", lambda t: t.get("leisure") == "pitch" and t.get("sport") == "soccer"),
    "substation":         ("novel", lambda t: t.get("power") == "substation"),
    "helipad":            ("novel", lambda t: t.get("aeroway") == "helipad"),
    "lighthouse":         ("novel", lambda t: t.get("man_made") == "lighthouse"),
}
GATE2_KEYS = ("building", "aeroway", "man_made", "harbour")   # same keys as the Overpass gate in build_candidates.py
FILTER_KEYS = sorted({"building", "aeroway", "man_made", "harbour", "landuse", "leisure", "highway", "railway",
                      "barrier", "waterway", "amenity", "generator:source", "plant:source", "junction", "tower:type",
                      "power", "bridge"})


def merc(lon, lat):
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def merc_inv(x, y):
    return math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)


def centroid(o):
    """(lon, lat) of a node, way or area; None if locations are missing."""
    if isinstance(o, osmium.osm.Node):
        return (o.location.lon, o.location.lat) if o.location.valid() else None
    pts = [n.location for n in o.nodes] if isinstance(o, osmium.osm.Way) else \
          [n.location for ring in o.outer_rings() for n in ring]
    pts = [p for p in pts if p.valid()]
    if not pts:
        return None
    return sum(p.lon for p in pts) / len(pts), sum(p.lat for p in pts) / len(pts)


def scan(pbf, cell_m):
    """-> {(ix, iy): {"cats": Counter, "nobj": int}} on a Web Mercator grid with side `cell_m`."""
    cells = defaultdict(lambda: {"cats": Counter(), "nobj": 0})
    fp = osmium.FileProcessor(pbf).with_locations().with_areas() \
        .with_filter(osmium.filter.KeyFilter(*FILTER_KEYS))
    n = 0
    for o in fp:
        if isinstance(o, osmium.osm.Area):
            if o.from_way():          # closed ways were already seen as ways
                continue
        elif not isinstance(o, (osmium.osm.Node, osmium.osm.Way)):
            continue
        t = dict(o.tags)
        hits = [c for c, (_, f) in CATS.items() if f(t)]
        g2 = any(k in t for k in GATE2_KEYS)
        if not hits and not g2:
            continue
        c = centroid(o)
        if c is None:
            continue
        x, y = merc(*c)
        cell = cells[(int(x // cell_m), int(y // cell_m))]
        cell["cats"].update(hits)
        cell["nobj"] += g2
        n += 1
        if n % 500000 == 0:
            print(f"  {n:,} features ...", flush=True)
    return cells


def select(cells, n, rng):
    """Round-robin over categories (rarest first), best cell per category per round, spaced >= SPACING cells."""
    ok = {k: v for k, v in cells.items() if v["nobj"] >= quality.MIN_OBJECTS and v["cats"]}
    freq = Counter(c for v in ok.values() for c in v["cats"])
    by_cat = {}
    for c in freq:
        score = lambda k: ok[k]["cats"][c] * (1 + 0.3 * len(ok[k]["cats"])) + rng.random()
        by_cat[c] = sorted((k for k in ok if c in ok[k]["cats"]), key=score, reverse=True)
    picked, taken = [], set()

    def free(k):
        return all((k[0] + dx, k[1] + dy) not in taken
                   for dx in range(-SPACING + 1, SPACING) for dy in range(-SPACING + 1, SPACING))

    n_rr = n - int(n * RANDOM_FRAC)
    order = sorted(freq, key=freq.get)
    while len(picked) < n_rr and any(by_cat.values()):
        for c in order:
            while by_cat[c]:
                k = by_cat[c].pop(0)
                if free(k):
                    picked.append((k, c)); taken.add(k); break
            if len(picked) >= n_rr:
                break
    rest = [k for k in ok if free(k)]
    rng.shuffle(rest)
    for k in rest:
        if len(picked) >= n:
            break
        if free(k):
            picked.append((k, "random")); taken.add(k)
    return picked, len(ok), freq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pbf")
    ap.add_argument("--source", required=True, choices=sorted(GSD))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    region = os.path.basename(a.pbf).split(".")[0]
    rng = random.Random(a.seed)

    # Grid side in Mercator metres, fixed from the extract's central latitude (scale error < 1% within a region).
    b = osmium.io.Reader(a.pbf, osmium.osm.osm_entity_bits.NOTHING).header().box()
    lat0 = (b.bottom_left.lat + b.top_right.lat) / 2
    gsd = GSD[a.source](lat0)
    cell_m = TILE * gsd / math.cos(math.radians(lat0))

    t0 = time.time()
    print(f"[{a.source}/{region}] scanning {a.pbf} (gsd {gsd:.3f} m, cell {cell_m:.0f} Mercator m)")
    cells = scan(a.pbf, cell_m)
    picked, n_ok, freq = select(cells, a.n, rng)

    locs = []
    for i, ((ix, iy), seed) in enumerate(picked):
        lon, lat = merc_inv((ix + 0.5) * cell_m, (iy + 0.5) * cell_m)
        w, s = merc_inv(ix * cell_m, iy * cell_m)
        e, nn = merc_inv((ix + 1) * cell_m, (iy + 1) * cell_m)
        v = cells[(ix, iy)]
        locs.append(dict(id=f"{a.source}_{region}_{i:04d}", source=a.source, region=region,
                         lon=round(lon, 6), lat=round(lat, 6), gsd_m=round(GSD[a.source](lat), 3),
                         bbox=[round(z, 6) for z in (w, s, e, nn)], cell=[ix, iy], seed=seed,
                         cats=dict(v["cats"].most_common()), osm_objects=v["nobj"],
                         levels=sorted({CATS[c][0] for c in v["cats"]})))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{a.source}_{region}.json")
    meta = dict(source=a.source, region=region, pbf=os.path.basename(a.pbf), gsd_m=round(gsd, 3), cell_m=round(cell_m, 1),
                spacing_cells=SPACING, min_objects=quality.MIN_OBJECTS, cells_total=len(cells), cells_eligible=n_ok,
                cat_cells=dict(freq.most_common()), seed=a.seed, created=time.strftime("%F %T"))
    json.dump(dict(meta=meta, locations=locs), open(p, "w"), indent=1)

    seeds = Counter(l["seed"] for l in locs)
    print(f"[{a.source}/{region}] {len(cells):,} cells, {n_ok:,} eligible, {len(locs)} picked "
          f"in {time.time() - t0:.0f}s -> {os.path.relpath(p, ROOT)}")
    print("  picks per seed category:", ", ".join(f"{c} {k}" for c, k in seeds.most_common()))
    print("  with a novel category:", sum("novel" in l["levels"] for l in locs))


if __name__ == "__main__":
    main()
