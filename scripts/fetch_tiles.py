"""Fetch the tiles picked by osm_locations.py and run gate 1 on them; append one record per tile to the manifest.

  input  : samples/locations/<source>_<region>.json (all of them by default)
  image  : data/tiles/<source>/<id>.png (800 x 800 at the source's GSD; saved even when gate 1 fails, for audit)
  gates  : gate 1 = quality.check (pixels); gate 2 = OSM object count from the extract >= quality.MIN_OBJECTS
  output : data/tiles/manifest.jsonl - id, source, region, lon/lat, bbox, gsd, date, layer, OSM seeds, gate results.

Resumable: ids already in the manifest are skipped. Single-threaded with a short pause, to be polite to public services.
Usage:  .venv/bin/python scripts/fetch_tiles.py [samples/locations/pdok_groningen.json ...] [--limit N]
"""
import argparse, glob, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality
from fetch_samples import S, get_wms, get_xyz
from build_candidates import cog_window

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "tiles")
MANIFEST = os.path.join(DATA, "manifest.jsonl")
PAUSE = 0.3

PDOK = ("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR")
IGN = ("https://data.geopf.fr/wms-r", "ORTHOIMAGERY.ORTHOPHOTOS")
SWISS = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg"
_NAIP_TOK = {}


def naip(lon, lat):
    """Most recent NAIP scene covering the point -> (image, gsd, date, scene id)."""
    if time.time() - _NAIP_TOK.get("at", 0) > 1800:      # SAS tokens expire; refresh every 30 min
        _NAIP_TOK.update(t=S.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/naip", timeout=60).json()["token"],
                         at=time.time())
    q = {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": 1,
         "sortby": [{"field": "datetime", "direction": "desc"}]}
    f = S.post("https://planetarycomputer.microsoft.com/api/stac/v1/search", json=q, timeout=60).json()["features"][0]
    im, gsd, _ = cog_window("/vsicurl/" + f["assets"]["image"]["href"] + "?" + _NAIP_TOK["t"], lonlat=(lon, lat))
    return im, gsd, f["properties"]["datetime"][:10], f["id"]


def fetch(loc):
    """-> (image, gsd_m, date or None, layer / scene id)."""
    s, lon, lat = loc["source"], loc["lon"], loc["lat"]
    if s == "pdok":
        return get_wms(*PDOK, lon, lat, loc["gsd_m"]), loc["gsd_m"], None, PDOK[1]
    if s == "ign":
        return get_wms(*IGN, lon, lat, loc["gsd_m"]), loc["gsd_m"], None, IGN[1]
    if s == "swisstopo":
        return get_xyz(SWISS, lon, lat, 19), round(156543.03 * math.cos(math.radians(lat)) / 2 ** 19, 3), None, "swissimage z19"
    if s == "naip":
        return naip(lon, lat)
    raise ValueError(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--limit", type=int, default=0, help="max tiles per locations file (0 = all)")
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(os.path.join(ROOT, "samples", "locations", "*.json")))
    done = set()
    if os.path.exists(MANIFEST):
        done = {json.loads(l)["id"] for l in open(MANIFEST) if l.strip()}
    os.makedirs(DATA, exist_ok=True)
    out = open(MANIFEST, "a")
    for fp in files:
        locs = json.load(open(fp))["locations"]
        locs = locs[:a.limit] if a.limit else locs
        n_ok = n_new = 0
        for loc in locs:
            if loc["id"] in done:
                continue
            for attempt in range(3):
                try:
                    im, gsd, date, layer = fetch(loc); break
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"; time.sleep(5 * (attempt + 1))
            else:
                print(f"  {loc['id']} FAILED {err}", flush=True)
                continue
            ok1, sc, why = quality.check(im, loc["source"], gsd)
            ok2 = loc["osm_objects"] >= quality.MIN_OBJECTS
            rel = os.path.join(loc["source"], loc["id"] + ".png")
            os.makedirs(os.path.join(DATA, loc["source"]), exist_ok=True)
            im.save(os.path.join(DATA, rel))
            rec = dict(id=loc["id"], source=loc["source"], region=loc["region"], file=rel, lon=loc["lon"], lat=loc["lat"],
                       bbox=loc["bbox"], gsd_m=gsd, date=date, layer=layer, seed=loc["seed"], cats=loc["cats"],
                       levels=loc["levels"], osm_objects=loc["osm_objects"], gate1=ok1, gate1_reasons=why, gate2=ok2,
                       kept=ok1 and ok2, scores={k: round(float(v), 4) for k, v in sc.items()},
                       fetched=time.strftime("%F %T"))
            out.write(json.dumps(rec) + "\n"); out.flush()
            n_new += 1; n_ok += rec["kept"]
            time.sleep(PAUSE)
        print(f"[{os.path.basename(fp)}] {n_new} fetched, {n_ok} kept", flush=True)


if __name__ == "__main__":
    main()
