"""Run the RSVG-Shift tile-selection pipeline on a small scale (8 candidates per source).

  1. candidates : map services -> 4 points of interest + 4 random points inside the coverage area;
                  scene sources -> random windows inside scenes (2 per scene / event / city).
  2. gate 1     : per-source pixel checks (scripts/quality.py).
  3. gate 2     : object check - OpenStreetMap features (buildings, aeroway, man_made, harbour) inside the
                  tile footprint >= quality.MIN_OBJECTS. Only run on gate-1 passers. Cached in samples/osm_cache.json.
  4. kept       : tiles passing both gates.

Output: samples/candidates/<source>/<id>.png and samples/candidates.json.
Usage:  .venv/bin/python scripts/build_candidates.py [source ...]
"""
import json, math, os, random, re, sys, urllib.parse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality
from fetch_samples import S, TILE, get_wms, get_xyz, _to8, wms_bbox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "samples")
CAND = os.path.join(OUT, "candidates")
CACHE_P = os.path.join(OUT, "osm_cache.json")
CACHE = json.load(open(CACHE_P)) if os.path.exists(CACHE_P) else {}
rng = random.Random(42)


# ---------------- footprints & object gate ----------------
def merc_inv(x, y):
    lon = x / 20037508.34 * 180
    lat = math.degrees(2 * math.atan(math.exp(y / 20037508.34 * math.pi)) - math.pi / 2)
    return lon, lat


def point_bbox(lon, lat, gsd):
    """WGS84 bbox of a TILE x TILE tile centred on lon/lat at `gsd` m/px."""
    x0, y0, x1, y1 = wms_bbox(lon, lat, gsd)
    (w, s), (e, n) = merc_inv(x0, y0), merc_inv(x1, y1)
    return w, s, e, n


def osm_objects(bbox):
    """Count OSM buildings / aeroway / man_made / harbour features in bbox (W, S, E, N); -1 if unavailable."""
    key = ",".join(f"{v:.5f}" for v in bbox)
    if key in CACHE:
        return CACHE[key]
    w, s, e, n = bbox
    b = f"({s},{w},{n},{e})"
    q = f'[out:json][timeout:20];(nwr["building"]{b};nwr["aeroway"]{b};nwr["man_made"]{b};nwr["harbour"]{b};);out count;'
    val = -1
    try:  # one fast attempt; mirrors were unreachable from this network on 2026-10-13
        r = S.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=20); r.raise_for_status()
        val = int(r.json()["elements"][0]["tags"]["total"])
    except Exception:
        pass
    if val >= 0:  # never cache failures: the public Overpass servers are often overloaded
        CACHE[key] = val
        json.dump(CACHE, open(CACHE_P, "w"))
    return val


# ---------------- COG window reader ----------------
def cog_window(href, frac=None, lonlat=None):
    """TILE x TILE window from a cloud GeoTIFF -> (PIL image, gsd_m, WGS84 bbox)."""
    import rasterio
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import Window
    with rasterio.open(href) as ds:
        if lonlat:
            xs, ys = transform("EPSG:4326", ds.crs, [lonlat[0]], [lonlat[1]])
            row, col = ds.index(xs[0], ys[0])
        else:
            col, row = int(ds.width * frac[0]), int(ds.height * frac[1])
        col = min(max(col - TILE // 2, 0), max(ds.width - TILE, 0))
        row = min(max(row - TILE // 2, 0), max(ds.height - TILE, 0))
        w = Window(col, row, min(TILE, ds.width), min(TILE, ds.height))
        a = np.moveaxis(ds.read([1, 2, 3], window=w), 0, -1)
        gsd = abs(ds.transform.a)
        if ds.crs.is_geographic:
            gsd *= 111320 * math.cos(math.radians(ds.xy(row, col)[1]))
        bb = transform_bounds(ds.crs, "EPSG:4326", *ds.window_bounds(w))
    return Image.fromarray(_to8(a)), round(gsd, 3), bb


def rnd_frac():
    return (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))


# ---------------- candidate generators: yield (id, kind, image, gsd, bbox) ----------------
def map_service(pois, area, fetch, gsd):
    for n, lon, lat in pois:
        yield n, "POI", fetch(lon, lat), gsd(lat), point_bbox(lon, lat, gsd(lat))
    for i in range(4):
        lon, lat = rng.uniform(area[0], area[2]), rng.uniform(area[1], area[3])
        yield f"random_{i}_{lat:.3f}_{lon:.3f}", "random", fetch(lon, lat), gsd(lat), point_bbox(lon, lat, gsd(lat))


def pdok():
    pois = [("schiphol_airport", 4.7639, 52.3105), ("rotterdam_maasvlakte_port", 4.0446, 51.9533),
            ("eemshaven_wind", 6.8350, 53.4400), ("utrecht_centre", 5.1214, 52.0907)]
    f = lambda lon, lat: get_wms("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR", lon, lat, 0.25)
    yield from map_service(pois, (4.2, 51.5, 6.8, 53.0), f, lambda lat: 0.25)


def ign():
    pois = [("paris_orly_airport", 2.3652, 48.7262), ("marseille_port", 5.3570, 43.3260),
            ("le_havre_port", 0.1700, 49.4650), ("marseille_marignane_airport", 5.2150, 43.4367)]
    f = lambda lon, lat: get_wms("https://data.geopf.fr/wms-r", "ORTHOIMAGERY.ORTHOPHOTOS", lon, lat, 0.25)
    yield from map_service(pois, (-1.0, 44.0, 6.0, 49.5), f, lambda lat: 0.25)


def swisstopo():
    pois = [("zurich_airport", 8.5555, 47.4582), ("basel_rhine_port", 7.5920, 47.5870),
            ("bern_centre", 7.4474, 46.9480), ("geneva_airport", 6.1090, 46.2381)]
    t = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg"
    g = lambda lat: round(156543.03 * math.cos(math.radians(lat)) / 2 ** 19, 3)
    yield from map_service(pois, (6.3, 46.2, 9.8, 47.6), lambda lon, lat: get_xyz(t, lon, lat, 19), g)


def gsi_japan():
    pois = [("tokyo_haneda_airport", 139.7798, 35.5494), ("tokyo_oi_container_port", 139.7650, 35.6040),
            ("osaka_kansai_airport", 135.2440, 34.4347), ("nagoya_port", 136.8500, 35.0500)]
    t = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
    g = lambda lat: round(156543.03 * math.cos(math.radians(lat)) / 2 ** 18, 3)
    yield from map_service(pois, (132.0, 33.5, 140.5, 39.5), lambda lon, lat: get_xyz(t, lon, lat, 18), g)


_NAIP_TOK = {}


def _naip(lon, lat):
    if "t" not in _NAIP_TOK:
        _NAIP_TOK["t"] = S.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/naip", timeout=60).json()["token"]
    q = {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": 1,
         "sortby": [{"field": "datetime", "direction": "desc"}]}
    f = S.post("https://planetarycomputer.microsoft.com/api/stac/v1/search", json=q, timeout=60).json()["features"][0]
    return cog_window("/vsicurl/" + f["assets"]["image"]["href"] + "?" + _NAIP_TOK["t"], lonlat=(lon, lat))


def naip():
    pois = [("los_angeles_lax", -118.4081, 33.9425), ("seattle_port_terminal18", -122.3480, 47.5700),
            ("chicago_ohare", -87.9048, 41.9786), ("atlanta_airport", -84.4277, 33.6407)]
    for n, lon, lat in pois:
        im, gsd, bb = _naip(lon, lat); yield n, "POI", im, gsd, bb
    for i in range(4):
        lon, lat = rng.uniform(-120, -78), rng.uniform(31, 46)
        im, gsd, bb = _naip(lon, lat); yield f"random_{i}_{lat:.3f}_{lon:.3f}", "random", im, gsd, bb


def linz():
    base = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/"
    xml = S.get(base, params={"list-type": "2", "prefix": "auckland/auckland-central_2023_0.06m/rgb/2193/", "max-keys": "1000"}, timeout=60).text
    keys = [k for k, sz in re.findall(r"<Key>([^<]+\.tiff)</Key>.*?<Size>(\d+)</Size>", xml) if int(sz) > 5e7]
    for k in rng.sample(keys, min(8, len(keys))):
        im, gsd, bb = cog_window("/vsicurl/" + base + k, frac=rnd_frac())
        yield "auckland_" + os.path.basename(k)[:-5], "scene window", im, gsd, bb


def maxar():
    root = "https://maxar-opendata.s3.amazonaws.com/events/"
    for ev in ["Morocco-Earthquake-Sept-2023", "Libya-Floods-Sept-2023", "Kahramanmaras-turkey-earthquake-23", "Nepal-Earthquake-Nov-2023"]:
        cu = root + ev + "/collection.json"
        acq = [l["href"] for l in S.get(cu, timeout=60).json()["links"] if l["rel"] == "child"]
        su = urllib.parse.urljoin(cu, rng.choice(acq))
        items = [l["href"] for l in S.get(su, timeout=60).json()["links"] if l["rel"] == "item"]
        for j in range(2):
            iu = urllib.parse.urljoin(su, rng.choice(items))
            href = urllib.parse.urljoin(iu, S.get(iu, timeout=60).json()["assets"]["visual"]["href"])
            im, gsd, bb = cog_window("/vsicurl/" + href, frac=rnd_frac())
            yield f"{ev}_{j}", "scene window", im, gsd, bb


def spacenet():
    http = "https://spacenet-dataset.s3.amazonaws.com/"
    for name, aoi in [("dar_es_salaam", "AOI_10_Dar_Es_Salaam"), ("mumbai", "AOI_8_Mumbai"),
                      ("shanghai", "AOI_4_Shanghai"), ("khartoum", "AOI_5_Khartoum")]:
        xml = S.get(http, params={"list-type": "2", "prefix": f"AOIs/{aoi}/PS-RGB/", "max-keys": "200"}, timeout=60).text
        tifs = [k for k in re.findall(r"<Key>([^<]+\.(?:tif|TIF))</Key>", xml) if "mosaic" not in k.lower()]
        for j in range(2):
            im, gsd, bb = cog_window("/vsicurl/" + http + rng.choice(tifs), frac=rnd_frac())
            yield f"{name}_{j}", "scene window", im, gsd, bb


def opencities():
    base = "https://data.source.coop/open-cities/"
    for city, label in [("acc", "accra_GH"), ("dar", "dar_es_salaam_TZ"), ("kam", "kampala_UG"), ("znz", "zanzibar_TZ")]:
        xml = S.get(base + "ai-challenge/", params={"prefix": f"train_tier_1/{city}/", "max-keys": "1000"}, timeout=60).text
        tifs = [(m[0], int(m[2])) for m in re.findall(r"<Key>([^<]+/([0-9a-f]{6})/\2\.tif)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag><Size>(\d+)</Size>", xml)]
        key = min(tifs, key=lambda kv: kv[1])[0]
        for j in range(2):
            im, gsd, bb = cog_window("/vsicurl/" + base + key, frac=rnd_frac())
            yield f"{label}_{j}", "scene window", im, gsd, bb


def openaerialmap():
    areas = [("dar_es_salaam_TZ", (39.1, -6.95, 39.35, -6.65)), ("kathmandu_NP", (85.25, 27.65, 85.40, 27.75)),
             ("kampala_UG", (32.50, 0.25, 32.70, 0.40)), ("manila_PH", (120.95, 14.50, 121.10, 14.70))]
    for n, bb0 in areas:
        res = S.get("https://api.openaerialmap.org/meta", params={"bbox": ",".join(map(str, bb0)), "limit": 20}, timeout=60).json()["results"]
        res = [r for r in res if r.get("properties", {}).get("tms") and (r.get("gsd") or 1) < 0.3]
        for j, r in enumerate(res[:2]):
            b = r["bbox"]
            lon, lat = b[0] + (b[2] - b[0]) * rng.uniform(0.3, 0.7), b[1] + (b[3] - b[1]) * rng.uniform(0.3, 0.7)
            z = 19
            gsd = round(156543.03 * math.cos(math.radians(lat)) / 2 ** z, 3)
            yield f"{n}_{j}", "scene window", get_xyz(r["properties"]["tms"], lon, lat, z), gsd, point_bbox(lon, lat, gsd)


SOURCES = dict(pdok=pdok, ign=ign, swisstopo=swisstopo, gsi_japan=gsi_japan, naip=naip, linz=linz,
               maxar=maxar, spacenet=spacenet, opencities=opencities, openaerialmap=openaerialmap)


def main(names):
    jp = os.path.join(OUT, "candidates.json")
    res = json.load(open(jp)) if os.path.exists(jp) else {}
    for src in names:
        os.makedirs(os.path.join(CAND, src), exist_ok=True)
        res[src] = []
        try:
            for cid, kind, im, gsd, bb in SOURCES[src]():
                ok1, sc, why = quality.check(im, src, gsd)
                nobj = osm_objects(bb) if ok1 else None
                if not ok1:
                    status = "rejected: gate 1"
                elif nobj == -1:
                    status = "gate 2 not checked"          # OSM unavailable -> neither kept nor rejected
                elif nobj < quality.MIN_OBJECTS:
                    status = "rejected: gate 2"; why = why + [f"only {nobj} OSM objects"]
                else:
                    status = "kept"
                ok2 = status == "kept"
                p = os.path.join("candidates", src, re.sub(r"[^A-Za-z0-9_.-]", "_", cid) + ".png")
                im.save(os.path.join(OUT, p))
                res[src].append(dict(id=cid, kind=kind, file=p, gsd_m=gsd, bbox=bb, gate1=ok1, osm_objects=nobj,
                                     status=status, kept=ok2, reasons=why, interest=round(quality.interest(sc), 4),
                                     scores={k: round(float(v), 4) for k, v in sc.items()}))
                print(f"[{src}] {cid[:40]:40s} {kind:12s} {status:20s} osm={nobj} {'; '.join(why)}")
        except Exception as e:
            print(f"[{src}] ERROR {type(e).__name__}: {e}")
        json.dump(res, open(jp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SOURCES))
