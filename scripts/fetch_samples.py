"""Fetch 4 sample tiles (~800x800 px) from each candidate imagery source.

Tiles are cut around chosen points of interest (airports, ports, city centres) so they are not
empty land. Output: samples/<source>/<name>.png plus samples/index.json with provenance.

Usage: .venv/bin/python scripts/fetch_samples.py [source ...]
"""
import io, json, math, os, sys, urllib.parse
import numpy as np
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "samples")
TILE = 800
S = requests.Session()
S.headers["User-Agent"] = "rsvg-shift-research/0.1 (academic PFE)"
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff,.TIF")


# ---------- helpers ----------
def merc(lon, lat):
    x = lon * 20037508.34 / 180
    y = math.log(math.tan((90 + lat) * math.pi / 360)) * 20037508.34 / math.pi
    return x, y


def wms_bbox(lon, lat, gsd):
    """EPSG:3857 bbox for a TILE x TILE image with ground resolution `gsd` metres."""
    x, y = merc(lon, lat)
    half = gsd * TILE / 2 / math.cos(math.radians(lat))
    return x - half, y - half, x + half, y + half


def get_wms(base, layer, lon, lat, gsd, version="1.3.0"):
    b = wms_bbox(lon, lat, gsd)
    p = dict(SERVICE="WMS", VERSION=version, REQUEST="GetMap", LAYERS=layer, STYLES="",
             CRS="EPSG:3857", BBOX=",".join(f"{v:.2f}" for v in b), WIDTH=TILE, HEIGHT=TILE, FORMAT="image/jpeg")
    r = S.get(base, params=p, timeout=60); r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def get_xyz(url_tmpl, lon, lat, z):
    """Stitch XYZ tiles around (lon, lat) and crop TILE x TILE centred on the point."""
    n = 2 ** z
    fx = (lon + 180) / 360 * n
    fy = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    px, py = fx * 256, fy * 256
    x0, y0 = int((px - TILE / 2) // 256), int((py - TILE / 2) // 256)
    x1, y1 = int((px + TILE / 2) // 256), int((py + TILE / 2) // 256)
    canvas = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            r = S.get(url_tmpl.format(z=z, x=tx, y=ty), timeout=60)
            if r.ok:
                canvas.paste(Image.open(io.BytesIO(r.content)).convert("RGB"), ((tx - x0) * 256, (ty - y0) * 256))
    ox, oy = int(px - TILE / 2 - x0 * 256), int(py - TILE / 2 - y0 * 256)
    return canvas.crop((ox, oy, ox + TILE, oy + TILE))


def _texture(a):
    g = a.astype(np.float32).mean(-1)
    return float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())


def read_cog(href, lon=None, lat=None, frac=None, search=False, source=None):
    """Read a TILE x TILE window from a (cloud) GeoTIFF.

    Centred on lon/lat, or at fractional position frac=(fx, fy). With search=True, a 4x4 grid of
    candidate windows is scored and the most textured one without no-data is kept (avoids empty tiles).
    """
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window
    with rasterio.open(href) as ds:
        def win(col, row):
            col = min(max(col - TILE // 2, 0), max(ds.width - TILE, 0))
            row = min(max(row - TILE // 2, 0), max(ds.height - TILE, 0))
            return Window(col, row, min(TILE, ds.width), min(TILE, ds.height))
        if lon is not None:
            xs, ys = transform("EPSG:4326", ds.crs, [lon], [lat])
            row, col = ds.index(xs[0], ys[0])
            cands = [win(col, row)]
        elif search:
            g = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85) if source else (0.2, 0.4, 0.6, 0.8)
            cands = [win(int(ds.width * fx), int(ds.height * fy)) for fx in g for fy in g]
        else:
            cands = [win(int(ds.width * frac[0]), int(ds.height * frac[1]))]
        gsd = abs(ds.transform.a)
        if ds.crs and ds.crs.is_geographic:
            gsd_m = gsd * 111320 * math.cos(math.radians(ds.xy(ds.height // 2, ds.width // 2)[1]))
        else:
            gsd_m = gsd
        scored = []
        for w in cands:
            a = np.moveaxis(ds.read([1, 2, 3], window=w), 0, -1)
            if source:  # per-source quality profile (scripts/quality.py): passing tiles always beat failing ones
                ok, sc, _ = quality.check(Image.fromarray(_to8(a)), source, gsd_m)
                score = quality.interest(sc) + (1.0 if ok else 0.0)
            else:
                nodata = float((a.max(-1) == 0).mean())
                score = _texture(a) * (1 - nodata) if nodata < 0.05 else -nodata
            scored.append((score, w, a))
        scored.sort(key=lambda t: -t[0])
        best = scored[0][2]
        # Object gate: for profiles with osm_gate, re-rank the top pixel-passing windows by the number of
        # OpenStreetMap buildings inside each window footprint (small bbox queries are fast).
        if source and quality.PROFILES[source].get("osm_gate") and ds.crs:
            from rasterio.warp import transform_bounds
            top = [t for t in scored if t[0] >= 1.0][:6] or scored[:6]
            counts = []
            for _, w, a in top:
                bb = transform_bounds(ds.crs, "EPSG:4326", *ds.window_bounds(w))
                counts.append((osm_count(bb), a))
            n_best, a_best = max(counts, key=lambda t: t[0])
            if n_best >= quality.MIN_OBJECTS:
                best = a_best
            print(f"    osm gate: building counts {[c for c, _ in counts]} -> {n_best}")
    return Image.fromarray(_to8(best)), round(gsd_m, 3)


def osm_count(bbox, tag="building"):
    """Number of OpenStreetMap features with `tag` inside a small bbox=(W, S, E, N); -1 on failure."""
    w, so, e, n = bbox
    q = f'[out:json][timeout:25];nwr["{tag}"]({so},{w},{n},{e});out count;'
    for url in ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"):
        try:
            r = S.post(url, data={"data": q}, timeout=40); r.raise_for_status()
            return int(r.json()["elements"][0]["tags"]["total"])
        except Exception:
            continue
    return -1


def _to8(a):
    """Stretch 11/16-bit products to 8-bit, per channel (2-98 percentile)."""
    if a.dtype == np.uint8:
        return a
    out = np.zeros(a.shape, np.uint8)
    for c in range(3):
        ch = a[..., c].astype(np.float32); v = ch[ch > 0]
        lo, hi = np.percentile(v, (2, 98)) if v.size else (0, 1)
        out[..., c] = np.clip((ch - lo) / max(hi - lo, 1) * 255, 0, 255)
    return out


# ---------- sources ----------
def pdok():
    pts = [("schiphol_airport", 4.7639, 52.3105), ("rotterdam_maasvlakte_port", 4.0446, 51.9533),
           ("eemshaven_wind", 6.8350, 53.4400), ("utrecht_centre", 5.1214, 52.0907)]
    for n, lon, lat in pts:
        yield n, lon, lat, get_wms("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR", lon, lat, 0.25), 0.25


def ign():
    pts = [("paris_orly_airport", 2.3652, 48.7262), ("marseille_port", 5.3570, 43.3260),
           ("le_havre_port", 0.1700, 49.4650), ("marseille_marignane_airport", 5.2150, 43.4367)]
    for n, lon, lat in pts:
        yield n, lon, lat, get_wms("https://data.geopf.fr/wms-r", "ORTHOIMAGERY.ORTHOPHOTOS", lon, lat, 0.25), 0.25


def swisstopo():
    t = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg"
    pts = [("zurich_airport", 8.5555, 47.4582), ("basel_rhine_port", 7.5920, 47.5870),
           ("bern_centre", 7.4474, 46.9480), ("geneva_airport", 6.1090, 46.2381)]
    for n, lon, lat in pts:
        yield n, lon, lat, get_xyz(t, lon, lat, 19), round(156543.03 * math.cos(math.radians(lat)) / 2 ** 19, 3)


def gsi_japan():
    t = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
    pts = [("tokyo_haneda_airport", 139.7798, 35.5494), ("tokyo_oi_container_port", 139.7650, 35.6040),
           ("osaka_kansai_airport", 135.2440, 34.4347), ("nagoya_port", 136.8500, 35.0500)]
    for n, lon, lat in pts:
        yield n, lon, lat, get_xyz(t, lon, lat, 18), round(156543.03 * math.cos(math.radians(lat)) / 2 ** 18, 3)


def naip():
    tok = S.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/naip", timeout=60).json()["token"]
    pts = [("los_angeles_lax", -118.4081, 33.9425), ("seattle_port_terminal18", -122.3480, 47.5700),
           ("chicago_ohare", -87.9048, 41.9786), ("atlanta_airport", -84.4277, 33.6407)]
    for n, lon, lat in pts:
        q = {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
             "limit": 1, "sortby": [{"field": "datetime", "direction": "desc"}]}
        f = S.post("https://planetarycomputer.microsoft.com/api/stac/v1/search", json=q, timeout=60).json()["features"][0]
        im, gsd = read_cog("/vsicurl/" + f["assets"]["image"]["href"] + "?" + tok, lon, lat)
        yield n, lon, lat, im, gsd


def linz():
    base = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/"
    # Auckland central 0.06 m: pick the 4 largest tiles from the first listing page (dense urban/port tiles).
    xml = S.get(base, params={"list-type": "2", "prefix": "auckland/auckland-central_2023_0.06m/rgb/2193/", "max-keys": "400"}, timeout=60).text
    import re
    items = re.findall(r"<Key>([^<]+\.tiff)</Key>.*?<Size>(\d+)</Size>", xml)
    items = sorted(items, key=lambda kv: -int(kv[1]))[:4]
    for key, _ in items:
        im, gsd = read_cog("/vsicurl/" + base + key, search=True, source="linz")
        yield "auckland_" + os.path.basename(key)[:-5], None, None, im, gsd


def osm_densest(bbox, tag="building", timeout=90):
    """(lon, lat) of the densest cluster of OpenStreetMap features with `tag` inside bbox=(W, S, E, N)."""
    w, so, e, n = bbox
    q = f'[out:json][timeout:{timeout}];nwr["{tag}"]({so},{w},{n},{e});out center 3000;'
    for url in ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"):
        try:
            r = S.post(url, data={"data": q}, timeout=timeout + 30); r.raise_for_status(); break
        except requests.RequestException as ex:
            print(f"  overpass {url.split('/')[2]} failed: {ex.__class__.__name__}")
    else:
        return None
    pts = np.array([(el.get("lon") or el["center"]["lon"], el.get("lat") or el["center"]["lat"])
                    for el in r.json()["elements"] if "lon" in el or "center" in el])
    if len(pts) == 0:
        return None
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=30)
    ix, iy = np.unravel_index(H.argmax(), H.shape)
    return (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2


def spacenet():
    """SpaceNet PS-RGB products: per-source quality-checked search over a 6x6 grid of candidate windows
    in up to 3 scene tiles per AOI (rejects sea, desert, flat land and bad colour stretches)."""
    import re
    http = "https://spacenet-dataset.s3.amazonaws.com/"
    for name, aoi in [("dar_es_salaam", "AOI_10_Dar_Es_Salaam"), ("mumbai", "AOI_8_Mumbai"),
                      ("shanghai", "AOI_4_Shanghai"), ("khartoum", "AOI_5_Khartoum")]:
        xml = S.get(http, params={"list-type": "2", "prefix": f"AOIs/{aoi}/PS-RGB/", "max-keys": "200"}, timeout=60).text
        tifs = [k for k in re.findall(r"<Key>([^<]+\.(?:tif|TIF))</Key>", xml) if "mosaic" not in k.lower()]
        best = None
        for k in tifs[len(tifs) // 3::max(1, len(tifs) // 3)][:3] or tifs[:1]:
            im, gsd = read_cog("/vsicurl/" + http + k, search=True, source="spacenet")
            ok, sc, _ = quality.check(im, "spacenet", gsd)
            score = quality.interest(sc) + (1.0 if ok else 0.0)
            if best is None or score > best[0]:
                best = (score, im, gsd)
        yield name, None, None, best[1], best[2]


def maxar():
    """One post-event 'visual' COG from each of 4 Global-South events."""
    root = "https://maxar-opendata.s3.amazonaws.com/events/"
    events = ["Morocco-Earthquake-Sept-2023", "Libya-Floods-Sept-2023", "Kahramanmaras-turkey-earthquake-23", "Nepal-Earthquake-Nov-2023"]
    for ev in events:
        col = S.get(root + ev + "/collection.json", timeout=60).json()
        acq = [l["href"] for l in col["links"] if l["rel"] == "child"]
        sub = S.get(urllib.parse.urljoin(root + ev + "/collection.json", acq[len(acq) // 2]), timeout=60).json()
        sub_url = urllib.parse.urljoin(root + ev + "/collection.json", acq[len(acq) // 2])
        items = [l["href"] for l in sub["links"] if l["rel"] == "item"]
        it_url = urllib.parse.urljoin(sub_url, items[len(items) // 2])
        it = S.get(it_url, timeout=60).json()
        href = urllib.parse.urljoin(it_url, it["assets"]["visual"]["href"])
        im, gsd = read_cog("/vsicurl/" + href, search=True, source="maxar")
        yield ev, None, None, im, gsd


def openaerialmap():
    """4 CC-BY drone/aerial scenes from Africa and Asia, via the OAM catalogue (TMS tiles)."""
    areas = [("dar_es_salaam_TZ", (39.1, -6.95, 39.35, -6.65)), ("kathmandu_NP", (85.25, 27.65, 85.40, 27.75)),
             ("kampala_UG", (32.50, 0.25, 32.70, 0.40)), ("manila_PH", (120.95, 14.50, 121.10, 14.70))]
    for n, bb in areas:
        res = S.get("https://api.openaerialmap.org/meta", params={"bbox": ",".join(map(str, bb)), "limit": 20}, timeout=60).json()["results"]
        res = [r for r in res if r.get("properties", {}).get("tms") and (r.get("gsd") or 1) < 0.3]
        if not res:
            continue
        r = res[0]
        b = r["bbox"]; lon, lat = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        tms = r["properties"]["tms"]
        z = 19 if (r.get("gsd") or 0.1) > 0.15 else 20
        yield f"{n}__{r['title'][:30].replace(' ', '_').replace('/', '_')}", lon, lat, get_xyz(tms, lon, lat, z), round(r.get("gsd") or 0, 3)


def opencities():
    """Open Cities AI Challenge (World Bank/GFDRR), train_tier_1 city scenes (drone, CC BY 4.0).

    For each city, take its smallest scene, load the building-footprint labels and centre the
    window on the densest cluster of buildings (avoids the empty land of the anonymised test chips).
    """
    import re
    base = "https://data.source.coop/open-cities/"
    for city, label in [("acc", "accra_GH"), ("dar", "dar_es_salaam_TZ"), ("kam", "kampala_UG"), ("znz", "zanzibar_TZ")]:
        xml = S.get(base + "ai-challenge/", params={"prefix": f"train_tier_1/{city}/", "max-keys": "1000"}, timeout=60).text
        tifs = [(k, int(sz)) for k, sz in re.findall(r"<Key>([^<]+/([0-9a-f]{6})/\2\.tif)</Key>.*?<Size>(\d+)</Size>", xml) and
                [(m[0], m[2]) for m in re.findall(r"<Key>([^<]+/([0-9a-f]{6})/\2\.tif)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag><Size>(\d+)</Size>", xml)]]
        if not tifs:
            print(f"[opencities] no scene for {city}"); continue
        key, _ = min(tifs, key=lambda kv: kv[1])
        sid = os.path.basename(key)[:-4]
        gj = S.get(base + key.replace(f"{sid}/{sid}.tif", f"{sid}-labels/{sid}.geojson"), timeout=300).json()
        cents = []
        for f in gj["features"]:
            g = f.get("geometry") or {}
            ring = (g.get("coordinates") or [[]])[0] if g.get("type") == "Polygon" else None
            if ring:
                a = np.asarray(ring, dtype=float)[:, :2]; cents.append(a.mean(0))
        c = np.asarray(cents)
        H, xe, ye = np.histogram2d(c[:, 0], c[:, 1], bins=40)
        ix, iy = np.unravel_index(H.argmax(), H.shape)
        lon, lat = (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2
        im, gsd = read_cog("/vsicurl/" + base + key, lon, lat)
        yield f"{label}_{sid}", round(lon, 5), round(lat, 5), im, gsd


SOURCES = dict(pdok=pdok, ign=ign, swisstopo=swisstopo, gsi_japan=gsi_japan, naip=naip, linz=linz,
               maxar=maxar, openaerialmap=openaerialmap, spacenet=spacenet, opencities=opencities)


def main(names):
    idx_path = os.path.join(OUT, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    for name in names:
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        index[name] = []
        try:
            for n, lon, lat, im, gsd in SOURCES[name]():
                p = os.path.join(name, n + ".png")
                im.save(os.path.join(OUT, p))
                ok, sc, why = quality.check(im, name, gsd)
                index[name].append(dict(file=p, lon=lon, lat=lat, gsd_m=gsd, size=im.size, quality_pass=ok, quality_reasons=why))
                print(f"[{name}] {n}  gsd={gsd}  {'PASS' if ok else 'FAIL ' + '; '.join(why)}")
        except Exception as e:
            print(f"[{name}] ERROR {type(e).__name__}: {e}")
        json.dump(index, open(idx_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SOURCES))
