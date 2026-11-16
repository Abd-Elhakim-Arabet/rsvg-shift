"""Read-only OSM context links from tile provenance, without inferring image alignment."""
import math
from urllib.parse import urlencode


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def context_of(record):
    """Return a marked, roughly 1 km context window; absent coordinates stay absent.

    The manifest bbox is the OSM selection grid, not necessarily the fetched
    image's footprint (notably for NAIP). Never use it to align image pixels.
    """
    lat, lon = _number(record.get("lat")), _number(record.get("lon"))
    if lat is None or lon is None or not -85.0511 <= lat <= 85.0511 or not -180 <= lon <= 180:
        return None
    half_lat = math.degrees(500 / 6378137)
    half_lon = half_lat / math.cos(math.radians(lat))
    bounds = [max(-180, lon - half_lon), max(-85.0511, lat - half_lat),
              min(180, lon + half_lon), min(85.0511, lat + half_lat)]
    query = urlencode({"bbox": ",".join(f"{v:.7f}" for v in bounds),
                       "layer": "mapnik", "marker": f"{lat:.7f},{lon:.7f}"})
    return dict(lat=lat, lon=lon,
                embed_url="https://www.openstreetmap.org/export/embed.html?" + query,
                osm_url=f"https://www.openstreetmap.org/?mlat={lat:.7f}&mlon={lon:.7f}#map=17/{lat:.7f}/{lon:.7f}")
