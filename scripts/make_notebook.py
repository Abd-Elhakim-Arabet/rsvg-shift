"""Generate and execute notebooks/01_dataset_construction.ipynb from samples/candidates.json + samples/index.json."""
import os
import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "01_dataset_construction.ipynb")

nb = nbf.v4.new_notebook()
C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# RSVG-Shift: how tiles are selected from each source

This notebook **demonstrates** the tile-selection checks on a few tiles per source: 2 per source, one that passes gate 1 and one that fails where the sample has both. The real filtering runs later, on the tiles we download for the benchmark. Demo tiles come from `scripts/build_candidates.py`; the checks live in `scripts/quality.py` and are re-run live in this notebook.

```
candidates ──► gate 1: per-source pixel checks ──► gate 2: object check ──► kept tiles ──► (later) detector + SAM + VLM + human check
```

- **Candidates.** National map services give 4 points of interest (airports, ports) + 4 **random** points in the coverage area; the random ones show what blind sampling returns. Scene sources (Maxar, SpaceNet, LINZ, Open Cities, OpenAerialMap) give random windows inside scenes.
- **Gate 1: pixel checks** (`quality.PROFILES`, one profile per source): no-data border, greyscale, edge density, open water, flat area, cloud/bright, blur, colour cast. Drone/6 cm sources are downsampled to ~0.25 m before checking. Cheap, and it only rejects obvious junk.
- **Gate 2: object check.** At least `MIN_OBJECTS` = 3 OpenStreetMap features (buildings, aeroway, man_made, harbour) inside the tile. In the real pipeline this becomes the **detector count**, which doesn't depend on an external server. When the public OSM server is overloaded, the tile is marked **"gate 2 not checked"**, neither kept nor rejected.
- **Established datasets** (DIOR-RSVG/DIOR-R-RSVG, FAIR1M, xView) are **not filtered**: they are already curated around labelled objects. They are shown at the end.

Frame colours below: **green = kept**, **red = rejected**, **orange = gate 2 not checked**.""")

code("""import json, os, sys
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import quality

cands = json.load(open(os.path.join(ROOT, 'samples', 'candidates.json')))
index = json.load(open(os.path.join(ROOT, 'samples', 'index.json')))
ORDER = [s for s in ['pdok', 'ign', 'swisstopo', 'gsi_japan', 'naip', 'linz', 'maxar', 'spacenet', 'opencities', 'openaerialmap'] if s in cands]
COLOR = {'kept': '#1a9850', 'rejected: gate 1': '#d73027', 'rejected: gate 2': '#d73027', 'gate 2 not checked': '#fc8d59'}""")

md("## Gate-1 profiles per source")
code("""keys = ['nodata_max', 'edge_min', 'water_max', 'flat_max', 'bright_max', 'sharp_min', 'cast_max', 'downsample_to', 'osm_gate']
print(f"{'source':14s}" + ''.join(f'{k:>14s}' for k in keys))
for s in ORDER:
    p = quality.PROFILES[s]
    print(f'{s:14s}' + ''.join(f"{str(p.get(k, '-')):>14s}" for k in keys))
print(f'\\nMIN_OBJECTS (gate 2) = {quality.MIN_OBJECTS}')""")

md("""## Demo: gate 1 re-run live on 2 tiles per source

For each source: one tile that passes gate 1 and one that fails (when the sample has both). `quality.check` runs here on the saved tile. Gate 2 shows the OpenStreetMap object count recorded when the tile was fetched (`n/a` = the public server did not answer).""")
code("""def pick(src):
    c = cands[src]
    ok = sorted([x for x in c if x['gate1']], key=lambda x: -x['interest']); bad = [x for x in c if not x['gate1']]
    out = ok[:1] + bad[:1]
    return out + [x for x in c if x not in out][:2 - len(out)]

def demo(src):
    tiles = pick(src)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8))
    for ax, x in zip(axes, tiles):
        im = Image.open(os.path.join(ROOT, 'samples', x['file']))
        ok1, sc, why = quality.check(im, src, x['gsd_m'])
        n = x['osm_objects']
        if not ok1: status = 'rejected: gate 1'
        elif n is None or n < 0: status = 'gate 2 not checked'
        elif n < quality.MIN_OBJECTS: status = 'rejected: gate 2'; why = why + [f'only {n} OSM objects']
        else: status = 'kept'
        col = COLOR[status]
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(5)
        sco = f"edges {sc['edges']:.3f} | flat {sc['flat']:.2f} | water {sc['water']:.2f} | sharp {sc['sharp']:.1f}"
        osm = 'n/a' if n is None or n < 0 else n
        ax.set_title(f"{x['id'][:34]} ({x['kind']}, {x['gsd_m']} m)\\n{sco} | OSM {osm}\\n{status.upper()}"
                     + (f"\\n{'; '.join(why)[:70]}" if why else ''), fontsize=8.5, color=col)
    for ax in list(axes)[len(tiles):]: ax.axis('off')
    fig.suptitle(src, fontsize=13, weight='bold'); plt.tight_layout(); plt.show()""")

TITLES = dict(
    pdok="PDOK: Netherlands aerial, 0.25 m", ign="IGN BD ORTHO: France aerial, 0.25 m",
    swisstopo="swisstopo SWISSIMAGE: Switzerland aerial, ~0.2 m", gsi_japan="GSI seamless photo: Japan aerial, ~0.5 m",
    naip="NAIP: USA aerial, 0.3–0.6 m (Planetary Computer)", linz="LINZ: New Zealand aerial, 0.06 m (checked at 0.25 m)",
    maxar="Maxar Open Data: Morocco, Libya, Turkey, Nepal events, ~0.3 m",
    spacenet="SpaceNet: Dar es Salaam, Mumbai, Shanghai, Khartoum, ~0.3 m",
    opencities="Open Cities AI: Accra, Dar es Salaam, Kampala, Zanzibar drone scenes (checked at 0.25 m)",
    openaerialmap="OpenAerialMap: Dar es Salaam, Kathmandu, Kampala, Manila drone imagery")
for s in ["pdok", "ign", "swisstopo", "gsi_japan", "naip", "linz", "maxar", "spacenet", "opencities", "openaerialmap"]:
    md(f"### {TITLES[s]}")
    code(f"if '{s}' in cands: demo('{s}')")

md("""## Established datasets (no gates)

Already curated around labelled objects, so they skip gates 1 and 2. DIOR-RSVG feeds **Block A** (green = HBB, red = OBB from DIOR-R-RSVG, caption = referring expression). FAIR1M and xView are the **answer key** for measuring pipeline accuracy (boxes coloured by class).""")
code("""def show_existing(ds):
    items = index[ds]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.9))
    for ax, it in zip(axes, items):
        ax.imshow(Image.open(os.path.join(ROOT, 'samples', it['file'])))
        cap = it['caption']
        ax.set_title('\\n'.join([cap[i:i + 42] for i in range(0, min(len(cap), 126), 42)]), fontsize=8.5); ax.axis('off')
    fig.suptitle(ds, fontsize=13, weight='bold'); plt.tight_layout(); plt.show()

for ds in ['dior_rsvg', 'fair1m', 'xview']:
    show_existing(ds)""")

md("""## How the full dataset will be built (no nationwide downloads)

The national services hold millions of tiles each, so we never download them whole. We first decide **where** to look, then fetch only those tiles.

1. **Set the quota first.** Blocks B, C and G need about 1,200 target objects, in roughly 1,000–1,500 tiles. We fetch about 3× that (≈ 4,000 tiles) to leave room for rejections, split by source and by category.
2. **Take locations from an offline OSM extract.**
   - Download each country's Geofabrik extract once and filter it with `osmium` to the tags we need: airports, ports, stadiums, storage tanks, bridges, dams, parking, wind turbines, …
   - This gives a list of coordinates per category, and gate 2 can count OSM objects **locally**, without the public Overpass server.
   - Drop points closer than ~1 km to each other to avoid near-duplicate tiles.
   - Add a small share of background points for zero-target expressions.
3. **Fetch only the tiles.**
   - Map services: one WMS/XYZ request per tile, with the bbox sized to give the target resolution directly (e.g. 0.3 m).
   - Scene sources (NAIP, LINZ, Maxar, SpaceNet, Open Cities, OpenAerialMap): windowed HTTP range reads from cloud-optimised GeoTIFFs, so only the window's bytes are transferred.
   - One 800×800 tile is ≈ 0.3–0.6 MB, so 4,000 tiles is ≈ 2 GB.
4. **Keep a manifest per tile:** source, URL/scene, bbox + CRS, native and output GSD, acquisition date, licence, and the OSM tags at the point. The tile set can be rebuilt from the manifest alone.
5. **Filter after download:** gate 1 (pixel checks) → gate 2 (detector count, OSM count as backup) → detector + SAM → VLM expressions → human check.
6. **Stage 2 (training split):** same procedure with a larger quota (20–50k tiles ≈ 10–25 GB), only if Stage 1 meets the pass marks.""")

md("""## Takeaways

- **Blind sampling wastes most tiles.** In the 80-tile sample run, random points mostly landed on fields, forest or water. Collection should start from object locations (OpenStreetMap tags, then detector proposals), not from random coordinates.
- **Gate 1 catches junk cheaply** (blank tiles outside coverage, water, flat land, drone borders) but **cannot tell striped fields or terraces from a city**. That is gate 2's job.
- **Gate 2 must not depend on a public server.** The public Overpass API was overloaded during the sample run (orange tiles). In production, gate 2 = number of detector proposals in the tile, with OSM counted from the local extract as a backup.
- **Resolution differs by 30×** (2 cm drone to 0.6 m NAIP). Checks run at ≥0.25 m; the benchmark should fix a GSD band (e.g. 0.2–0.6 m) and record native GSD per tile.""")

nb.metadata["kernelspec"] = {"name": "rsvg-shift", "display_name": "rsvg-shift", "language": "python"}
os.makedirs(os.path.dirname(NB), exist_ok=True)
nbf.write(nb, NB)
NotebookClient(nb, timeout=600, kernel_name="rsvg-shift", resources={"metadata": {"path": os.path.dirname(NB)}}).execute()
nbf.write(nb, NB)
print("written", NB)
