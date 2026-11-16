"""Render 4 annotated examples from each existing dataset on disk (DIOR-RSVG/DIOR-R-RSVG, FAIR1M, xView).

Reads straight from dataset/ (zips / parquet, nothing is extracted). Output:
samples/existing/<dataset>/<name>.png and entries in samples/index.json (with caption + channel check).
"""
import io, json, os, random, re, zipfile, collections
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
OUT = os.path.join(ROOT, "samples")
random.seed(0)


def grey_like(im):
    a = np.asarray(im.convert("RGB")).astype(int)
    return bool(np.abs(a[..., 0] - a[..., 1]).mean() < 2 and np.abs(a[..., 1] - a[..., 2]).mean() < 2)


def save(ds, name, im, caption, extra):
    os.makedirs(os.path.join(OUT, "existing", ds), exist_ok=True)
    p = os.path.join("existing", ds, name + ".png")
    im.save(os.path.join(OUT, p))
    return dict(file=p, caption=caption, greyscale=grey_like(im), size=im.size, **extra)


def dior_rsvg():
    """DIOR-RSVG test examples: HBB (green), OBB from DIOR-R-RSVG (red), referring expression as caption."""
    hz = zipfile.ZipFile(os.path.join(DATA, "dior_rsvg", "Annotations.zip"))
    oz = zipfile.ZipFile(os.path.join(DATA, "dior_r_rsvg", "Annotations_obb.zip"))
    names = sorted(n for n in hz.namelist() if n.endswith(".xml"))
    wanted, seen, out = 4, set(), []
    for n in random.sample(names, 400):
        x = hz.read(n).decode()
        objs = re.findall(r"<object>.*?<name>(.*?)</name>.*?<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>.*?<description>(.*?)</description>", x, re.S)
        if not objs or objs[0][0] in seen:
            continue
        cat, x0, y0, x1, y1, desc = objs[0]
        seen.add(cat)
        fid = os.path.basename(n)[:-4]
        im = Image.open(os.path.join(DATA, "rrsis-d", "JPEGImages", fid + ".jpg")).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([int(x0), int(y0), int(x1), int(y1)], outline=(0, 255, 0), width=3)
        try:
            ox = oz.read("Annotations_obb/" + fid + ".xml").decode()
            ob = re.search(r"<robndbox>(.*?)</robndbox>", ox, re.S).group(1)
            v = [float(t) for t in re.findall(r">([\d.]+)<", ob)]
            pts = list(zip(v[0::2], v[1::2]))[:4]
            d.polygon(pts, outline=(255, 0, 0), width=3)
        except Exception:
            pass
        out.append(save("dior_rsvg", fid, im, f'{cat}: "{desc}"', dict(category=cat)))
        if len(out) == wanted:
            break
    return out


def fair1m():
    """FAIR1M train part1: oriented boxes coloured by class; the most class-diverse images are picked."""
    lz = zipfile.ZipFile(os.path.join(DATA, "fair1m", "train", "part1", "labelXml.zip"))
    iz = zipfile.ZipFile(os.path.join(DATA, "fair1m", "train", "part1", "images.zip"))
    scored = []
    for n in lz.namelist():
        if not n.endswith(".xml"):
            continue
        x = lz.read(n).decode()
        cls = re.findall(r"<name>(.*?)</name>", x)
        scored.append((len(set(cls)), len(cls), n, x))
    scored.sort(reverse=True)
    out, used = [], set()
    palette = [(255, 60, 60), (60, 255, 60), (60, 160, 255), (255, 220, 0), (255, 0, 255), (0, 255, 255), (255, 140, 0), (180, 120, 255)]
    for _, _, n, x in scored:
        objs = re.findall(r"<name>(.*?)</name>.*?<points>(.*?)</points>", x, re.S)
        main = collections.Counter(o[0] for o in objs).most_common(1)[0][0]
        if main in used:
            continue
        used.add(main)
        fid = os.path.basename(n)[:-4]
        im = Image.open(io.BytesIO(iz.read("images/" + fid + ".tif"))).convert("RGB")
        d = ImageDraw.Draw(im)
        classes = sorted({o[0] for o in objs})
        col = {c: palette[i % len(palette)] for i, c in enumerate(classes)}
        for c, pts in objs:
            p = [tuple(map(float, q.split(","))) for q in re.findall(r"<point>(.*?)</point>", pts)][:4]
            d.polygon(p, outline=col[c], width=2)
        counts = collections.Counter(o[0] for o in objs)
        cap = ", ".join(f"{k} ×{v}" for k, v in counts.most_common(5))
        out.append(save("fair1m", fid, im, cap, dict(n_objects=len(objs), classes=classes)))
        if len(out) == 4:
            break
    return out


def xview():
    """xView (HF mirror) validation tiles: HBBs coloured by class; the most class-diverse tiles are picked."""
    import pyarrow.parquet as pq
    readme = open(os.path.join(DATA, "xview_hf", "README.md")).read()
    names = dict((int(k), v) for k, v in re.findall(r"'(\d+)': (.+)", readme))
    t = pq.read_table(os.path.join(DATA, "xview_hf", "data", "validation-00000-of-00001.parquet"))
    rows = t.slice(0, 600).to_pylist()
    rows.sort(key=lambda r: -len(set(r["objects"]["category"])))
    out, used = [], set()
    palette = [(255, 60, 60), (60, 255, 60), (60, 160, 255), (255, 220, 0), (255, 0, 255), (0, 255, 255), (255, 140, 0), (180, 120, 255)]
    for r in rows:
        cats = [names.get(c, str(c)) for c in r["objects"]["category"]]
        main = collections.Counter(cats).most_common(1)[0][0]
        if main in used:
            continue
        used.add(main)
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        d = ImageDraw.Draw(im)
        col = {c: palette[i % len(palette)] for i, c in enumerate(sorted(set(cats)))}
        for (x, y, w, h), c in zip(r["objects"]["bbox"], cats):
            d.rectangle([x, y, x + w, y + h], outline=col[c], width=2)
        cap = ", ".join(f"{k} ×{v}" for k, v in collections.Counter(cats).most_common(5))
        out.append(save("xview", f"tile_{r['image_id']}", im, cap, dict(n_objects=len(cats))))
        if len(out) == 4:
            break
    return out


if __name__ == "__main__":
    idx_path = os.path.join(OUT, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    for k, fn in [("dior_rsvg", dior_rsvg), ("fair1m", fair1m), ("xview", xview)]:
        index[k] = fn()
        for it in index[k]:
            print(k, it["file"], "| grey" if it["greyscale"] else "", "|", it["caption"][:90])
    json.dump(index, open(idx_path, "w"), indent=1)
