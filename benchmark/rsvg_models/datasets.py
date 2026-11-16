"""Convert the published RSVG test sets into the RSVG-Shift benchmark format, so the same runners, evaluator and fault
labels work on the papers' benchmarks and on ours.

Each record = one image: image_id, source, size, path (absolute), objects (hbb [x, y, w, h], optional obb 4 corners),
expressions (one per sentence, single target, block = the benchmark name, complexity = "original").

Benchmarks (name -> where its claims come from):
  dior_rsvg         official DIOR-RSVG test, 7,500 objects (split indices count objects over SORTED annotation XMLs,
                    as in the official loader and LPQR-DVG; LPVA/LQVG use unsorted os.walk order). Specialists' claims.
  dior_rsvg_refgeo  DIOR-RSVG test as filtered in refGeo (7,422), GeoGround's Table 2 protocol.
  dior_r_rsvg       DIOR-RSVG test with oriented boxes (O2-VG's DIOR-R-RSVG): same split, obb from Annotations_obb.
  opt_rsvg          OPT-RSVG test (LPVA 4:1:5 split, sorted XMLs).
  vrsbench_refgeo   VRSBench test as modified in refGeo (GeoGround's "VRSBench*").
  rrsisd_refgeo     RRSIS-D test, boxes from refGeo.
  avvg_refgeo       AVVG test (refGeo), oriented boxes; O2-VG and GeoGround claims.
Images stay where the datasets are (not redistributable); --n samples sentences (seeded) to keep runs short.

Usage: python benchmark/rsvg_models/datasets.py --all [--n 1500] [--seed 2027]
       python benchmark/rsvg_models/datasets.py --name dior_rsvg --n 0      (0 = full test set)
"""
import argparse, collections, json, os, random, zipfile
import xml.etree.ElementTree as ET

PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
D = os.path.join(PFE, "dataset")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "data", "benchmark", "external")
REFGEO = os.path.join(D, "refgeo", "refGeo")


def _norm(p):
    return [[float(x), float(y)] for x, y in p]


def _voc_split(zip_path, split_file, img_dir, obb_zip=None):
    """Objects of a VOC-style RSVG dataset whose split file lists object indices over sorted XMLs."""
    idx = {int(l) for l in open(split_file) if l.strip()} if isinstance(split_file, str) else split_file
    z = zipfile.ZipFile(zip_path)
    names = sorted(n for n in z.namelist() if n.endswith(".xml") and "__MACOSX" not in n)
    zo = zipfile.ZipFile(obb_zip) if obb_zip else None
    out, count = [], 0
    for n in names:
        root = ET.fromstring(z.read(n))
        robb = ET.fromstring(zo.read("Annotations_obb/" + os.path.basename(n))).findall("object") if zo else None
        fn = root.findtext("filename")
        W, H = int(root.findtext("size/width")), int(root.findtext("size/height"))
        for k, ob in enumerate(root.findall("object")):
            if count in idx:
                b = [float(ob.findtext(f"bndbox/{t}")) for t in ("xmin", "ymin", "xmax", "ymax")]
                x = dict(file=fn, path=os.path.join(img_dir, fn), size=[W, H], name=ob.findtext("name").strip().lower(),
                         hbb=[b[0], b[1], b[2] - b[0], b[3] - b[1]], text=(ob.findtext("description") or "").strip())
                if robb is not None:
                    r = robb[k].find("robndbox")
                    x["obb"] = [[float(r.findtext(f"x_{c}")), float(r.findtext(f"y_{c}"))]
                                for c in ("left_top", "right_top", "right_bottom", "left_bottom")]
                out.append(x)
            count += 1
    return out


def _refgeo(name, img_dir):
    out = []
    for l in open(os.path.join(REFGEO, "metainfo", f"{name}_test.jsonl")):
        q = json.loads(l)
        b = q["bbox"]
        out.append(dict(file=q["image_id"], path=os.path.join(img_dir, q["image_id"]), size=None, name=None,
                        hbb=[b[0], b[1], b[2] - b[0], b[3] - b[1]], text=q["question"].strip(),
                        obb=_norm(q["poly"]) if len(q.get("poly") or []) == 4 else None))
    return out


def load(name):
    if name in ("dior_rsvg", "dior_r_rsvg"):
        r = os.path.join(D, "dior_rsvg")
        return _voc_split(os.path.join(r, "Annotations.zip"), os.path.join(r, "test.txt"), os.path.join(r, "JPEGImages"),
                          obb_zip=os.path.join(D, "dior_r_rsvg", "Annotations_obb.zip") if name == "dior_r_rsvg" else None)
    if name == "opt_rsvg":
        r = os.path.join(D, "opt_rsvg")
        idx = {int(l) for l in zipfile.ZipFile(os.path.join(r, "split.zip")).read("split/test.txt").decode().split() if l.strip()}
        return _voc_split(os.path.join(r, "Annotations.zip"), idx, os.path.join(r, "Image"))
    if name == "dior_rsvg_refgeo":
        return _refgeo("dior_rsvg", os.path.join(D, "dior_rsvg", "JPEGImages"))
    if name == "vrsbench_refgeo":
        return _refgeo("vrsbench", os.path.join(D, "vrsbench", "Images_val"))
    if name == "rrsisd_refgeo":
        return _refgeo("rrsisd", os.path.join(D, "rrsis-d", "JPEGImages"))
    if name == "avvg_refgeo":
        return _refgeo("avvg", os.path.join(REFGEO, "images", "avvg"))
    raise KeyError(name)


NAMES = ["dior_rsvg", "dior_rsvg_refgeo", "dior_r_rsvg", "opt_rsvg", "vrsbench_refgeo", "rrsisd_refgeo", "avvg_refgeo"]


def build(name, n, seed):
    items = load(name)
    total = len(items)
    if n and n < total:
        items = random.Random(seed).sample(items, n)
    from PIL import Image
    by = collections.OrderedDict()
    for i, x in enumerate(items):
        by.setdefault(x["path"], []).append((i, x))
    recs = []
    for path, xs in by.items():
        size = xs[0][1]["size"] or list(Image.open(path).size)
        objs, exprs = [], []
        for j, (i, x) in enumerate(xs, 1):
            o = dict(obj_id=j, category=x["name"], cat_level="seen", hbb=x["hbb"])
            if x.get("obb"):
                o["obb"] = x["obb"]
            objs.append(o)
            exprs.append(dict(expr_id=f"x{i}", text=x["text"], targets=[j], n_type="single", complexity="original",
                              block=name, category=x["name"], cat_level="seen"))
        recs.append(dict(image_id=f"{name}:{os.path.basename(path)}", source=name, size=size, path=path, objects=objs,
                         partial_objects=True, expressions=exprs))
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{name}.jsonl")
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(items)}/{total} sentences, {len(recs)} images -> {os.path.relpath(out, ROOT)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", choices=NAMES); ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    for nm in (NAMES if a.all else [a.name]):
        try:
            build(nm, a.n, a.seed)
        except FileNotFoundError as e:
            print(f"{nm}: skipped, missing {e.filename}")


if __name__ == "__main__":
    main()
