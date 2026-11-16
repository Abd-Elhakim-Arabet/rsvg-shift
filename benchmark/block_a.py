"""Block A records (DIOR-RSVG test) in the benchmark format of benchmark_spec.md Sec. 3b.

Block A is meant to carry NEW paired sentences (simple + complex) on DIOR-RSVG test objects. Until those are written,
--original builds a stand-in with the ORIGINAL DIOR-RSVG test sentences (complexity = "original"). It serves two
purposes: a sanity check of each model runner on the data the models were trained for, and the in-domain reference
point of the source gap (A - B). Only the 12 DIOR classes that are in our vocabulary are sampled.

DIOR-RSVG split files index the objects in order of the sorted annotation files (as in the official loader).
Images stay in the DIOR-RSVG folder (they cannot be redistributed); records carry an absolute "path".

Leak rule (2026-10-31): refGeo, the training data of GeoGround / GeoChat / EarthDial, splits DIOR-RSVG differently from
the official release, so some official test images are refGeo TRAIN images. Block A keeps only images that are in the
test split of BOTH (official test.txt and refGeo metainfo/dior_rsvg_test.jsonl). The earlier stand-in drawn without this
rule is kept as data/benchmark/block_a_original_oldsplit.jsonl.

Usage: python benchmark/block_a.py --original [--n 300] [--seed 2027] [--out data/benchmark/block_a_original.jsonl]
"""
import argparse, collections, json, os, random, zipfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
DIOR = os.path.join(PFE, "dataset/dior_rsvg")
REFGEO_TEST = os.path.join(PFE, "dataset/refgeo/refGeo/metainfo/dior_rsvg_test.jsonl")


def refgeo_test_images():
    return {json.loads(l)["image_id"] for l in open(REFGEO_TEST) if l.strip()}
NAMES = {"airplane": "airplane", "ship": "ship", "vehicle": "vehicle", "storagetank": "storage tank",
         "tenniscourt": "tennis court", "basketballcourt": "basketball court", "baseballfield": "baseball field",
         "groundtrackfield": "ground track field", "bridge": "bridge", "chimney": "chimney", "windmill": "windmill",
         "stadium": "stadium"}


def load_split(split="test"):
    idx = {int(l) for l in open(os.path.join(DIOR, f"{split}.txt")) if l.strip()}
    z = zipfile.ZipFile(os.path.join(DIOR, "Annotations.zip"))
    names = sorted(n for n in z.namelist() if n.endswith(".xml"))
    out, count = [], 0
    for n in names:
        root = ET.fromstring(z.read(n))
        fn = root.findtext("filename")
        W, H = int(root.findtext("size/width")), int(root.findtext("size/height"))
        for k, ob in enumerate(root.findall("object")):
            if count in idx:
                b = [float(ob.findtext(f"bndbox/{t}")) for t in ("xmin", "ymin", "xmax", "ymax")]
                out.append(dict(file=fn, size=[W, H], name=ob.findtext("name").strip().lower(), k=k,
                                hbb=[b[0], b[1], b[2] - b[0], b[3] - b[1]], text=ob.findtext("description").strip()))
            count += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", action="store_true", required=True)
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "benchmark", "block_a_original.jsonl"))
    a = ap.parse_args()
    rg = refgeo_test_images()
    items = [x for x in load_split() if x["name"] in NAMES]
    n0 = len({x["file"] for x in items})
    items = [x for x in items if x["file"] in rg]          # test split of both releases (leak rule)
    print(f"official test images with a shared class: {n0}; also in refGeo test: {len({x['file'] for x in items})}")
    by_img = collections.defaultdict(list)
    for x in items:
        by_img[x["file"]].append(x)
    # one sentence per image keeps the expressions independent (design effect); classes drawn evenly
    by_cls = collections.defaultdict(list)
    for f, xs in by_img.items():
        by_cls[xs[0]["name"]].append(f)
    rng = random.Random(a.seed)
    for v in by_cls.values():
        rng.shuffle(v)
    pick, cls = [], sorted(by_cls)
    while len(pick) < a.n and any(by_cls.values()):
        for c in cls:
            if by_cls[c] and len(pick) < a.n:
                pick.append(by_cls[c].pop())
    with open(a.out, "w") as fo:
        for f in sorted(pick):
            xs = by_img[f]
            objs = [dict(obj_id=i + 1, category=NAMES[x["name"]], cat_level="seen", hbb=x["hbb"]) for i, x in enumerate(xs)]
            t = xs[0]
            fo.write(json.dumps(dict(image_id="dior_" + f[:-4], source="dior", region=None, gsd_m=None, date=None, size=t["size"],
                                     file="dior_rsvg/JPEGImages/" + f, path=os.path.join(DIOR, "JPEGImages", f),
                                     objects=objs, partial_objects=True,
                                     expressions=[dict(expr_id="a1", text=t["text"], targets=[1], n_type="single",
                                                       complexity="original", block="A", category=objs[0]["category"],
                                                       cat_level="seen", verified=True, verified_by="DIOR-RSVG")])) + "\n")
    print(len(pick), "images;", dict(collections.Counter(NAMES[by_img[f][0]["name"]] for f in pick)), "->", a.out)


if __name__ == "__main__":
    main()
