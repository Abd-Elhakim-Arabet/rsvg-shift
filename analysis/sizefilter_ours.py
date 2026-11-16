"""How many SAM 3 objects (score >= 0.35) the too-big rule dismisses on our 3,877 tiles, by category and reason."""
import collections, json, os, sys
import engine as E
sys.path.insert(0, os.path.join(E.ROOT, "scripts"))
import size_filter as SF
from sampling_gates import manifest, RAW

tot, gone, why = collections.Counter(), collections.Counter(), collections.Counter()
for m in manifest():
    p = os.path.join(RAW, m["id"] + ".json")
    if not m.get("kept") or not os.path.exists(p):
        continue
    ob = json.load(open(p))["objects"]
    xy = lambda o: [o["hbb"][0], o["hbb"][1], o["hbb"][0] + o["hbb"][2], o["hbb"][1] + o["hbb"][3]]
    r = SF.reasons([(o["category"], SF.length_px(box=xy(o), obb=o.get("obb"))) for o in ob], m.get("gsd_m"))
    for o, w in zip(ob, r):
        tot[o["category"]] += 1
        if w:
            gone[o["category"]] += 1
            why["relative" if "longer than the other" in w else "physical"] += 1
out = dict(total=sum(tot.values()), dismissed=sum(gone.values()), by_reason=dict(why),
           categories={c: dict(dismissed=gone[c], of=tot[c]) for c, _ in gone.most_common()})
E.save("sizefilter_ours", out)
print(out["total"], out["dismissed"], out["by_reason"]); print(list(out["categories"].items())[:12])
