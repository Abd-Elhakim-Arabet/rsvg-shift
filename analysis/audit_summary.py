"""Summarise the visual audit of the rejected tiles by gate-1 reason and by source (analysis/audit/gate_audit.json)."""
import collections, json, os
import engine as E
from sampling_gates import manifest

A = json.load(open(os.path.join(E.HERE, "audit", "gate_audit.json")))
M = manifest()
rej = [m for m in M if not m.get("gate1")]
useful, junk = set(A["gate1_rejected"]["useful"]), set(A["gate1_rejected"]["junk"])
by = collections.defaultdict(lambda: collections.Counter())
for i, m in enumerate(rej):
    lab = "useful" if i in useful else "junk" if i in junk else "empty"
    rs = {r.split(" ")[0] if not r.startswith("few edges") else "few edges" for r in m["gate1_reasons"]}
    for r in rs:
        by[r][lab] += 1
    by["_source:" + m["source"]][lab] += 1
    by["_all"][lab] += 1
out = {k: dict(v, n=sum(v.values()), useful_share=v["useful"] / sum(v.values())) for k, v in by.items()}
for k, v in sorted(out.items()):
    print(f"{k:22s} n {v['n']:4d}  useful {v.get('useful',0):3d} ({v['useful_share']:.0%})  junk {v.get('junk',0):3d}  empty {v.get('empty',0):3d}")
g2 = len([1 for _ in A["gate2_failed"]["missed_targets"]])
out["_gate2"] = dict(missed_targets=g2, of=178)
E.save("sampling_audit", out)
