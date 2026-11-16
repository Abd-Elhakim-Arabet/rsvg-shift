"""Sanity check: the engine reproduces the published held-out F1 when given the published per-category tiling."""
import engine as E
for ds in ("xview", "fair1m"):
    per = E.run(ds, "nmm", E.v_nmm)
    R = E.results(ds)["categories"]
    for c in E.cats(ds):
        h, i = E.held_out(per, c), E.in_sample(per, c)
        print(f"{ds:7s} {c:20s} in-sample F1 {i['f1']:.3f} (published {R[c]['in_sample']['f1']:.3f})   held-out {h['f1']:.3f} (published {R[c]['held_out']['f1']:.3f}, tilings {R[c]['held_out']['tilings']})")
