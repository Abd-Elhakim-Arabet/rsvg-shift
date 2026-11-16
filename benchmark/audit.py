"""Human audit of the auto-verified sentences (decision of 2026-10-26: no full manual check).

The sentences that enter the benchmark without a human decision are those that passed the writer's rules and that BOTH
blind checkers (Qwen, scripts/sentences.py; Gemma, scripts/check2.py) resolved to the right target. Their error rate is
estimated from a random sample that the reviewer checks in the review tool (Sentences tab, "audit sample" filter).

  sample  draw N sentences (default 200) from the auto-verified benchmark sentences (benchmark/export.py --planned),
          stratified by kind (simple / complex / multi / zero hard / zero easy) x source, proportional allocation with
          at least MIN_PER stratum; fixed seed. Written to data/audit/sample_r<round>.json; data/audit/current.json points
          to the active round. A sample is never redrawn silently: --round 2 starts a new one (after fixing the writer).
  report  the reviewer's decisions on the sample: keep = correct, edit or reject = error (an edit means the sentence
          was not right as written; minor edits are reported separately). Error rate overall and by kind, with exact
          Clopper-Pearson 95 % intervals; overall also weighted back to the population of each stratum.

v4 (2026-10-31): population = data/claude_writer/out sentences with rules ok + check ok (Qwen) + check2 ok (Gemma);
sample in data/audit/sample_v4_r<round>.json; decisions read from data/expressions_verified_v4 (Sentences tab).

Usage (.venv-sam3):  python benchmark/audit.py sample [--n 200] [--round 1]
                     python benchmark/audit.py report
"""
import argparse, collections, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export as X  # noqa: E402

AUD = X.D("audit")
V4 = True                      # 2026-10-31: the benchmark sentences are the Claude Haiku ones (sentence stage v4)
DEC = "expressions_verified_v4" if V4 else "expressions_verified"
MIN_PER = 3
SEED = 2026


def cp(k, n, a=0.05):
    from scipy.stats import beta
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def population_v4():
    """v4: the Claude Haiku sentences (data/claude_writer/out) that pass the rules and that both blind checks resolved"""
    import glob
    out = []
    for f in sorted(glob.glob(X.D("claude_writer", "out", "*.json"))):
        r = json.load(open(f))
        for e in r["expressions"]:
            if e["text"] and not e["problems"] and (e.get("check") or {}).get("ok") and (e.get("check2") or {}).get("ok"):
                out.append(dict(tile=r["image_id"], expr_id=e["expr_id"], kind=e["kind"],
                                source=r["source"], text=e["text"]))
    return out


def population():
    if V4:
        return population_v4()
    recs, _ = X.build(planned=True, unverified=False)
    return [dict(tile=r["image_id"], expr_id=e["expr_id"], kind=kind(e), source=r["source"], text=e["text"])
            for r in recs for e in r["expressions"] if e.get("verified_by") == "two models"]


def kind(e):
    return e.get("complexity") if e["n_type"] == "single" else "multi" if e["n_type"] == "multi" else "zero_" + (e.get("zero_kind") or "?")


def sample(a):
    os.makedirs(AUD, exist_ok=True)
    path = os.path.join(AUD, f"sample{'_v4' if V4 else ''}_r{a.round}.json")
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists; a sample is never redrawn silently (use --round {a.round + 1} for a new round, or --force)")
    pop = population()
    strata = collections.defaultdict(list)
    for p in pop:
        strata[(p["kind"], p["source"])].append(p)
    n = min(a.n, len(pop))
    alloc = {k: min(len(v), max(MIN_PER, round(n * len(v) / len(pop)))) for k, v in strata.items()}
    while sum(alloc.values()) > n:                      # trim the largest strata back to n
        k = max(alloc, key=lambda k: alloc[k] - MIN_PER); alloc[k] -= 1
    rng = random.Random(SEED + a.round)
    items = []
    for k in sorted(strata):
        items += rng.sample(sorted(strata[k], key=lambda p: (p["tile"], p["expr_id"])), alloc[k])
    rng.shuffle(items)
    out = dict(round=a.round, created=time.strftime("%F %T"), seed=SEED + a.round, n=len(items), population=len(pop),
               strata={f"{k[0]}|{k[1]}": dict(population=len(strata[k]), sampled=alloc[k]) for k in sorted(strata)}, items=items)
    json.dump(out, open(path, "w"), indent=1)
    json.dump(dict(round=a.round, file=os.path.basename(path)), open(os.path.join(AUD, "current.json"), "w"))
    print(f"sampled {len(items)} of {len(pop)} auto-verified benchmark sentences -> {path}")


def current():
    p = os.path.join(AUD, "current.json")
    if not os.path.exists(p):
        return None
    return json.load(open(os.path.join(AUD, json.load(open(p))["file"])))


def report(a):
    smp = current()
    if not smp:
        sys.exit("no audit sample yet: run `audit.py sample` first")
    rows = []
    for it in smp["items"]:
        d = (X.jload(X.D(DEC, it["tile"] + ".json")) or {}).get(it["expr_id"])
        if d and d.get("bulk"):                 # bulk keeps (hard zeros, 2026-11-01) are not human audit decisions
            d = None
        rows.append(dict(it, decision=d["decision"] if d else None))
    done = [r for r in rows if r["decision"]]
    err = lambda rs: sum(r["decision"] != "keep" for r in rs)
    by = collections.defaultdict(list)
    for r in done:
        by[r["kind"]].append(r)
    # weighted back to the strata populations
    st = collections.defaultdict(list)
    for r in done:
        st[f'{r["kind"]}|{r["source"]}'].append(r)
    popn = sum(v["population"] for k, v in smp["strata"].items() if k in st)
    w = sum(smp["strata"][k]["population"] * err(v) / len(v) for k, v in st.items()) / popn if popn else None
    out = dict(round=smp["round"], sampled=len(rows), audited=len(done), errors=err(done), edits=sum(r["decision"] == "edit" for r in done),
               rejects=sum(r["decision"] == "reject" for r in done),
               error_rate=round(err(done) / len(done), 4) if done else None, ci95=cp(err(done), len(done)),
               error_rate_weighted=round(w, 4) if w is not None else None,
               by_kind={k: dict(audited=len(v), errors=err(v), rate=round(err(v) / len(v), 4), ci95=cp(err(v), len(v))) for k, v in sorted(by.items())})
    json.dump(out, open(os.path.join(AUD, f"report{'_v4' if V4 else ''}_r{smp['round']}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sample"); s.add_argument("--n", type=int, default=200); s.add_argument("--round", type=int, default=1)
    s.add_argument("--force", action="store_true")
    sp.add_parser("report")
    a = ap.parse_args()
    sample(a) if a.cmd == "sample" else report(a)


if __name__ == "__main__":
    main()
