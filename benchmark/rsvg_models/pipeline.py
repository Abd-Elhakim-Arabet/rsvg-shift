"""Remote-sensing grounding models: re-test each model's PUBLISHED claim on the benchmark it was claimed on, then run
it on RSVG-Shift, with one command. When the benchmark is final, only --run and --gt change.

Stages (all resumable; predictions are appended, finished sentences are skipped):
  datasets   convert the published test sets (datasets.py) into our format, --n sentences each (seeded sample)
  reproduce  every (model, claimed benchmark) pair -> data/benchmark/runs/repro/pred_<model>__<bench>.jsonl
             (independent of our data, so it is done once and reused by every later run)
  ours       every model on the RSVG-Shift files -> data/benchmark/runs/<run>/pred_<model>.jsonl
  report     repro.json / repro.md + LaTeX (rsvg_repro.tex, rsvg_repro_macros.tex) and faults.py on the run, which
             puts these models next to the general baselines in every table of the journey report (Sec. 11)

Claims are taken from the papers (table numbers in REGISTRY). Each model is run with its authors' own evaluation
settings (prompt, resolution, decoding); see the runner files. Jobs run one at a time, sized to share the GPUs.

Usage (test run):  .venv/bin/python benchmark/rsvg_models/pipeline.py --run t20 \\
                     --gt data/benchmark/block_a_original.jsonl data/benchmark/rsvg_shift_sonnet_t20_all.jsonl \\
                     --subset data/benchmark/rsvg_shift_sonnet_t20_planned.jsonl
Final benchmark:   same with --run v1 --gt <v1 files> --stages ours,report   (reproduction is reused)
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(ROOT, "data", "benchmark", "runs")
EXT = os.path.join(ROOT, "data", "benchmark", "external")
PFE = os.environ.get("RSVG_WORKSPACE") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # folder holding dataset/, rsvg-code/, rsvg-weights/
TEX = os.path.join(PFE, "projects-reports/rsvg-shift/journey/gen")
PY = dict(spec=os.path.join(PFE, "rsvg-code/.venv-spec/bin/python"),
          llava=os.path.join(PFE, "rsvg-code/.venv-llava/bin/python"),
          o2vg=os.path.join(PFE, "o2vg-demo/.venv/bin/python"),
          main=os.path.join(ROOT, ".venv", "bin", "python"))
BENCH = {"dior_rsvg": "DIOR-RSVG test", "dior_rsvg_refgeo": "DIOR-RSVG test (refGeo)", "dior_r_rsvg": "DIOR-R-RSVG test",
         "opt_rsvg": "OPT-RSVG test", "vrsbench_refgeo": "VRSBench$^\\ast$ (refGeo)", "avvg_refgeo": "AVVG test (refGeo)"}

# key = prediction name (= faults.py model key); claims: (benchmark, published Pr@0.5 / Acc@0.5, box type, source)
REGISTRY = [
    dict(key="lpqr-dvg_dior", name="LPQR-DVG", env="spec", cmd=["rsvg_models/run_lpqr_dvg.py", "--weights", "dior"], dev="cuda:1",
         ours=True, claims=[("dior_rsvg", 78.56, "hbb", "best accuracy stored in the authors' released checkpoint (TGRS 2025 paper not accessible)")]),
    dict(key="lpqr-dvg_opt", name="LPQR-DVG (OPT ckpt)", env="spec", cmd=["rsvg_models/run_lpqr_dvg.py", "--weights", "opt"], dev="cuda:1",
         ours=False, claims=[("opt_rsvg", 77.27, "hbb", "best accuracy stored in the authors' released OPT-RSVG checkpoint")]),
    dict(key="lqvg_dior", name="LQVG", env="spec", cmd=["rsvg_models/run_lqvg.py", "--weights", "dior"], dev="cuda:1",
         ours=True, claims=[("dior_rsvg", 83.41, "hbb", "LQVG, TGRS 2024, as reprinted in LGFormer (IJCAI 2025) Tab. 1")]),
    dict(key="o2-vg_dior", name="O$^2$-VG (DIOR-R)", env="o2vg", cmd=["baselines/run_locateanything.py", "--weights", "o2vg_dior"], dev="cuda:1",
         ours=True, claims=[("dior_r_rsvg", 73.24, "obb", "arXiv 2609.28230 Tab. VIII, without O2-VG-Uni proposals (78.35 with them, Tab. IV)")]),
    dict(key="o2-vg", name="O$^2$-VG (AVVG)", env="o2vg", cmd=["baselines/run_locateanything.py", "--weights", "o2vg"], dev="cuda:1",
         ours=False, claims=[("avvg_refgeo", 31.29, "obb", "arXiv 2609.28230 Tab. IV (with proposals)")]),
    dict(key="geochat", name="GeoChat-7B", env="llava", cmd=["rsvg_models/run_llava_rs.py", "--model", "geochat"], dev=None,
         ours=True, claims=[(b, v, "hbb", "measured by the GeoGround authors (arXiv 2411.11904 Tab. 2); GeoChat's own claim is on its own benchmark")
                            for b, v in (("dior_rsvg_refgeo", 24.05), ("vrsbench_refgeo", 11.52), ("avvg_refgeo", 0.28))]),
    dict(key="earthdial", name="EarthDial-4B", env="llava", cmd=["rsvg_models/run_earthdial.py"], dev=None,
         ours=True, claims=[("dior_rsvg_refgeo", 46.1, "hbb", "measured by GeoViS (arXiv 2512.02715 Tab. 1); EarthDial reports none although it trains on DIOR-RSVG")]),
    dict(key="geoground", name="GeoGround-7B", env="llava", cmd=["rsvg_models/run_llava_rs.py", "--model", "geoground"], dev=None,
         ours=True, claims=[(b, v, "hbb", "arXiv 2411.11904 Tab. 2 (N=16)")
                            for b, v in (("dior_rsvg_refgeo", 77.73), ("vrsbench_refgeo", 66.04), ("avvg_refgeo", 21.58))]),
]


def job(m, gt, out, log):
    cmd = [PY[m["env"]], os.path.join(ROOT, "benchmark", m["cmd"][0]), *m["cmd"][1:], "--gt", *gt, "--out", out]
    if m["dev"]:
        cmd += ["--device", m["dev"]]
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t = time.time()
    print(f"[{time.strftime('%T')}] {m['key']} -> {os.path.relpath(out, ROOT)}", flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    print(f"    exit {r.returncode}, {(time.time() - t) / 60:.1f} min (log {os.path.relpath(log, ROOT)})", flush=True)
    return r.returncode == 0


def models(only):
    return [m for m in REGISTRY if not only or m["key"] in only]


def reproduce(a):
    d = os.path.join(RUNS, "repro")
    for m in models(a.models):
        for b, *_ in m["claims"]:
            job(m, [os.path.join(EXT, b + ".jsonl")], os.path.join(d, f"pred_{m['key']}__{b}.jsonl"), os.path.join(d, "logs", f"{m['key']}__{b}.log"))


def ours(a):
    d = os.path.join(RUNS, a.run)
    for m in models(a.models):
        if m["ours"]:
            job(m, a.gt, os.path.join(d, f"pred_{m['key']}.jsonl"), os.path.join(d, "logs", f"{m['key']}.log"))


def report(a):
    sys.path.insert(0, HERE)
    from score import score
    d = os.path.join(RUNS, "repro")
    rows = []
    for m in REGISTRY:
        for b, claim, box, src in m["claims"]:
            p = os.path.join(d, f"pred_{m['key']}__{b}.jsonl")
            s = score(os.path.join(EXT, b + ".jsonl"), p, obb=box == "obb") if os.path.exists(p) else dict(n=0)
            rows.append(dict(model=m["key"], name=m["name"], bench=b, box=box, claim=claim, source=src, **s))
    json.dump(rows, open(os.path.join(d, "repro.json"), "w"), indent=1)
    md = ["| model | benchmark | box | claimed | ours | 95% CI | n | gap |", "|---|---|---|---|---|---|---|---|"]
    T = [r"% generated by benchmark/rsvg_models/pipeline.py -- do not edit by hand", r"\begin{tabular}{lllrrrr}", r"\toprule",
         r"Model & Benchmark & Box & Claimed & Re-tested & 95\% CI & $n$ \\ \midrule"]
    Q = [r"% generated by benchmark/rsvg_models/pipeline.py -- do not edit by hand",
         r"\providecommand{\RPv}[3]{\csname RPv@#1@#2@#3\endcsname}"]
    prev = None
    for r in rows:
        ok = r["n"] > 0
        ours_, ci = (f"{r['pr5']:.1f}", f"[{r['pr5_ci'][0]:.1f}, {r['pr5_ci'][1]:.1f}]") if ok else ("--", "")
        md.append(f"| {r['name']} | {r['bench']} | {r['box']} | {r['claim']:.2f} | {ours_} | {ci} | {r['n']} | "
                  + (f"{r['pr5'] - r['claim']:+.1f}" if ok else "") + " |")
        T.append(f"{r['name'] if r['name'] != prev else ''} & {BENCH[r['bench']]} & {r['box'].upper()} & {r['claim']:.1f} & {ours_} & {ci} & {r['n']} \\\\")
        prev = r["name"]
        tag = r["model"].replace("-", "").replace("_", "")
        for k, v in (("claim", f"{r['claim']:.1f}"), ("ours", ours_), ("n", str(r["n"])),
                     ("gap", f"{r['pr5'] - r['claim']:+.1f}" if ok else "--")):
            Q.append(r"\expandafter\def\csname RPv@" + tag + "@" + r["bench"].replace("_", "") + "@" + k + r"\endcsname{" + v + "}")
    T += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(d, "repro.md"), "w").write("\n".join(md) + "\n")
    os.makedirs(a.tex_dir, exist_ok=True)
    open(os.path.join(a.tex_dir, "rsvg_repro.tex"), "w").write("\n".join(T) + "\n")
    open(os.path.join(a.tex_dir, "rsvg_repro_macros.tex"), "w").write("\n".join(Q) + "\n")
    print("\n".join(md))
    if a.gt:
        subprocess.run([PY["main"], os.path.join(ROOT, "benchmark", "faults.py"), "--run", os.path.join(RUNS, a.run), "--gt", *a.gt,
                        *(["--subset", a.subset] if a.subset else []), "--tex-dir", a.tex_dir], cwd=ROOT, check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="t20"); ap.add_argument("--gt", nargs="*", default=[])
    ap.add_argument("--subset", default=None); ap.add_argument("--tex-dir", default=TEX)
    ap.add_argument("--stages", default="datasets,reproduce,ours,report")
    ap.add_argument("--models", default="", help="comma-separated keys (default: all)")
    ap.add_argument("--n", type=int, default=1500, help="sentences per published test set (0 = all)")
    a = ap.parse_args()
    a.models = [x for x in a.models.split(",") if x]
    a.gt = [os.path.abspath(g) for g in a.gt]
    st = a.stages.split(",")
    if "datasets" in st:
        need = sorted({b for m in REGISTRY for b, *_ in m["claims"]})
        for b in need:
            if not os.path.exists(os.path.join(EXT, b + ".jsonl")):
                subprocess.run([PY["main"], os.path.join(HERE, "datasets.py"), "--name", b, "--n", str(a.n)], cwd=ROOT, check=True)
    if "reproduce" in st:
        reproduce(a)
    if "ours" in st:
        assert a.gt, "--gt is needed for the ours stage"
        ours(a)
    if "report" in st:
        report(a)


if __name__ == "__main__":
    main()
