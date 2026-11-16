"""Second-order measurements for the journey report: the statistics behind the headline numbers.

  loc        localisation error in pixels: the IoU of a matched box converted to an equivalent displacement
             delta = s (1 - IoU) / (1 + IoU), s = sqrt(reference area); is delta constant in pixels (so IoU must fall for
             small objects), and does the model IoU(s) = (s - delta) / (s + delta) predict the hit rate by size?
  cluster    objects on one image are not independent: cluster-robust (linearised ratio) standard errors of recall and
             precision, design effect DEFF = var_cluster / var_binomial, intra-image correlation rho, effective n;
             same for the human review (per tile)
  exact      exact (Clopper-Pearson) intervals for the rare-category hit rates and Katz log intervals for the OSM lift
  calib      calibration of the SAM 3 score: reliability (equal-mass bins), expected calibration error (ECE), Brier
             score, Platt recalibration p = sigmoid(a logit(s) + b); against the keys and against the human review
  ap         average precision (area under the precision-recall curve, all thresholds >= 0.15) per category, against
             the threshold-chosen F1
  capture    capture-recapture (Chapman / Lincoln-Petersen): the key and SAM 3 as two independent observers ->
             estimated true number of objects, completeness of the key and true recall of SAM 3
  shift      two-sample tests on CLIP embeddings: unbiased MMD^2 (RBF kernel, permutation p), Frechet distance
             (Gaussian fit in a 64-d PCA space), proxy A-distance from the probe accuracy; object size: Wasserstein-1
             distance and Kolmogorov-Smirnov D between log2 size distributions
  shrink     empirical-Bayes (beta-binomial) shrinkage of per-category recall on the keys
Output: analysis/results/adv_<exp>.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import collections, glob, json, math, re, sys
import numpy as np
from scipy import stats, optimize, linalg

import engine as E
from box_stage import iou_mat, greedy, merged, src, pub_thr, DS


# ---------------------------------------------------------------- helpers
def cp(k, n, a=0.05):
    """Clopper-Pearson exact interval for k successes in n trials."""
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ratio_se(num, den):
    """Linearised (cluster-robust) SE of R = sum(num)/sum(den), clusters = rows."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n, R = len(num), num.sum() / den.sum()
    z = num - R * den
    return R, math.sqrt(n / (n - 1) * (z ** 2).sum()) / den.sum()


def area(o, obb):
    if obb:
        p = np.float32(o[3])
        x, y = p[:, 0], p[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    b = o[2]
    return (b[2] - b[0]) * (b[3] - b[1])


MAIN = {"xview": ["vehicle", "ship", "storage tank", "excavator", "shipping container"],
        "fair1m": ["vehicle", "ship", "airplane", "storage tank", "tennis court"]}


def main_cats(ds):
    return [c for c in MAIN[ds] if c in E.cats(ds)]


# ---------------------------------------------------------------- loc
def loc():
    out = {}
    edges = [8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 1024]
    for ds in DS:
        D = E.data(ds)
        rows = {}
        for c in main_cats(ds):
            t = pub_thr(ds, c)
            pairs, allg = [], []          # (s, IoU) of matched pairs (IoU >= 0.1); s of every reference object
            for i, iid in enumerate(D["ids"]):
                d = merged(D[src(ds, c)][i], c, t)
                g = [o for o in D["gt"][iid] if o[1] == c]
                M = iou_mat([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
                a = greedy(M, 0.1)
                best = {j: float(M[k, j]) for k, j in enumerate(a) if j >= 0}
                for j, o in enumerate(g):
                    s = math.sqrt(max(area(o, D["obb"]), 1e-6))
                    allg.append((s, best.get(j, 0.0)))
            s = np.array([x[0] for x in allg]); v = np.array([x[1] for x in allg])
            m = v >= 0.1
            delta = s[m] * (1 - v[m]) / (1 + v[m])
            bins = []
            for lo, hi in zip(edges, edges[1:]):
                k = (s >= lo) & (s < hi)
                km = k & m
                if k.sum() < 15:
                    continue
                dl = s[km] * (1 - v[km]) / (1 + v[km])
                dmed = float(np.median(dl)) if km.sum() else None
                smed = float(np.median(s[k]))
                # model: each matched object has its own delta; predicted hit share at 0.5 = share of matched with
                # delta < s/3 (since IoU >= 0.5 <=> delta <= s/3), times the matched share; observed = share IoU >= 0.5
                rows_bin = dict(lo=lo, hi=hi, n=int(k.sum()), s_median=smed, matched_share=float(km.sum() / k.sum()),
                                delta_median=dmed, delta_q25=float(np.quantile(dl, .25)) if km.sum() else None,
                                delta_q75=float(np.quantile(dl, .75)) if km.sum() else None,
                                iou_median=float(np.median(v[km])) if km.sum() else None,
                                hit05=float((v[k] >= 0.5).mean()), hit07=float((v[k] >= 0.7).mean()))
                bins.append(rows_bin)
            # global fit delta = a + b s (least squares on log-binned medians, weighted by n)
            B = [b for b in bins if b["delta_median"] is not None]
            if len(B) >= 3:
                w = np.array([b["n"] for b in B], float)
                A = np.vstack([np.ones(len(B)), [b["s_median"] for b in B]]).T
                coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], np.array([b["delta_median"] for b in B]) * np.sqrt(w), rcond=None)[0]
            else:
                coef = [float("nan"), float("nan")]
            # out-of-sample test of the model delta(s) = a + b s: move every matched object of the OTHER bins to this
            # bin's size, delta_i' = delta_i * f(s_bin) / f(s_i), and predict the share with IoU >= 0.5 (delta' <= s/3)
            # and >= 0.7 (delta' <= 3s/17); also the two extreme models, constant delta (b = 0) and constant IoU (a = 0)
            sm, dm = s[m], delta
            f = lambda x, A, Bc: A + Bc * x
            models = dict(fit=(coef[0], coef[1]), const_delta=(1.0, 0.0), const_iou=(0.0, 1.0))
            for bb in bins:
                inb = (sm >= bb["lo"]) & (sm < bb["hi"])
                if inb.all() or not inb.any():
                    continue
                sb = bb["s_median"]
                for name, (A, Bc) in models.items():
                    if not np.isfinite(A):
                        continue
                    d2 = dm[~inb] * f(sb, A, Bc) / np.maximum(f(sm[~inb], A, Bc), 1e-6)
                    bb[f"pred05_{name}"] = float(bb["matched_share"] * (d2 <= sb / 3).mean())
                    bb[f"pred07_{name}"] = float(bb["matched_share"] * (d2 <= 3 * sb / 17).mean())
            err = {}
            for name in models:
                e = [(bb["n"], abs(bb[f"pred05_{name}"] - bb["hit05"]), abs(bb[f"pred07_{name}"] - bb["hit07"])) for bb in bins if f"pred05_{name}" in bb]
                if e:
                    w = sum(x[0] for x in e)
                    err[name] = dict(mae05=sum(x[0] * x[1] for x in e) / w, mae07=sum(x[0] * x[2] for x in e) / w)
            rows[c] = dict(n=int(len(s)), matched=int(m.sum()), delta_median=float(np.median(delta)),
                           delta_q25=float(np.quantile(delta, .25)), delta_q75=float(np.quantile(delta, .75)),
                           fit_a=float(coef[0]), fit_b=float(coef[1]),
                           corr_s_delta_spearman=float(stats.spearmanr(s[m], delta).correlation),
                           corr_s_iou_spearman=float(stats.spearmanr(s[m], v[m]).correlation), model_error=err, bins=bins)
            print(ds, c, f"delta median {rows[c]['delta_median']:.2f}px  fit {coef[0]:.2f}+{coef[1]:.3f}s  "
                         f"rho(s,delta) {rows[c]['corr_s_delta_spearman']:.2f} rho(s,IoU) {rows[c]['corr_s_iou_spearman']:.2f}", flush=True)
            for b in bins:
                print(f"   s {b['lo']:4d}-{b['hi']:4d} n {b['n']:5d}  delta {b['delta_median']:.2f}  IoU {b['iou_median']:.2f}  hit@.5 {b['hit05']:.2f} "
                      f"pred {b.get('pred05_fit', float('nan')):.2f}/{b.get('pred05_const_delta', float('nan')):.2f}/{b.get('pred05_const_iou', float('nan')):.2f}  "
                      f"hit@.7 {b['hit07']:.2f} pred {b.get('pred07_fit', float('nan')):.2f}/{b.get('pred07_const_delta', float('nan')):.2f}/{b.get('pred07_const_iou', float('nan')):.2f}")
            print("   model error", err)
        out[ds] = rows
    E.save("adv_loc", out)


# ---------------------------------------------------------------- cluster
def cluster():
    out = {}
    for ds in DS:
        per = E.run(ds, "nmm", E.v_nmm)
        rows = {}
        for c in E.cats(ds):
            t = E.in_sample(per, c)["thr"]
            tp = np.array([per[i][(c, t)][0] for i in range(len(per))], float)
            npd = np.array([per[i][(c, t)][1] for i in range(len(per))], float)
            ng = np.array([per[i][(c, t)][2] for i in range(len(per))], float)
            r = {}
            for name, den in (("recall", ng), ("precision", npd)):
                k = den > 0
                R, se_c = ratio_se(tp[k], den[k])
                N = den.sum()
                se_b = math.sqrt(R * (1 - R) / N)
                deff = (se_c / se_b) ** 2 if se_b > 0 else None
                mbar = (den[k] ** 2).sum() / den[k].sum()          # size-weighted mean cluster size
                rho = (deff - 1) / (mbar - 1) if deff and mbar > 1 else None
                r[name] = dict(value=R, n=int(N), clusters=int(k.sum()), se_binomial=se_b, se_cluster=se_c, deff=deff,
                               n_eff=N / deff if deff else None, mbar=mbar, rho=rho,
                               ci95_binomial=[R - 1.96 * se_b, R + 1.96 * se_b], ci95_cluster=[R - 1.96 * se_c, R + 1.96 * se_c])
            rows[c] = dict(thr=t, **r)
            print(ds, c, {n: {q: (round(v, 4) if isinstance(v, float) else v) for q, v in r[n].items() if q in ("value", "n", "deff", "mbar", "rho", "se_binomial", "se_cluster")} for n in r}, flush=True)
        out[ds] = rows
    # human review: precision (kept / raw >= 0.5) and recall (kept / final) per tile
    hr = E.load("human_review")
    pt = hr["per_tile"]
    kept = [t["kept"] for t in pt]
    raw = [t["kept"] + t["deleted"] + t["dismissed"] for t in pt]
    fin = [t["n_final"] for t in pt]
    hrow = {}
    for name, den in (("precision", raw), ("recall", fin)):
        R, se_c = ratio_se(kept, den)
        N = sum(den); se_b = math.sqrt(R * (1 - R) / N)
        deff = (se_c / se_b) ** 2
        mbar = sum(d * d for d in den) / N
        hrow[name] = dict(value=R, n=N, tiles=len(den), se_binomial=se_b, se_cluster=se_c, deff=deff, n_eff=N / deff,
                          mbar=mbar, rho=(deff - 1) / (mbar - 1), wilson=wilson(round(R * N), N),
                          ci95_cluster=[R - 1.96 * se_c, R + 1.96 * se_c],
                          wilson_neff=wilson(R * N / deff, N / deff) if deff > 1 else wilson(round(R * N), N))
        print("human", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in hrow[name].items()})
    out["human"] = hrow
    # benchmark: half-width of a block's accuracy interval at p = 0.5 when each tile contributes m questions
    blocks = dict(A=600, B=800, C=1000, G=600)
    bench = {}
    for rho in (0.0, 0.05, 0.1, 0.2, 0.3):
        for m in (1, 2, 3, 5, 10):
            deff = 1 + (m - 1) * rho
            bench[f"rho={rho},m={m}"] = dict(rho=rho, m=m, deff=deff,
                                            **{b: 1.96 * math.sqrt(0.25 * deff / n) * 100 for b, n in blocks.items()})
    out["benchmark"] = bench
    E.save("adv_cluster", out)


# ---------------------------------------------------------------- exact
def exact():
    hit = E.load("sampling_seed_hit")
    osm = E.load("sampling_osm_vs_random") if os.path.exists(os.path.join(E.RES, "sampling_osm_vs_random.json")) else {}
    n_rand = 400
    out = {}
    for c, r in hit.items():
        n1 = r["n_tiles"]; a = round(r["hit"] * n1); b0 = round(r["base_rate"] * n_rand)
        row = dict(n_tiles=n1, hits=a, hit=r["hit"], hit_ci=cp(a, n1) if n1 else None, random_hits=b0, base_rate=r["base_rate"],
                   base_ci=cp(b0, n_rand), lift=r["lift"])
        if a and b0:
            se = math.sqrt(1 / a - 1 / n1 + 1 / b0 - 1 / n_rand)
            row["lift_ci_katz"] = [math.exp(math.log(r["lift"]) - 1.96 * se), math.exp(math.log(r["lift"]) + 1.96 * se)]
        elif a and not b0:
            # no random hit: lower bound of the lift from the exact upper bound of the base rate
            row["lift_lower_bound"] = r["hit"] / cp(0, n_rand)[1]
        # exact p (Fisher) that the guided hit rate exceeds the random one
        if n1:
            row["fisher_p"] = float(stats.fisher_exact([[a, n1 - a], [b0, n_rand - b0]], alternative="greater")[1])
        out[c] = row
        print(f"{c:20s} hit {a}/{n1} {row['hit_ci']}  random {b0}/400 {row['base_ci']}  lift {r['lift']}  "
              f"{row.get('lift_ci_katz') or row.get('lift_lower_bound')}  p {row.get('fisher_p')}")
    E.save("adv_exact", out)


# ---------------------------------------------------------------- calib + ap
def _pts(ds, c):
    """(score, matched to the key at IoU >= 0.5) for every merged detection >= 0.15, and the number of references."""
    D = E.data(ds)
    pts, ng = [], 0
    for i, iid in enumerate(D["ids"]):
        d = merged(D[src(ds, c)][i], c, 0.15)
        g = [o for o in D["gt"][iid] if o[1] == c]
        M = iou_mat([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
        a = greedy(M, 0.5)
        pts += [(x[1], j >= 0, i) for x, j in zip(d, a)]
        ng += len(g)
    return pts, ng


def _calstats(s, y, nb=10):
    s, y = np.asarray(s, float), np.asarray(y, float)
    o = np.argsort(s)
    chunks = np.array_split(o, nb)
    rel = [dict(score=float(s[k].mean()), freq=float(y[k].mean()), n=int(len(k))) for k in chunks if len(k)]
    ece = sum(r["n"] * abs(r["score"] - r["freq"]) for r in rel) / len(s)
    brier = float(((s - y) ** 2).mean())
    base = float(((y.mean() - y) ** 2).mean())
    # Platt: y ~ sigmoid(a * logit(s) + b)
    ls = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))

    def nll(p):
        z = p[0] * ls + p[1]
        return np.sum(np.logaddexp(0, z) - y * z)
    a, b = optimize.minimize(nll, [1.0, 0.0], method="BFGS").x
    q = 1 / (1 + np.exp(-(a * ls + b)))
    rel2 = [dict(score=float(q[k].mean()), freq=float(y[k].mean())) for k in chunks if len(k)]
    ece2 = sum(len(k) * abs(r["score"] - r["freq"]) for k, r in zip(chunks, rel2)) / len(s)
    s50 = (math.log(1) - b) / a                          # logit(s) where the recalibrated p = 0.5
    return dict(n=int(len(s)), ece=float(ece), brier=brier, brier_climatology=base, brier_skill=1 - brier / base if base else None,
                platt_a=float(a), platt_b=float(b), ece_after_platt=float(ece2),
                score_for_p50=float(1 / (1 + math.exp(-s50))), reliability=rel)


def calib():
    out = {}
    for ds in DS:
        rows = {}
        for c in main_cats(ds):
            pts, ng = _pts(ds, c)
            k = [p for p in pts if p[0] >= 0.35]
            rows[c] = _calstats([p[0] for p in k], [p[1] for p in k])
            print(ds, c, {q: round(v, 3) for q, v in rows[c].items() if isinstance(v, float)}, flush=True)
        out[ds] = rows
    # human review: raw objects >= 0.35 on the reviewed tiles, label = survived the review
    hr = E.load("human_review")
    ids = {t["id"] for t in hr["per_tile"]}
    s, y = [], []
    for tid in sorted(ids):
        raw = json.load(open(os.path.join(E.ROOT, "data", "boxes_sam3", tid + ".json")))
        rv = json.load(open(os.path.join(E.ROOT, "data", "review_boxes_sam3", tid + ".json")))
        keep = {o.get("src_id") for o in rv["objects"] if o.get("src_id") is not None}
        for o in raw["objects"]:
            if o["score"] >= 0.35:
                s.append(o["score"]); y.append(o["obj_id"] in keep)
    out["human"] = _calstats(s, y)
    print("human", {q: round(v, 3) for q, v in out["human"].items() if isinstance(v, float)})
    E.save("adv_calib", out)


def ap():
    out = {}
    for ds in DS:
        per = E.run(ds, "nmm", E.v_nmm)
        rows = {}
        for c in E.cats(ds):
            pts, ng = _pts(ds, c)
            pts.sort(key=lambda p: -p[0])
            y = np.array([p[1] for p in pts], float)
            tp = np.cumsum(y); fp = np.cumsum(1 - y)
            rec = tp / ng; prec = tp / np.maximum(tp + fp, 1)
            # all-point interpolated AP (precision envelope), as in VOC 2010+ / COCO without the 101-point sampling
            mp = np.maximum.accumulate(prec[::-1])[::-1]
            r0 = np.r_[0, rec]
            apv = float(np.sum((r0[1:] - r0[:-1]) * mp))
            # bootstrap over images
            rng = np.random.default_rng(0)
            idx_img = np.array([p[2] for p in pts]); n_img = len(per)
            g_img = np.array([per[i][(c, E.GRID[0])][2] for i in range(n_img)], float)
            boots = []
            for _ in range(300):
                w = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float)
                ww = w[idx_img]
                tpb = np.cumsum(y * ww); fpb = np.cumsum((1 - y) * ww); ngb = (g_img * w).sum()
                rb = tpb / ngb; pb = tpb / np.maximum(tpb + fpb, 1e-9)
                mpb = np.maximum.accumulate(pb[::-1])[::-1]
                boots.append(float(np.sum((np.r_[0, rb][1:] - np.r_[0, rb][:-1]) * mpb)))
            h = E.held_out(per, c)
            rows[c] = dict(n_gt=ng, ap=apv, ap_ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                           max_recall=float(rec[-1]) if len(rec) else 0.0, f1_heldout=h["f1"])
            print(ds, f"{c:20s} AP {apv:.3f} [{rows[c]['ap_ci'][0]:.3f}-{rows[c]['ap_ci'][1]:.3f}]  maxR {rows[c]['max_recall']:.2f}  held-out F1 {h['f1']:.3f}", flush=True)
        out[ds] = rows
    E.save("adv_ap", out)


# ---------------------------------------------------------------- capture
def capture():
    A = json.load(open(os.path.join(E.HERE, "audit", "key_audit.json")))
    K = E.load("key_audit")
    out = {}
    for key in ("xview|vehicle|high", "fair1m|vehicle|high", "fair1m|ship|high"):
        ds, c, _ = key.split("|")
        D = E.data(ds)
        nK = m = 0
        for i, iid in enumerate(D["ids"]):
            d = [x for x in merged(D[src(ds, c)][i], c, 0.35) if x[1] >= 0.5]
            g = [o for o in D["gt"][iid] if o[1] == c]
            M = iou_mat([E.geom(x, D["obb"]) for x in d], [E.gt_geom(o, D["obb"]) for o in g], D["obb"])
            a = greedy(M, 0.1)                      # same object if they overlap at all (loose boxes count)
            nK += len(g); m += sum(j >= 0 for j in a)
        k = K[key]
        U, n_s = k["no_overlap"], k["sampled"]
        res = {}
        for name, real in (("real only", k["real"]), ("real + unsure", k["real"] + k["unsure"])):
            sh = real / n_s
            u = U * sh                               # SAM-only real objects
            nS = m + u
            N = (nK + 1) * (nS + 1) / (m + 1) - 1    # Chapman
            var = (nK + 1) * (nS + 1) * (nK - m) * (nS - m) / ((m + 1) ** 2 * (m + 2))
            # add the sampling uncertainty of the audited share (delta method through u)
            lo_s, hi_s = cp(real, n_s)
            dN_du = (nK + 1) / (m + 1)
            var_s = (dN_du * U) ** 2 * ((hi_s - lo_s) / 3.92) ** 2
            se = math.sqrt(var + var_s)
            res[name] = dict(share_real=sh, share_ci=[lo_s, hi_s], sam_only=u, n_sam=nS, N=N, N_ci=[N - 1.96 * se, N + 1.96 * se],
                             key_completeness=nK / N, sam_recall_true=nS / N, both_missed=N - nK - u,
                             key_recall_vs_key=m / nK)
        out[key] = dict(n_key=nK, both=m, no_overlap=U, **res)
        print(key, json.dumps(out[key], indent=None, default=lambda x: round(x, 3)))
    E.save("adv_capture", out)


# ---------------------------------------------------------------- shift
def _mmd2(X, Y, sigma):
    def k(A, B):
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-np.maximum(d, 0) / (2 * sigma ** 2))
    m, n = len(X), len(Y)
    Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    return (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * Kxy.mean()


def _mmd_test(X, Y, rng, perms=200):
    Z = np.concatenate([X, Y])
    sub = Z[rng.choice(len(Z), min(len(Z), 1000), replace=False)]
    d = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    sigma = math.sqrt(np.median(d[d > 0]) / 2)
    obs = _mmd2(X, Y, sigma)
    null = []
    for _ in range(perms):
        p = rng.permutation(len(Z))
        null.append(_mmd2(Z[p[:len(X)]], Z[p[len(X):]], sigma))
    return float(obs), float((1 + sum(v >= obs for v in null)) / (perms + 1)), float(np.quantile(null, .95)), sigma


def _fd(X, Y):
    mu1, mu2 = X.mean(0), Y.mean(0)
    S1, S2 = np.cov(X, rowvar=False), np.cov(Y, rowvar=False)
    cs = linalg.sqrtm(S1 @ S2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(S1 + S2 - 2 * cs))


def shift():
    import shift as SH
    rng = np.random.default_rng(0)
    T = np.load(SH.EMB)
    srcs = {m["id"]: m["source"] for m in SH.kept()}
    tn, te = T["names"], T["embs"].astype(np.float32)
    de = np.load(os.path.join(SH.LEAK, "dior.npz"), allow_pickle=True)["embs"].astype(np.float32)
    idx = rng.permutation(len(de))
    # PCA (fitted on DIOR) for the Frechet distance: 768 dimensions are too many for 900 samples
    ref = de[idx[:4000]]
    mu = ref.mean(0)
    _, _, Vt = np.linalg.svd(ref - mu, full_matrices=False)
    P = Vt[:64].T
    proj = lambda X: (X - mu) @ P
    n = 900
    out = dict(images={}, sizes={})
    a, b = de[idx[4000:4000 + n]], de[idx[4000 + n:4000 + 2 * n]]
    mm, p, q95, sg = _mmd_test(a, b, rng)
    out["images"]["DIOR vs DIOR (control)"] = dict(mmd2=mm, p=p, null_q95=q95, fd=_fd(proj(a), proj(b)))
    print("control", out["images"]["DIOR vs DIOR (control)"], flush=True)
    probe = E.load("shift_domain")["probe"]
    for s in sorted(set(srcs.values())):
        o = te[[srcs[x] == s for x in tn]]
        o = o[rng.choice(len(o), min(n, len(o)), replace=False)]
        d = de[idx[4000 + 2 * n:]][rng.choice(len(de) - 4000 - 2 * n, len(o), replace=False)]
        mm, p, q95, _ = _mmd_test(d, o, rng)
        acc = probe[f"DIOR vs {s}"]
        out["images"][s] = dict(mmd2=mm, p=p, null_q95=q95, fd=_fd(proj(d), proj(o)), probe_acc=acc,
                                proxy_a_distance=2 * (1 - 2 * (1 - acc)))
        print(s, out["images"][s], flush=True)
    acc = probe["DIOR vs DIOR (control)"]
    out["images"]["DIOR vs DIOR (control)"]["probe_acc"] = acc
    out["images"]["DIOR vs DIOR (control)"]["proxy_a_distance"] = 2 * (1 - 2 * (1 - acc))
    # object sizes: DIOR (all annotated objects) vs our tiles (SAM 3 >= 0.5), log2 longest side
    import pyarrow.parquet as pq
    meta = open(os.path.join(SH.DIOR_FULL, "..", "README.md")).read()
    cname = {int(k): v.strip() for k, v in re.findall(r"'(\d+)': (.+)", meta)}
    dsz = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(SH.DIOR_FULL, "*.parquet"))):
        for r in pq.read_table(f, columns=["objects"]).to_pylist():
            for c, b in zip(r["objects"]["category"], r["objects"]["bbox"]):
                dsz[cname[c]].append(max(b[2], b[3]))
    from sampling_gates import RAW
    osz = collections.defaultdict(list)
    for m_ in SH.kept():
        p_ = os.path.join(RAW, m_["id"] + ".json")
        if os.path.exists(p_):
            for o in json.load(open(p_))["objects"]:
                if o["score"] >= 0.5:
                    osz[o["category"]].append(max(o["hbb"][2], o["hbb"][3]))
    for dc, oc in SH.DIOR2OURS.items():
        x, y = np.log2(np.maximum(dsz.get(dc, []), 1)), np.log2(np.maximum(osz.get(oc, []), 1))
        if len(x) < 20 or len(y) < 20:
            continue
        ks = stats.ks_2samp(x, y)
        out["sizes"][oc] = dict(n_dior=len(x), n_ours=len(y), w1_log2=float(stats.wasserstein_distance(x, y)),
                                median_shift_log2=float(np.median(y) - np.median(x)), ks_d=float(ks.statistic), ks_p=float(ks.pvalue))
        print(f"{oc:20s} W1 {out['sizes'][oc]['w1_log2']:.2f} octaves  shift {out['sizes'][oc]['median_shift_log2']:+.2f}  KS D {ks.statistic:.2f}", flush=True)
    E.save("adv_shift", out)


# ---------------------------------------------------------------- shrink
def shrink():
    out = {}
    rows = []
    for ds in DS:
        per = E.run(ds, "nmm", E.v_nmm)
        for c in E.cats(ds, min_gt=1):
            if c not in E.cats(ds):
                continue
            h = E.held_out(per, c)
            rows.append((ds, c, h["tp"], h["n_gt"]))
    k = np.array([r[2] for r in rows]); n = np.array([r[3] for r in rows])

    def nll(p):
        a, b = np.exp(p)
        return -stats.betabinom.logpmf(k, n, a, b).sum()
    la, lb = optimize.minimize(nll, [0.0, 0.0], method="Nelder-Mead").x
    a, b = math.exp(la), math.exp(lb)
    out["prior"] = dict(alpha=a, beta=b, mean=a / (a + b), prior_n=a + b)
    out["categories"] = []
    for (ds, c, kk, nn) in rows:
        post = stats.beta(kk + a, nn - kk + b)
        out["categories"].append(dict(ds=ds, cat=c, tp=int(kk), n=int(nn), raw=kk / nn, raw_ci=cp(kk, nn),
                                      shrunk=float(post.mean()), cred=[float(post.ppf(.025)), float(post.ppf(.975))],
                                      weight_on_data=nn / (nn + a + b)))
    for r in sorted(out["categories"], key=lambda r: r["n"]):
        print(f"{r['ds']:7s} {r['cat']:20s} {r['tp']:5d}/{r['n']:5d} raw {r['raw']:.2f} -> {r['shrunk']:.2f}  w {r['weight_on_data']:.2f}")
    print("prior", out["prior"])
    E.save("adv_shrink", out)


if __name__ == "__main__":
    for t in sys.argv[1:] or ["exact", "cluster", "loc", "calib", "ap", "capture", "shrink", "shift"]:
        print("=====", t, flush=True)
        globals()[t]()
