"""Are the block sizes of the benchmark big enough to measure what they are meant to measure?

  ci        95 % interval half-width of an accuracy measured on n expressions (normal approximation, checked by
            simulation), for every block and for a category inside a block (<= 15 % of it)
  paired    smallest simple-vs-complex accuracy gap detectable on the same objects (McNemar test, 5 % level, 80 % power)
  unpaired  smallest accuracy gap detectable between two blocks (two-proportion test), e.g. block A vs block B
  kappa     95 % interval of Cohen's kappa from the 10 % double check
Output: analysis/results/design_power.json
"""
import math
import numpy as np
from scipy import stats

import engine as E

BLOCKS = dict(A=dict(objects=300, expressions=600), B=dict(objects=400, expressions=800), C=dict(objects=500, expressions=1000),
              G=dict(objects=None, expressions=600))
ZA, ZB = stats.norm.ppf(0.975), stats.norm.ppf(0.8)


def half_width(p, n):
    return ZA * math.sqrt(p * (1 - p) / n)


def sim_half_width(p, n, reps=20000, seed=0):
    x = np.random.default_rng(seed).binomial(n, p, reps) / n
    return float((np.quantile(x, 0.975) - np.quantile(x, 0.025)) / 2)


def mcnemar_mde(n, psi):
    """Smallest gap d (share of pairs) detectable with discordant share psi (Connor 1987 approximation)."""
    lo, hi = 1e-4, psi
    for _ in range(60):
        d = (lo + hi) / 2
        need = (ZA * math.sqrt(psi) + ZB * math.sqrt(psi - d * d)) ** 2 / (d * d)
        lo, hi = (d, hi) if need > n else (lo, d)
    return hi


def two_prop_mde(n1, n2, p=0.5):
    return (ZA + ZB) * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


def kappa_ci(n, po, pe):
    k = (po - pe) / (1 - pe)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return k, k - ZA * se, k + ZA * se


def main():
    out = dict(ci={}, paired={}, unpaired={}, kappa={})
    for b, v in BLOCKS.items():
        n = v["expressions"]
        out["ci"][b] = {str(p): dict(formula=half_width(p, n), simulated=sim_half_width(p, n)) for p in (0.3, 0.5, 0.7)}
        out["ci"][b + " one category (15 %)"] = {str(p): dict(formula=half_width(p, int(0.15 * n))) for p in (0.3, 0.5, 0.7)}
        if v["objects"]:
            out["paired"][b] = {str(psi): mcnemar_mde(v["objects"], psi) for psi in (0.1, 0.2, 0.3, 0.4)}
    out["unpaired"]["A vs B (expressions)"] = two_prop_mde(600, 800)
    out["unpaired"]["B vs C"] = two_prop_mde(800, 1000)
    out["unpaired"]["multi vs zero inside G"] = two_prop_mde(300, 300)
    out["unpaired"]["seen vs novel inside C (half each)"] = two_prop_mde(500, 500)
    for po in (0.9, 0.95):
        k, lo, hi = kappa_ci(300, po, 0.5)
        out["kappa"][str(po)] = dict(n=300, agreement=po, chance=0.5, kappa=k, lo=lo, hi=hi)
    E.save("design_power", out)
    for b in BLOCKS:
        print(b, {p: round(100 * x["formula"], 1) for p, x in out["ci"][b].items()}, "one cat:",
              {p: round(100 * x["formula"], 1) for p, x in out["ci"][b + " one category (15 %)"].items()},
              "paired MDE:", {k: round(100 * v, 1) for k, v in out["paired"].get(b, {}).items()})
    print({k: round(100 * v, 1) for k, v in out["unpaired"].items()})
    print(out["kappa"])


if __name__ == "__main__":
    main()
