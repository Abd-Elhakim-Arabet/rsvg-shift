"""Figures of the journey report, drawn from analysis/results/*.json only. Output: analysis/figures/*.pdf (and .jpg crops)."""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import engine as E

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "legend.frameon": False, "figure.dpi": 150})
BLUE, ORANGE, GREY, GREEN, RED = "#2f4cff", "#e8871e", "#9aa0aa", "#2a9d5c", "#d64545"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(E.FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def lift():
    s = E.load("sampling_seed_hit")
    items = sorted(s.items(), key=lambda kv: kv[1]["hit"])
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    y = range(len(items))
    ax.barh([i + 0.2 for i in y], [100 * v["hit"] for _, v in items], 0.4, color=BLUE, label="tiles picked for this category")
    ax.barh([i - 0.2 for i in y], [100 * v["base_rate"] for _, v in items], 0.4, color=GREY, label="tiles drawn at random")
    ax.set_yticks(list(y)); ax.set_yticklabels([c for c, _ in items])
    ax.set_xlabel("share of tiles where SAM 3 finds the category (%)")
    ax.legend(loc="lower right")
    save(fig, "fig_lift")


def audit():
    a = E.load("sampling_audit")
    rs = ["water", "few edges", "flat", "cloud/bright", "blurry", "greyscale"]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    for i, r in enumerate(rs):
        v = a[r]
        left = 0
        for k, col in (("useful", RED), ("empty", GREY), ("junk", "#444444")):
            n = v.get(k, 0)
            ax.barh(i, n, left=left, color=col, label=k if i == 0 else None)
            left += n
    ax.set_yticks(range(len(rs))); ax.set_yticklabels(rs); ax.invert_yaxis()
    ax.set_xlabel("rejected tiles (a tile can fail several checks)")
    ax.legend(["visibly useful (wrongly rejected)", "empty (rightly rejected)", "junk (rightly rejected)"], loc="lower right")
    save(fig, "fig_gate_audit")


def luck():
    L = E.load("box_luck")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True)
    for ax, ds in zip(axes, ("xview", "fair1m")):
        rows = [(c, v) for c, v in L[ds].items() if c != "_micro"]
        rows.sort(key=lambda kv: kv[1]["in_sample"])
        for i, (c, v) in enumerate(rows):
            ax.plot([v["boot_lo"], v["boot_hi"]], [i, i], color=GREY, lw=3, solid_capstyle="butt")
            ax.plot([v["held_min"], v["held_max"]], [i, i], color=BLUE, lw=1.2)
            ax.plot(v["in_sample"], i, "o", color=ORANGE, ms=3.5)
            ax.plot(v["held_mean"], i, "|", color=BLUE, ms=8, mew=1.5)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{c} ({v['n_gt']})" for c, v in rows], fontsize=7.5)
        ax.set_title("xView" if ds == "xview" else "FAIR1M"); ax.set_xlim(0, 1); ax.set_xlabel("F1")
    axes[0].plot([], [], color=GREY, lw=3, label="bootstrap 95 % interval"); axes[0].plot([], [], color=BLUE, label="50 different splits: range, mean")
    axes[0].plot([], [], "o", color=ORANGE, ms=3.5, label="in-sample (optimistic)")
    fig.legend(loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(E.FIG, "fig_luck.pdf")); plt.close(fig); print("wrote fig_luck")


def iou():
    I = E.load("box_iou")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for ds, c, col in (("xview", "vehicle", BLUE), ("fair1m", "vehicle", GREEN), ("fair1m", "airplane", ORANGE), ("fair1m", "ship", RED),
                       ("fair1m", "tennis court", GREY)):
        f = I[ds][c]["f1"]
        ax.plot([0.3, 0.5, 0.7], [f["0.3"], f["0.5"], f["0.7"]], "o-", color=col, ms=3, label=f"{c} ({'xView' if ds == 'xview' else 'FAIR1M'})")
    ax.set_xticks([0.3, 0.5, 0.7]); ax.set_xlabel("IoU needed to count as found"); ax.set_ylabel("held-out F1"); ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    save(fig, "fig_iou")


def size():
    S = E.load("box_size")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, (ds, c) in zip(axes, (("fair1m", "vehicle"), ("fair1m", "ship"))):
        z, w = S[ds][c]["zoom"], S[ds][c]["whole"]
        lab = [f"{b['lo']}-{b['hi'] if b['hi'] < 10**5 else ''}" for b in z]
        xs = range(len(z))
        ax.bar([x - 0.2 for x in xs], [100 * (b["recall"] or 0) for b in z], 0.4, color=BLUE, label="zoom")
        ax.bar([x + 0.2 for x in xs], [100 * (b["recall"] or 0) for b in w], 0.4, color=GREY, label="no zoom")
        for x, b in zip(xs, z):
            ax.text(x, 2, str(b["n"]), ha="center", fontsize=6, color="white" if b["recall"] else "black", rotation=90)
        ax.set_xticks(list(xs)); ax.set_xticklabels(lab, fontsize=7); ax.set_xlabel("object length (pixels)"); ax.set_title(f"FAIR1M {c}")
    axes[0].set_ylabel("recall (%)"); axes[0].legend()
    save(fig, "fig_size")


def calib():
    K = E.load("box_calib")
    H = E.load("human_review")
    A = E.load("key_audit")
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for ds, c, col in (("xview", "vehicle", BLUE), ("fair1m", "vehicle", GREEN), ("fair1m", "ship", RED)):
        b = [x for x in K[ds][c]["bands"] if x["n"]]
        ax.plot([(x["lo"] + x["hi"]) / 2 for x in b], [x["precision"] for x in b], "o-", color=col, ms=3, label=f"answer key: {c} ({'xView' if ds == 'xview' else 'FAIR1M'})")
    hb = H["score_bands"]
    mids = {"0.35-0.5": 0.425, "0.5-0.65": 0.575, "0.65-0.8": 0.725, "0.8-1": 0.9}
    ax.plot([mids[k] for k in hb], [hb[k]["kept_share"] for k in hb], "s-", color="black", ms=3.5, label="kept by the human reviewer (IGN)")
    for x, (key, col) in zip((0.39, 0.415, 0.44), (("xview|vehicle|band", BLUE), ("fair1m|vehicle|band", GREEN), ("fair1m|ship|band", RED))):
        a = A[key]
        ax.plot([x, x], [a["corrected_lo"], a["corrected_hi"]], color=col, lw=4, alpha=0.45, solid_capstyle="butt")
    ax.plot([], [], color=GREY, lw=4, alpha=0.5, label="answer key corrected by the audit (0.35-0.5)")
    ax.axvspan(0.35, 0.5, color="#f3e7d0", zorder=-1)
    ax.set_xlabel("SAM 3 score"); ax.set_ylabel("share that is a real object"); ax.set_ylim(0, 1.02); ax.set_xlim(0.15, 1)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.set_size_inches(6.4, 2.9)
    save(fig, "fig_calib")


def errors():
    R = E.load("box_errors")
    rows = [("xview", "vehicle"), ("xview", "ship"), ("xview", "storage tank"), ("fair1m", "vehicle"), ("fair1m", "ship"), ("fair1m", "airplane"),
            ("fair1m", "tennis court")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    cols = dict(duplicate="#8c6bb1", loose_box=ORANGE, wrong_label=GREEN, background=GREY, below_threshold=BLUE, other_label=GREEN, missed=GREY)
    for ax, kind in zip(axes, ("fp", "fn")):
        for i, (ds, c) in enumerate(rows):
            v = R[ds][c][kind]
            tot = sum(v.values()) or 1
            left = 0
            for k, n in v.items():
                ax.barh(i, 100 * n / tot, left=left, color=cols[k], label=k.replace("_", " ") if i == 0 else None)
                left += 100 * n / tot
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{c} ({'xV' if ds == 'xview' else 'F1M'})" for ds, c in rows], fontsize=7.5)
        ax.invert_yaxis(); ax.set_xlabel("% of " + ("false detections" if kind == "fp" else "missed objects"))
        ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    save(fig, "fig_errors")


def human():
    H = E.load("human_review")
    cats = [c for c, v in H["categories"].items() if v["final"] + v["raw"] >= 8]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    parts = [("kept", "kept from SAM 3 (score $\\geq$ 0.5)", BLUE), ("suggestions", "accepted dashed suggestion (0.35-0.5)", "#8fa0ff"),
             ("added", "drawn by hand", ORANGE)]
    for i, c in enumerate(cats):
        v = H["categories"][c]
        left = 0
        for k, lab, col in parts:
            ax.barh(i, v[k], left=left, color=col, label=lab if i == 0 else None); left += v[k]
        gone = v["deleted"] + v["dismissed"] + v["relabelled_from"]
        ax.barh(i, -gone, color=RED, label="SAM 3 object removed or relabelled" if i == 0 else None)
    ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats); ax.invert_yaxis(); ax.set_xscale("symlog", linthresh=10)
    ax.axvline(0, color="black", lw=0.6); ax.set_xlabel("objects (symmetric log scale; left of 0 = removed)")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "fig_human")


def objsize():
    O = E.load("shift_objects")
    rows = sorted([(c, v) for c, v in O["categories"].items() if v.get("ours") and v.get("dior")], key=lambda kv: kv[1]["dior"]["median"])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for i, (c, v) in enumerate(rows):
        d, o = v["dior"], v["ours"]
        ax.plot([d["q25"], d["q75"]], [i + 0.15, i + 0.15], color=GREY, lw=3); ax.plot(d["median"], i + 0.15, "o", color="black", ms=3)
        ax.plot([o["q25"], o["q75"]], [i - 0.15, i - 0.15], color=BLUE, lw=3); ax.plot(o["median"], i - 0.15, "o", color=BLUE, ms=3)
    ax.set_xscale("log"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([c for c, _ in rows])
    ax.set_xlabel("object length in pixels (median and middle half)")
    ax.plot([], [], color=GREY, lw=3, label="DIOR (all annotated objects)"); ax.plot([], [], color=BLUE, lw=3, label="our tiles (SAM 3, score $\\geq$ 0.5)")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig_objsize")


def sizerule():
    R = E.load("box_sizerule")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for ds, col in (("xview", BLUE), ("fair1m", GREEN)):
        fr = [k for k in R[ds] if k != "chosen per category"]
        xs = [float(k) for k in fr]
        ax.plot([min(x, 1.25) for x in xs], [R[ds][k]["micro"]["f1"] for k in fr], "o-", color=col, ms=3, label=f"{'xView' if ds == 'xview' else 'FAIR1M'}: all categories")
        ax.plot([min(x, 1.25) for x in xs], [R[ds][k]["micro_no_vehicle"]["f1"] for k in fr], "o--", color=col, ms=3, label=f"{'xView' if ds == 'xview' else 'FAIR1M'}: without vehicles")
        ax.axhline(R[ds]["chosen per category"]["micro"]["f1"], color=col, lw=0.6, ls=":")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25]); ax.set_xticklabels(["0\n(no zoom)", ".25", ".5", ".75", "1", "all\n(zoom)"])
    ax.set_xlabel("crop detections kept if shorter than this share of the crop side"); ax.set_ylabel("held-out micro F1")
    ax.legend(fontsize=6.5)
    save(fig, "fig_sizerule")


def crops():
    """Example rows cut from the contact sheets (for the report)."""
    def row(sheet, idx, out, px=160, cols=8, lab=16):
        S = Image.open(os.path.join(E.FIG, sheet))
        tiles = []
        for k in idx:
            x, y = (k % cols) * px, (k // cols) * (px + lab)
            tiles.append(S.crop((x, y, x + px, y + px + lab)))
        R = Image.new("RGB", (px * len(tiles), px + lab), "white")
        for i, t in enumerate(tiles):
            R.paste(t, (i * px, 0))
        R.save(os.path.join(E.FIG, out), quality=88)
    row("rejected_0.jpg", [2, 11, 29, 46, 10, 40, 3, 37], "ex_rejected.jpg")
    row("rejected_3.jpg", [17, 19, 21, 22, 24, 28, 31, 33], "ex_rejected_water.jpg")
    row("gate2_fail_0.jpg", [40, 42, 17, 14, 10, 13, 29, 31], "ex_gate2.jpg")
    for name in ("keyaudit_xview_vehicle_high", "keyaudit_fair1m_ship_high"):
        S = Image.open(os.path.join(E.FIG, name + ".jpg"))
        S.crop((0, 0, S.width, 2 * 164)).save(os.path.join(E.FIG, "ex_" + name + ".jpg"), quality=88)
    print("wrote example crops")



def adv_loc():
    """Localisation error delta against object size, with the fitted line, and the IoU it implies."""
    import numpy as np
    L = E.load("adv_loc")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    show = [("fair1m", "vehicle", BLUE, "FAIR1M vehicle"), ("xview", "vehicle", ORANGE, "xView vehicle"),
            ("fair1m", "ship", GREEN, "FAIR1M ship"), ("fair1m", "airplane", RED, "FAIR1M airplane")]
    for ds, c, col, lab in show:
        r = L[ds][c]
        b = [x for x in r["bins"] if x["delta_median"] is not None]
        sx = [x["s_median"] for x in b]
        axes[0].plot(sx, [x["delta_median"] for x in b], "o", color=col, ms=4, label=lab)
        xs = np.linspace(min(sx) * 0.9, max(sx) * 1.1, 50)
        axes[0].plot(xs, r["fit_a"] + r["fit_b"] * xs, "-", color=col, lw=1)
        axes[1].plot(sx, [x["hit05"] for x in b], "o", color=col, ms=4)
        axes[1].plot(sx, [x.get("pred05_fit") for x in b], "-", color=col, lw=1)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("object size $s=\\sqrt{\\mathrm{area}}$ (px)"); axes[0].set_ylabel("equivalent shift $\\delta$ (px)")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log"); axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("object size $s$ (px)"); axes[1].set_ylabel("share of objects found at IoU $\\geq0.5$")
    axes[1].set_title("dots measured, lines predicted", fontsize=8)
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    for ax in axes:
        for a in (ax.xaxis, ax.yaxis) if ax is axes[0] else (ax.xaxis,):
            a.set_major_formatter(ScalarFormatter()); a.set_minor_formatter(NullFormatter())
    axes[0].set_yticks([2, 4, 8, 16]); axes[0].set_xticks([10, 20, 50, 100]); axes[1].set_xticks([10, 20, 50, 100])
    save(fig, "fig_adv_loc")


def adv_calib():
    """Reliability: score against the share confirmed, on the keys and in the human review, with the Platt curves."""
    import numpy as np
    C_ = E.load("adv_calib")
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot([0, 1], [0, 1], ":", color=GREY, lw=1)
    xs = np.linspace(0.35, 0.99, 80)
    lg = np.log(xs / (1 - xs))
    for key, col, lab in ((("xview", "vehicle"), ORANGE, "xView vehicle (key)"), (("fair1m", "vehicle"), BLUE, "FAIR1M vehicle (key)"),
                          (("human",), GREEN, "our tiles (human review)")):
        r = C_[key[0]] if key[0] == "human" else C_[key[0]][key[1]]
        ax.plot([x["score"] for x in r["reliability"]], [x["freq"] for x in r["reliability"]], "o", color=col, ms=4, label=lab)
        ax.plot(xs, 1 / (1 + np.exp(-(r["platt_a"] * lg + r["platt_b"]))), "-", color=col, lw=1)
    ax.set_xlim(0.33, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("SAM 3 score"); ax.set_ylabel("share confirmed")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig_adv_calib")

if __name__ == "__main__":
    for f in sys.argv[1:] or ["lift", "audit", "luck", "iou", "size", "calib", "errors", "human", "objsize", "sizerule", "crops", "adv_loc", "adv_calib"]:
        globals()[f]()
