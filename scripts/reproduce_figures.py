#!/usr/bin/env python3
"""
Regenerate every figure and table in the paper from the committed result JSONs.

No GPU, no dataset, no model weights, no AMOT installation. Runs in seconds.
This is the reproduction path a reviewer can actually execute; the full
experimental pipeline is documented in REPRODUCE.md and takes several hours
on a GPU.

    python scripts/reproduce_figures.py

Writes PNGs to figures/ and a machine-readable summary to results/summary.csv.
"""

import csv
import json
import os
import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is required:  pip install -r requirements.txt")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(FIGURES, exist_ok=True)

# Measured in notebooks/03_amot_gflops.ipynb, DCN-corrected at 1088x608.
# thop cannot see deformable convolution -- it reports 146.01 -- so the value
# below comes from a forward hook over all 16 DCN layers.
DENSE_GFLOPS = 181.83

# Fallbacks only. The real values are read from results/dense_baseline.json,
# which is written by notebooks/02_amot_dense_baseline.ipynb.
DENSE_MOTA_FALLBACK, DENSE_IDF1_FALLBACK = 44.1, 61.5


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        print(f"  [missing] {name}")
        return {}
    with open(path) as f:
        return json.load(f)


def load_dense_baseline():
    """Dense AMOT reference, from the measurement rather than a constant.

    Returns (MOTA, IDF1). Falls back to the published values with a warning if
    dense_baseline.json is absent, so the script still runs on a fresh clone.
    """
    d = load("dense_baseline.json")
    if not d or "dense" not in d:
        print(f"  [!] dense_baseline.json missing -- using fallback "
              f"{DENSE_MOTA_FALLBACK} / {DENSE_IDF1_FALLBACK}. "
              f"Run notebook 02 to generate it.")
        return DENSE_MOTA_FALLBACK, DENSE_IDF1_FALLBACK

    b = d["dense"]
    mota, idf1 = b["MOTA"], b["IDF1"]
    det = b.get("detect_frac", 1.0)
    print(f"  dense    MOTA {mota:.1f}  IDF1 {idf1:.1f}  "
          f"detect {100*det:.1f}%  (measured)")
    if abs(det - 1.0) > 1e-6:
        print(f"  [!] dense_baseline.json reports {100*det:.1f}% detector calls, "
              f"not 100% -- that file is not a dense run.")
    return mota, idf1


def curve(items):
    """-> (detect_frac, MOTA, IDF1) arrays sorted by budget."""
    pts = sorted((v["detect_frac"], v["MOTA"], v["IDF1"]) for v in items)
    if not pts:
        return None
    return (np.array([p[0] for p in pts]),
            np.array([p[1] for p in pts]),
            np.array([p[2] for p in pts]))


def main():
    print("Loading results...")
    global DENSE_MOTA, DENSE_IDF1
    DENSE_MOTA, DENSE_IDF1 = load_dense_baseline()

    ids_r = load("ids_frontier.json")
    emo = load("emo_frontier.json")            # last-detected reference
    emof = load("emo_faithful_frontier.json")  # EMO's own consecutive reference
    aggr = load("agg_frontier.json")

    if not ids_r or not emo:
        sys.exit("\nids_frontier.json and emo_frontier.json are required.\n"
                 "Run scripts/populate_from_drive.py in Colab to fetch them.")

    ids_full = [v for v in ids_r.values() if v.get("cfg") == "ids_full"]
    ic = curve(ids_full)
    ec = curve(emo.values())
    mc = curve([v for v in aggr.values() if v.get("agg") == "min"]) if aggr else None
    # faithful EMO at its own documented cap (k=4)
    # k is derived from the run NAME (emoF_k4_*) rather than a JSON field,
    # which may be stored as a string and silently match nothing.
    fc = curve([v for k, v in emof.items() if "_k4_" in k]) if emof else None
    fc3 = curve([v for k, v in emof.items() if "_k3_" in k]) if emof else None

    print(f"  IDS      {len(ids_full)} operating points")
    print(f"  EMO      {len(emo)} operating points")
    if mc:
        print(f"  NCC-min  {len(mc[0])} operating points (ablation)")
    if fc:
        print(f"  EMO-F    {len(fc[0])} operating points (faithful, k=4)")
    if fc3:
        print(f"  EMO-F    {len(fc3[0])} operating points (faithful, k=3)")
    if emof and not fc:
        print("  !! emo_faithful_frontier.json loaded but no emoF_k4_* entries "
              "-- check the run names")

    ix, im, ii = ic
    ex, em, ei = ec

    # ---------------- Figure 1: frontier + savings ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    ax[0].axhline(DENSE_IDF1, color="k", ls=":", lw=1,
                  label=f"dense AMOT ({DENSE_IDF1})")
    ax[0].plot(100 * ex, ei, "s--", color="tab:blue", ms=6,
               label="EMO (last-detected ref)")
    if fc:
        ax[0].plot(100 * fc[0], fc[2], "D--", color="tab:cyan", ms=5,
                   label="EMO faithful (consecutive ref, k=4)")
    if mc:
        ax[0].plot(100 * mc[0], mc[2], "^-", color="tab:green", ms=5,
                   alpha=0.7, label="NCC-min (ablation)")
    ax[0].plot(100 * ix, ii, "o-", color="tab:red", ms=6, lw=2,
               label="IDS (ours)")
    ax[0].axvspan(55, 80, color="green", alpha=0.07)
    ax[0].set_xlabel("detector calls (% of frames)")
    ax[0].set_ylabel("IDF1")
    ax[0].set_title("IDF1 vs detector budget\nVisDrone2019-MOT test-dev / AMOT",
                    fontsize=10)
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower right")

    order = np.argsort(ei)
    ei_s, ex_s, em_s = ei[order], ex[order], em[order]
    targets, saves, dmota, ids_budget = [], [], [], []
    for bx, bm, bi in zip(ix, im, ii):
        if bi < ei_s.min() or bi > ei_s.max():
            continue
        e_b = float(np.interp(bi, ei_s, ex_s))
        e_m = float(np.interp(bi, ei_s, em_s))
        targets.append(bi)
        ids_budget.append(bx)          # measured, not interpolated
        saves.append(100 * (e_b - bx) / e_b)
        dmota.append(bm - e_m)

    bars = ax[1].bar([f"{t:.1f}" for t in targets], saves,
                     color="tab:red", alpha=0.8)
    for b, dm in zip(bars, dmota):
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                   f"{dm:+.1f}\nMOTA", ha="center", fontsize=7)
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_xlabel("matched IDF1")
    ax[1].set_ylabel("detector calls saved vs EMO (%)")
    ax[1].set_title("Compute saved at equal IDF1\n(MOTA cost annotated)",
                    fontsize=10)
    ax[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out1 = os.path.join(FIGURES, "fig1_headline.png")
    plt.savefig(out1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nwrote {os.path.relpath(out1, ROOT)}")

    # ---------------- Figure 2: four-panel detail ----------------
    series = {"EMO (last-detected ref)": (ec, "tab:blue", "s--"),
              "IDS (ours)": (ic, "tab:red", "o-")}
    if fc:
        series["EMO faithful (k=4)"] = (fc, "tab:cyan", "D--")
    if mc:
        series["NCC-min (ablation)"] = (mc, "tab:green", "^-")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [(False, False, "MOTA vs detector calls"),
              (True, False, "IDF1 vs detector calls"),
              (False, True, "MOTA vs GFLOPs"),
              (True, True, "IDF1 vs GFLOPs")]
    for axis, (use_idf1, use_gflops, title) in zip(axes.flat, panels):
        dense_v = DENSE_IDF1 if use_idf1 else DENSE_MOTA
        axis.axhline(dense_v, color="k", ls=":", lw=1.2,
                     label=f"dense ({dense_v})")
        for name, ((x, mo, idf), col, style) in series.items():
            xx = x * DENSE_GFLOPS if use_gflops else 100 * x
            axis.plot(xx, idf if use_idf1 else mo, style, color=col,
                      ms=5, lw=1.4, label=name)
        axis.set_xlabel("detector GFLOPs / frame" if use_gflops
                        else "detector calls (% of frames)")
        axis.set_ylabel("IDF1" if use_idf1 else "MOTA")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="lower right")
    fig.suptitle("Accuracy vs compute -- AMOT / VisDrone2019 test-dev",
                 fontsize=12)
    plt.tight_layout()
    out2 = os.path.join(FIGURES, "fig2_frontiers.png")
    plt.savefig(out2, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"wrote {os.path.relpath(out2, ROOT)}")

    # ---------------- Table 1: all operating points ----------------
    print("\n" + "=" * 74)
    print("TABLE 1  All operating points")
    print("=" * 74)
    print(f"{'method':16} {'point':22} {'detect%':>9} {'GFLOPs':>9} "
          f"{'MOTA':>7} {'IDF1':>7}")
    print("-" * 74)
    rows = []
    for label, src, keyfilter in [
            ("IDS", ids_r, lambda v: v.get("cfg") == "ids_full"),
            ("IDS-ablation", ids_r, lambda v: v.get("cfg") != "ids_full"),
            ("EMO", emo, lambda v: True),
            ("EMO-faithful", emof, lambda v: True),
            ("NCC-min", aggr, lambda v: v.get("agg") == "min")]:
        for k, v in sorted(src.items(),
                           key=lambda kv: -kv[1].get("detect_frac", 0)):
            if not keyfilter(v):
                continue
            g = v["detect_frac"] * DENSE_GFLOPS
            print(f"{label:16} {k:22} {100*v['detect_frac']:8.1f}% {g:9.1f} "
                  f"{v['MOTA']:7.1f} {v['IDF1']:7.1f}")
            rows.append({"method": label, "point": k,
                         "detect_pct": round(100 * v["detect_frac"], 2),
                         "gflops_per_frame": round(g, 2),
                         "MOTA": v["MOTA"], "IDF1": v["IDF1"]})
    print(f"{'dense':16} {'-':22} {100.0:8.1f}% {DENSE_GFLOPS:9.1f} "
          f"{DENSE_MOTA:7.1f} {DENSE_IDF1:7.1f}")
    rows.append({"method": "dense", "point": "-", "detect_pct": 100.0,
                 "gflops_per_frame": DENSE_GFLOPS,
                 "MOTA": DENSE_MOTA, "IDF1": DENSE_IDF1})

    # ---------------- Table 2: matched-IDF1 savings ----------------
    print("\n" + "=" * 74)
    print("TABLE 2  Detector budget at matched IDF1 (IDS vs EMO)")
    print("=" * 74)
    print(f"{'IDF1':>6} {'IDS%':>8} {'EMO%':>8} {'IDS saves':>11} {'dMOTA':>8}")
    print("-" * 74)
    for t, bx, sv, d in sorted(zip(targets, ids_budget, saves, dmota)):
        e_b = float(np.interp(t, ei_s, ex_s))
        print(f"{t:6.1f} {100*bx:7.1f}% {100*e_b:7.1f}% {sv:10.1f}% {d:+8.1f}")
    print("\nA saving is only meaningful alongside its MOTA cost -- never")
    print("quote the percentage on its own.")

    # ---------------- Table 2b: vs faithful EMO ----------------
    if fc:
        fx, fm, fi = fc
        o2 = np.argsort(fi)
        fi_s, fx_s, fm_s = fi[o2], fx[o2], fm[o2]
        print("\n" + "=" * 74)
        print("TABLE 2b  Detector budget at matched IDF1 (IDS vs FAITHFUL EMO, k=4)")
        print("=" * 74)
        print(f"{'IDF1':>6} {'IDS%':>8} {'EMO-F%':>8} {'IDS saves':>11} {'dMOTA':>8}")
        print("-" * 74)
        rows2b = []
        for bx, bm, bi in zip(ix, im, ii):
            if bi < fi_s.min() or bi > fi_s.max():
                continue
            f_b = float(np.interp(bi, fi_s, fx_s))
            f_m = float(np.interp(bi, fi_s, fm_s))
            rows2b.append((bi, bx, f_b, 100 * (f_b - bx) / f_b, bm - f_m))
        for t, bx, f_b, sv, d in sorted(rows2b):
            print(f"{t:6.1f} {100*bx:7.1f}% {100*f_b:7.1f}% {sv:10.1f}% {d:+8.1f}")
        if not rows2b:
            print("  (no overlapping IDF1 range)")
        print("\nFaithful EMO uses EMO's own consecutive-frame reference.")
        print("It is the weaker baseline; Table 2 against the last-detected")
        print("variant is the harder comparison. Report both.")

    # ---------------- Table 3: ablation ----------------
    abl = {k: v for k, v in ids_r.items() if str(v.get("risk_thr")) == "1.1"}
    if len(abl) > 1:
        print("\n" + "=" * 74)
        print("TABLE 3  Risk-term ablation (risk_thr = 1.10)")
        print("=" * 74)
        terms = {"ids_full": "drift + crowd + stale + uncert",
                 "abl_no_crowd": "drift + stale + uncert",
                 "abl_drift_only": "drift only"}
        print(f"{'config':18} {'terms':32} {'detect%':>9} {'MOTA':>7} {'IDF1':>7}")
        print("-" * 74)
        for k, v in sorted(abl.items(), key=lambda kv: -kv[1]["detect_frac"]):
            cfg = v.get("cfg", k)
            print(f"{cfg:18} {terms.get(cfg, ''):32} "
                  f"{100*v['detect_frac']:8.1f}% {v['MOTA']:7.1f} {v['IDF1']:7.1f}")
        print("\nNote: these configurations do not sit at identical budgets,")
        print("so part of the difference is a budget difference.")

    # ---------------- summary.csv ----------------
    csv_path = os.path.join(RESULTS, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {os.path.relpath(csv_path, ROOT)}  ({len(rows)} rows)")
    print("\nDone.")


if __name__ == "__main__":
    main()
