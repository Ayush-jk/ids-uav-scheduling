#!/usr/bin/env python3
"""
Copy result artifacts from Google Drive into this repository.

Run this ONCE in Colab after uploading and unzipping the repo. It fetches the
files that are produced by running the notebooks and are too specific to your
Drive to ship in the zip:

  * result JSONs      -> results/
  * per-sequence stats -> results/per_sequence_stats/   (tiny; detect counts)
  * figures            -> figures/
  * patched AMOT files -> patches/

It deliberately does NOT copy: the dataset, model weights, DCNv2 build
artifacts, or the 380+ MB of raw per-sequence .txt predictions.

    python scripts/populate_from_drive.py

Then run scripts/make_patches.sh to turn the copied AMOT files into diffs,
and scripts/reproduce_figures.py to regenerate everything.
"""

import glob
import json
import os
import shutil
import sys

AMOT = "/content/drive/MyDrive/AMOT"
DIAG = f"{AMOT}/gated_diag"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
PATCHES = os.path.join(ROOT, "patches")

# JSONs that belong in the repo, and what each one is
WANTED_JSON = {
    "ids_frontier.json": "IDS operating points + term ablations",
    "dense_baseline.json": "dense AMOT reference (MOTA/IDF1 at 100% detector calls)",
    "emo_frontier.json": "EMO baseline, last-detected reference frame",
    "emo_faithful_frontier.json": "EMO with its own consecutive-frame reference",
    "agg_frontier.json": "NCC aggregation study (mean / min / p10 / p25)",
    "baselines_frontier.json": "fixed-GOP and random baselines",
}

# Files that must NEVER be copied, whatever the glob matches
SKIP_SUBSTRINGS = [" (1)", " (2)", "copy", ".pth", ".pt", ".so"]


def skip(name):
    low = name.lower()
    return any(s.lower() in low for s in SKIP_SUBSTRINGS)


def copy_one(src, dst_dir, label):
    if not os.path.isfile(src):
        print(f"  [missing] {label}: {src}")
        return False
    base = os.path.basename(src)
    if skip(base):
        print(f"  [skipped] {base}  (duplicate or binary)")
        return False
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy(src, os.path.join(dst_dir, base))
    size = os.path.getsize(src)
    print(f"  {base:42} {size/1024:8.1f} KB")
    return True


def main():
    if not os.path.isdir(AMOT):
        sys.exit(f"Drive not mounted, or {AMOT} does not exist.\n"
                 "In Colab:  from google.colab import drive; drive.mount('/content/drive')")

    print("=" * 70)
    print("1. Result JSONs")
    print("=" * 70)
    n = 0
    for name, desc in WANTED_JSON.items():
        if copy_one(f"{DIAG}/{name}", RESULTS, desc):
            n += 1
    print(f"  -> {n}/{len(WANTED_JSON)} copied")

    print("\n" + "=" * 70)
    print("2. Per-sequence detect counts (small; enables budget verification)")
    print("=" * 70)
    stats = [p for p in glob.glob(f"{DIAG}/results/*.stats.json")
             if not skip(os.path.basename(p))]
    if stats:
        dst = os.path.join(RESULTS, "per_sequence_stats")
        os.makedirs(dst, exist_ok=True)
        total = 0
        for p in stats:
            shutil.copy(p, os.path.join(dst, os.path.basename(p)))
            total += os.path.getsize(p)
        print(f"  {len(stats)} files, {total/1024:.1f} KB total")
    else:
        print("  none found")

    print("\n" + "=" * 70)
    print("3. Figures")
    print("=" * 70)
    n = 0
    for pat in [f"{DIAG}/*.png", f"{DIAG}/figures/*.png"]:
        for p in glob.glob(pat):
            if copy_one(p, FIGURES, "figure"):
                n += 1
    print(f"  -> {n} copied")

    print("\n" + "=" * 70)
    print("4. Patched AMOT source (for diffing against upstream)")
    print("=" * 70)
    raw = os.path.join(PATCHES, "modified_upstream")
    for f in ["multitracker.py", "matching.py"]:
        copy_one(f"{AMOT}/src/lib/tracker/{f}", raw, "patched AMOT file")

    print("\n" + "=" * 70)
    print("5. Duplicate-file audit")
    print("=" * 70)
    dupes = [os.path.basename(p) for p in glob.glob(f"{DIAG}/results/*")
             if " (1)" in p or " (2)" in p]
    if dupes:
        print(f"  !! {len(dupes)} duplicate files exist in your Drive results dir.")
        for d in sorted(set(dupes))[:10]:
            print(f"     {d}")
        print("  They were NOT copied. Resolve which set your reported numbers")
        print("  came from before publishing -- this is a data-integrity issue,")
        print("  not a tidiness one.")
    else:
        print("  none found")

    print("\n" + "=" * 70)
    print("Next:")
    print("  bash scripts/make_patches.sh          # diff against upstream AMOT")
    print("  python scripts/reproduce_figures.py   # regenerate figures + tables")
    print("=" * 70)


if __name__ == "__main__":
    main()
