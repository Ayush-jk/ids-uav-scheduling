"""
Print the UAVDT operating-point table (det% / GFLOPs / HOTA / AssA / MOTA / IDF1)
directly from files already in the repo -- no recomputation, no notebook needed.

Reads:
  results/uavdt_hota_frontier.json   (dense, EMO published, HOG, IDS -- all four
                                       families, produced by notebook 19's K5)

GFLOPs is not stored as a field -- it's detect_frac * DENSE_GFLOPS. DENSE_GFLOPS
(181.83) was measured once in 03_amot_gflops.ipynb and reused for UAVDT throughout
every UAVDT notebook (14/16/18/19's own markdown cells document this): same
dla_34 backbone, same 1088x608 input as VisDrone; only the hm head's channel
count differs (10 -> 1), a negligible cost. Not remeasured, so it is not a field
in the JSON -- computed here instead.

Usage:
    python scripts/uavdt_results_table.py
"""
import json
import os

DENSE_GFLOPS = 181.83  # measured in 03_amot_gflops.ipynb, reused for UAVDT

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOTA_JSON = os.path.join(REPO_ROOT, "results", "uavdt_hota_frontier.json")

FAMILY_ORDER = {"dense": 0, "EMO (published)": 1, "HOG": 2, "IDS": 3}


def main():
    if not os.path.exists(HOTA_JSON):
        raise SystemExit(f"not found: {HOTA_JSON}\n"
                          f"run this from the repo root, or check the path above.")

    data = json.load(open(HOTA_JSON))
    runs = data["runs"]

    rows = []
    for tag, v in runs.items():
        family = v.get("family", "?")
        detect_frac = v["detect_frac"]
        gflops = detect_frac * DENSE_GFLOPS
        rows.append((family, tag, detect_frac, gflops,
                     v["HOTA"], v["AssA"], v["MOTA"], v["IDF1"]))

    rows.sort(key=lambda r: (FAMILY_ORDER.get(r[0], 99), r[2]))

    header = f'{"operating point":<18}{"family":<18}{"det%":>7}{"GFLOPs":>9}' \
             f'{"HOTA":>8}{"AssA":>8}{"MOTA":>8}{"IDF1":>8}'
    print(header)
    print("-" * len(header))
    last_family = None
    for family, tag, df, gf, hota, assa, mota, idf1 in rows:
        if family != last_family and last_family is not None:
            print()
        last_family = family
        print(f'{tag:<18}{family:<18}{100*df:6.1f}%{gf:9.1f}'
              f'{hota:8.2f}{assa:8.2f}{mota:8.2f}{idf1:8.2f}')

    print(f"\n{len(rows)} operating points total | "
          f"GFLOPs = detect_frac x {DENSE_GFLOPS} (reused from VisDrone, not remeasured)")


if __name__ == "__main__":
    main()