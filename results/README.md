# Results

Every number cited in the paper comes from these files.

## Files

| File | Produced by | Contents |
|---|---|---|
| `ids_frontier.json` | `06_ids_main.ipynb` | IDS operating points (`cfg: ids_full`) and term ablations (`cfg: abl_*`) |
| `emo_frontier.json` | `04_emo_baseline.ipynb` | EMO with the last-detected reference frame |
| `emo_faithful_frontier.json` | `05_emo_faithful_baseline.ipynb` | EMO with its own consecutive-frame reference, at `k=4` and `k=3` |
| `agg_frontier.json` | `04_emo_baseline.ipynb` | NCC aggregation study: min / p10 / p25 |
| `baselines_frontier.json` | auxiliary GOP/random sweep (notebook not shipped) | fixed-GOP and random baselines |
| `dense_baseline.json` | `02_amot_dense_baseline.ipynb` | dense AMOT reference (MOTA 44.1 / IDF1 61.5) at 100% detector calls |
| `gflops.json` | `03_amot_gflops.ipynb` | detector cost: 181.83 GFLOPs/frame, 20.35M params (DCN-corrected) |
| `per_sequence_stats/` | all sweeps | `n_frames` / `n_detect` per sequence per run |
| `summary.csv` | `scripts/reproduce_figures.py` | every operating point, flat |

## Schema

Each frontier JSON maps a run name to:

```json
{
  "ids_full_1.1": {
    "MOTA": 42.8,
    "IDF1": 60.4,
    "detect_frac": 0.587,
    "cfg": "ids_full",
    "risk_thr": 1.1
  }
}
```

| Key | Meaning |
|---|---|
| `MOTA` | pooled CLEAR MOTA across all 17 sequences |
| `IDF1` | pooled identity F1 |
| `detect_frac` | fraction of frames the detector ran on; 1.0 = dense |
| `cfg` | which risk terms were active (IDS files only) |
| `risk_thr` | sensitivity; **higher is cheaper** |
| `thr` / `agg` / `k_max` / `ref_mode` | threshold, aggregation, staleness cap, and reference-frame mode (EMO / aggregation files) |

Metrics are **pooled**, not averaged per sequence: raw event counts from all
17 sequences are accumulated and MOTA/IDF1 computed once from the totals.
Averaging per-sequence percentages gives wrong answers when sequences differ
in length, and produced impossible values (MOTA above the dense ceiling)
during development.

## Reference points

| | detect% | MOTA | IDF1 |
|---|---|---|---|
| dense AMOT | 100.0 | 44.1 | 61.5 |
| IDS `risk_thr=1.1` | 58.7 | 42.8 | 60.4 |
| EMO faithful `emoF_k4_0.85` | 59.2 | 41.2 | 55.8 |
| EMO last-detected `emo_0.78` | 60.0 | 42.8 | 58.6 |

In `emo_faithful_frontier.json`, the `k_max` key records the staleness cap
(4 = EMO's documented setting, 3 = matched to IDS).

Detector cost: 181.83 GFLOPs/frame (DLA-34, 1088×608, DCN-corrected).
GFLOPs at any operating point = `detect_frac × 181.83`.

## Caveat

The raw per-sequence `.txt` predictions are not committed (~381 MB across 663
files). Their `.stats.json` sidecars are, so `detect_frac` is independently
verifiable, but per-sequence MOTA/IDF1 is not. Regenerating the `.txt` files
requires the full Tier 2 pipeline.
