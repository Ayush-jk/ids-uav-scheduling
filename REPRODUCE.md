# Reproducing these results

Two tiers. Tier 1 takes seconds and needs nothing. Tier 2 needs a GPU, the
dataset, and about eight to nine hours.

---

## Tier 1 — figures and tables (seconds, no GPU)

```bash
pip install -r requirements.txt
python scripts/reproduce_figures.py
```

Reads the committed JSONs in `results/` and regenerates every figure and
table. No dataset, no model weights, no AMOT installation, no GPU.

This is the path to verify the numbers in the paper against the recorded
experimental output.

---

## Tier 2 — full experimental pipeline (GPU, ~8–9 hours)

### Prerequisites

| Item | Where | Size |
|---|---|---|
| AMOT repository | <https://github.com/ydhcg-BoBo/AMOT> | ~50 MB |
| `visdrone.pth` weights | AMOT repo's Drive link | ~110 MB |
| VisDrone2019-MOT test-dev | <https://github.com/VisDrone/VisDrone-Dataset> | ~2 GB |
| VisDrone2019-MOT val | same | ~1 GB |
| GPU | Colab T4 or better | — |

Weights are **not** in this repository (they exceed GitHub's file limit and
are not ours to redistribute).

### Expected Drive layout

The notebooks assume Colab with Drive mounted:

```
/content/drive/MyDrive/
  AMOT/                       upstream repo + our patches applied
    models/visdrone.pth
    DCNv2/
    gated_diag/               all outputs land here
  AirTrack/
    VisDrone2019-MOT-test-dev.zip
    VisDrone2019-MOT-val.zip
```

### Apply our modifications

```bash
cd /path/to/AMOT/src/lib/tracker
patch -p0 < /path/to/this/repo/patches/multitracker.patch
patch -p0 < /path/to/this/repo/patches/matching.patch
```

Two additions: `update_tracking_skip()` (Kalman-propagate without running the
detector) and a `gap=` parameter on `update_tracking()` so association
tolerances widen after skipped frames.

### Run order

| # | Notebook | Produces | Time |
|---|---|---|---|
| 1 | `01_dcnv2_build_test.ipynb` | working DCNv2 | ~10 min |
| 2 | `02_amot_dense_baseline.ipynb` | dense 44.1 / 61.5 | ~20 min |
| 3 | `03_amot_gflops.ipynb` | 181.83 GFLOPs | ~5 min |
| 4 | `04_emo_baseline.ipynb` | `emo_frontier.json`, `agg_frontier.json` (last-detected EMO + aggregation study) | ~3 h |
| 5 | `05_emo_faithful_baseline.ipynb` | `emo_faithful_frontier.json` (EMO at its own consecutive reference, `k=4` and `k=3`) | ~2.5 h |
| 6 | `06_ids_main.ipynb` | `ids_frontier.json`, per-sequence significance | ~2.5 h |
| 7 | `07_frontier_analysis.ipynb` | all figures | ~1 min |

Roughly eight to nine hours of GPU time in total.

### Things that will bite you

**DCNv2 must be rebuilt on every fresh runtime.** The compiled `.so` does not
survive a Python or torch version change, and it is not stored in Drive in a
reusable form. Notebook 01 handles this; run it first, every session. The
upstream repo targets PyTorch 1.11 / CUDA 11.4; it does build on 2.11 / 12.8,
and notebook 01 runs DCNv2's own correctness suite to confirm the outputs are
right, not merely that it compiled.

**`opt.device` is not set by AMOT's `opts.py`.** It is only assigned inside
`track_AMOT.py`'s `__main__` block, so notebooks must set it explicitly:

```python
opt.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
```

**Verify the dataset extracted completely.** A partial extraction produced
silently wrong results once. The notebooks assert 17 sequences and 6,635
frames; do not remove those assertions.

**Track IDs are per-class in AMOT.** Anything keyed on a bare `track_id`
collides across classes. Use `(cls_id, track_id)`.

**Runs are resumable.** Each operating point writes its per-sequence results
and a `.stats.json` sidecar before moving on, so an interrupted sweep resumes
where it stopped. Colab GPU quota exhaustion mid-sweep is common; it costs at
most the run in flight.

**Results must go to Drive, not `/content`.** `/content` is wiped when the
runtime dies.

### Collect the outputs

After the notebooks have run, in Colab:

```bash
python scripts/populate_from_drive.py    # JSONs, figures, patched sources
bash   scripts/make_patches.sh           # diff against upstream AMOT
python scripts/reproduce_figures.py      # regenerate figures and tables
```

---

## What is not reproducible from this repository

- **Model training.** The published `visdrone.pth` weights were used; no
  training was performed. Training data preparation and the training run are
  therefore out of scope here.
- **Raw per-sequence predictions.** The 663 per-sequence `.txt` files total
  ~381 MB and are not committed — only their `.stats.json` sidecars are, in
  `results/per_sequence_stats/`. So **detector-call fractions can be verified
  from the repository, but per-sequence MOTA/IDF1 cannot**. Consequently the
  per-sequence significance tests (notebook 06) reproduce only through the full
  Tier-2 pipeline; the frontier figures and tables (`reproduce_figures.py`)
  reproduce from the committed JSONs without them.
