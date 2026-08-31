# Identity-Deadline Scheduling (IDS)

Detection scheduling for UAV multi-object tracking. Evaluated on
VisDrone2019-MOT test-dev with the AMOT tracker.

**What it is.** A scheduler, not a model. It decides *when* an existing
tracker needs to run its expensive detector. No training, no weight changes,
no architectural modification to the tracker.

**The idea.** Prior methods ask one question per *frame* — "is this frame
different enough to need detection?" IDS asks a question per *tracked
object* — "which object is closest to losing its identity, and how soon must
it be refreshed?" Each track carries its own deadline; the detector fires
when the earliest deadline expires.

---

## Result

VisDrone2019-MOT test-dev, 17 sequences, 6,635 frames. AMOT backbone
(DLA-34, 1088×608, 181.83 GFLOPs/frame).

Dense baseline: **MOTA 44.1 / IDF1 61.5** at 100% detector calls.

| Method | Detector calls | MOTA | IDF1 |
|---|---|---|---|
| **IDS** (`risk_thr=1.1`) | **58.7%** | 42.8 | **60.4** |
| EMO, faithful (`emoF_k4_0.85`) | 59.2% | 41.2 | 55.8 |
| EMO, last-detected ref (`emo_0.78`) | 60.0% | 42.8 | 58.6 |

Per-sequence sign test at matched budget, 17 sequences:

| Comparison | Metric | Difference | Wins | p |
|---|---|---|---|---|
| vs faithful EMO | **IDF1** | **+2.85** | 13/17 | **0.049** |
| vs faithful EMO | MOTA | +0.78 | 10/17 | 0.454 |
| vs last-detected EMO | **IDF1** | **+1.09** | 13/17 | **0.021** |
| vs last-detected EMO | MOTA | −0.34 | 6/17 | 0.332 |

### Two EMO variants, and why both are reported

EMO's `track.py` advances its reference frame **every** frame, comparing i−1
against i. Our first reimplementation advanced it only on detect frames,
comparing the last-detected frame against i — which crops an old image at a
current box, so NCC decays from spatial mismatch on top of genuine appearance
drift.

Correcting this makes EMO **weaker**, not stronger (55.8 vs 58.6 IDF1 at
~59% budget). Our earlier runs were therefore an unintentionally *stronger*
baseline than the published method. Both are reported: the faithful one
because it is what EMO specifies, the other because it is the harder
comparison. IDS wins on IDF1 against both.

The staleness cap is not a factor: at equal threshold, `k=3` and `k=4` differ
by about 2 percentage points of budget and under 1 MOTA.

At matched IDF1, IDS needs **17–28% fewer detector calls** than EMO:
17% at IDF1 61.1 for −0.1 MOTA; 28% at IDF1 60.4 for −1.1 MOTA.

**Scope.** The claim holds in the 55–80% detector-budget band. Below ~52%,
EMO is better on MOTA (at 51%: −2.51 MOTA, losing 12/17 sequences).

---

## Method

Per-track identity risk in [0,1], a weighted sum of four terms:

| Term | Definition | Origin |
|---|---|---|
| `drift` | `1 − NCC(prev crop, Kalman-predicted crop)`, 128×128 | EMO |
| `crowd` | `exp(−dist_nearest_same_class / (2·diagonal))` | **new** |
| `stale` | frames since this track was last refreshed | new |
| `uncert` | `tanh((cov[0,0] + cov[1,1]) / 100)` | new, free |

Risk becomes a deadline:

```
r_eff    = clip(risk / risk_thr, 0, 1)
deadline = clip(round(d_max · (1 − r_eff)), 1, d_max)
```

The detector fires when any track reaches `since_refresh ≥ deadline`.
All counters reset on every detection, including cap-forced ones.

`risk_thr` is the only swept parameter. **Higher `risk_thr` is cheaper** —
risks are divided by a larger number, deadlines lengthen, more frames skip.

Implementation: [`ids/scheduler.py`](ids/scheduler.py).

### Why the gain is in IDF1, not MOTA

MOTA measures detection; skipping a frame affects all objects roughly
equally, so a scheduler has little leverage. IDF1 measures identity, which
fails *locally* — two same-class objects converge while one has a stale
position estimate, and their IDs swap. That is a property of individual
objects and their neighbours, which a per-frame scheduler cannot express and
a per-track one can. The `crowd` term is exactly that expression.

### Ablation (`risk_thr = 1.10`)

| Config | Terms | detect% | MOTA | IDF1 |
|---|---|---|---|---|
| `ids_full` | drift + crowd + stale + uncert | 58.7% | 42.8 | 60.4 |
| `abl_no_crowd` | drift + stale + uncert | 55.9% | 42.1 | 59.3 |
| `abl_drift_only` | drift only | 73.1% | 43.7 | 60.3 |

Crowd contributes **+1.0 IDF1, +0.7 MOTA**.

`abl_drift_only` is verified bit-identical to a standalone worst-object NCC
implementation (0 mismatches over 356 decisions), so that variant is a strict
ablation rather than a separate method.

---

## Quick start (no GPU, no dataset)

```bash
pip install -r requirements.txt
python scripts/reproduce_figures.py
```

Regenerates every figure and table from the committed result JSONs in a few
seconds. Full experimental reproduction is documented in
[REPRODUCE.md](REPRODUCE.md) and needs a GPU and several hours.

---

## Layout

```
ids/scheduler.py        the scheduler -- the contribution, as an importable module
notebooks/              experiments, in run order (see REPRODUCE.md)
results/                frontier JSONs; every number cited above lives here
figures/                generated plots
patches/                our diffs against upstream AMOT
scripts/
  reproduce_figures.py  CPU-only; regenerates all figures and tables
  populate_from_drive.py  pulls result artifacts from Drive (Colab)
  make_patches.sh       diffs our AMOT changes against upstream
docs/                   technical walkthrough
```

---

## Known limitations

- Single dataset (VisDrone). UAVDT not yet run.
- Ablation configurations sit at 55.9 / 58.7 / 73.1% detector calls, not
  matched budgets, so part of the crowd-term difference is a budget
  difference.
- Only 1 of 6 IDS/EMO comparison pairs was budget-matched closely enough for
  a significance test.
- The best-trade row interpolates EMO across an 81.6% → 97.4% gap with no
  measured point between.
- The scheduler's own cost (one 128×128 NCC per track per frame, plus a
  nearest-neighbour scan) is small relative to a DLA-34 forward pass but is
  **not** zero and is not subtracted in the reported savings.

---

## Credit

- **AMOT** — Ma et al., AAAI 2026. Tracker, DLA-34 backbone, Kalman filter.
  Used unmodified apart from the two additions in `patches/`.
  <https://github.com/ydhcg-BoBo/AMOT>
- **EMO** — Ganesh et al., 2023. The NCC appearance signal, 128×128 crop
  protocol, `min_box_area=100`, and aspect-ratio filter are taken from EMO
  and used unmodified so comparisons are like-for-like.
  <https://github.com/git-disl/EMO>
- **VisDrone2019-MOT** — Du et al., 2019.

The contribution here is the scheduling policy layered on top.

## License

See [LICENSE](LICENSE). Note that this work builds on AMOT and EMO; check
their licenses before redistributing anything derived from their source.
