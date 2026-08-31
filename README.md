# Identity-Deadline Scheduling (IDS)

A detection scheduler for tracking-by-detection MOT. Each frame it decides
whether the tracker must run its (expensive) detector or can coast on its
Kalman filter. Every tracked object carries its own refresh **deadline**
derived from an identity-risk score; the detector fires when the earliest
deadline expires.

No training, no weights, no changes to the tracker. The scheduler is a single
module: [`ids/scheduler.py`](ids/scheduler.py).

## Install

```bash
pip install -r requirements.txt
```

Pure Python (numpy, opencv, scipy, matplotlib). Running the full experiments
additionally needs a GPU and the AMOT tracker — see [REPRODUCE.md](REPRODUCE.md).

## Usage

```python
from ids.scheduler import IDSScheduler

sched = IDSScheduler(risk_thr=1.1)      # defaults reproduce the paper's ids_full
sched.reset()                           # call at the start of each sequence

for gray, prev_gray in frames:          # grayscale current + previous frame
    run = prev_gray is None or sched.decide(gray, prev_gray, tracker, shared_kalman)
    if run:
        tracker.update_with_detector(...)   # expensive path
        sched.notify_detect()               # reset every per-track deadline
    else:
        tracker.update_skip(...)            # coast on Kalman only
```

`decide()` returns `True` when the detector should run. `shared_kalman` is the
tracker's Kalman filter (used for a non-mutating position look-ahead).
`risk_thr` moves along the cost/accuracy curve — **higher is cheaper**. The
four risk terms (drift, crowd, stale, uncert) and their weights are documented
in the module docstring.

## Result

VisDrone2019-MOT test-dev (17 seqs), AMOT backbone. At a matched ~59%
detector budget:

| Method | detect% | MOTA | IDF1 |
|---|---|---|---|
| **IDS** (`risk_thr=1.1`) | 58.7% | 42.8 | **60.4** |
| EMO (published) | 59.2% | 41.2 | 55.8 |

+2.85 IDF1, 13/17 sequences, p=0.049 (per-sequence sign test). All operating
points and both EMO variants are in [`results/`](results/).

## Layout

```
ids/scheduler.py              the scheduler (the contribution)
notebooks/                    experiments 01–07, in run order
results/                      frontier JSONs + summary.csv
scripts/reproduce_figures.py  regenerate figures/tables from JSONs (CPU)
patches/                      our two diffs against upstream AMOT
```

## Reproduce

```bash
python scripts/reproduce_figures.py     # figures + tables from committed JSONs, no GPU
```

Full experimental pipeline (GPU, ~6 h) and environment: [REPRODUCE.md](REPRODUCE.md),
[ENVIRONMENT.md](ENVIRONMENT.md).

## Credit

Built on **AMOT** (Ma et al., 2026, <https://github.com/ydhcg-BoBo/AMOT>) and
the **EMO** appearance signal (Ganesh et al., 2023,
<https://github.com/git-disl/EMO>), evaluated on **VisDrone2019-MOT**. Related
scheduling and identity work is cited in [`references.bib`](references.bib).
See [LICENSE](LICENSE).
