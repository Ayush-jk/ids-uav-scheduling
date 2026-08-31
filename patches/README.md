# Patches to AMOT

Two additions to `src/lib/tracker/`. AMOT's source is not redistributed here;
`make_patches.sh` clones upstream and produces diffs.

## What was added

### `multitracker.py`

**`update_tracking_skip(img_0)`** — a skip path. Calls
`MCTrack.multi_predict()` to Kalman-propagate every active and lost track one
step and returns the propagated boxes. No detector forward pass, no
association, no track state transitions. Purely additive; `update_tracking()`
is untouched by it.

**`gap=` on `update_tracking()`** — the number of frames since the last
detection, so association tolerances can widen after skipped frames.

### `matching.py`

**`sigma_scale`** — scales association tolerance by the gap.

## Generating and applying

```bash
python scripts/populate_from_drive.py   # copies the modified files
bash   scripts/make_patches.sh          # diffs them against upstream

cd /path/to/AMOT/src/lib/tracker
patch -p0 < /path/to/repo/patches/multitracker.patch
patch -p0 < /path/to/repo/patches/matching.patch
```

## Why diffs rather than whole files

A diff shows exactly what is ours and what is AMOT's. It keeps the novelty
claim honest and avoids redistributing their code wholesale.
