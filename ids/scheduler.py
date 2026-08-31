"""
Identity-Deadline Scheduling (IDS)
==================================

A detection scheduler for tracking-by-detection multi-object tracking.

Prior detection-scheduling methods (EMO, fixed-GOP, learned per-frame gates)
answer one question per *frame*: "is this frame different enough to warrant
running the detector?"  IDS asks a question per *tracked object*: "which
object is closest to losing its identity, and how soon must it be refreshed?"
Each track carries its own refresh deadline; the detector fires when the
earliest deadline expires (earliest-deadline-first scheduling).

The scheduler is a policy, not a model. It has no learned parameters and
requires no training. It reads state that a tracking-by-detection system
already maintains (Kalman means and covariances, previous-frame crops) and
returns a single boolean per frame.

Identity risk per track combines four terms:

    drift   1 - NCC(previous crop, Kalman-predicted crop)      [EMO's signal]
    crowd   exp(-dist_to_nearest_same_class / (2 * diagonal))  [new]
    stale   frames since this track was last refreshed          [new]
    uncert  tanh((cov[0,0] + cov[1,1]) / 100)                   [new, free]

and the deadline follows from the risk:

    r_eff    = clip(risk / risk_thr, 0, 1)
    deadline = clip(round(d_max * (1 - r_eff)), 1, d_max)

Setting only ``w_drift`` with ``step_deadline=True`` reproduces a worst-object
NCC baseline exactly (verified: 0 mismatches over 356 decisions), so that
variant is a strict ablation of IDS rather than a separate method.

The NCC signal, the 128x128 crop protocol, ``min_box_area=100`` and the
aspect-ratio filter are taken unmodified from EMO (Ganesh et al., 2023) so
that comparisons are like-for-like.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "IDSScheduler",
    "DEFAULT_WEIGHTS",
    "peek_predict_tlwh",
    "crop_resize",
    "eligible_tracks",
]

# --- constants inherited from EMO, kept identical for fair comparison -------
EMO_MIN_BOX_AREA = 100      # opts.py default in the EMO repository
EMO_VERTICAL = 1.6          # max width/height ratio before a box is ignored
CROP_SIZE = 128             # NCC crops are resized to CROP_SIZE x CROP_SIZE

# --- configuration used for every headline result in the paper -------------
DEFAULT_WEIGHTS = dict(w_drift=1.0, w_crowd=1.0, w_stale=0.5, w_uncert=0.5)


def peek_predict_tlwh(track, shared_kalman):
    """One-step-ahead Kalman position peek that does NOT mutate track state.

    The real ``predict()`` still happens later inside the tracker's own
    update; this is only a look-ahead used to decide where the object is
    expected to be.

    Parameters
    ----------
    track : object with ``.mean`` (8-vector), ``.covariance``, ``.state``
    shared_kalman : the tracker's Kalman filter instance

    Returns
    -------
    ndarray, shape (4,) -- box as (top-left x, top-left y, width, height)
    """
    mean = track.mean.copy()
    if track.state != 1:          # TrackState.Tracked == 1
        mean[7] = 0
    mean, _ = shared_kalman.predict(mean, track.covariance)
    ret = mean[:4].copy()
    ret[2] *= ret[3]              # aspect ratio -> width
    ret[:2] -= ret[2:] / 2        # centre -> top-left
    return ret


def crop_resize(gray, tlwh, size=CROP_SIZE):
    """Crop a box from a grayscale frame, clip to bounds, resize to a square.

    Returns None when the box has no on-screen area, in which case the caller
    should treat that track as uninformative rather than as low risk.
    """
    H, W = gray.shape
    x1, y1 = int(tlwh[0]), int(tlwh[1])
    x2, y2 = int(tlwh[0] + tlwh[2]), int(tlwh[1] + tlwh[3])
    x1 = max(0, min(x1, W - 1))
    x2 = max(x1 + 1, min(x2, W))
    y1 = max(0, min(y1, H - 1))
    y2 = max(y1 + 1, min(y2, H))
    crop = gray[y1:y2, x1:x2]
    return None if crop.size == 0 else cv2.resize(crop, (size, size))


def eligible_tracks(tracker, num_classes):
    """Every activated track with a valid Kalman state, as (cls_id, track).

    Track IDs are assigned per class in AMOT, so a bare ``track_id`` is not
    unique across classes -- callers must key on ``(cls_id, track_id)``.
    """
    out = []
    for cls_id in range(num_classes):
        for t in tracker.tracked_tracks_dict[cls_id]:
            if t.is_activated and t.mean is not None:
                out.append((cls_id, t))
    return out


class IDSScheduler:
    """Per-track deadline scheduler for detection.

    Parameters
    ----------
    w_drift, w_crowd, w_stale, w_uncert : float
        Risk-term weights. Setting a weight to 0 disables that term and skips
        its computation. Defaults reproduce ``ids_full`` from the paper.
    risk_thr : float
        Sensitivity. Risk at or above this maps to deadline 1. **Higher
        values are cheaper** -- risks are divided by a larger number, so
        deadlines lengthen and more frames are skipped. This is the only
        parameter swept to move along the cost/accuracy frontier.
    d_max : int
        Maximum deadline, and the hard staleness cap. Bounds how long any
        track may go unrefreshed.
    step_deadline : bool
        If True, deadlines are binary (1 if risk exceeds ``risk_thr``, else
        never). Only used to reproduce the worst-object NCC ablation exactly.
    num_classes : int
        Number of object classes the tracker maintains.

    Notes
    -----
    ``notify_detect()`` must be called on **every** detection, including ones
    forced by an external cap. If it is not, per-track counters keep climbing
    through forced detections and the scheduler fires spuriously.
    """

    def __init__(self, w_drift=1.0, w_crowd=1.0, w_stale=0.5, w_uncert=0.5,
                 risk_thr=1.1, d_max=3, step_deadline=False, num_classes=10):
        self.w = dict(drift=w_drift, crowd=w_crowd,
                      stale=w_stale, uncert=w_uncert)
        self.risk_thr = risk_thr
        self.d_max = d_max
        self.step_deadline = step_deadline
        self.num_classes = num_classes
        self.since_refresh = {}          # (cls_id, track_id) -> frames waited

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        """Clear all state. Call at the start of each sequence."""
        self.since_refresh = {}

    def notify_detect(self):
        """Reset every counter. Call on EVERY detection, forced or not.

        All tracks are refreshed simultaneously because a single detector
        pass observes the whole frame.
        """
        self.since_refresh = {k: 0 for k in self.since_refresh}

    # -- risk --------------------------------------------------------------
    def risks(self, gray, prev_gray, tracker, shared_kalman):
        """Identity risk in [0, 1] for every eligible track.

        Returns a list of ``((cls_id, track_id), risk)``. Tracks filtered out
        by the min-area or aspect-ratio rules, or whose crops fall off-screen,
        are omitted entirely.
        """
        items = eligible_tracks(tracker, self.num_classes)
        if not items:
            return []

        # centres per class, for the crowding term
        centers = {}
        for cls_id, t in items:
            b = t.tlwh
            centers.setdefault(cls_id, []).append(
                (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0, t.track_id))

        out = []
        for cls_id, t in items:
            key = (cls_id, t.track_id)
            b = t.tlwh
            w_, h_ = b[2], b[3]
            if w_ * h_ <= EMO_MIN_BOX_AREA or (w_ / max(h_, 1e-6)) > EMO_VERTICAL:
                continue

            c1 = crop_resize(prev_gray, b)
            c2 = crop_resize(gray, peek_predict_tlwh(t, shared_kalman))
            if c1 is None or c2 is None:
                continue

            ncc = float(cv2.matchTemplate(c1, c2, cv2.TM_CCOEFF_NORMED)[0][0])
            drift = 1.0 - ncc

            crowd = 0.0
            if self.w['crowd'] > 0:
                cx, cy = b[0] + w_ / 2.0, b[1] + h_ / 2.0
                best = 1e9
                for ox, oy, oid in centers.get(cls_id, []):
                    if oid == t.track_id:
                        continue
                    best = min(best, float(np.hypot(cx - ox, cy - oy)))
                scale = max(np.hypot(w_, h_), 1.0)
                crowd = float(np.exp(-best / (2.0 * scale))) if best < 1e9 else 0.0

            stale = 0.0
            if self.w['stale'] > 0:
                stale = min(self.since_refresh.get(key, 0), self.d_max) / self.d_max

            uncert = 0.0
            if self.w['uncert'] > 0:
                pos_var = float(t.covariance[0, 0] + t.covariance[1, 1])
                uncert = float(np.tanh(pos_var / 100.0))

            r = (self.w['drift'] * drift + self.w['crowd'] * crowd
                 + self.w['stale'] * stale + self.w['uncert'] * uncert)
            tw = sum(v for v in self.w.values() if v > 0) or 1.0
            out.append((key, float(np.clip(r / tw, 0.0, 1.0))))
        return out

    # -- decision ----------------------------------------------------------
    def deadline_for(self, risk):
        """Convert a risk score into a deadline in frames."""
        if self.step_deadline:
            # Low-risk tracks never fire on their own; staleness is handled by
            # the external cap. Using d_max here would fire one frame early,
            # because since_refresh runs one ahead of the frame counter.
            return 1 if risk > self.risk_thr else float('inf')
        r_eff = float(np.clip(risk / max(self.risk_thr, 1e-6), 0.0, 1.0))
        return int(np.clip(round(self.d_max * (1.0 - r_eff)), 1, self.d_max))

    def decide(self, gray, prev_gray, tracker, shared_kalman):
        """True if the detector should run on this frame.

        Fails safe: returns True when there is no previous frame, or when no
        track yields a usable risk score.
        """
        if prev_gray is None:
            self.since_refresh = {}
            return True

        rs = self.risks(gray, prev_gray, tracker, shared_kalman)
        if not rs:
            return True

        for key, _ in rs:
            self.since_refresh[key] = self.since_refresh.get(key, 0) + 1

        for key, r in rs:
            if self.since_refresh[key] >= self.deadline_for(r):
                return True      # counters are reset by notify_detect()
        return False
