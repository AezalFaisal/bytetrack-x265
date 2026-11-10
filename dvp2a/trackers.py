"""Trackers for the 2a study.

ByteTrack logic follows the official code (Zhang et al., ECCV 2022,
github.com/ifzhang/ByteTrack, MIT licence). Changes made here:
  * the high, low and new-track thresholds are parameters;
  * the second association can be switched off;
  * numpy-2 fixes, and a SciPy fallback when the `lap` package is missing.
SORT follows Bewley et al. (ICIP 2016) as packaged in the ByteTrack repo,
with a small built-in Kalman filter instead of filterpy.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman_filter import KalmanFilter

try:
    import lap  # fast exact solver used by the official code
    _HAVE_LAP = True
except Exception:  # pragma: no cover
    _HAVE_LAP = False


# ----------------------------------------------------------------------------
# Matching helpers
# ----------------------------------------------------------------------------
def box_iou(a, b):
    """IoU of boxes in x1y1x2y2 form, with the +1 pixel rule of cython_bbox."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    out = np.where(inter > 0, inter / union, 0.0)
    return out


def linear_assignment(cost, thresh):
    """Min-cost matching; pairs dearer than `thresh` stay unmatched."""
    n, m = cost.shape
    if cost.size == 0:
        return np.empty((0, 2), dtype=int), np.arange(n), np.arange(m)
    if _HAVE_LAP:
        _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
        matches = np.array([[i, j] for i, j in enumerate(x) if j >= 0], dtype=int).reshape(-1, 2)
        return matches, np.where(x < 0)[0], np.where(y < 0)[0]
    # Same problem as lapjv(cost_limit): each side may pair with a dummy at cost thresh/2.
    big = 1e6
    half = thresh / 2.0
    ext = np.full((n + m, n + m), big)
    c = cost.copy()
    c[c > thresh] = big
    ext[:n, :m] = c
    ext[:n, m:] = np.where(np.eye(n, dtype=bool), half, big)
    ext[n:, :m] = np.where(np.eye(m, dtype=bool), half, big)
    ext[n:, m:] = 0.0
    r, cidx = linear_sum_assignment(ext)
    matches = [[i, j] for i, j in zip(r, cidx) if i < n and j < m and cost[i, j] <= thresh]
    matches = np.array(matches, dtype=int).reshape(-1, 2)
    ua = np.setdiff1d(np.arange(n), matches[:, 0])
    ub = np.setdiff1d(np.arange(m), matches[:, 1])
    return matches, ua, ub


# ----------------------------------------------------------------------------
# ByteTrack
# ----------------------------------------------------------------------------
class TrackState:
    New, Tracked, Lost, Removed = 0, 1, 2, 3


class STrack:
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score):
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.score = float(score)
        self.tracklet_len = 0
        self.state = TrackState.New
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

    @property
    def end_frame(self):
        return self.frame_id

    @staticmethod
    def multi_predict(stracks):
        if not stracks:
            return
        mean = np.asarray([s.mean.copy() for s in stracks])
        cov = np.asarray([s.covariance for s in stracks])
        for i, s in enumerate(stracks):
            if s.state != TrackState.Tracked:
                mean[i][7] = 0
        mean, cov = STrack.shared_kalman.multi_predict(mean, cov)
        for i, s in enumerate(stracks):
            s.mean, s.covariance = mean[i], cov[i]

    def activate(self, kf, frame_id, track_id):
        self.kalman_filter = kf
        self.track_id = track_id
        self.mean, self.covariance = kf.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new, frame_id):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new.tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new.score

    def update(self, new, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new.tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new.score

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        r = self.mean[:4].copy()
        r[2] *= r[3]
        r[:2] -= r[2:] / 2
        return r

    @property
    def tlbr(self):
        r = self.tlwh.copy()
        r[2:] += r[:2]
        return r

    @staticmethod
    def tlwh_to_xyah(tlwh):
        r = np.asarray(tlwh, dtype=np.float64).copy()
        r[:2] += r[2:] / 2
        r[2] /= r[3]
        return r


def _iou_cost(a_tracks, b_tracks):
    a = [t.tlbr for t in a_tracks]
    b = [t.tlbr for t in b_tracks]
    return 1.0 - box_iou(a, b)


def _fuse_score(cost, dets):
    if cost.size == 0:
        return cost
    s = np.array([d.score for d in dets])[None, :]
    return 1.0 - (1.0 - cost) * s


def _joint(a, b):
    seen, out = set(), []
    for t in a + b:
        if t.track_id not in seen:
            seen.add(t.track_id)
            out.append(t)
    return out


def _sub(a, b):
    ids = {t.track_id for t in b}
    return [t for t in a if t.track_id not in ids]


def _remove_dup(a, b):
    d = _iou_cost(a, b)
    pairs = np.where(d < 0.15)
    dupa, dupb = set(), set()
    for p, q in zip(*pairs):
        if a[p].frame_id - a[p].start_frame > b[q].frame_id - b[q].start_frame:
            dupb.add(q)
        else:
            dupa.add(p)
    return [t for i, t in enumerate(a) if i not in dupa], [t for i, t in enumerate(b) if i not in dupb]


@dataclass
class ByteParams:
    high: float = 0.6          # first-association threshold (track_thresh)
    low: float = 0.1           # lower bound for the second association
    new: float = None          # new-track threshold; None -> high + 0.1 (official)
    match: float = 0.9         # first-association cost limit
    second: bool = True        # use the second association?
    buffer: int = 30           # frames a lost track is kept
    frame_rate: int = 30       # official evaluator always passes 30

    def resolved_new(self):
        return self.high + 0.1 if self.new is None else self.new

    def as_dict(self):
        d = asdict(self)
        d["new"] = self.resolved_new()
        return d


class BYTETracker:
    def __init__(self, p: ByteParams):
        self.p = p
        self.tracked, self.lost, self.removed = [], [], []
        self.frame_id = 0
        self.max_time_lost = int(p.frame_rate / 30.0 * p.buffer)
        self.kf = KalmanFilter()
        self._next = 0

    def _new_id(self):
        self._next += 1
        return self._next

    def update(self, boxes, scores):
        """boxes: Nx4 x1y1x2y2 in image pixels; scores: N."""
        p = self.p
        self.frame_id += 1
        activated, refind, lost_now, removed_now = [], [], [], []

        keep = scores > p.high
        sec = (scores > p.low) & (scores < p.high)
        dets = [STrack(self._tlbr_to_tlwh(b), s) for b, s in zip(boxes[keep], scores[keep])]
        dets_sec = [STrack(self._tlbr_to_tlwh(b), s) for b, s in zip(boxes[sec], scores[sec])]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]

        # First association: high-score boxes
        pool = _joint(confirmed, self.lost)
        STrack.multi_predict(pool)
        cost = _fuse_score(_iou_cost(pool, dets), dets)
        m, u_track, u_det = linear_assignment(cost, p.match)
        for it, idt in m:
            t, d = pool[it], dets[idt]
            if t.state == TrackState.Tracked:
                t.update(d, self.frame_id); activated.append(t)
            else:
                t.re_activate(d, self.frame_id); refind.append(t)

        # Second association: low-score boxes
        r_tracked = [pool[i] for i in u_track if pool[i].state == TrackState.Tracked]
        if p.second:
            cost = _iou_cost(r_tracked, dets_sec)
            m, u_r, _ = linear_assignment(cost, 0.5)
            for it, idt in m:
                t, d = r_tracked[it], dets_sec[idt]
                if t.state == TrackState.Tracked:
                    t.update(d, self.frame_id); activated.append(t)
                else:
                    t.re_activate(d, self.frame_id); refind.append(t)
        else:
            u_r = np.arange(len(r_tracked))
        for it in u_r:
            t = r_tracked[it]
            if t.state != TrackState.Lost:
                t.mark_lost(); lost_now.append(t)

        # Unconfirmed tracks
        dets = [dets[i] for i in u_det]
        cost = _fuse_score(_iou_cost(unconfirmed, dets), dets)
        m, u_unc, u_det = linear_assignment(cost, 0.7)
        for it, idt in m:
            unconfirmed[it].update(dets[idt], self.frame_id); activated.append(unconfirmed[it])
        for it in u_unc:
            unconfirmed[it].mark_removed(); removed_now.append(unconfirmed[it])

        # New tracks
        for i in u_det:
            d = dets[i]
            if d.score < p.resolved_new():
                continue
            d.activate(self.kf, self.frame_id, self._new_id())
            activated.append(d)

        # Lost-track ageing
        for t in self.lost:
            if self.frame_id - t.end_frame > self.max_time_lost:
                t.mark_removed(); removed_now.append(t)

        self.tracked = [t for t in self.tracked if t.state == TrackState.Tracked]
        self.tracked = _joint(self.tracked, activated)
        self.tracked = _joint(self.tracked, refind)
        self.lost = _sub(self.lost, self.tracked)
        self.lost.extend(lost_now)
        self.lost = _sub(self.lost, self.removed)
        self.removed.extend(removed_now)
        self.tracked, self.lost = _remove_dup(self.tracked, self.lost)
        return [t for t in self.tracked if t.is_activated]

    @staticmethod
    def _tlbr_to_tlwh(b):
        r = np.asarray(b, dtype=np.float64).copy()
        r[2:] -= r[:2]
        return r


# Per-sequence buffer used by the official MOT17 evaluator.
def official_buffer(seq):
    if seq.startswith("MOT17-05") or seq.startswith("MOT17-06"):
        return 14
    if seq.startswith("MOT17-13") or seq.startswith("MOT17-14"):
        return 25
    return 30


def run_bytetrack(dets, n_frames, params: ByteParams, min_box_area=100.0):
    """dets: dict with 'frame' (1-based), 'boxes' (x1y1x2y2), 'scores'.
    Returns rows: frame, id, x, y, w, h, score."""
    trk = BYTETracker(params)
    fr = dets["frame"]
    order = np.argsort(fr, kind="stable")
    fr, bx, sc = fr[order], dets["boxes"][order], dets["scores"][order]
    starts = np.searchsorted(fr, np.arange(1, n_frames + 2))
    rows = []
    for f in range(1, n_frames + 1):
        a, b = starts[f - 1], starts[f]
        if b > a:
            out = trk.update(bx[a:b].astype(np.float64), sc[a:b].astype(np.float64))
        else:
            # The official evaluator skips the tracker when a frame has no boxes.
            continue
        for t in out:
            x, y, w, h = t.tlwh
            if w * h > min_box_area and not (w / h > 1.6):
                rows.append((f, t.track_id, x, y, w, h, t.score))
    return rows


# ----------------------------------------------------------------------------
# SORT
# ----------------------------------------------------------------------------
class _KF:
    """Minimal linear Kalman filter with the filterpy defaults used by SORT."""

    def __init__(self, dim_x, dim_z):
        self.x = np.zeros((dim_x, 1))
        self.P = np.eye(dim_x)
        self.Q = np.eye(dim_x)
        self.R = np.eye(dim_z)
        self.F = np.eye(dim_x)
        self.H = np.zeros((dim_z, dim_x))

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(self.x.shape[0]) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T


def _bbox_to_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, w * h, w / float(h)]).reshape(4, 1)


def _x_to_bbox(x):
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape(1, 4)


class _KBT:
    def __init__(self, bbox, tid):
        kf = _KF(7, 4)
        kf.F = np.array([[1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 1],
                         [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0],
                         [0, 0, 0, 0, 0, 0, 1]], dtype=float)
        kf.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
                         [0, 0, 0, 1, 0, 0, 0]], dtype=float)
        kf.R[2:, 2:] *= 10.0
        kf.P[4:, 4:] *= 1000.0
        kf.P *= 10.0
        kf.Q[-1, -1] *= 0.01
        kf.Q[4:, 4:] *= 0.01
        kf.x[:4] = _bbox_to_z(bbox)
        self.kf = kf
        self.time_since_update = 0
        self.id = tid
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(_bbox_to_z(bbox))

    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _x_to_bbox(self.kf.x)

    def state(self):
        return _x_to_bbox(self.kf.x)


def _iou_plain(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    wh = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return wh / (area_a[:, None] + area_b[None, :] - wh)


class Sort:
    def __init__(self, det_thresh=0.6, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age, self.min_hits, self.iou_t = max_age, min_hits, iou_threshold
        self.det_thresh = det_thresh
        self.trackers, self.frame_count, self._next = [], 0, 0

    def update(self, boxes, scores):
        self.frame_count += 1
        keep = scores > self.det_thresh
        dets = boxes[keep]
        trks = np.zeros((len(self.trackers), 4))
        bad = []
        for i, t in enumerate(self.trackers):
            pos = t.predict()[0]
            trks[i] = pos
            if np.any(np.isnan(pos)):
                bad.append(i)
        for i in reversed(bad):
            self.trackers.pop(i)
        trks = np.delete(trks, bad, axis=0)

        matched, um_dets = np.empty((0, 2), dtype=int), list(range(len(dets)))
        if len(trks) and len(dets):
            iou = _iou_plain(dets, trks)
            r, c = linear_sum_assignment(-iou)
            pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= self.iou_t]
            matched = np.array(pairs, dtype=int).reshape(-1, 2)
            um_dets = [d for d in range(len(dets)) if d not in set(matched[:, 0])]
        for d, t in matched:
            self.trackers[t].update(dets[d])
        for d in um_dets:
            self._next += 1
            self.trackers.append(_KBT(dets[d], self._next))

        out = []
        for i in range(len(self.trackers) - 1, -1, -1):
            t = self.trackers[i]
            b = t.state()[0]
            if t.time_since_update < 1 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                out.append((b, t.id))
            if t.time_since_update > self.max_age:
                self.trackers.pop(i)
        return out


def run_sort(dets, n_frames, det_thresh=0.6, min_box_area=100.0):
    trk = Sort(det_thresh)
    fr = dets["frame"]
    order = np.argsort(fr, kind="stable")
    fr, bx, sc = fr[order], dets["boxes"][order], dets["scores"][order]
    starts = np.searchsorted(fr, np.arange(1, n_frames + 2))
    rows = []
    for f in range(1, n_frames + 1):
        a, b = starts[f - 1], starts[f]
        if b <= a:
            continue
        for box, tid in trk.update(bx[a:b].astype(float), sc[a:b].astype(float)):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            if w * h > min_box_area and not (w / h > 1.6):
                rows.append((f, int(tid), x1, y1, w, h, 1.0))
    return rows


def write_mot(path, rows):
    with open(path, "w") as f:
        for fr, tid, x, y, w, h, s in rows:
            f.write(f"{fr},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.3f},-1,-1,-1\n")
