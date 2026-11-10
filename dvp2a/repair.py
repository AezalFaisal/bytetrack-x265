"""Training-free repairs.

(a) QP-aware score thresholds for ByteTrack, tuned with leave-one-sequence-out.
(b) Decoder-side post-filter: the FFmpeg deblocking filter, applied to the
    decoded frames before detection.
"""
import itertools
import os
import numpy as np
import pandas as pd

from .common import SEQS
from .evaluate import trackeval_score, combine
from .trackers import ByteParams, official_buffer
from . import pipeline as pl

DEBLOCK_VF = "deblock=filter=strong:block=8"

# Search grid for repair (a). 'new' is the threshold to start a new track.
GRID_HIGH = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
GRID_LOW = [0.05, 0.10, 0.20]
GRID_NEW_GAP = [0.0, 0.1]          # new = high + gap (official gap is 0.1)


def grid():
    for h, l, g in itertools.product(GRID_HIGH, GRID_LOW, GRID_NEW_GAP):
        if l < h:
            yield ByteParams(high=h, low=l, new=round(h + g, 3))


def _key(p):
    return f"h{p.high:.2f}_l{p.low:.2f}_n{p.resolved_new():.2f}"


def sweep(P, variant, seqs=SEQS, metric="HOTA", verbose=True):
    """Track and score every grid point once. Returns {key: (params, raw per-seq counts)}."""
    out = {}
    cfgs = list(grid())
    for i, p in enumerate(cfgs):
        k = _key(p)
        d = pl.track_variant(P, variant, "byte", params=p, tag=f"grid/{k}", seqs=seqs,
                             out_root=os.path.join(P.work, "grid_tracks"))
        _, raw = trackeval_score(P.gt_root, d, seqs, return_raw=True)
        out[k] = (p, raw)
        if verbose and (i + 1) % 10 == 0:
            print(f"  {variant}: {i + 1}/{len(cfgs)} grid points done", flush=True)
    return out


def loso(sweep_out, seqs=SEQS, metric="HOTA"):
    """Leave-one-sequence-out: for each held-out sequence, pick the grid point that
    is best on the other six, then score it on the held-out one.
    Returns (combined metrics over held-out results, table of choices, raw counts)."""
    choices, held_raw = [], {}
    for s in seqs:
        train = [t for t in seqs if t != s]
        best_k = max(sweep_out, key=lambda k: combine(sweep_out[k][1], train)[metric])
        p, raw = sweep_out[best_k]
        held_raw[s] = raw[s]
        choices.append({"held_out": s, "high": p.high, "low": p.low, "new": p.resolved_new(),
                        "train_" + metric: combine(raw, train)[metric],
                        "test_" + metric: combine(raw, [s])[metric]})
    return combine(held_raw, seqs), pd.DataFrame(choices), held_raw


def best_on_all(sweep_out, seqs=SEQS, metric="HOTA"):
    """Grid point that is best on all sequences (for the final per-QP rule only;
    never used to report a test number)."""
    k = max(sweep_out, key=lambda k: combine(sweep_out[k][1], seqs)[metric])
    return sweep_out[k][0]


def per_seq_metric(raw, seqs=SEQS, metric="HOTA"):
    return {s: combine(raw, [s])[metric] for s in seqs}


# ----------------------------------------------------------------------------
# Statistics across the seven sequences
# ----------------------------------------------------------------------------
def paired_test(a, b):
    """a, b: dict seq -> metric. Returns mean difference (b - a), how many
    sequences improved, and the Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon
    seqs = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in seqs])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"mean_diff": float(d.mean()), "improved": int((d > 0).sum()), "n": len(d), "p_wilcoxon": p}
