"""High-level steps used by the notebooks.

Variant names:  'clean'  original MOT17 JPEG frames
                'LL'     x265 lossless (only the YUV 4:2:0 round trip)
                'qp22' ... 'qp42'  x265 constant QP
A post-filter adds a suffix, e.g. 'qp37+deblock'.
"""
import os
import time
import numpy as np
import pandas as pd

from .common import SEQS, QPS, read_seqinfo, val_half, save_dets, load_dets, save_json, load_json
from .encode import encode_seq, frames_from_video, frames_from_jpg
from .evaluate import trackeval_score, detection_ap50, val_length
from .trackers import ByteParams, run_bytetrack, run_sort, write_mot, official_buffer

VARIANTS = ["clean", "LL"] + [f"qp{q}" for q in QPS]


def variant_qp(v):
    base = v.split("+")[0]
    return {"clean": 0, "LL": 0}.get(base, int(base[2:]) if base.startswith("qp") else None)


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------
def encode_variant(P, variant, preset="medium", seqs=SEQS):
    """Encode every sequence for one variant; returns a table of rate figures."""
    assert variant != "clean"
    qp = "LL" if variant == "LL" else int(variant[2:])
    rows = []
    for seq in seqs:
        out = os.path.join(P.videos, variant, seq + ".mp4")
        meta = out.replace(".mp4", ".json")
        if os.path.exists(meta) and os.path.exists(out):
            rows.append(load_json(meta)); continue
        t0 = time.time()
        r = encode_seq(os.path.join(P.mot_train, seq), out, qp, preset=preset)
        r["encode_s"] = time.time() - t0
        save_json(meta, r)
        print(f"  {variant} {seq}: {r['kbps']:.0f} kbps, PSNR-Y {r['psnr_y']:.2f} dB, {r['encode_s']:.0f} s")
        rows.append(r)
    return pd.DataFrame(rows)


def rate_table(P, variants=None, seqs=SEQS):
    rows = []
    for v in variants or VARIANTS[1:]:
        for seq in seqs:
            p = os.path.join(P.videos, v, seq + ".json")
            if os.path.exists(p):
                r = load_json(p); r["variant"] = v; rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Detection (GPU)
# ----------------------------------------------------------------------------
def frames_for(P, variant, seq, vf=None):
    base = variant.split("+")[0]
    seq_dir = os.path.join(P.mot_train, seq)
    if base == "clean":
        return frames_from_jpg(seq_dir)
    info = read_seqinfo(seq_dir)
    return frames_from_video(os.path.join(P.videos, base, seq + ".mp4"), info["width"], info["height"], vf=vf)


def detect_variant(P, detector, variant, filt=None, vf=None, seqs=SEQS, overwrite=False):
    """variant: name to save under (e.g. 'qp37+deblock'). The frames come from the
    base name before '+'. filt: Python filter on the GPU; vf: ffmpeg filter at decode."""
    for seq in seqs:
        out = os.path.join(P.dets, variant, seq + ".npz")
        if os.path.exists(out) and not overwrite:
            continue
        info = read_seqinfo(os.path.join(P.mot_train, seq))
        _, length, _ = val_half(info["length"])
        r = detector.run(frames_for(P, variant, seq, vf=vf), n_frames=length, filt=filt, desc=f"{variant} {seq}")
        assert r["n_frames"] == length, f"{seq}: got {r['n_frames']} frames, expected {length}"
        save_dets(out, r["frame"], r["boxes"], r["scores"],
                  extra={"ms_filter": np.float32(r["ms_filter"]), "ms_detect": np.float32(r["ms_detect"])})
        print(f"  saved {variant} {seq}: {len(r['scores'])} boxes, "
              f"{r['ms_detect']:.1f} ms/frame detect, {r['ms_filter']:.1f} ms/frame filter")


def load_variant_dets(P, variant, seqs=SEQS):
    return {s: load_dets(os.path.join(P.dets, variant, s + ".npz")) for s in seqs}


def timing_table(P, variants, seqs=SEQS):
    rows = []
    for v in variants:
        for s in seqs:
            p = os.path.join(P.dets, v, s + ".npz")
            if os.path.exists(p):
                d = load_dets(p)
                rows.append({"variant": v, "seq": s, "ms_detect": float(d["ms_detect"]),
                             "ms_filter": float(d["ms_filter"])})
    df = pd.DataFrame(rows)
    return df.groupby("variant")[["ms_detect", "ms_filter"]].mean() if len(df) else df


# ----------------------------------------------------------------------------
# Tracking (CPU) and scoring
# ----------------------------------------------------------------------------
def track_variant(P, variant, tracker="byte", params=None, params_by_seq=None, tag=None, seqs=SEQS,
                  out_root=None):
    """tracker: 'byte' or 'sort'. params: ByteParams applied to all sequences
    (buffer follows the official per-sequence rule unless params_by_seq is given).
    Returns the folder with <seq>.txt results."""
    tag = tag or tracker
    out_dir = os.path.join(out_root or P.tracks, variant, tag)
    os.makedirs(out_dir, exist_ok=True)
    dets = load_variant_dets(P, variant, seqs)
    for seq in seqs:
        n = val_length(P.gt_root, seq)
        if tracker == "sort":
            rows = run_sort(dets[seq], n, det_thresh=(params.high if params else 0.6))
        else:
            if params_by_seq and seq in params_by_seq:
                p = params_by_seq[seq]
            else:
                base = params or ByteParams()
                p = ByteParams(**{**base.__dict__, "buffer": official_buffer(seq)})
            rows = run_bytetrack(dets[seq], n, p)
        write_mot(os.path.join(out_dir, seq + ".txt"), rows)
    return out_dir


def score(P, results_dir, seqs=SEQS):
    return trackeval_score(P.gt_root, results_dir, seqs)


def evaluate_run(P, variant, tracker="byte", params=None, tag=None, seqs=SEQS, per_seq=False):
    d = track_variant(P, variant, tracker, params, tag=tag, seqs=seqs)
    res = score(P, d, seqs)
    if per_seq:
        return res
    return res["COMBINED"]


def ap50(P, variant, seqs=SEQS):
    return detection_ap50(P.gt_root, load_variant_dets(P, variant, seqs), seqs)


def results_row(P, variant, tracker, metrics, rate=None, extra=None):
    row = {"variant": variant, "qp": variant_qp(variant), "tracker": tracker, **metrics}
    if rate is not None:
        row.update(rate)
    if extra:
        row.update(extra)
    return row


def mean_rate(P, variant, seqs=SEQS):
    """Frame-weighted mean kbps and bpp, and mean PSNR, over the val half."""
    base = variant.split("+")[0]
    if base == "clean":
        return {"kbps": np.nan, "bpp": np.nan, "psnr_y": np.nan}
    df = rate_table(P, [base], seqs)
    w = df["frames"].values
    return {"kbps": float(np.average(df["kbps"], weights=w)),
            "bpp": float(np.average(df["bpp"], weights=w)),
            "psnr_y": float(np.mean(df["psnr_y"].replace(np.inf, np.nan)))}
