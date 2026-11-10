"""Scoring: TrackEval (HOTA, DetA, AssA, MOTA, IDF1) and detection AP50."""
import os
import shutil
import numpy as np

from .common import SEQS, read_seqinfo, val_half

# Classes in MOT17 ground truth
PED = 1
IGNORE_CLASSES = {2, 7, 8, 12}   # person on vehicle, static person, distractor, reflection


def build_val_gt(mot_train_dir, gt_root, seqs=SEQS):
    """Write TrackEval-style ground truth for the val half.
    Layout: gt_root/MOT17-val/<seq>/{gt/gt.txt, seqinfo.ini} and a seqmap."""
    bench = os.path.join(gt_root, "MOT17-val")
    for seq in seqs:
        src = os.path.join(mot_train_dir, seq)
        info = read_seqinfo(src)
        first, length, off = val_half(info["length"])
        gt = np.loadtxt(os.path.join(src, "gt", "gt.txt"), delimiter=",")
        gt = gt[(gt[:, 0] - 1 >= off) & (gt[:, 0] - 1 <= info["length"] - 1)]
        gt[:, 0] -= off
        dst = os.path.join(bench, seq)
        os.makedirs(os.path.join(dst, "gt"), exist_ok=True)
        with open(os.path.join(dst, "gt", "gt.txt"), "w") as f:
            for r in gt:
                f.write("{:d},{:d},{:d},{:d},{:d},{:d},{:d},{:d},{:.6f}\n".format(
                    int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]),
                    int(r[6]), int(r[7]), r[8]))
        with open(os.path.join(dst, "seqinfo.ini"), "w") as f:
            f.write("[Sequence]\nname={}\nimDir=img1\nframeRate={}\nseqLength={}\n"
                    "imWidth={}\nimHeight={}\nimExt=.jpg\n".format(
                        seq, int(info["fps"]), length, info["width"], info["height"]))
    os.makedirs(os.path.join(gt_root, "seqmaps"), exist_ok=True)
    with open(os.path.join(gt_root, "seqmaps", "MOT17-val.txt"), "w") as f:
        f.write("name\n" + "\n".join(seqs) + "\n")


def val_length(gt_root, seq):
    import configparser
    cp = configparser.ConfigParser()
    cp.read(os.path.join(gt_root, "MOT17-val", seq, "seqinfo.ini"))
    return int(cp["Sequence"]["seqLength"])


def trackeval_score(gt_root, results_dir, seqs=SEQS, tmp_root=None, return_raw=False):
    """results_dir holds <seq>.txt in MOT format. Returns dict seq -> metrics,
    plus 'COMBINED'. Needs TrackEval on sys.path."""
    import trackeval
    tmp_root = tmp_root or os.path.join(os.path.dirname(results_dir.rstrip("/")), "_te_tmp")
    name = "run"
    tdir = os.path.join(tmp_root, "MOT17-val", name, "data")
    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)
    os.makedirs(tdir)
    for s in seqs:
        src = os.path.join(results_dir, s + ".txt")
        dst = os.path.join(tdir, s + ".txt")
        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            open(dst, "w").close()
    seqmap = os.path.join(tmp_root, "seqmap.txt")
    with open(seqmap, "w") as f:
        f.write("name\n" + "\n".join(seqs) + "\n")

    ecfg = trackeval.Evaluator.get_default_eval_config()
    ecfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                 "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                 "PLOT_CURVES": False, "DISPLAY_LESS_PROGRESS": True})
    dcfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dcfg.update({"GT_FOLDER": gt_root, "TRACKERS_FOLDER": tmp_root, "BENCHMARK": "MOT17",
                 "SPLIT_TO_EVAL": "val", "TRACKERS_TO_EVAL": [name], "SEQMAP_FILE": seqmap,
                 "PRINT_CONFIG": False, "SKIP_SPLIT_FOL": False})
    mcfg = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}
    evaluator = trackeval.Evaluator(ecfg)
    metrics = [trackeval.metrics.HOTA(mcfg), trackeval.metrics.CLEAR(mcfg),
               trackeval.metrics.Identity(mcfg)]
    res, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(dcfg)], metrics)
    raw = res["MotChallenge2DBox"][name]
    out, keep = {}, {}
    for key, v in raw.items():
        r = v["pedestrian"]
        if key != "COMBINED_SEQ":
            keep[key] = {f: np.asarray(r["HOTA"][f], dtype=float) for f in
                         ["HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA", "LocA"]}
            keep[key].update({f: float(r["CLEAR"][f]) for f in ["CLR_TP", "CLR_FN", "CLR_FP", "IDSW"]})
            keep[key].update({f: float(r["Identity"][f]) for f in ["IDTP", "IDFN", "IDFP"]})
        out["COMBINED" if key == "COMBINED_SEQ" else key] = {
            "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
            "DetA": 100 * float(np.mean(r["HOTA"]["DetA"])),
            "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
            "LocA": 100 * float(np.mean(r["HOTA"]["LocA"])),
            "MOTA": 100 * float(r["CLEAR"]["MOTA"]),
            "IDF1": 100 * float(r["Identity"]["IDF1"]),
            "IDSW": int(r["CLEAR"]["IDSW"]),
            "FP": int(r["CLEAR"]["CLR_FP"]),
            "FN": int(r["CLEAR"]["CLR_FN"]),
        }
    shutil.rmtree(tmp_root, ignore_errors=True)
    return (out, keep) if return_raw else out


def combine(raw, seqs):
    """Combined metrics over any subset of sequences, using TrackEval's own rules.
    Lets us score leave-one-out folds without re-running TrackEval."""
    tp = sum(raw[s]["HOTA_TP"] for s in seqs)
    fn = sum(raw[s]["HOTA_FN"] for s in seqs)
    fp = sum(raw[s]["HOTA_FP"] for s in seqs)
    ass = sum(raw[s]["AssA"] * raw[s]["HOTA_TP"] for s in seqs) / np.maximum(1e-10, tp)
    det = tp / np.maximum(1, tp + fn + fp)
    hota = np.sqrt(det * ass)
    c = {f: sum(raw[s][f] for s in seqs) for f in ["CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "IDTP", "IDFN", "IDFP"]}
    mota = (c["CLR_TP"] - c["CLR_FP"] - c["IDSW"]) / max(1.0, c["CLR_TP"] + c["CLR_FN"])
    idf1 = c["IDTP"] / max(1.0, c["IDTP"] + 0.5 * c["IDFP"] + 0.5 * c["IDFN"])
    return {"HOTA": 100 * float(np.mean(hota)), "DetA": 100 * float(np.mean(det)),
            "AssA": 100 * float(np.mean(ass)), "MOTA": 100 * mota, "IDF1": 100 * idf1,
            "IDSW": int(c["IDSW"])}


# ----------------------------------------------------------------------------
# Detection AP at IoU 0.5 (pedestrians, MOT17 ignore rules)
# ----------------------------------------------------------------------------
def _iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter)


def detection_ap50(gt_root, dets_by_seq, seqs=SEQS, min_score=0.0, return_curve=False):
    """AP at IoU 0.5 pooled over sequences. Valid GT: class 1 with flag 1.
    A detection that hits only an ignore box (other classes, or flag 0) is dropped."""
    all_scores, all_tp, n_pos = [], [], 0
    for seq in seqs:
        gt = np.loadtxt(os.path.join(gt_root, "MOT17-val", seq, "gt", "gt.txt"), delimiter=",", ndmin=2)
        d = dets_by_seq[seq]
        keep = d["scores"] >= min_score
        fr, bx, sc = d["frame"][keep], d["boxes"][keep], d["scores"][keep]
        for f in np.unique(np.concatenate([gt[:, 0].astype(int), fr])):
            g = gt[gt[:, 0] == f]
            valid = (g[:, 7] == PED) & (g[:, 6] == 1)
            ign = ~valid
            gv = g[valid][:, 2:6].copy(); gv[:, 2:] += gv[:, :2]
            gi = g[ign][:, 2:6].copy(); gi[:, 2:] += gi[:, :2]
            n_pos += len(gv)
            m = fr == f
            if not np.any(m):
                continue
            b, s = bx[m], sc[m]
            o = np.argsort(-s)
            b, s = b[o], s[o]
            iou_v = _iou_xyxy(b, gv)
            iou_i = _iou_xyxy(b, gi)
            used = np.zeros(len(gv), bool)
            for k in range(len(b)):
                if len(gv):
                    cand = np.where(~used)[0]
                    if len(cand):
                        j = cand[np.argmax(iou_v[k, cand])]
                        if iou_v[k, j] >= 0.5:
                            used[j] = True
                            all_scores.append(s[k]); all_tp.append(1)
                            continue
                if len(gi) and iou_i[k].max() >= 0.5:
                    continue  # ignored
                all_scores.append(s[k]); all_tp.append(0)
    if n_pos == 0 or not all_scores:
        return 0.0
    o = np.argsort(-np.asarray(all_scores), kind="stable")
    tp = np.asarray(all_tp)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_pos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])) * 100
    if return_curve:
        return ap, rec, prec, np.asarray(all_scores)[o]
    return ap
