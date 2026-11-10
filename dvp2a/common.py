"""Shared settings and MOT17 helpers for the 2a study."""
import configparser
import json
import os
import numpy as np

SEQS = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
        "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
QPS = [22, 27, 32, 37, 42]
STATIC_CAM = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]


def read_seqinfo(seq_dir):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(seq_dir, "seqinfo.ini"))
    s = cp["Sequence"]
    return {"name": s["name"], "fps": float(s["frameRate"]), "length": int(s["seqLength"]),
            "width": int(s["imWidth"]), "height": int(s["imHeight"]), "ext": s.get("imExt", ".jpg")}


def val_half(n):
    """Second-half split used by ByteTrack (tools/convert_mot17_to_coco.py).
    Returns (first original frame number, number of val frames, offset).
    Val frame k (1-based) == original frame k + offset."""
    first0 = n // 2 + 1            # 0-based index of first val image
    last0 = n - 1
    length = last0 - first0 + 1
    return first0 + 1, length, first0


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_dets(path, frames, boxes, scores, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, frame=np.asarray(frames, np.int32),
                        boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
                        scores=np.asarray(scores, np.float32), **(extra or {}))


def load_dets(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}
