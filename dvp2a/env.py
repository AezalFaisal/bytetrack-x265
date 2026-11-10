"""One-call environment setup for Google Colab (or any Linux GPU machine).

Everything slow is cached on Google Drive, so a new session only re-links it.
"""
import os
import re
import subprocess
import sys

BYTETRACK_GIT = "https://github.com/ifzhang/ByteTrack.git"
TRACKEVAL_GIT = "https://github.com/JonathonLuiten/TrackEval.git"
ABLATION_GDRIVE_ID = "1iqhM-6V_r1FpOlOzrdP_Ejshgk0DxOob"   # bytetrack_ablation.pth.tar
MOT17_URL = "https://motchallenge.net/data/MOT17.zip"


class Paths:
    def __init__(self, root, work="/content/work", run_tag="gop30"):
        self.root = root                                   # on Drive (kept)
        self.work = work                                   # local disk (fast, lost on reset)
        self.weights = os.path.join(root, "weights", "bytetrack_ablation.pth.tar")
        self.mot_tar = os.path.join(root, "data", "MOT17_train_FRCNN.tar")
        self.mot_train = os.path.join(work, "MOT17", "train")
        self.gt_root = os.path.join(root, "gt")
        # Each run_tag keeps its own videos, detections and results, so the
        # fixed-GOP rerun never mixes with the first (default-GOP) pilot run.
        self.run_tag = run_tag
        self.old_dets = os.path.join(root, "cache", "dets")          # pilot run
        self.dets = os.path.join(root, "cache", run_tag, "dets")
        self.videos = os.path.join(root, "cache", run_tag, "videos")
        self.results = os.path.join(root, "results", run_tag)
        self.tracks = os.path.join(self.results, "tracks")
        self.bytetrack = os.path.join(work, "ByteTrack")
        self.trackeval = os.path.join(work, "TrackEval")


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}")
    return r.returncode


def _patch_numpy_aliases(folder):
    """Old code uses np.float / np.int / np.bool, removed in NumPy 1.24."""
    pat = re.compile(r"\bnp\.(float|int|bool)\b(?!\d|_)")
    for dp, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith(".py"):
                p = os.path.join(dp, fn)
                s = open(p).read()
                s2 = pat.sub(lambda m: m.group(1), s)
                if s2 != s:
                    open(p, "w").write(s2)


def setup(root, work="/content/work", need_detector=True, run_tag="gop30"):
    P = Paths(root, work, run_tag)
    for d in [P.work, os.path.dirname(P.weights), os.path.dirname(P.mot_tar),
              P.dets, P.videos, P.results, P.tracks]:
        os.makedirs(d, exist_ok=True)

    # Python packages (light; the tracker code here does not need them, the detector does)
    if need_detector:
        sh(f"{sys.executable} -m pip install -q loguru thop gdown lap")

    # Code repositories
    if not os.path.isdir(P.trackeval):
        sh(f"git clone -q --depth 1 {TRACKEVAL_GIT} {P.trackeval}")
        _patch_numpy_aliases(P.trackeval)
    if P.trackeval not in sys.path:
        sys.path.insert(0, P.trackeval)
    if need_detector and not os.path.isdir(P.bytetrack):
        sh(f"git clone -q --depth 1 {BYTETRACK_GIT} {P.bytetrack}")
        _patch_numpy_aliases(P.bytetrack)

    # Weights
    if need_detector and not os.path.exists(P.weights):
        sh(f"gdown {ABLATION_GDRIVE_ID} -O '{P.weights}'")

    # MOT17 train, FRCNN copies only (images are the same for all three detectors)
    if not os.path.isdir(P.mot_train):
        if not os.path.exists(P.mot_tar):
            z = os.path.join(P.work, "MOT17.zip")
            sh(f"wget -q --show-progress -O {z} {MOT17_URL}")
            sh(f"cd {P.work} && unzip -q {z} 'MOT17/train/*FRCNN*'")
            os.remove(z)
            sh(f"cd {P.work} && tar -cf '{P.mot_tar}' MOT17")
        else:
            sh(f"cd {P.work} && tar -xf '{P.mot_tar}'")

    # Val-half ground truth for TrackEval
    if not os.path.exists(os.path.join(P.gt_root, "seqmaps", "MOT17-val.txt")):
        from .evaluate import build_val_gt
        build_val_gt(P.mot_train, P.gt_root)
    # Clean frames are not coded, so their detections do not depend on the GOP.
    import shutil
    old_clean = os.path.join(P.old_dets, "clean")
    new_clean = os.path.join(P.dets, "clean")
    if os.path.isdir(old_clean) and not os.path.isdir(new_clean):
        shutil.copytree(old_clean, new_clean)
    print(f"Setup done. Run tag: {run_tag}")
    return P
