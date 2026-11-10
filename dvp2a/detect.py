"""YOLOX-X detector from the ByteTrack ablation model.

Runs once per input version and stores every box with score >= 0.01
(the same --conf used by the official tools/track.py). All tracker
variants later read these stored boxes, so tracking needs no GPU.
"""
import os
import sys
import time
import numpy as np
import cv2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preproc(img, size):
    """Same resize, pad and normalise as yolox.data.data_augment.preproc."""
    padded = np.ones((size[0], size[1], 3), dtype=np.float32) * 114.0
    r = min(size[0] / img.shape[0], size[1] / img.shape[1])
    rs = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)),
                    interpolation=cv2.INTER_LINEAR).astype(np.float32)
    padded[: rs.shape[0], : rs.shape[1]] = rs
    padded = padded[:, :, ::-1] / 255.0
    padded = (padded - MEAN) / STD
    return np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32), r


class Detector:
    def __init__(self, bytetrack_dir, ckpt_path, fp16=True, conf=0.01, nms=0.7):
        import torch
        if bytetrack_dir not in sys.path:
            sys.path.insert(0, bytetrack_dir)
        from yolox.exp import get_exp
        from yolox.utils import fuse_model, postprocess
        self.torch, self.postprocess = torch, postprocess
        exp = get_exp(os.path.join(bytetrack_dir, "exps/example/mot/yolox_x_ablation.py"), None)
        self.size = exp.test_size            # (800, 1440)
        self.num_classes = exp.num_classes
        self.conf, self.nms, self.fp16 = conf, nms, fp16
        model = exp.get_model()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model = fuse_model(model.cuda().eval())
        self.model = model.half() if fp16 else model
        for _ in range(3):  # warm-up, so timing is not skewed by CUDA start-up
            self(np.zeros((1080, 1920, 3), np.uint8))

    def __call__(self, img):
        torch = self.torch
        x, r = preproc(img, self.size)
        t = torch.from_numpy(x).unsqueeze(0).cuda()
        t = t.half() if self.fp16 else t
        with torch.no_grad():
            out = self.model(t)
            out = self.postprocess(out, self.num_classes, self.conf, self.nms)[0]
        if out is None:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        out = out.float().cpu().numpy()
        boxes = out[:, :4] / r
        scores = out[:, 4] * out[:, 5]
        return boxes.astype(np.float32), scores.astype(np.float32)

    def run(self, frames, n_frames=None, filt=None, desc=""):
        """frames: iterator of BGR images. filt: optional function applied to
        each frame before detection (decoder-side post-filter).
        Returns dict for save_dets, plus timing in ms per frame."""
        torch = self.torch
        F, B, S = [], [], []
        t_filter, t_det = 0.0, 0.0
        k = 0
        for k, img in enumerate(frames, start=1):
            if filt is not None:
                t0 = time.perf_counter()
                img = filt(img)
                torch.cuda.synchronize()
                t_filter += time.perf_counter() - t0
            t0 = time.perf_counter()
            b, s = self(img)
            torch.cuda.synchronize()
            t_det += time.perf_counter() - t0
            F.append(np.full(len(s), k, np.int32)); B.append(b); S.append(s)
            if k % 200 == 0:
                print(f"  {desc} frame {k}/{n_frames or '?'}", flush=True)
        n = max(k, 1)
        return {"frame": np.concatenate(F) if F else np.zeros(0, np.int32),
                "boxes": np.concatenate(B) if B else np.zeros((0, 4), np.float32),
                "scores": np.concatenate(S) if S else np.zeros(0, np.float32),
                "n_frames": k,
                "ms_filter": 1000 * t_filter / n, "ms_detect": 1000 * t_det / n}
