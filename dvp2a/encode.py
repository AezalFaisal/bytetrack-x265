"""x265 encoding of the MOT17 val half, plus frame readers."""
import os
import re
import subprocess
import numpy as np
import cv2

from .common import read_seqinfo, val_half


def _run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + " ".join(cmd) + "\n" + p.stderr[-2000:])
    return p


def encode_seq(seq_dir, out_path, qp, preset="medium", threads=0, keyint=30):
    """Encode the val half of one sequence. qp=int for constant QP, or 'LL'
    for x265 lossless (shows the cost of YUV 4:2:0 conversion alone).
    Returns a dict with bytes, kbps, bpp and luma PSNR."""
    info = read_seqinfo(seq_dir)
    first, length, _ = val_half(info["length"])
    fps = info["fps"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    xp = "lossless=1" if qp == "LL" else f"qp={int(qp)}"
    # Fixed GOP: one I-frame every `keyint` frames, no scene-cut I-frames, closed GOP.
    # This keeps the frame-type pattern identical across sequences, so bitrates compare.
    xp += f":keyint={keyint}:min-keyint={keyint}:scenecut=0:open-gop=0:log-level=error"
    if threads:
        xp += f":pools={threads}"
    src = ["-framerate", str(fps), "-start_number", str(first),
           "-i", os.path.join(seq_dir, "img1", "%06d.jpg"), "-frames:v", str(length)]
    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *src,
          "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", preset,
          "-x265-params", xp, "-tag:v", "hvc1", out_path])
    nbytes = os.path.getsize(out_path)
    kbps = nbytes * 8 * fps / length / 1000.0
    bpp = nbytes * 8 / (length * info["width"] * info["height"])
    psnr = luma_psnr(seq_dir, out_path)
    return {"seq": info["name"], "qp": qp, "keyint": keyint, "frames": length, "fps": fps,
            "bytes": nbytes, "kbps": kbps, "bpp": bpp, "psnr_y": psnr}


def luma_psnr(seq_dir, video_path):
    """Average Y-PSNR of decoded video against the source val frames (in YUV 4:2:0)."""
    info = read_seqinfo(seq_dir)
    first, length, _ = val_half(info["length"])
    p = _run(["ffmpeg", "-hide_banner", "-i", video_path,
              "-framerate", str(info["fps"]), "-start_number", str(first),
              "-i", os.path.join(seq_dir, "img1", "%06d.jpg"), "-frames:v", str(length),
              "-lavfi", "[1:v]format=yuv420p[ref];[0:v]format=yuv420p[dis];[dis][ref]psnr",
              "-f", "null", "-"])
    m = re.search(r"PSNR y:([\d\.]+|inf)", p.stderr)
    if not m:
        return None
    return float("inf") if m.group(1) == "inf" else float(m.group(1))


def frames_from_video(video_path, width, height, vf=None):
    """Yield decoded BGR frames (uint8) through an ffmpeg pipe.
    vf: optional ffmpeg filter applied after decoding (e.g. a deblocking filter)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video_path]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * height * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        p.stdout.close()
        p.wait()


def frames_from_jpg(seq_dir):
    """Yield the clean val-half frames (BGR) in order."""
    info = read_seqinfo(seq_dir)
    first, length, _ = val_half(info["length"])
    for k in range(length):
        yield cv2.imread(os.path.join(seq_dir, "img1", f"{first + k:06d}.jpg"))


def decode_ms_per_frame(video_path, vf=None, repeat=3):
    """Wall time of decoding (and filtering) one video, in ms per frame, on the CPU.
    Single-threaded and the best of `repeat` runs, so the numbers are comparable."""
    import time
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", video_path]
    if vf:
        cmd += ["-filter_threads", "1", "-vf", vf]
    cmd += ["-f", "null", "-"]
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        _run(cmd)
        times.append(time.perf_counter() - t0)
    dt = min(times)
    p = _run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
              "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video_path])
    n = int(p.stdout.strip())
    return 1000.0 * dt / n
