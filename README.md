# ByteTrack under x265 compression

Code for the 2102665 Digital Video Processing term project (Track 2a, Level B), Chulalongkorn University, semester 1/2026. Author: Faisal Hameed (6971025421).

The project measures how much of ByteTrack's accuracy on MOT17 survives when the video is coded with x265 at constant QP 22 to 42, splits the loss into detection and association with HOTA, and tests two training-free repairs: QP-aware score thresholds and an FFmpeg deblocking filter after decoding.

## Repository layout

```
dvp2a/            Python package used by the notebooks
  common.py       sequence list, val-half split, saving and loading detections
  env.py          one-call setup: tools, data, weights, ground truth
  encode.py       x265 encoding with a fixed GOP, bitrate, luma PSNR, frame readers
  detect.py       YOLOX-X detector from the ByteTrack ablation model
  trackers.py     ByteTrack with adjustable thresholds, and SORT
  evaluate.py     TrackEval scoring (HOTA, DetA, AssA, MOTA, IDF1) and detection AP50
  repair.py       QP-aware thresholds (leave-one-sequence-out), deblocking, paired tests
  pipeline.py     the steps the notebooks call
  analysis.py     knee point, loss split, figures
notebooks/        01 baseline, 02 compression sweep, 03 repairs and ablation
results/          metric files of every reported run
```

## Environment

Google Colab with a T4 GPU, Python 3.13 and PyTorch with CUDA. FFmpeg with libx265 is already on Colab. The other packages are listed in `requirements.txt`; the notebooks install the ones Colab lacks. TrackEval and the ByteTrack code are cloned at run time, and `env.py` patches their old NumPy aliases (`np.float`, `np.int`, `np.bool`).

## Data and weights

Nothing large is stored in this repository. On the first run `env.setup()` downloads:

- MOT17 from https://motchallenge.net/data/MOT17.zip and keeps only the FRCNN copies of the seven training sequences (licence CC BY-NC-SA 3.0)
- the ByteTrack ablation weights (`bytetrack_ablation.pth.tar`) from the authors' Google Drive link in the ByteTrack README

Both are cached in the Drive folder, so later sessions skip the download.

## How to run

1. In Google Drive, create the folder `MyDrive/DVP2a`.
2. Either upload a zip of the `dvp2a/` folder as `DVP2a/dvp2a_code.zip`, or set `REPO_URL` in the first cell of each notebook to this repository.
3. Open the notebooks in Colab and run them in order.

| Notebook | Runtime | Produces | Time on a T4 |
|---|---|---|---|
| 01_setup_and_baseline | GPU | Table I (E1, reproduction) | about 40 min the first time, mostly the MOT17 download |
| 02_compression_sweep | Part A CPU, Part B GPU, Part C CPU | E2 and E3 tables, rate and loss-split figures | encoding about 1.5 to 2 h, detection about 45 min |
| 03_repairs_and_ablation | Part A GPU, Parts B and C CPU | E4 to E6 ablation, paired tests, run times | deblocking and detection about 40 min, threshold search 2 to 3 h |

Every step saves its output and skips work that is already done, so a notebook can be stopped and started again from the top.

## Settings of every run

| Item | Setting |
|---|---|
| Test data | second half of MOT17-02, 04, 05, 09, 10, 11, 13 (FRCNN), 2,652 frames, ByteTrack half split |
| Detector | YOLOX-X ablation weights, input 800 x 1440, fp16, confidence 0.01, NMS 0.7, run once per input |
| ByteTrack | high 0.6, low 0.1, new track 0.7, match 0.9, buffer 30 (14 for MOT17-05, 25 for MOT17-13), as in the official evaluator |
| SORT | same detections, threshold 0.6, max age 30, min hits 3, IoU 0.3 |
| Encoder | FFmpeg libx265, preset medium, constant QP 22, 27, 32, 37, 42, plus lossless; keyint = min-keyint = 30, scenecut = 0, closed GOP |
| Post-filter | FFmpeg `deblock=filter=strong:block=8` on the decoded frames |
| Threshold search | high 0.30 to 0.70 in steps of 0.05, low 0.05, 0.10, 0.20, new-track gap 0 or 0.1; chosen by leave-one-sequence-out |
| Statistics | Wilcoxon signed-rank test over the seven sequences |
| Seeds | none needed: detections are computed once and stored, so tracking runs repeat exactly |

## Credits

The ByteTrack tracker logic in `dvp2a/trackers.py` follows the official code by Zhang et al. (MIT licence), and `dvp2a/kalman_filter.py` is taken from that repository. The SORT logic follows Bewley et al. as packaged in the ByteTrack repository. TrackEval (Luiten and Hoffhues) and YOLOX (Ge et al.) are cloned or installed at run time.
