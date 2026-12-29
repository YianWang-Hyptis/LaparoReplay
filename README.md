# LaparoReplay

LaparoReplay reconstructs laparoscopic surgical scenes with motion-separated Gaussian memory.
Fit a sequence once to replay the tissue, hide individual instruments, or render from a nearby camera pose.

<!-- Demo video -->

## Environment setup

Tested with Python 3.10 and CUDA 12.8 on an NVIDIA GeForce RTX 3090 (24 GB).

```bash
git clone --recursive https://github.com/YianWang-Hyptis/LaparoReplay.git
cd LaparoReplay
pip install -r requirements.txt
python -m replay.build
```

For temporal evaluation, place [raft-things.pth](https://github.com/princeton-vl/RAFT#demos) in `submodules/RAFT/pretrained/`.

## Datasets

See the [Google Drive folder for the 60 s sample sequence](https://drive.google.com/drive/folders/1bTNqocOn2MyO6VBnHCOksYcrtEFHu20k) and visit [LaparoStream](https://laparostream.com/) for dataset details.

Prepare each sequence at 640 × 512 and 30 fps. Number frames consecutively from zero:

```text
/data/
├── images/frame-000000.png
├── masks/frame-000000.mask.png           # 8-bit grayscale, 0 = tissue, 255 = excluded
├── depth/frame_000000_depth.png          # 8-bit grayscale
├── instances/frame-000000.obj1.mask.png  # optional
└── poses_bounds.npy
```

To hide instrument 1, add its masks to `instances/` before training and pass `hide=[1]` to [`Replay.render()`](replay/api.py).

## Training

```bash
python train.py -s /data -m /output
```

Add `--viewer` and paste the full URL after `Preview:` into your browser. For remote training, forward port `8765` over SSH first.

## Rendering

```bash
python render.py -m /output
```

Add `--benchmark` to measure rendering speed.

## Evaluation

```bash
python metrics.py -m /output
```

## Run all stages

```bash
python run.py -s /data -m /output
```

For test views only, add `--test-only` to both `render.py` and `metrics.py`, or to `run.py`.

## Acknowledgements

We are grateful to the authors of [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) and [4DGS](https://github.com/hustvl/4DGaussians) for sharing the foundations of Gaussian scene reconstruction. We built our surgical reconstruction pipeline on [EndoGaussian](https://github.com/CUHK-AIM-Group/EndoGaussian) and adapted the temporal basis representation from [Deform3DGS](https://github.com/jinlab-imvr/Deform3DGS).

We also thank the teams behind [SAM 2](https://github.com/facebookresearch/sam2), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [COLMAP](https://github.com/colmap/colmap) for making their data preparation tools available, and the authors of [RAFT](https://github.com/princeton-vl/RAFT) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) for the implementations we use in evaluation. See [source credits](NOTICE.md) for the rendering and geometry libraries.
