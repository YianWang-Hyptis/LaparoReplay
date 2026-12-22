# Source notices

LaparoReplay implements motion-separated Gaussian memory in [replay/memory](replay/memory/) and [replay/motion](replay/motion/).

## 3D Gaussian Splatting

Our scene representation and renderer build on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). The fixed-point CUDA code in [replay/cuda](replay/cuda/) adapts the [depth rasterizer](https://github.com/ingra14m/depth-diff-gaussian-rasterization/tree/8fa430b7ca9d6e08c1a1dd9679c4935beeb3debb). See the [Gaussian-Splatting License](LICENSE.md#gaussian-splatting-license).

## Deform3DGS

The temporal basis representation in [flexible_deform_model.py](replay/scene/flexible_deform_model.py) adapts the [Deform3DGS implementation](https://github.com/jinlab-imvr/Deform3DGS/blob/main/scene/flexible_deform_model.py). The [license distributed with Deform3DGS](https://github.com/jinlab-imvr/Deform3DGS/blob/main/LICENSE.md) is reproduced in [LICENSE.md](LICENSE.md#gaussian-splatting-license).

## EndoGaussian

Our scene loading, training, rendering and evaluation code builds on [EndoGaussian](https://github.com/CUHK-AIM-Group/EndoGaussian).

<details>
<summary>MIT License · Copyright (c) 2024 Yifan LIU</summary>

MIT License

Copyright (c) 2024 Yifan LIU

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</details>

## Other components

- The SSIM functions in [loss_utils.py](replay/utils/loss_utils.py) derive from [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim) via [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md). Copyright Evan Su, 2017. [MIT License](https://github.com/Po-Hsun-Su/pytorch-ssim/blob/master/LICENSE.txt).
- The PlenOctree copyright and license are reproduced in [sh_utils.py](replay/utils/sh_utils.py).
- [simple-knn](submodules/simple-knn), [depth-diff-gaussian-rasterization](submodules/depth-diff-gaussian-rasterization), [GLM](submodules/glm) and [RAFT](submodules/RAFT) retain their respective licenses. Pretrained weights are not distributed here.
