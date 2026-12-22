# Source notices

LaparoReplay implements motion-separated Gaussian memory, temporal basis
scheduling, time-dependent material refinement and the reconstruction pipeline.
The memory and motion modules are under `memory/` and `motion/`.

The scene, training, rendering and evaluation code builds on
[EndoGaussian](https://github.com/CUHK-AIM-Group/EndoGaussian) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).
The temporal basis representation in `scene/flexible_deform_model.py`
adapts the [Deform3DGS model](https://github.com/jinlab-imvr/Deform3DGS/blob/main/scene/flexible_deform_model.py).
The fixed-point CUDA files in `fixedpoint/` adapt the
[depth rasterizer](https://github.com/ingra14m/depth-diff-gaussian-rasterization/tree/8fa430b7ca9d6e08c1a1dd9679c4935beeb3debb).
The Gaussian Splatting [license](LICENSE.md) restricts use to non-commercial
research and evaluation. The PlenOctree notice is retained in `utils/sh_utils.py`.

Dependencies are referenced at pinned revisions. Their respective terms apply:
[simple-knn](submodules/simple-knn),
[depth-diff-gaussian-rasterization](submodules/depth-diff-gaussian-rasterization),
[GLM](submodules/glm) and
[RAFT](submodules/RAFT). Pretrained weights are not distributed here.

## EndoGaussian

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
