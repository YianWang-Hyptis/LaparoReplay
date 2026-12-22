import os
from pathlib import Path
from shutil import copyfile

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "submodules"
KNN = DEPS / "simple-knn"
RASTER = DEPS / "depth-diff-gaussian-rasterization"
OUTPUT = ROOT / "build/extensions"


def build():
    os.chdir(ROOT)
    os.environ.setdefault("MAX_JOBS", "4")
    for path in (KNN / "simple_knn.cu", RASTER / "ext.cpp", DEPS / "glm/glm/glm.hpp"):
        if not path.is_file():
            raise SystemExit("Run git submodule update --init before building.")

    # Build outside the upstream trees and never import their precompiled binaries.
    for package in ("simple_knn", "diff_gaussian_rasterization"):
        (OUTPUT / package).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "simple_knn/__init__.py").touch()
    module = "diff_gaussian_rasterization/__init__.py"
    copyfile(RASTER / module, OUTPUT / module)

    def rasterizer(name, backward):
        return CUDAExtension(
            name,
            sources=[
                str(backward / "rasterizer_impl.cu"),
                str(RASTER / "cuda_rasterizer/forward.cu"),
                str(backward / "backward.cu"),
                str(RASTER / "rasterize_points.cu"),
                str(RASTER / "ext.cpp"),
            ],
            include_dirs=[str(RASTER / "cuda_rasterizer"), str(DEPS / "glm")],
        )

    setup(
        name="laparoreplay",
        packages=[],
        script_args=["build_ext", "--build-lib", str(OUTPUT)],
        ext_modules=[
            CUDAExtension(
                "simple_knn._C",
                sources=[str(KNN / f) for f in ("spatial.cu", "simple_knn.cu", "ext.cpp")],
                extra_compile_args={"nvcc": ["-include=cfloat"]},
            ),
            rasterizer("diff_gaussian_rasterization._C", RASTER / "cuda_rasterizer"),
            rasterizer("laparo_fixedpoint", ROOT / "replay/cuda"),
        ],
        cmdclass={"build_ext": BuildExtension},
    )


if __name__ == "__main__":
    build()
