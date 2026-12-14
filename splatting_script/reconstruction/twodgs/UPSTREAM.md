# 2D Gaussian Splatting (vendored subset)

Copy of the files our reconstruction pipeline uses from
https://github.com/hbb1/2d-gaussian-splatting at commit `f3e3b9f`
(Huang et al., "2D Gaussian Splatting for Geometrically Accurate Radiance Fields", SIGGRAPH 2024).

Licensed under the Inria/MPII Gaussian-Splatting license in `LICENSE.md`
(non-commercial research use; keep this notice and the license with any copy).

Local change (one line, compatibility only):
`scene/dataset_readers.py` line 210 builds the image as `np.uint8` instead of `np.byte`.
Upstream relied on int8 wraparound, which Pillow 12 with numpy 2 rejects
(`TypeError: Cannot handle this data type: (1, 1, 3), |i1`). The pixel values are
those upstream intended. No other edits.

Kept: `train.py`, `render.py`, `arguments/`, `scene/`, `gaussian_renderer/`, `utils/`.
Not kept: evaluation scripts, LPIPS, viewer, COLMAP conversion and the CUDA sources.

The two CUDA extensions (`diff_surfel_rasterization`, `simple_knn`) are installed in
the `hktex` env. They were built from the upstream submodules with CUDA 12.9 and
GCC 13.3, using `NVCC_APPEND_FLAGS`/`CXXFLAGS` set to "-include cstdint -include cfloat",
because GCC 13 no longer pulls in those headers implicitly. No source edits.
To rebuild, re-clone upstream with `--recursive` and repeat that build.

Run these scripts through `splatting_script/reconstruction/run_2dgs.py`, which puts this
folder first on the Python path. The scripts import `scene`, `utils`, ... as top-level modules.
