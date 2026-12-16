# Heat Kernel Textures: the Geodesic Gaussians That Do Not Splat

<div align="center">

**Simone Foti<sup>&#42;</sup> · Caner Korkmaz<sup>&#42;</sup> · Stefanos Zafeiriou · Tolga Birdal**

<sup>&#42;</sup> Equal contribution

ECCV 2026 (Best Paper and Long Oral)

[![Paper](https://img.shields.io/badge/arXiv-2609.07557-b31b1b.svg)](https://arxiv.org/abs/2609.07557) [![Publication](https://img.shields.io/badge/ECCV-2026-013243.svg)](https://doi.org/10.1007/978-3-032-37595-7_17) [![Project page](https://img.shields.io/badge/Project-Page-4c8bf5.svg)](https://circle-group.github.io/research/HeatKernelTextures/)

</div>

Heat Kernel Textures (HKTex) are an intrinsic texture representation for triangular meshes. Instead of relying on a UV atlas, HKTex represents appearance with anisotropic heat kernels—the geodesic counterparts of Gaussians—defined directly on the surface. Kernel positions, optimisation, pruning, and densification all operate on the mesh.

HKTex avoids UV seams, distortion, wasted atlas space, duplicated vertices, and uneven texel resolution. The representation can be fitted from an existing texture or from multi-view images and integrates with physically based rendering.

## Heat-Kernel Splatting (this fork)

This repository extends HKTex with **Heat-Kernel Splatting (HKS)**. Original HKTex
finds the nearest kernels for every pixel. HKS works the other way round: each heat
kernel is splatted onto the visible triangles inside its own footprint on the surface.
The kernels, the mesh eigenbasis and the colour formula stay those of HKTex.

| Step | Command | Status |
| --- | --- | --- |
| Fast HKS training, compared with original HKTex | `splatting_script.experiments.train_surface` | working |
| Photos → 2DGS mesh → HKS | `splatting_script.reconstruction.photos_to_hks` | working on synthetic photos |
| Relighting with learned colour and lighting | `train_surface --lighting precomputed` | working on synthetic scenes |

![Lego trained from photos, held-out views](docs/images/lego_heldout.png)

### How to run

Run everything from the repository root. Every command below only **prints its plan**
until you add `--execute`. Previews need no GPU; `--execute` needs an NVIDIA GPU
(we used an A100 40 GB).

**1. Install.** Follow the [HKS setup](hktex_splatting/README.md#setup), then
`mamba activate hktex-hks`.

**2. Train on a textured mesh: original HKTex against HKS**

Meshes are not in the repository. Download the sneaker from the link in the
[sneaker guide](data/converse/README.md), then:

```bash
# Once: copy the mesh in, then compute its eigenbasis (GPU)
python -B -m hktex_splatting.prepare_assets --mesh /path/to/converse__free.glb --execute
python -B -m hktex_splatting.prepare_assets --precompute --execute

# Check both methods without training
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset converse --verify-only --execute

# Short test, then the full run
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset converse --iterations 40 --kernels 1000 \
  --execute --output experiments/sneaker_test
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset converse --execute --output experiments/sneaker_full
```

Add `--backend hybrid` to train HKS only (`hybrid` is HKS, `native` is original HKTex).

**3. Train from photos: photos → 2DGS mesh → HKS**

This needs the [photo extras](hktex_splatting/README.md#3-optional-photo-reconstruction)
and a folder of photos with known cameras in NeRF-synthetic format, such as the NeRF lego:

```bash
python -B -m splatting_script.reconstruction.photos_to_hks \
  --images data/nerf_synthetic/lego --name my_lego --execute
```

Use a new `--name`: the repository already records the checksum of our own `lego` mesh, and
a mesh you build yourself will not match it. If the run stops, the same command skips the
finished stages. If it stopped during training, first delete `experiments/my_lego_recon_images`.
Add `--view-dependence sh2` for colour that changes with the viewing angle.

**4. Relight: learn colour and lighting, then test under new lighting**

```bash
L=experiments/teapot_lit
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset teapot_recon --lighting precomputed \
  --lit-datasets $L/day $L/sunset $L/night --relight-eval $L/overcast $L/golden_hour \
  --learn-lighting on --lighting-sky-l2 1e-4 --albedo-l1 1e-1 \
  --execute --output experiments/teapot_relight
```

This one does not run from a fresh clone: it needs our reconstructed teapot and its rendered
lighting datasets, which are not in the repository. See
[how they are made](splatting_script/README.md#relighting-learn-albedo-from-lit-presets).

**Results.** Open `comparison.md` in the output folder first: it has time, PSNR and memory for
both methods. Photo runs also save prediction and photo pairs in `hybrid_train/heldout_views/`,
and relighting runs save images in `hybrid_train/relighting/`. Use a new `--output` each time.

**On a Slurm cluster.** Use `--execute` only inside a GPU job, never on a login node. On TAMU
Grace, for example:

```bash
srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --pty bash
source splatting_script/stage_env.sh   # unpacks the environment on the node; sets $HKTEX_PY
$HKTEX_PY -B -m splatting_script.experiments.train_surface --preset splat-128 --asset converse --execute
```

`stage_env.sh` reads a packed copy of the environment; set `HKTEX_ENV_TAR` to your own.

More: the [HKS README](hktex_splatting/README.md) covers the method, results and limits, and the
[command guide](splatting_script/README.md) covers every option.
The rest of this page describes original HKTex, whose code in `hktex/` is the baseline.

## Highlights

- Intrinsic, UV-free texturing for arbitrary triangular meshes.
- Anisotropic heat kernels with learnable positions and appearance.
- Surface-aware optimisation, importance pruning, and error-based densification.
- Texture fitting from textured meshes or multi-view observations.
- Differentiable and physically based rendering workflows.

## Installation

For HKS, including its nvdiffrast dependency, see the
[HKS setup](hktex_splatting/README.md#setup). Original HKTex installation follows.

The environments below target Python 3.11, Linux, and an NVIDIA GPU with a CUDA 12.9-compatible driver. [Mamba](https://mamba.readthedocs.io/) is recommended for environment management.

### HKTex

To create the environment, open a terminal and run the following commands to install the necessary dependencies:

```bash
mamba create -n hktex python=3.11.13
mamba activate hktex

pip install torch==2.10.0+cu129 torchvision==0.25.0+cu129 --index-url https://download.pytorch.org/whl/cu129
pip install torch_geometric==2.7.0
pip install digeo==0.0.4
pip install git+https://github.com/skoch9/meshplot.git@0.4.0

pip install trimesh==4.11.2 Pillow==12.0.0 rtree==1.4.1 pyglet==1.5.31 imageio==2.37.2
pip install robust_laplacian==1.0.0 point-cloud-utils==0.34.0 libigl==2.6.1 potpourri3d==1.3
pip install mitsuba==3.7.1
pip install termcolor==3.3.0 tqdm==4.67.3 matplotlib==3.10.8
pip install jaxtyping==0.3.9 omegaconf==2.3.0
pip install ipykernel==7.2.0 ipywidgets==8.1.8
pip install imageio[ffmpeg]==2.37.2
pip install "ray[tune]==2.54.0" optuna==4.7.0 pydantic==2.12.5 scikit-learn==1.8.0
pip install torchmetrics==1.8.2
pip install objaverse==0.1.7

mamba install -c pytorch -c nvidia -c rapidsai -c conda-forge libnvjitlink=12.9.86 faiss-gpu-cuvs=1.13.1
```


### Neural texture baselines

This optional environment includes the tiny-cuda-nn dependency used by the neural texture baselines.

```bash
mamba create -n hktex-mlp python=3.11.13
mamba activate hktex-mlp

pip install torch==2.8.0+cu129 torchvision==0.23.0+cu129 --index-url https://download.pytorch.org/whl/cu129
pip install torch_geometric==2.7.0

pip install --extra-index-url https://miropsota.github.io/torch_packages_builder tinycudann==2.0+pt2.8.0cu129

pip install git+https://github.com/skoch9/meshplot.git@0.4.0

pip install trimesh==4.11.2 Pillow==12.0.0 rtree==1.4.1 pyglet==1.5.31 imageio==2.37.2 robust_laplacian==1.0.0 point-cloud-utils==0.34.0 libigl==2.6.1 potpourri3d==1.3 mitsuba==3.7.1 termcolor==3.3.0 tqdm==4.67.3 matplotlib==3.10.8 jaxtyping==0.3.9 omegaconf==2.3.0 ipykernel==7.2.0 ipywidgets==8.1.8 imageio[ffmpeg]==2.37.2 "ray[tune]==2.54.0" optuna==4.7.0 pydantic==2.12.5 scikit-learn==1.8.0 torchmetrics==1.8.2 objaverse==0.1.7

pip install --no-build-isolation -e "digeo @ git+ssh://git@github.com/circle-group/DiGeo.git@0.0.7"
```

## Quick start

Run commands from the repository root. The example configurations refer to local mesh paths, so provide the path to your own textured triangular mesh as an override:

```bash
mamba activate hktex
python optimisation.py \
  --config configs/texture_hktex_knn.yaml \
  data.mesh_path=/path/to/your/textured_mesh.obj
```

By default, experiment configurations, logs, renderings, and checkpoints are written below `outputs/`. Configuration values can be overridden from the command line using dot notation; for example:

```bash
python optimisation.py \
  --config configs/texture_hktex_knn.yaml \
  data.mesh_path=/path/to/your/textured_mesh.obj \
  trainer.model.n_sources=2000 \
  optim.iters=10000
```

Use `--gpu 0` to choose a GPU, or set `CUDA_VISIBLE_DEVICES` before launching the command.

## Data and preprocessing

Provide your own textured triangular mesh and keep any external material and
texture files at the paths referenced by the mesh. Override `data.mesh_path`
in the configuration; the example Spot paths are placeholders for local assets.

Original HKTex computes and caches the spectral precomputation beside the mesh
when it is absent, unless the configuration requires an existing archive. Keep
that archive matched to the exact mesh and preprocessing settings. Rendering
and training reuse the precomputed eigensystem.

For the Converse experiment layout, see the [asset guide](data/converse/README.md).
The HKS comparison harness requires prepared assets and recorded camera definitions;
its [setup instructions](hktex_splatting/README.md#2-prepare-the-inputs) describe
those additional requirements.

## Configurations and experiments

The main experiment families are defined in [`configs/`](configs/):

| Configuration | Purpose |
| --- | --- |
| `texture_hktex_knn.yaml` | Fit the KNN-accelerated HKTex model to a textured mesh. |
| `multiview_hktex_knn_ray_small.yaml` | Fit the KNN-accelerated HKTex model from multiview observations through the Mitsuba ray rendering pipeline. |
| `texture_mlp.yaml`<br>`multiview_mlp_ray.yaml` | Run the texture and Mitsuba ray rendering based neural texture baselines. |
| `multiview_vertex_ray.yaml` | Run the Mitsuba ray rendering based vertex-colour baseline. |
| `ablations/` | Reproduce individual HKTex ablations. |

Original training, preprocessing and benchmark utilities remain in [scripts/](scripts/).
For matched original HKTex versus Heat-Kernel Splatting training, timing, memory
and quality comparisons, follow the [HKS guide](hktex_splatting/README.md#compare-original-hktex-and-hks).

## Repository structure

```text
.
├── configs/                 # Original experiment and rendering configurations
├── hktex/                   # Original HKTex implementation
│   ├── data/                # Mesh and observation data modules
│   ├── density_controllers/ # Adaptive pruning and densification
│   ├── knn_heat/            # Pointwise KNN heat-kernel evaluation
│   ├── modules/             # Texture, geometry, spectral models and optimizers
│   ├── rendering/           # Differentiable and Mitsuba renderers
│   ├── trainers/            # Original optimization workflows
│   └── utils/
├── hktex_splatting/          # Heat-Kernel Splatting extension and its README
├── splatting_script/        # Matched training, benchmarks and profiling
├── scripts/                 # Original preprocessing and benchmark utilities
├── data/                    # Local mesh, texture and spectral assets
├── docs/                    # README figures
├── optimisation.py          # Original HKTex experiment entry point
└── interactive_*.py         # Interactive experiment helpers
```

## Citation

If you use HKTex in your research, please cite:

```bibtex
@inproceedings{foti2026hktex,
    author    = {Foti, Simone and Korkmaz, Caner and Zafeiriou, Stefanos and Birdal, Tolga},
    title     = {Heat Kernel Textures: the Geodesic Gaussians That Do Not Splat},
    booktitle = {Computer Vision -- ECCV 2026},
    year      = {2026},
    publisher = {Springer Nature Switzerland},
    pages     = {306--323},
    doi       = {10.1007/978-3-032-37595-7_17},
}
```

For the work that HKS builds on, plus licences and model credits, see [CITATION.md](CITATION.md).

## Links

- [arXiv Preprint](https://arxiv.org/abs/2609.07557)
- [Paper](https://doi.org/10.1007/978-3-032-37595-7_17)
- [Project page](https://circle-group.github.io/research/HeatKernelTextures/)


## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
Exception: the 2DGS code in `splatting_script/reconstruction/twodgs/` is for non-commercial research use only;
see its [license](splatting_script/reconstruction/twodgs/LICENSE.md).
