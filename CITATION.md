# Citations and credits

Heat-Kernel Splatting (HKS) extends **Heat Kernel Textures (HKTex)**. If you use this
repository, cite HKTex. If you use the photo reconstruction, also cite 2D Gaussian
Splatting. HKS itself has no paper yet; refer to it by this repository's URL.

## Cite first

**HKTex**: the heat kernels, mesh eigenbasis, colour formula and baseline (`hktex/`, `scripts/`)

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

**2D Gaussian Splatting**: turns photos into the mesh (`splatting_script/reconstruction/twodgs/`)

```bibtex
@inproceedings{huang2024twodgs,
    author    = {Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
    title     = {{2D} Gaussian Splatting for Geometrically Accurate Radiance Fields},
    booktitle = {ACM SIGGRAPH 2024 Conference Papers},
    year      = {2024},
    publisher = {ACM},
    doi       = {10.1145/3641519.3657428},
}
```

## Methods used

| Used for | Work |
| --- | --- |
| Basis of 2DGS; spherical-harmonic colour convention | Kerbl, Kopanas, Leimkuehler, Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering.* ACM TOG 42(4), 2023. [doi](https://doi.org/10.1145/3592433) |
| Lego photos and the camera file format | Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020. [doi](https://doi.org/10.1007/978-3-030-58452-8_24) |
| Depth fusion (TSDF) when extracting the mesh | Curless, Levoy. *A Volumetric Method for Building Complex Models from Range Images.* SIGGRAPH 1996. [doi](https://doi.org/10.1145/237170.237269) |
| Mesh simplification | Garland, Heckbert. *Surface Simplification Using Quadric Error Metrics.* SIGGRAPH 1997. [doi](https://doi.org/10.1145/258734.258849) |
| Geodesic tracing that moves kernels on the mesh | Verninas, Korkmaz, Zafeiriou, Birdal, Foti. *Parallelised Differentiable Straightest Geodesics for 3D Meshes* (DiGeo). 2026. [arXiv:2603.15780](https://arxiv.org/abs/2603.15780) |
| Soft sky shadows, traced once per mesh | Sloan, Kautz, Snyder. *Precomputed Radiance Transfer for Real-Time Rendering in Dynamic, Low-Frequency Lighting Environments.* ACM TOG 21(3), 2002. [doi](https://doi.org/10.1145/566654.566612) |
| Spherical-harmonic sky light | Ramamoorthi, Hanrahan. *An Efficient Representation for Irradiance Environment Maps.* SIGGRAPH 2001. [doi](https://doi.org/10.1145/383259.383317) |
| GGX highlights and Smith masking | Walter, Marschner, Li, Torrance. *Microfacet Models for Refraction through Rough Surfaces.* EGSR 2007. [doi](https://doi.org/10.2312/EGWR/EGSR07/195-206) |
| Fresnel approximation | Schlick. *An Inexpensive BRDF Model for Physically-based Rendering.* Computer Graphics Forum 13(3), 1994. [doi](https://doi.org/10.1111/1467-8659.1330233) |
| Diffuse material model | Burley. *Physically Based Shading at Disney.* SIGGRAPH 2012 course. [page](https://disneyanimation.com/publications/physically-based-shading-at-disney) |
| Fast sky reflections (`EnvBRDFApprox`) | Karis. *Physically Based Shading on Mobile.* Epic Games, 2014. [page](https://www.unrealengine.com/en-US/blog/physically-based-shading-on-mobile) |
| Specular occlusion | Lagarde, de Rousiers. *Moving Frostbite to Physically Based Rendering.* SIGGRAPH 2014 course. [course page](https://blog.selfshadow.com/publications/s2014-shading-course/) |

## Software used

| Used for | Software |
| --- | --- |
| HKS GPU kernels | [Triton](https://github.com/triton-lang/triton): Tillet, Kung, Cox, MAPL 2019. [doi](https://doi.org/10.1145/3315508.3329973) |
| Finding visible triangles | [nvdiffrast](https://github.com/NVlabs/nvdiffrast): Laine et al., ACM TOG 39(6), 2020. [doi](https://doi.org/10.1145/3414685.3417861) |
| Reference images and the HKTex ray-traced baseline | [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3), with Dr.Jit (Jakob et al., ACM TOG 41(4), 2022, [doi](https://doi.org/10.1145/3528223.3530099)) and path replay backpropagation (Vicini et al., ACM TOG 40(4), 2021, [doi](https://doi.org/10.1145/3450626.3459804)) |
| Nearest-kernel search in the HKTex baseline | FAISS: Johnson, Douze, Jégou, IEEE Trans. Big Data 7(3), 2021. [doi](https://doi.org/10.1109/TBDATA.2019.2921572) |
| Training and mesh processing | [PyTorch](https://pytorch.org), [trimesh](https://github.com/mikedh/trimesh), [fast-simplification](https://github.com/pyvista/fast-simplification), NumPy, SciPy, scikit-image, Numba |

## Licences

- The repository is under the [MIT License](LICENSE), **except** the copied 2DGS code in
  `splatting_script/reconstruction/twodgs/`. That folder is under the Inria/MPII
  [Gaussian-Splatting License](splatting_script/reconstruction/twodgs/LICENSE.md), which
  allows **non-commercial research use only**. Its source commit and our one-line change
  are listed in [UPSTREAM.md](splatting_script/reconstruction/twodgs/UPSTREAM.md).
- Each library above keeps its own licence.

## 3D models

- **Sneaker:** [Converse — FREE](https://sketchfab.com/3d-models/converse-free-bc791439d26f4dd9974819c168e12385)
  by Yaroslav Karas (@yakaras), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Keep this credit with any image or file made from it.
- **Lego:** from the NeRF synthetic dataset (Mildenhall et al., above).
- **Other models** (teapot, skull, piggy and the rest): their source and licence are not
  recorded here. Check them before publishing images made from them.
