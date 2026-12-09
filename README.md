<div align="center">

<h1>PCGS</h1>

<h3>Photometrically Constrained Gaussian Splatting<br>for Sparse-View Asteroid Shape Reconstruction</h3>

Xin-Yu Xiao<sup>1,2</sup> &nbsp;&nbsp; Fei He<sup>1,2,\*</sup> &nbsp;&nbsp; Wei Lin<sup>1,2</sup>

<sup>1</sup>Institute of Geology and Geophysics, Chinese Academy of Sciences<br>
<sup>2</sup>College of Earth and Planetary Sciences, University of Chinese Academy of Sciences<br>
<sup>\*</sup>Corresponding author: [hefei@mail.iggcas.ac.cn](mailto:hefei@mail.iggcas.ac.cn)

<p>
  <a href="https://arxiv.org/abs/2611.39885"><img src="https://img.shields.io/badge/arXiv-2611.39885-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2611.39885"></a>
  <a href="https://xin-yuxiao.github.io/AsteroidModeling/"><img src="https://img.shields.io/badge/Project-Page-1c5ea8" alt="Project page"></a>
  <a href="supplementary/README.md"><img src="https://img.shields.io/badge/Supplementary-Movies%20%26%20tables-555" alt="Supplementary movies and tables"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20%2B%20GS-lightgrey" alt="License: MIT and Gaussian-Splatting License"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.1-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.1">
  <img src="https://img.shields.io/badge/CUDA-11.8-76b900?logo=nvidia&logoColor=white" alt="CUDA 11.8">
</p>

<img src="docs/static/images/teaser.jpg" width="100%" alt="Held-out spacecraft images of Itokawa, Ryugu and Bennu next to shaded renders of the mission reference model, PCGS, PGSR and Asteroid-GS from the same camera poses">

<sub>Held-out images of Itokawa (Hayabusa AMICA, phase angle 10&deg;), Ryugu (Hayabusa2 ONC-T, 19&deg;) and Bennu (OSIRIS-REx MapCam, 26&ndash;60&deg;), with shaded renders of the mission reference model, PCGS, PGSR and Asteroid-GS from the same poses.</sub>

</div>

PCGS builds closed global asteroid shape models from 40 to 50 spacecraft images. It extends [2D Gaussian splatting](https://github.com/hbb1/2d-gaussian-splatting) (2DGS) by shading a view-independent scalar albedo with a lunar-Lambert law under the known solar direction of each image. The unlit limb is excluded from the silhouette loss, and a phase switch selects an albedo total-variation prior below 15&deg; or Sun-view cast shadows at 15&deg; and above. Meshes are extracted by multi-view depth consensus and screened Poisson reconstruction without access to any reference model.

| 40&ndash;50 | 0.50&ndash;0.75 m | &asymp; 30 min | 0.38% |
|:---:|:---:|:---:|:---:|
| spacecraft images per shape model | mean error against mission reference models (phase angles 7&deg;&ndash;60&deg;) | per reconstruction on one GPU | largest volume difference after registration |

**Contents:** [News](#news) &middot; [Method](#method) &middot; [Results](#results) &middot; [Turntable movies](#turntable-movies) &middot; [Installation](#installation) &middot; [Data](#data) &middot; [Training and evaluation](#training-and-evaluation) &middot; [Citation](#citation)

## News

- **2026-11-29.** The paper is available on arXiv ([2611.39885](https://arxiv.org/abs/2611.39885)).
- **2026-11.** Code, evaluation scripts, baseline wrappers, turntable movies and per-split result tables are released.

## Method

<img src="docs/static/images/overview.jpg" width="100%" alt="PCGS overview: camera and Sun geometry, the four-stage pipeline, and the decomposition of a held-out Ryugu image into albedo, shading, normals and residual">

Each training image provides a camera pose refined by COLMAP and a solar direction from SPICE. Planar Gaussian surfels carry a scalar albedo, and the rendered brightness is $\hat{I} = A \Phi(\mu_0, \mu) V$, where $A$ is the composited albedo, $\Phi = (1-L)\mu_0 + 2L\mu_0/(\mu_0+\mu)$ is the lunar-Lambert disc function with one learned parameter $L$, and $V$ is the solar visibility. Multi-view normalised cross-correlation anchors metric depth. The silhouette loss is switched off inside a night-side band of width $1.5 r (1-\cos\alpha) + 5$ pixels beyond the sunlit limb, where $r$ is the apparent radius and $\alpha$ the phase angle. The code for these terms is in [`pcgs/extras.py`](pcgs/extras.py), and mesh extraction is in [`extraction/`](extraction/).

## Results

Mean vertex-to-reference distance and F-score at 1 m, averaged over three random splits of 50 training and 10 test images (mean &plusmn; standard deviation). Bold marks the best value in each column.

| Method | Itokawa 10&deg;<br>Mean (m) | Itokawa 10&deg;<br>F@1 m | Ryugu 19&deg;<br>Mean (m) | Ryugu 19&deg;<br>F@1 m | Bennu 26&ndash;60&deg;<br>Mean (m) | Bennu 26&ndash;60&deg;<br>F@1 m |
|---|---:|---:|---:|---:|---:|---:|
| COLMAP dense MVS | 0.85 &plusmn; 0.01 | 0.808 | 1.13 &plusmn; 0.01 | 0.718 | 0.53 &plusmn; 0.01 | **0.818** |
| 2DGS | 6.55 &plusmn; 3.41 | 0.546 | 2.50 &plusmn; 0.08 | 0.416 | 26.77 &plusmn; 1.59 | 0.138 |
| GOF | 2.40 &plusmn; 0.12 | 0.362 | 4.20 &plusmn; 0.08 | 0.162 | out of memory | |
| RaDe-GS | 0.62 &plusmn; 0.01 | 0.828 | 3.12 &plusmn; 0.85 | 0.249 | 1.21 &plusmn; 0.33 | 0.760 |
| PGSR | 0.99 &plusmn; 0.07 | 0.812 | 0.73 &plusmn; 0.01 | 0.787 | 3.78 &plusmn; 0.85 | 0.689 |
| Asteroid-GS<sup>&dagger;</sup> | 0.94 &plusmn; 0.03 | 0.658 | 1.29 &plusmn; 0.01 | 0.530 | 3.78 &plusmn; 1.75 | 0.368 |
| **PCGS** | **0.59 &plusmn; 0.02** | **0.853** | **0.62 &plusmn; 0.00** | **0.798** | **0.50 &plusmn; 0.01** | 0.794 |

<sub>Reference models: stereophotoclinometry for Itokawa, SfM-MVS for Ryugu and OSIRIS-REx laser altimetry (OLA v21) for Bennu. <sup>&dagger;</sup>Asteroid-GS with its default camera-ring scene extent. GOF exceeded 80 GB of GPU memory during meshing on Bennu.</sub>

On Bennu, COLMAP dense MVS reaches a similar mean error with lower RMSE (0.71 m against 0.78 m) and Chamfer distance (0.67 m against 0.76 m). PCGS retains more boulder-scale surface area (area deficit &minus;12.3% against &minus;16.4%), closes the mesh on every split and also renders novel views. All PCGS meshes are watertight, and their enclosed volumes agree with the reference models within 0.38% after registration. RMSE, Chamfer distance, normal error, novel-view metrics, the phase-angle sweep and per-split values are listed in [`docs/RESULTS.md`](docs/RESULTS.md) and [`supplementary/tables/`](supplementary/tables/).

## Turntable movies

Each movie rotates the mission reference model next to the PCGS mesh from the first split, with the signed distance to the reference (&plusmn;3 m). Click a thumbnail to open the MP4, or watch them all on the [project page](https://xin-yuxiao.github.io/AsteroidModeling/#gallery).

<table>
  <tr>
    <td align="center" width="33%"><a href="supplementary/movies/movie_S1_itokawa_turntable.mp4"><img src="docs/static/images/thumb_S1.jpg" alt="Movie S1: Itokawa turntable"></a><br><sub><b>S1</b> Itokawa, 10&deg; &middot; mean 0.60 m</sub></td>
    <td align="center" width="33%"><a href="supplementary/movies/movie_S2_ryugu_turntable.mp4"><img src="docs/static/images/thumb_S2.jpg" alt="Movie S2: Ryugu turntable"></a><br><sub><b>S2</b> Ryugu, 19&deg; &middot; mean 0.62 m</sub></td>
    <td align="center" width="33%"><a href="supplementary/movies/movie_S3_bennu_turntable.mp4"><img src="docs/static/images/thumb_S3.jpg" alt="Movie S3: Bennu turntable"></a><br><sub><b>S3</b> Bennu, 26&ndash;60&deg; &middot; mean 0.51 m</sub></td>
  </tr>
  <tr>
    <td align="center"><a href="supplementary/movies/movie_S4_bennu_baselines.mp4"><img src="docs/static/images/thumb_S4.jpg" alt="Movie S4: Bennu, PCGS against PGSR and Asteroid-GS"></a><br><sub><b>S4</b> Bennu, PCGS against PGSR and Asteroid-GS</sub></td>
    <td align="center"><a href="supplementary/movies/movie_S5_ryugu_multiphase.mp4"><img src="docs/static/images/thumb_S5.jpg" alt="Movie S5: Ryugu at three phase angles"></a><br><sub><b>S5</b> Ryugu at 7&deg;, 19&deg; and 40&deg;</sub></td>
    <td></td>
  </tr>
</table>

## Installation

The experiments in the paper used Ubuntu 22.04, CUDA 11.8, Python 3.10, PyTorch 2.1.2 and one NVIDIA A100. Training fits within 24 GB of GPU memory.

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git
cd AsteroidModeling

# Training, meshing and evaluation
conda env create -f configs/environment.yml
conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn

# Data preparation (CPU only, separate environment)
conda create -n pcgs-data python=3.11
conda activate pcgs-data
pip install -r configs/data-requirements.txt
```

## Data

All images, SPICE kernels and reference shape models are public archival products from [JAXA DARTS](https://darts.isas.jaxa.jp/) and the [NASA PDS Small Bodies Node](https://pds-smallbodies.astro.umd.edu/). The repository stores only the frame lists and splits ([`data/lists/`](data/lists/)). `prepare_data.sh` downloads the data, computes poses and solar vectors, runs COLMAP bundle adjustment, builds the masks and checks the result against the stored lists.

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa    # or ryugu_7deg, ryugu_19deg, ryugu_40deg, bennu
```

| Campaign | Instrument | Images | Phase angle | Reference model |
|---|---|---:|---:|---|
| `ryugu_7deg` | Hayabusa2 ONC-T | 60 | 7.1&ndash;7.3&deg; | SfM-MVS (Watanabe et al., 2019) |
| `itokawa` | Hayabusa AMICA | 60 | 9.3&ndash;10.4&deg; | SPC (Gaskell et al., 2008) |
| `ryugu_19deg` | Hayabusa2 ONC-T | 60 | 18.5&ndash;18.7&deg; | SfM-MVS (Watanabe et al., 2019) |
| `ryugu_40deg` | Hayabusa2 ONC-T | 48 | 39.9&ndash;40.3&deg; | SfM-MVS (Watanabe et al., 2019) |
| `bennu` | OSIRIS-REx MapCam | 60 | 26.1&ndash;59.9&deg; | OLA v21 (Seabrook et al., 2022) |

The Bennu reference model has to be downloaded by hand before `prepare_data.sh bennu`. Place `g_00880mm_alt_obj_0000n00000_v021.obj` from the PDS OSIRIS-REx shape model archive at `datasets/bennu/shape/`.

## Training and evaluation

`run_campaign.sh` trains one split, renders the held-out views, extracts the mesh and evaluates it. Completed stages are skipped when the script is run again.

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0    # <campaign> <split> [gpu]
python scripts/summarize.py itokawa
```

The shape model is written to `output/itokawa/pcgs_s0/mesh_mvpoisson_fairoff.ply` in body-fixed coordinates (km). The same directory holds the trained surfels, the photometric parameters (`phot.pt`), held-out renders, and the geometric and novel-view metrics as JSON.

To run the 12 PCGS reconstructions reported in the paper on GPU 0 and print the summary table:

```bash
bash scripts/reproduce_paper.sh 0
python scripts/summarize.py
```

Training flags, ablation runs, the individual extraction and evaluation steps, and known build problems are described in the [reproducibility guide](docs/REPRODUCIBILITY.md). Baseline runs and the scripts for the paper figures are in [`benchmark/`](benchmark/README.md).

## Repository layout

| Path | Content |
|---|---|
| [`pcgs/`](pcgs/) | Photometric rendering, cast shadows, night-side band, albedo prior, multi-view NCC |
| [`extraction/`](extraction/) | Depth-consensus Poisson meshing, biharmonic hole fairing, tie-point offset |
| [`evaluation/`](evaluation/) | Shared registration, smoothing and metrics for all methods |
| [`data/`](data/), [`configs/`](configs/), [`scripts/`](scripts/) | Data preparation, per-campaign settings and run scripts |
| [`benchmark/`](benchmark/) | Baseline wrappers, result tables and figure scripts |
| [`supplementary/`](supplementary/) | Movies S1 to S5 and Tables S1 to S3 |
| `train.py`, `render.py`, `arguments/`, `gaussian_renderer/`, `scene/`, `utils/`, `submodules/` | 2DGS code base, partly modified (see [`licenses/NOTICE.md`](licenses/NOTICE.md)) |

## Citation

```bibtex
@misc{xiao2026pcgs,
  title         = {{PCGS}: Photometrically constrained {G}aussian splatting for sparse-view
                   asteroid shape reconstruction},
  author        = {Xiao, Xin-Yu and He, Fei and Lin, Wei},
  year          = {2026},
  eprint        = {2611.39885},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.39885}
}
```

## Acknowledgements

This work was supported by the National Natural Science Foundation of China (Grant No. 42388101). The code is built on [2DGS](https://github.com/hbb1/2d-gaussian-splatting) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), and the multi-view loss follows [PGSR](https://github.com/zju3dv/PGSR). Mission data and reference models are provided by JAXA DARTS, the NASA PDS Small Bodies Node and NASA NAIF.

## License

The PCGS code is released under the [MIT License](LICENSE). The 2DGS and 3DGS files and the two CUDA submodules remain under the [Gaussian-Splatting License](licenses/LICENSE.md), which permits research and evaluation use only. Training uses these files, so the complete training pipeline is limited to non-commercial use. File-level provenance is listed in [`licenses/NOTICE.md`](licenses/NOTICE.md).
