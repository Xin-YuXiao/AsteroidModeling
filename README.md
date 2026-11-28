<div align="center">

<img src="docs/static/images/pcgs-banner.svg" alt="PCGS project identity with a schematic faceted asteroid under solar illumination" width="100%">

# PCGS: Photometrically Constrained Gaussian Splatting for Sparse-View Asteroid Shape Reconstruction

**Xin-Yu Xiao<sup>1,2</sup> · Fei He<sup>1,2,*</sup> · Wei Lin<sup>1,2</sup>**

<sup>1</sup> Institute of Geology and Geophysics, Chinese Academy of Sciences<br>
<sup>2</sup> College of Earth and Planetary Sciences, University of Chinese Academy of Sciences<br>
<sup>*</sup> Correspondence: [hefei@mail.iggcas.ac.cn](mailto:hefei@mail.iggcas.ac.cn)

*Manuscript submitted to Astronomy &amp; Astrophysics*

[![Project page](https://img.shields.io/badge/Project-Website-B45309?style=flat-square)](https://xin-yuxiao.github.io/AsteroidModeling/)
[![Manuscript](https://img.shields.io/badge/Manuscript-LaTeX-334155?style=flat-square)](paper/manuscript.tex)
[![CI](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml/badge.svg)](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml)
[![License](https://img.shields.io/badge/License-MIT%20%2B%20upstream-475569?style=flat-square)](#license)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](environment.yml)

[Quick Start](#quick-start) · [Method](#pipeline-architecture) · [Results](#benchmark-results) · [Data](#mission-data) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Citation](#citation)

</div>

![Held-out spacecraft images and reference and reconstructed shape models of Itokawa, Ryugu and Bennu](docs/static/images/teaser.jpg)

*Held-out images from Hayabusa, Hayabusa2 and OSIRIS-REx, alongside mission reference shapes and reconstructions rendered from identical cameras.*

**PCGS** reconstructs closed global asteroid shape models from 40–50 sparse spacecraft images by explicitly modeling known solar illumination in 2D Gaussian splatting. It separates relative albedo from photometric shading, protects unobserved night-side terrain, and reconstructs meshes without using a mission reference shape during optimization or mesh extraction.

<div align="center">

<table>
<tr>
<td align="center" width="25%"><h3>0.50–0.75 m</h3>Mean shape error<br>across five campaigns</td>
<td align="center" width="25%"><h3>27 min</h3>Median training time<br>on one NVIDIA A100</td>
<td align="center" width="25%"><h3>7°–60°</h3>Phase-angle coverage<br>across three asteroids</td>
<td align="center" width="25%"><h3>6</h3>Primary baselines<br>under a shared protocol</td>
</tr>
</table>

</div>

Reported manuscript results; training times exclude mesh extraction (4–10 min) and evaluation. Geometric errors are measured after the shared evaluation registration.

## Explore the results

| Resource | What you can find |
|---|---|
| [Interactive project page](https://xin-yuxiao.github.io/AsteroidModeling/) | 360° reconstruction videos, manuscript figures, method and quantitative results |
| [Supplementary movies S1–S5](supplementary/README.md) | Full turntables and baseline comparisons |
| [Benchmark CSV (Table S1)](supplementary/tables/table_S1_per_split_benchmark.csv) | Per-split geometry and novel-view metrics |
| [Enclosed volumes (Table S2)](supplementary/tables/table_S2_enclosed_volumes.csv) | Registered and nominal-scale volume errors |
| [Phase sweep and ablations (Table S3)](supplementary/tables/table_S3_phase_and_ablations.csv) | Results under different illumination conditions |
| [Technical reference](docs/TECHNICAL_REFERENCE.md) | Full metric tables, CLI flags, extraction and evaluation commands |

<details>
<summary>November 2026 updates</summary>

- Detached Sun-view occluder depth and sunlit-consistent depth fusion for wide-phase scenes.
- Six-baseline comparison, five spacecraft-image campaigns and 12 reported PCGS runs.
- Supplementary videos, machine-readable tables and CPU verification suite.

See the [complete update history](docs/TECHNICAL_REFERENCE.md#news--updates).
</details>

## Quick Start

The shortest path to an end-to-end reconstruction is to prepare one campaign, then run a single GPU training, rendering, mesh extraction and evaluation command.

### Installation

Tested on Ubuntu 22.04 with Python 3.10, PyTorch 2.1.2, CUDA Toolkit 11.8 and one NVIDIA A100. The CUDA toolkit is required for compiling the rasterizer and KNN extensions. See the [tested environment and resource requirements](docs/TECHNICAL_REFERENCE.md#requirements--tested-environment).

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git
cd AsteroidModeling

# Training, extraction, and evaluation (GPU)
conda env create -f environment.yml
conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn

# Mission-data preparation (CPU; a separate environment)
conda create -n pcgs-data python=3.11
conda activate pcgs-data
pip install -r data/requirements.txt
```

### Data Preparation

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa
```

This prepares mission images, SPICE-derived camera and solar geometry, COLMAP reconstruction, masks, fixed image splits and evaluation references. Use the [data preparation section](#mission-data) for the five campaign identifiers and the required manual Bennu reference download.

### Train, reconstruct and evaluate

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0
python scripts/summarize.py itokawa
```

Arguments are campaign, split and GPU index. Completed stages are skipped on restart; use a new output tag if changing training options.

| Output in `output/itokawa/pcgs_s0/` | Description |
|---|---|
| `point_cloud/iteration_30000/point_cloud.ply` | Trained 2D Gaussian surfels |
| `phot.pt` | Learned photometric parameter |
| `test/ours_30000/` | Held-out renders and ground truth |
| `mesh_mvpoisson_fairoff.ply` | Closed PCGS mesh in body-fixed coordinates (km) |
| `table_mesh_mvpoisson_fairoff_sfm_t20.json` | Geometry metrics |
| `nvs_table.json` | Novel-view metrics |

For separate stages, custom flags, ablations and recovery tips, see the [technical reference](docs/TECHNICAL_REFERENCE.md#training-extraction--evaluation) and [reproducibility guide](docs/REPRODUCIBILITY.md).

## Pipeline Architecture

![PCGS pipeline and intrinsic decomposition of a held-out spacecraft image](docs/static/images/overview.jpg)

### Highlights

- **Photometric constraints.** View-independent scalar albedo and a learned lunar-Lambert scattering law use SPICE solar vectors to constrain the surface orientation.
- **Illumination-dependent regularization.** Albedo total variation at phase angles below 15° and soft cast shadows at higher phase angles, with a directional night-side exclusion band in the silhouette loss.
- **Reference-free shape extraction.** Multi-view depth consensus, screened Poisson reconstruction, biharmonic fairing and a normal offset estimated from SfM tie points. Mission reference meshes are reserved for evaluation.

For the implementation and mathematical definitions, see [`pcgs/extras.py`](pcgs/extras.py) and the [technical method description](docs/TECHNICAL_REFERENCE.md#highlights).

## Benchmark Results

Mean vertex distance (m, lower is better), mean ± sample standard deviation over three fixed random 50/10 splits. These are the reported Table 4 results using the shared evaluation protocol.

| Method | Itokawa (10°) | Ryugu (19°) | Bennu (26–60°) |
|---|---:|---:|---:|
| COLMAP Dense MVS | 0.85 ± 0.01 | 1.13 ± 0.01 | 0.53 ± 0.01 |
| 2DGS | 6.55 ± 3.41 | 2.50 ± 0.08 | 26.77 ± 1.59 |
| GOF | 2.40 ± 0.12 | 4.20 ± 0.08 | OOM |
| RaDe-GS | 0.62 ± 0.01 | 3.12 ± 0.85 | 1.21 ± 0.33 |
| PGSR | 0.99 ± 0.07 | 0.73 ± 0.01 | 3.78 ± 0.85 |
| Asteroid-GS | 1.01 ± 0.10 | 1.27 ± 0.02 | — |
| Asteroid-GS<sup>†</sup> | 0.94 ± 0.03 | 1.29 ± 0.01 | 3.78 ± 1.75 |
| **PCGS** | **0.59 ± 0.02** | **0.62 ± 0.00** | **0.50 ± 0.01** |

<sub>† Default camera-ring scene extent. Other Gaussian-splatting rows use the shared object extent. OOM denotes out-of-memory on an 80 GB GPU. A dash indicates an unreported result.</sub>

PCGS has the lowest reported mean vertex error in these comparisons. COLMAP Dense MVS has lower RMSE, Chamfer distance and higher F@1m on Bennu; PCGS provides closed shapes and novel-view synthesis. These metrics describe different aspects of reconstruction quality.

<details>
<summary>Full benchmark visualization</summary>

![Shape accuracy and held-out image fidelity across all evaluated methods](docs/static/images/numbers.jpg)

</details>

**Full results:** [RMSE, Chamfer, F@1m, normals and PSNR](docs/TECHNICAL_REFERENCE.md#benchmark-results) · [Per-split CSV](supplementary/tables/table_S1_per_split_benchmark.csv) · [Benchmark reproduction](benchmark/README.md)

## Mission Data

Five publicly archived spacecraft image sets. The prepared data directory is `$PCGS_DATA` (default `./datasets`) and is excluded from Git.

| Campaign ID | Mission / camera | Images (train/test) | Phase angle | Reference |
|---|---|---:|---|---|
| `itokawa` | Hayabusa AMICA | 60 (50/10) | 9.3–10.4° | SPC |
| `ryugu_7deg` | Hayabusa2 ONC-T | 60 (50/10) | 7.1–7.3° | SfM-MVS |
| `ryugu_19deg` | Hayabusa2 ONC-T | 60 (50/10) | 18.5–18.7° | SfM-MVS |
| `ryugu_40deg` | Hayabusa2 ONC-T | 48 (40/8) | 39.9–40.3° | SfM-MVS |
| `bennu` | OSIRIS-REx MapCam | 60 (50/10) | 26.1–59.9° | OLA v21 |

> [!IMPORTANT]
> Bennu requires a manual download of the OLA v21 reference mesh before running its preparation script. Follow the [Bennu reference instructions](docs/TECHNICAL_REFERENCE.md#data-preparation). Raw mission data are not redistributed in this repository.

[Exact frame lists and splits](data/lists/) · [Data preparation details](docs/TECHNICAL_REFERENCE.md#data-preparation) · [JAXA DARTS](https://darts.isas.jaxa.jp/) · [NASA PDS Small Bodies Node](https://pds-smallbodies.astro.umd.edu/) · [NASA NAIF](https://naif.jpl.nasa.gov/)

## Training, Extraction &amp; Evaluation

The PCGS options in `train.py` are disabled by default, so the original 2DGS behavior is retained unless explicitly enabled. The paper configurations are in [`configs/`](configs/); the campaign runner computes an object-centric scene extent in km before training. The reference mesh is used only for the final evaluation.

- [Standalone training and full CLI flags](docs/TECHNICAL_REFERENCE.md#standalone-training)
- [Mesh extraction and decomposition](docs/TECHNICAL_REFERENCE.md#mesh-extraction--decomposition)
- [Shared evaluation protocol](docs/TECHNICAL_REFERENCE.md#shared-evaluation-protocol)

## Reproducing the Paper &amp; Benchmark

After preparing all five campaigns in the data environment:

```bash
conda activate pcgs
bash scripts/reproduce_paper.sh 0
python scripts/summarize.py
```

This runs the 12 manuscript PCGS experiments on GPU 0. Set `ALL_SPLITS=1` to run all three splits per campaign. Use [benchmark/README.md](benchmark/README.md) for the six principal baselines, pinned upstream versions, GPU queue, tables and figures. The [reproducibility guide](docs/REPRODUCIBILITY.md) records environment, storage and hardware requirements. Supplementary files can be verified with [the SHA-256 manifest](supplementary/MANIFEST.json).

## Repository Layout

| Path | Purpose |
|---|---|
| [`pcgs/`](pcgs/) | Photometric rendering, training losses and diagnostics |
| [`extraction/`](extraction/) | Depth fusion, Poisson reconstruction, fairing and offset |
| [`evaluation/`](evaluation/) | Shared geometric and novel-view metrics |
| [`data/`](data/) | Mission-data preparation, SPICE/COLMAP scenes and splits |
| [`configs/`](configs/) · [`scripts/`](scripts/) | Campaign settings and reproduction entry points |
| [`benchmark/`](benchmark/) | Baseline wrappers, comparison and manuscript figures |
| [`tests/`](tests/) | CPU regression tests |
| [`paper/`](paper/) · [`supplementary/`](supplementary/) | Manuscript source and supplementary materials |
| [`docs/`](docs/) | Documentation and project website |

Upstream 2DGS modules, their modifications and their license terms are documented in [NOTICE.md](NOTICE.md).

## Tests &amp; CI

CPU-only linting, shell syntax, byte-compilation and unit tests are defined in [`.github/workflows/checks.yml`](.github/workflows/checks.yml). GPU training and mission data preparation are not covered by CPU CI. For documentation changes, run `python docs/check_docs.py` to check local links, anchors, site markup and SVG assets. See [local test commands](docs/TECHNICAL_REFERENCE.md#tests--ci).

## Troubleshooting

Check the [tested dependencies and common issues](docs/TECHNICAL_REFERENCE.md#troubleshooting) before opening an issue. For bug reports, include the campaign, split, exact command, environment and relevant logs. See [CONTRIBUTING.md](CONTRIBUTING.md) and [GitHub Issues](https://github.com/Xin-YuXiao/AsteroidModeling/issues).

## Citation

If you use PCGS or the benchmark, please cite the manuscript using the metadata in [CITATION.cff](CITATION.cff). The manuscript is listed as submitted; an arXiv identifier and archival DOI have not yet been listed in this repository.

```bibtex
@article{xiao2026pcgs,
  title   = {{PCGS}: Photometrically constrained {G}aussian splatting for sparse-view
             asteroid shape reconstruction},
  author  = {Xiao, Xin-Yu and He, Fei and Lin, Wei},
  journal = {Astronomy \& Astrophysics},
  year    = {2026},
  note    = {Submitted}
}
```

## Acknowledgements

PCGS builds on [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) (Huang et al., SIGGRAPH 2024) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al., SIGGRAPH 2023). Our multi-view patch-consistency term follows [PGSR](https://github.com/zju3dv/PGSR), camera poses and the dense MVS baseline use [COLMAP](https://colmap.github.io/), and our benchmark builds on the public implementations of [RaDe-GS](https://github.com/BaowenZ/RaDe-GS), [GOF](https://github.com/autonomousvision/gaussian-opacity-fields), and [Asteroid-GS](https://github.com/zhangxiaojie1243fei-crypto/Asteroid-GS).

This work was supported by the National Natural Science Foundation of China (Grant No. 42388101). We thank the Hayabusa, Hayabusa2, and OSIRIS-REx mission teams, [JAXA DARTS](https://darts.isas.jaxa.jp/), the [NASA PDS Small Bodies Node](https://pds-smallbodies.astro.umd.edu/), and [NASA NAIF](https://naif.jpl.nasa.gov/) for public spacecraft imagery, SPICE kernels, and reference shape models.

---

## License

This repository uses a clear dual-license layout (see [`NOTICE.md`](NOTICE.md) for the complete file-by-file inventory):

| Scope | Paths | License |
|---|---|---|
| **Original PCGS code, extraction, evaluation, data prep &amp; benchmark** | `pcgs/`, `extraction/`, `evaluation/`, `data/`, `configs/`, `scripts/`, `benchmark/`, `tests/`, `docs/`, `supplementary/` | [**MIT License**](LICENSE) |
| **Upstream 2DGS / 3DGS files &amp; CUDA submodules** | `train.py`, `render.py`, `arguments/`, `gaussian_renderer/`, `scene/`, `utils/`, `submodules/` | [**Gaussian-Splatting License**](LICENSE.md) *(non-commercial research &amp; evaluation)* |

Because training invokes `train.py` and the 2DGS CUDA submodules, the end-to-end training pipeline is subject to the terms of [`LICENSE.md`](LICENSE.md). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines and [`SECURITY.md`](SECURITY.md) for security reporting.
