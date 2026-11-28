<div align="center">

<h1>PCGS</h1>
<h3>Photometrically Constrained Gaussian Splatting<br>for Sparse-View Asteroid Shape Reconstruction</h3>

**Xin-Yu Xiao<sup>1,2</sup> · Fei He<sup>1,2,*</sup> · Wei Lin<sup>1,2</sup>**

<sup>1</sup> Institute of Geology and Geophysics, Chinese Academy of Sciences<br>
<sup>2</sup> College of Earth and Planetary Sciences, University of Chinese Academy of Sciences<br>
<sup>*</sup> [Corresponding author](mailto:hefei@mail.iggcas.ac.cn)

<a href="https://xin-yuxiao.github.io/AsteroidModeling/"><img src="https://img.shields.io/badge/Project-Website-245d89?style=flat" alt="Project website"></a>
<a href="paper/manuscript.tex"><img src="https://img.shields.io/badge/Manuscript-LaTeX-475569?style=flat" alt="Manuscript source"></a>
<a href="benchmark/README.md"><img src="https://img.shields.io/badge/Benchmark-Results-245d89?style=flat" alt="Benchmark"></a>
<a href="supplementary/README.md"><img src="https://img.shields.io/badge/Supplementary-Materials-475569?style=flat" alt="Supplementary materials"></a>
<a href="https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml"><img src="https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml/badge.svg?branch=main" alt="CPU checks"></a>

<a href="https://xin-yuxiao.github.io/AsteroidModeling/"><img src="docs/static/images/teaser.jpg" width="100%" alt="Held-out spacecraft images, mission reference shapes and reconstructions of Itokawa, Ryugu and Bennu"></a>

<sub>Spacecraft observations, mission reference shapes and reconstructed surfaces rendered from matched viewpoints.</sub>

[Installation](#installation) · [Quick start](#quick-start) · [Results](#results) · [Citation](#citation)

</div>

PCGS reconstructs asteroid shapes from sparse spacecraft images under known solar illumination. It integrates lunar-Lambert shading, phase-dependent regularization and multi-view depth fusion into 2D Gaussian Splatting.

## Results

| Itokawa · 10° | Ryugu · 19° | Bennu · 26–60° |
|:---:|:---:|:---:|
| **0.59 ± 0.02 m** | **0.62 ± 0.00 m** | **0.50 ± 0.01 m** |

Mean vertex-to-reference distance, mean ± sample standard deviation over three splits.

[Main comparison](paper/tables/main.tex) · [Numerical results](supplementary/tables/table_S1_per_split_benchmark.csv) · [Reconstruction videos](https://xin-yuxiao.github.io/AsteroidModeling/#reconstructions)

<details>
<summary>Method overview</summary>

<img src="docs/static/images/overview.jpg" width="100%" alt="Photometric surfel reconstruction pipeline and intrinsic decomposition of a held-out image">

</details>

## Installation

Linux, Python 3.10, PyTorch 2.1.2 and CUDA 11.8.

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git
cd AsteroidModeling

conda env create -f configs/environment.yml
conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
```

Data preparation uses a separate CPU environment:

```bash
conda create -n pcgs-data python=3.11
conda activate pcgs-data
pip install -r configs/data-requirements.txt
```

## Quick start

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa

conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0
python scripts/summarize.py itokawa
```

The runner takes the campaign, split and GPU index, and performs training, held-out rendering, mesh extraction and evaluation. The reconstructed shape is saved to `output/itokawa/pcgs_s0/mesh_mvpoisson_fairoff.ply`.

### Datasets

| Campaign | Instrument | Train / test |
|---|---|---:|
| `itokawa` | Hayabusa AMICA | 50 / 10 |
| `ryugu_7deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_19deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_40deg` | Hayabusa2 ONC-T | 40 / 8 |
| `bennu` | OSIRIS-REx MapCam | 50 / 10 |

For archive links, exact image splits and the Bennu reference download, see [data preparation](docs/REPRODUCIBILITY.md#data-preparation).

### Full reproduction

After preparing all five campaigns:

```bash
conda activate pcgs
bash scripts/reproduce_paper.sh 0
```

[Reproduction guide](docs/REPRODUCIBILITY.md) · [Configurations](configs/) · [Benchmark](benchmark/README.md)

## Citation

```bibtex
@unpublished{xiao2026pcgs,
  title  = {{PCGS}: Photometrically constrained {G}aussian splatting for sparse-view asteroid shape reconstruction},
  author = {Xiao, Xin-Yu and He, Fei and Lin, Wei},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgments

PCGS builds on [2DGS](https://github.com/hbb1/2d-gaussian-splatting) and [3DGS](https://github.com/graphdeco-inria/gaussian-splatting). We thank the Hayabusa, Hayabusa2 and OSIRIS-REx teams and the JAXA and NASA archives. This work was supported by NSFC Grant 42388101.

## License

Original PCGS components are under the [MIT License](LICENSE). Upstream components retain the [Gaussian-Splatting License](licenses/LICENSE.md). See [license scope and attribution](licenses/NOTICE.md).
