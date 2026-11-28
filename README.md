<div align="center">

# PCGS: Photometrically Constrained Gaussian Splatting<br>for Sparse-View Asteroid Shape Reconstruction

**Xin-Yu Xiao<sup>1,2</sup> · Fei He<sup>1,2,*</sup> · Wei Lin<sup>1,2</sup>**

<sup>1</sup> Institute of Geology and Geophysics, Chinese Academy of Sciences<br>
<sup>2</sup> College of Earth and Planetary Sciences, University of Chinese Academy of Sciences<br>
<sup>*</sup> [Corresponding author](mailto:hefei@mail.iggcas.ac.cn)

[**Project page**](https://xin-yuxiao.github.io/AsteroidModeling/) &nbsp;·&nbsp; [Manuscript](paper/manuscript.tex) &nbsp;·&nbsp; [Supplementary](supplementary/README.md)

[![CPU checks](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml)
[![Documentation](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/documentation.yml/badge.svg?branch=main)](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/documentation.yml)

<img src="docs/static/images/teaser.jpg" width="100%" alt="Held-out spacecraft images, mission reference shapes and PCGS, PGSR and Asteroid-GS reconstructions of Itokawa, Ryugu and Bennu.">

<sub>Spacecraft observations and reconstructed surfaces under matched viewing geometry.</sub>

</div>

PCGS reconstructs asteroid shapes from sparse spacecraft images using known solar illumination. It integrates lunar-Lambert shading, phase-dependent regularization and multi-view depth fusion into 2D Gaussian Splatting.

[Installation](#installation) · [Quick start](#quick-start) · [Results](#results) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Benchmark](benchmark/README.md)

## Installation

Tested with Linux, Python 3.10, PyTorch 2.1.2 and CUDA 11.8.

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git
cd AsteroidModeling

conda env create -f environment.yml
conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
```

Create a separate environment for data preparation:

```bash
conda create -n pcgs-data python=3.11
conda activate pcgs-data
pip install -r data/requirements.txt
```

## Quick start

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa

conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0
python scripts/summarize.py itokawa
```

The arguments to `run_campaign.sh` specify the campaign, split and GPU index. The script trains PCGS, renders held-out views, extracts the mesh and evaluates the reconstruction.

The reconstructed shape is saved to `output/itokawa/pcgs_s0/mesh_mvpoisson_fairoff.ply`.

### Datasets

| Campaign | Instrument | Training / test |
|---|---|---:|
| `itokawa` | Hayabusa AMICA | 50 / 10 |
| `ryugu_7deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_19deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_40deg` | Hayabusa2 ONC-T | 40 / 8 |
| `bennu` | OSIRIS-REx MapCam | 50 / 10 |

See [data preparation](docs/REPRODUCIBILITY.md#data-preparation) for mission archives, exact splits and the Bennu reference model.

### Reproduce the experiments

After preparing all five campaigns, run:

```bash
conda activate pcgs
bash scripts/reproduce_paper.sh 0
```

[Training settings](configs/) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Baseline experiments](benchmark/README.md)

## Results

| Itokawa (10°) | Ryugu (19°) | Bennu (26–60°) |
|:---:|:---:|:---:|
| **0.59 ± 0.02 m** | **0.62 ± 0.00 m** | **0.50 ± 0.01 m** |

Mean vertex-to-reference distance, mean ± sample standard deviation over three splits.

[Main comparison table](paper/tables/main.tex) · [Per-split metrics](supplementary/tables/table_S1_per_split_benchmark.csv) · [Reconstruction videos](https://xin-yuxiao.github.io/AsteroidModeling/#reconstructions)

<details>
<summary>Method overview</summary>

<img src="docs/static/images/overview.jpg" alt="Photometric reconstruction pipeline and intrinsic decomposition of a held-out view" width="100%">

</details>

## Code structure

| Directory | Purpose |
|---|---|
| [`pcgs/`](pcgs/) | Photometric rendering and optimization |
| [`data/`](data/) · [`configs/`](configs/) | Mission data, splits and training configurations |
| [`extraction/`](extraction/) · [`evaluation/`](evaluation/) | Shape extraction and evaluation |
| [`scripts/`](scripts/) · [`benchmark/`](benchmark/) | Experiments and benchmark reproduction |
| [`supplementary/`](supplementary/) | Movies and numerical results |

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

Original PCGS components are under the [MIT License](LICENSE). Upstream Gaussian-Splatting components retain their [research and evaluation license](LICENSE.md). See [NOTICE.md](NOTICE.md).
