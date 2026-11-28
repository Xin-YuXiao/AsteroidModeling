# PCGS: Photometrically constrained Gaussian splatting for sparse-view asteroid shape reconstruction

**Xin-Yu Xiao · Fei He · Wei Lin**

[Project page](https://xin-yuxiao.github.io/AsteroidModeling/) | [Reproducibility](docs/REPRODUCIBILITY.md) | [Benchmark](benchmark/README.md) | [Supplementary materials](supplementary/README.md)

![Asteroid shape reconstruction from spacecraft images](docs/static/images/teaser.jpg)

PCGS reconstructs asteroid shapes from sparse spacecraft images by incorporating known solar illumination into 2D Gaussian Splatting. It combines lunar-Lambert shading, phase-dependent regularization and multi-view depth fusion.

## Installation

Linux, Python 3.10, PyTorch 2.1.2 and CUDA 11.8. Data preparation uses a separate CPU environment.

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git
cd AsteroidModeling

conda env create -f environment.yml
conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn

conda create -n pcgs-data python=3.11
conda activate pcgs-data
pip install -r data/requirements.txt
```

## Data preparation

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa
```

| Campaign | Instrument | Train / test images |
|---|---|---:|
| `itokawa` | Hayabusa AMICA | 50 / 10 |
| `ryugu_7deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_19deg` | Hayabusa2 ONC-T | 50 / 10 |
| `ryugu_40deg` | Hayabusa2 ONC-T | 40 / 8 |
| `bennu` | OSIRIS-REx MapCam | 50 / 10 |

See the [data guide](docs/REPRODUCIBILITY.md#data-preparation) for mission archives, frame lists and the Bennu reference model.

## Training and evaluation

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0
python scripts/summarize.py itokawa
```

The arguments are campaign, split and GPU index. The runner trains PCGS, renders held-out views, extracts the mesh and computes evaluation metrics. The reconstructed mesh is saved to `output/itokawa/pcgs_s0/mesh_mvpoisson_fairoff.ply`.

To run all 12 PCGS experiments after preparing the five campaigns:

```bash
bash scripts/reproduce_paper.sh 0
```

See [configs/](configs/) for training settings, the [reproduction guide](docs/REPRODUCIBILITY.md) for individual stages and ablations, and [benchmark/](benchmark/README.md) for baseline experiments.

## Results

Mean vertex-to-reference distance (m), mean ± sample standard deviation over three splits.

| Itokawa (10°) | Ryugu (19°) | Bennu (26–60°) |
|---:|---:|---:|
| 0.59 ± 0.02 | 0.62 ± 0.00 | 0.50 ± 0.01 |

[Benchmark results](paper/tables/main.tex) | [Per-split metrics](supplementary/tables/table_S1_per_split_benchmark.csv) | [Videos](https://xin-yuxiao.github.io/AsteroidModeling/#reconstructions)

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

Original PCGS components are under the [MIT License](LICENSE). Upstream Gaussian-Splatting components retain their [research and evaluation license](LICENSE.md). See [NOTICE.md](NOTICE.md) for attribution and license scope.
