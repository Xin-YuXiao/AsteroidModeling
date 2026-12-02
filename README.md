<div align="center">

# PCGS: Photometrically Constrained Gaussian Splatting<br>for Sparse-View Asteroid Shape Reconstruction

**Xin-Yu Xiao<sup>1,2</sup> &nbsp;&middot;&nbsp; Fei He<sup>1,2,\*</sup> &nbsp;&middot;&nbsp; Wei Lin<sup>1,2</sup>**

<sup>1</sup>Institute of Geology and Geophysics, Chinese Academy of Sciences &nbsp;&middot;&nbsp;
<sup>2</sup>University of Chinese Academy of Sciences<br>
<sup>\*</sup>Corresponding author: [hefei@mail.iggcas.ac.cn](mailto:hefei@mail.iggcas.ac.cn)

<p>
  <a href="https://xin-yuxiao.github.io/AsteroidModeling/"><img src="https://img.shields.io/badge/Project_Page-Live_360°_Gallery-c2410c?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="supplementary/README.md"><img src="https://img.shields.io/badge/Supplementary-5_Movies_%2B_3_CSVs-1b365d?style=for-the-badge&logo=youtube&logoColor=white" alt="Supplementary"></a>
  <a href="docs/REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/Reproducibility-FAIR_Guide-0f766e?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Reproducibility"></a>
  <a href="https://arxiv.org/abs/2611.39885"><img src="https://img.shields.io/badge/arXiv-2611.39885-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv:2611.39885"></a>
</p>

<p>
  <a href="https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml"><img src="https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml/badge.svg" alt="CI"></a>
  <a href="configs/environment.yml"><img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10"></a>
  <a href="configs/environment.yml"><img src="https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.1.2"></a>
  <a href="configs/environment.yml"><img src="https://img.shields.io/badge/CUDA-11.8-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 11.8"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Code_Style-Ruff-261230?style=flat-square&logo=ruff&logoColor=white" alt="Ruff"></a>
  <a href="#acknowledgements--license"><img src="https://img.shields.io/badge/License-MIT_%2B_3DGS-blue?style=flat-square" alt="License"></a>
</p>

<img src="docs/static/images/teaser.jpg" width="100%" alt="Held-out spacecraft views of Itokawa (10°), Ryugu (19°), and Bennu (26–60°) compared against mission references and reconstructions from PCGS, PGSR, and Asteroid-GS">

<sub><em>Held-out spacecraft views of Itokawa (Hayabusa AMICA, 10&deg;), Ryugu (Hayabusa2 ONC-T, 19&deg;), and Bennu (OSIRIS-REx MapCam, 26&ndash;60&deg;) compared against mission references (SPC, SfM-MVS, OLA laser altimetry) and reconstructions from PCGS, PGSR, and Asteroid-GS from identical poses.</em></sub>

</div>

<br>

| Metric | Result | Scope |
|---|---|---|
| **Global Shape Accuracy** | **`0.50–0.75 m`** mean error | All 5 campaigns (7&deg;&ndash;60&deg;); **`0.50–0.62 m`** on Itokawa, Ryugu (19&deg;), and Bennu OLA |
| **Watertight Volume Fidelity** | **`≤ 0.38%`** registered | Zero boundary edges on every split (`-3.4%` to `+1.1%` at nominal SPICE scale) |
| **Single-GPU Runtime** | **`~30 min`** end-to-end | `17–47 min` training (median `27 min`) + `4–10 min` reference-free meshing (1&times; A100) |
| **Multi-Baseline Suite** | **6 baselines** | Beats 2DGS, GOF, RaDe-GS, PGSR &amp; Asteroid-GS; matches/exceeds COLMAP Dense MVS |

> **TL;DR:** **PCGS** extends [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) with planetary lunar-Lambert shading under known SPICE solar vectors, a scaled terminator night-side band, a 15&deg; albedo-TV / detached cast-shadow phase switch, and sunlit-consistent depth-consensus meshing&mdash;building watertight, sub-metre global asteroid models from **40&ndash;50 early-rendezvous images** on a single GPU.

---

### News

- **[2026-11-29]** PCGS is available as an [arXiv preprint (arXiv:2611.39885)](https://arxiv.org/abs/2611.39885).
- **[2026-11]** Released the **interactive 360&deg; project page** ([xin-yuxiao.github.io/AsteroidModeling](https://xin-yuxiao.github.io/AsteroidModeling/)) and supplementary package ([`supplementary/`](supplementary/README.md): 5 turntable movies + 3 machine-readable CSV tables).
- **[2026-11]** Added detached (`stop-gradient`) Sun-view occluder depth and wide-phase sunlit depth consensus, achieving **`0.50 ± 0.01 m`** mean error against Bennu's OSIRIS-REx OLA laser-altimeter model (watertight on all splits).
- **[2026-11]** Expanded the benchmark to **6 baselines** with full 3-split evaluations of **RaDe-GS** and **COLMAP Dense MVS**, plus local Ryugu boulder comparisons (Appendix B).

---

## 360&deg; Turntable Gallery

<div align="center">
  <a href="https://xin-yuxiao.github.io/AsteroidModeling/#gallery">
    <img src="docs/static/images/gallery_preview.jpg" width="100%" alt="360-degree studio turntable showcase of Itokawa, Ryugu, Bennu OLA, and Bennu baseline comparisons">
  </a>
  <sub><b>Click the preview above to launch the interactive 360&deg; player on the Project Page</b>, or browse the individual MP4 movies directly:
  <a href="supplementary/movies/movie_S1_itokawa_turntable.mp4">Movie S1 (Itokawa)</a> &middot;
  <a href="supplementary/movies/movie_S2_ryugu_turntable.mp4">Movie S2 (Ryugu 19&deg;)</a> &middot;
  <a href="supplementary/movies/movie_S3_bennu_turntable.mp4">Movie S3 (Bennu OLA)</a> &middot;
  <a href="supplementary/movies/movie_S4_bennu_baselines.mp4">Movie S4 (Bennu 4-Method)</a> &middot;
  <a href="supplementary/movies/movie_S5_ryugu_multiphase.mp4">Movie S5 (Ryugu 7&deg;/19&deg;/40&deg;)</a></sub>
</div>

---

## Method Overview

![PCGS pipeline overview and held-out intrinsic decomposition on Ryugu](docs/static/images/overview.jpg)

1. **Photometric rendering under the known Sun (`pcgs/extras.py`):** Planar surfels carry a view-independent scalar albedo (`--sh_degree 0`) shaded by the learned lunar-Lambert law under each frame's SPICE solar vector, multiplied for $\alpha \ge 15^\circ$ by soft cast shadows from a $1024^2$ virtual Sun camera with detached occluder depth (`stop-gradient`): $\hat{I} = A \cdot \Phi(\mu_0, \mu; L) \cdot V$.
2. **Terminator protection &amp; 15&deg; phase switch:** A directional night-side band of width $w_{\mathrm{night}} = 1.5\,r(1-\cos\alpha) + 5\text{ px}$ beyond the sunlit limb is excluded from silhouette carving (cutting split-0 Bennu error eightfold from `4.18 m` to `0.51 m`). Below $15^\circ$ phase, an isotropic albedo TV prior separates slope from reflectance; at $\alpha \ge 15^\circ$, detached cast shadows activate instead.
3. **Reference-free watertight meshing (`extraction/`):** Median depths confirmed by $\ge 3$ of 6 neighbouring views within `1.5 m` (sunlit pixels $\mu_0 > 0$ on wide-phase Bennu) are meshed via depth-11 screened Poisson reconstruction, repaired across unsupported concavities (`> 2 m` from TSDF) by biharmonic fairing, and aligned to SfM tie points&mdash;with zero reference-model input.

---

## Benchmark Highlights

Three-split mean &plusmn; SD (`ddof=1`, 50 train / 10 test views; Table 4 of the manuscript). **Bold** = best mean, <u>underline</u> = second best.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3" align="center">Itokawa (10&deg;, SPC)</th>
      <th colspan="3" align="center">Ryugu (19&deg;, SfM-MVS)</th>
      <th colspan="3" align="center">Bennu (26&ndash;60&deg;, OLA)</th>
    </tr>
    <tr>
      <th align="right">Mean &darr;</th>
      <th align="right">RMSE &darr;</th>
      <th align="right">F@1m &uarr;</th>
      <th align="right">Mean &darr;</th>
      <th align="right">RMSE &darr;</th>
      <th align="right">F@1m &uarr;</th>
      <th align="right">Mean &darr;</th>
      <th align="right">RMSE &darr;</th>
      <th align="right">F@1m &uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="left">COLMAP MVS</td><td align="right">0.85 &plusmn; 0.01</td><td align="right">1.49 &plusmn; 0.04</td><td align="right">0.808</td><td align="right">1.13 &plusmn; 0.01</td><td align="right">1.76 &plusmn; 0.04</td><td align="right">0.718</td><td align="right"><u>0.53</u> &plusmn; 0.01</td><td align="right"><b>0.71</b> &plusmn; 0.05</td><td align="right"><b>0.818</b></td></tr>
    <tr><td align="left">2DGS</td><td align="right">6.55 &plusmn; 3.41</td><td align="right">17.96 &plusmn; 11.62</td><td align="right">0.546</td><td align="right">2.50 &plusmn; 0.08</td><td align="right">3.80 &plusmn; 0.17</td><td align="right">0.416</td><td align="right">26.77 &plusmn; 1.59</td><td align="right">41.64 &plusmn; 2.69</td><td align="right">0.138</td></tr>
    <tr><td align="left">GOF</td><td align="right">2.40 &plusmn; 0.12</td><td align="right">4.66 &plusmn; 0.45</td><td align="right">0.362</td><td align="right">4.20 &plusmn; 0.08</td><td align="right">5.98 &plusmn; 0.15</td><td align="right">0.162</td><td align="center" colspan="3"><em>OOM (&gt;80 GB VRAM)</em></td></tr>
    <tr><td align="left">RaDe-GS</td><td align="right"><u>0.62</u> &plusmn; 0.01</td><td align="right"><b>0.94</b> &plusmn; 0.03</td><td align="right"><u>0.828</u></td><td align="right">3.12 &plusmn; 0.85</td><td align="right">4.19 &plusmn; 1.23</td><td align="right">0.249</td><td align="right">1.21 &plusmn; 0.33</td><td align="right">4.76 &plusmn; 1.72</td><td align="right">0.760</td></tr>
    <tr><td align="left">PGSR</td><td align="right">0.99 &plusmn; 0.07</td><td align="right">2.83 &plusmn; 0.46</td><td align="right">0.812</td><td align="right"><u>0.73</u> &plusmn; 0.01</td><td align="right"><u>1.18</u> &plusmn; 0.04</td><td align="right"><u>0.787</u></td><td align="right">3.78 &plusmn; 0.85</td><td align="right">11.26 &plusmn; 3.39</td><td align="right">0.689</td></tr>
    <tr><td align="left">Asteroid-GS</td><td align="right">1.01 &plusmn; 0.10</td><td align="right">2.10 &plusmn; 0.41</td><td align="right">0.649</td><td align="right">1.27 &plusmn; 0.02</td><td align="right">1.88 &plusmn; 0.03</td><td align="right">0.525</td><td align="center" colspan="3">&mdash;</td></tr>
    <tr><td align="left">Asteroid-GS<sup>&dagger;</sup></td><td align="right">0.94 &plusmn; 0.03</td><td align="right">1.82 &plusmn; 0.17</td><td align="right">0.658</td><td align="right">1.29 &plusmn; 0.01</td><td align="right">1.98 &plusmn; 0.02</td><td align="right">0.530</td><td align="right">3.78 &plusmn; 1.75</td><td align="right">8.69 &plusmn; 5.00</td><td align="right">0.368</td></tr>
    <tr><td align="left"><b>PCGS (this work)</b></td><td align="right"><b>0.59</b> &plusmn; 0.02</td><td align="right"><u>1.02</u> &plusmn; 0.15</td><td align="right"><b>0.853</b></td><td align="right"><b>0.62</b> &plusmn; 0.00</td><td align="right"><b>0.89</b> &plusmn; 0.01</td><td align="right"><b>0.798</b></td><td align="right"><b>0.50</b> &plusmn; 0.01</td><td align="right"><u>0.78</u> &plusmn; 0.02</td><td align="right"><u>0.794</u></td></tr>
  </tbody>
</table>

<sub><sup>&dagger;</sup>Default camera-ring extent (all other GS rows use shared object extent). On Bennu, PCGS preserves boulder surface area better than COLMAP MVS (`-12.3 ± 0.3%` vs. `-16.4 ± 0.3%`), closes every split (volume `+0.37, +0.38, +0.37%` reg.; `+1.09, +1.10, +1.08%` nominal), and leads test PSNR (`22.7 ± 0.6 dB`). Machine-readable splits: [`table_S1`](supplementary/tables/table_S1_per_split_benchmark.csv) &middot; [`table_S2`](supplementary/tables/table_S2_enclosed_volumes.csv) &middot; [`table_S3`](supplementary/tables/table_S3_phase_and_ablations.csv).</sub>

<details>
<summary><b>Expand complete Table 4 (Chamfer, Normal, PSNR), Fig. 3, and Table 6 (7&deg;&ndash;60&deg; Phase Sweep)</b></summary>

<br>

![All-method benchmark comparison on Itokawa, Ryugu, and Bennu](docs/static/images/numbers.jpg)

#### Complete Table 4 (3-split mean &plusmn; SD)

| Body / Method | Mean (m) &darr; | RMSE (m) &darr; | Chamfer (m) &darr; | F@1m &uarr; | Normal (&deg;) &darr; | PSNR (dB) &uarr; |
|---|---:|---:|---:|---:|---:|---:|
| ***Itokawa (AMICA, 10&deg;; SPC reference)*** | | | | | | |
| COLMAP MVS | 0.85 &plusmn; 0.01 | 1.49 &plusmn; 0.04 | 0.71 &plusmn; 0.01 | 0.808 &plusmn; 0.003 | 15.1 &plusmn; 0.1 | &mdash; |
| 2DGS | 6.55 &plusmn; 3.41 | 17.96 &plusmn; 11.62 | 4.63 &plusmn; 1.92 | 0.546 &plusmn; 0.035 | 24.1 &plusmn; 2.4 | 33.6 &plusmn; 1.0 |
| GOF | 2.40 &plusmn; 0.12 | 4.66 &plusmn; 0.45 | 3.01 &plusmn; 0.24 | 0.362 &plusmn; 0.004 | 41.5 &plusmn; 0.4 | 38.0 &plusmn; 0.6 |
| RaDe-GS | <u>0.62</u> &plusmn; 0.01 | **0.94** &plusmn; 0.03 | <u>0.66</u> &plusmn; 0.00 | <u>0.828</u> &plusmn; 0.003 | <u>13.6</u> &plusmn; 0.2 | **40.0** &plusmn; 0.9 |
| PGSR | 0.99 &plusmn; 0.07 | 2.83 &plusmn; 0.46 | 0.76 &plusmn; 0.03 | 0.812 &plusmn; 0.001 | 14.3 &plusmn; 0.1 | <u>39.3</u> &plusmn; 0.8 |
| Asteroid-GS | 1.01 &plusmn; 0.10 | 2.10 &plusmn; 0.41 | 1.76 &plusmn; 0.55 | 0.649 &plusmn; 0.031 | 13.9 &plusmn; 1.1 | 29.6 &plusmn; 0.9 |
| Asteroid-GS<sup>&dagger;</sup> | 0.94 &plusmn; 0.03 | 1.82 &plusmn; 0.17 | 1.54 &plusmn; 0.16 | 0.658 &plusmn; 0.008 | **12.7** &plusmn; 0.2 | 29.5 &plusmn; 0.5 |
| **PCGS (this work)** | **0.59** &plusmn; 0.02 | <u>1.02</u> &plusmn; 0.15 | **0.59** &plusmn; 0.01 | **0.853** &plusmn; 0.005 | 14.7 &plusmn; 0.2 | 36.5 &plusmn; 0.5 |
| ***Ryugu (ONC-T, 19&deg;; SfM-MVS reference)*** | | | | | | |
| COLMAP MVS | 1.13 &plusmn; 0.01 | 1.76 &plusmn; 0.04 | 0.87 &plusmn; 0.01 | 0.718 &plusmn; 0.003 | 11.9 &plusmn; 0.1 | &mdash; |
| 2DGS | 2.50 &plusmn; 0.08 | 3.80 &plusmn; 0.17 | 1.96 &plusmn; 0.07 | 0.416 &plusmn; 0.010 | 28.0 &plusmn; 0.4 | 34.9 &plusmn; 1.8 |
| GOF | 4.20 &plusmn; 0.08 | 5.98 &plusmn; 0.15 | 4.50 &plusmn; 0.11 | 0.162 &plusmn; 0.003 | 42.4 &plusmn; 0.3 | 33.5 &plusmn; 0.0 |
| RaDe-GS | 3.12 &plusmn; 0.85 | 4.19 &plusmn; 1.23 | 3.43 &plusmn; 0.86 | 0.249 &plusmn; 0.050 | 32.6 &plusmn; 7.7 | **35.8** &plusmn; 0.9 |
| PGSR | <u>0.73</u> &plusmn; 0.01 | <u>1.18</u> &plusmn; 0.04 | <u>0.76</u> &plusmn; 0.01 | <u>0.787</u> &plusmn; 0.005 | 14.5 &plusmn; 0.1 | <u>35.2</u> &plusmn; 0.2 |
| Asteroid-GS | 1.27 &plusmn; 0.02 | 1.88 &plusmn; 0.03 | 1.42 &plusmn; 0.03 | 0.525 &plusmn; 0.005 | <u>11.4</u> &plusmn; 0.0 | 22.7 &plusmn; 0.2 |
| Asteroid-GS<sup>&dagger;</sup> | 1.29 &plusmn; 0.01 | 1.98 &plusmn; 0.02 | 1.52 &plusmn; 0.02 | 0.530 &plusmn; 0.004 | **11.3** &plusmn; 0.0 | 22.7 &plusmn; 0.0 |
| **PCGS (this work)** | **0.62** &plusmn; 0.00 | **0.89** &plusmn; 0.01 | **0.73** &plusmn; 0.00 | **0.798** &plusmn; 0.000 | 12.1 &plusmn; 0.0 | 31.3 &plusmn; 0.1 |
| ***Bennu (MapCam, 26&ndash;60&deg;; OLA reference)*** | | | | | | |
| COLMAP MVS | <u>0.53</u> &plusmn; 0.01 | **0.71** &plusmn; 0.05 | **0.67** &plusmn; 0.07 | **0.818** &plusmn; 0.021 | **29.1** &plusmn; 0.3 | &mdash; |
| 2DGS | 26.77 &plusmn; 1.59 | 41.64 &plusmn; 2.69 | 26.85 &plusmn; 0.33 | 0.138 &plusmn; 0.023 | 53.3 &plusmn; 0.8 | 20.1 &plusmn; 0.6 |
| RaDe-GS | 1.21 &plusmn; 0.33 | 4.76 &plusmn; 1.72 | 3.72 &plusmn; 1.58 | 0.760 &plusmn; 0.038 | 32.3 &plusmn; 0.6 | <u>20.7</u> &plusmn; 0.3 |
| PGSR | 3.78 &plusmn; 0.85 | 11.26 &plusmn; 3.39 | 3.84 &plusmn; 0.81 | 0.689 &plusmn; 0.049 | 38.0 &plusmn; 1.3 | 20.3 &plusmn; 0.3 |
| Asteroid-GS<sup>&dagger;</sup> | 3.78 &plusmn; 1.75 | 8.69 &plusmn; 5.00 | 5.94 &plusmn; 3.47 | 0.368 &plusmn; 0.035 | 33.1 &plusmn; 1.3 | 17.6 &plusmn; 1.0 |
| **PCGS (this work)** | **0.50** &plusmn; 0.01 | <u>0.78</u> &plusmn; 0.02 | <u>0.76</u> &plusmn; 0.01 | <u>0.794</u> &plusmn; 0.010 | <u>31.6</u> &plusmn; 0.3 | **22.7** &plusmn; 0.6 |

#### Phase-Angle Sweep across All Five Campaigns (Table 6, split 0 · Mean m / F@1m)

| Method | Ryugu 7&deg; | Itokawa 10&deg; | Ryugu 19&deg; | Ryugu 40&deg; | Bennu 26&ndash;60&deg; |
|---|---:|---:|---:|---:|---:|
| COLMAP MVS | &mdash; | 0.85 / 0.805 | 1.12 / 0.721 | 1.16 / 0.668 | <u>0.55</u> / **0.837** |
| PGSR | 0.84 / **0.730** | 0.90 / 0.812 | 0.72 / 0.789 | 0.92 / 0.711 | 4.06 / 0.642 |
| Asteroid-GS | 1.45 / 0.491 | 1.10 / 0.621 | 1.29 / 0.519 | 1.25 / 0.527 | 2.85 / 0.408 |
| PCGS w/o phase switch | **0.74** / <u>0.720</u> | 0.68 / 0.841 | <u>0.64</u> / 0.779 | <u>0.68</u> / <u>0.743</u> | 2.44 / 0.606 |
| PCGS w/o night-side band | 0.76 / 0.708 | **0.58** / <u>0.846</u> | **0.62** / <u>0.791</u> | 0.71 / 0.709 | 4.18 / 0.444 |
| **PCGS (this work)** | <u>0.75</u> / 0.712 | <u>0.60</u> / **0.849** | **0.62** / **0.798** | **0.66** / **0.757** | **0.51** / <u>0.788</u> |

<sub>Asteroid-GS uses object extent except on Bennu (camera-ring extent<sup>&dagger;</sup>). Across all five campaigns (7&deg;&ndash;60&deg;), PCGS holds mean errors within `0.50–0.75 m` (first split `0.51–0.75 m`).</sub>

</details>

---

## Quick Start

Tested on **Ubuntu 22.04**, **CUDA 11.8**, **Python 3.10**, **PyTorch 2.1.2** (fits within 24 GB VRAM; ~5 GB prepared scenes).

### Installation

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git && cd AsteroidModeling

# GPU training & meshing environment
conda env create -f configs/environment.yml && conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn

# Separate CPU-only data-preparation environment (pycolmap + spiceypy)
conda create -n pcgs-data python=3.11 && conda activate pcgs-data
pip install -r configs/data-requirements.txt
```

### 2. Prepare Mission Data

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa   # also: ryugu_7deg, ryugu_19deg, ryugu_40deg, bennu
```

> [!IMPORTANT]
> **Bennu OLA reference (manual download):** Before running `prepare_data.sh bennu`, place `g_00880mm_alt_obj_0000n00000_v021.obj` from the NASA PDS Small Bodies Node OSIRIS-REx shape archive at `datasets/bennu/shape/g_00880mm_alt_obj_0000n00000_v021.obj`.

### 3. Train, Extract Watertight Mesh &amp; Evaluate

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0   # <campaign> <split 0|1|2> [gpu=0]
python scripts/summarize.py itokawa
```

Outputs are written to `output/itokawa/pcgs_s0/` (completed stages auto-resume):
- **`mesh_mvpoisson_fairoff.ply`** &mdash; closed PCGS shape model (body-fixed frame, km; 0 boundary edges).
- `point_cloud/iteration_30000/point_cloud.ply` &amp; `phot.pt` &mdash; trained 2D surfels and learned lunar-Lambert $L$.
- `table_mesh_mvpoisson_fairoff_sfm_t20.json` &amp; `nvs_table.json` &mdash; 3D geometry and novel-view metrics.

To reproduce **all 12 manuscript runs** on one GPU:

```bash
bash scripts/reproduce_paper.sh 0 && python scripts/summarize.py
```

---

## Advanced Usage &amp; Documentation

<details>
<summary><b>Standalone CLI, Full Flag Reference &amp; Ablation Variants</b></summary>

<br>

```bash
S=datasets/itokawa/scene_split0
export OBJECT_EXTENT=$(python -c "import numpy as np; p=np.loadtxt('$S/sparse/0/points3D.txt', usecols=(1,2,3), comments='#'); print(round(1.1*np.percentile(np.linalg.norm(p,axis=1),99),5))")

python train.py -s "$S" -m output/itokawa/pcgs_s0 --eval \
  --depth_ratio 1 --lambda_mask 0.05 --sun_shading --sh_degree 0 --lambda_mv 0.15 --mv_mode ncc --pixfix \
  --limb_halfmax --lambda_albedo_tv 0.1 --tv_max_phase 15 --cast_shadows --shadow_slope 1.0 \
  --shadow_gate 0.9 --shadow_min_phase 15 --sil_night
```

| Flag | Description | Default | Paper (`configs/*.sh`) |
|---|---|---:|---:|
| `--sun_shading` | Lunar-Lambert shading under SPICE Sun from `--shading_from_iter` (`3000`) | off | on |
| `--sh_degree` | SH degree (`0` = view-independent scalar albedo) | `3` | `0` |
| `--depth_ratio` | Surfel depth blend (`1` = median termination depth) | `0.0` | `1` |
| `--lambda_mask`, `--limb_halfmax`, `--sil_night` | Silhouette BCE, 50% limb refinement, directional night-side band | `0.0`, off, off | `0.05`, on, on |
| `--lambda_mv`, `--mv_mode` | Plane-warped 7&times;7 multi-view NCC loss from iter `7000` | `0.0`, `ncc` | `0.15`, `ncc` |
| `--lambda_albedo_tv`, `--tv_max_phase` | Isotropic albedo TV for views with phase `&lt; tv_max_phase` | `0.0`, `180` | `0.1`, `15` |
| `--cast_shadows`, `--shadow_slope`, `--shadow_gate`, `--shadow_min_phase` | Detached Sun-view cast-shadow map (`1024²`, bias `3.0 m`, softness `0.5 m`) | off, `0`, `0`, `0` | on, `1.0`, `0.9`, `15` |
| `--pixfix` | Align rasteriser principal point &amp; depth lifting to COLMAP pixel centres | off | on |

Run controlled ablations with `DROP_FLAGS`, `EXTRA_FLAGS`, and `TAG`:

```bash
DROP_FLAGS=--sil_night TAG=pcgs_noband bash scripts/run_campaign.sh bennu 0 0
EXTRA_FLAGS="--lambda_mv 0" TAG=pcgs_nomv bash scripts/run_campaign.sh itokawa 0 0
DROP_FLAGS="--sun_shading --cast_shadows" EXTRA_FLAGS="--sh_degree 3 --lambda_albedo_tv 0" \
  TAG=pcgs_sh3 bash scripts/run_campaign.sh itokawa 0 0
```

</details>

<details>
<summary><b>Standalone Mesh Extraction, Shared Evaluation Protocol &amp; CPU Tests</b></summary>

<br>

```bash
# Extraction (zero reference input)
M=output/itokawa/pcgs_s0; S=datasets/itokawa/scene_split0
python pcgs/render_views.py -s "$S" -m "$M" --sun_shading
python extraction/mvfuse.py -s "$S" -m "$M"
python extraction/fair_holes.py "$M"
python extraction/offset_to_sfm.py "$S" "$M/mesh_mvpoisson_fair.ply" "$M/mesh_mvpoisson_fairoff.ply"

# Shared evaluation protocol
SC=datasets/itokawa/scene; MESH="$M/mesh_mvpoisson_fairoff"
python evaluation/align_to_sfm.py "$SC" "$MESH.ply" "${MESH}_sfm.ply"
python evaluation/smooth_mesh.py "${MESH}_sfm.ply" "${MESH}_sfm_t20.ply" 20
python evaluation/eval_mesh.py --rec "${MESH}_sfm_t20.ply" --ref datasets/itokawa/ref_mesh_km.ply \
  --out "$M/table_mesh_mvpoisson_fairoff_sfm_t20.json" --keep-largest \
  --frame-tf "$SC/frame_to_ref.json" --align similarity frame --samples 1000000
python evaluation/nvs_metrics.py --run "$M" --device cuda

# CPU CI checks (mirrors .github/workflows/checks.yml)
ruff check pcgs extraction evaluation data scripts tests benchmark
python -m compileall -q train.py render.py arguments gaussian_renderer scene utils pcgs extraction evaluation data scripts benchmark
python -m pytest -q
```

</details>

<details>
<summary><b>Troubleshooting Common Build &amp; Runtime Issues</b></summary>

<br>

- **`undefined symbol: iJIT_NotifyEvent` on `import torch`:** Keep `mkl=2023.1.0` as pinned in [`configs/environment.yml`](configs/environment.yml).
- **`No module named pkg_resources` during CUDA build:** Keep `setuptools<70` as pinned in [`configs/environment.yml`](configs/environment.yml).
- **Submodule CUDA version mismatch:** Export `CUDA_HOME=/usr/local/cuda-11.8` and install with `--no-build-isolation`.
- **`GLIBCXX_... not found` (OpenCV/Open3D):** `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` (automatic in `scripts/run_campaign.sh`).
- **Blurry surface or exploding densification:** Confirm `OBJECT_EXTENT` is exported in km.

</details>

- **Full FAIR Reproducibility Guide:** [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
- **Six-Baseline Benchmark &amp; Figure Scripts:** [`benchmark/README.md`](benchmark/README.md)
- **Supplementary Package (Movies S1&ndash;S5 &amp; CSVs S1&ndash;S3):** [`supplementary/README.md`](supplementary/README.md)

---

## Datasets &amp; Repository Layout

| Campaign | Instrument | Images | Distance (km) | Pixel Scale | Phase (&alpha;) | Splits | Reference Model |
|---|---|---:|---:|---:|---:|---|---|
| `ryugu_7deg` | Hayabusa2 ONC-T | 60 | 20.18&ndash;20.26 | 2.18&ndash;2.19 m | 7.1&ndash;7.3&deg; | 1&times; 50/10 | SfM-MVS (3.0M) |
| `itokawa` | Hayabusa AMICA | 60 | 7.32&ndash;8.00 | 0.73&ndash;0.79 m | 9.3&ndash;10.4&deg; | 3&times; 50/10 | SPC (3.1M) |
| `ryugu_19deg` | Hayabusa2 ONC-T | 60 | 19.90&ndash;20.09 | 2.15&ndash;2.17 m | 18.5&ndash;18.7&deg; | 3&times; 50/10 | SfM-MVS (3.0M) |
| `ryugu_40deg` | Hayabusa2 ONC-T | 48 | 21.77&ndash;21.89 | 2.35&ndash;2.36 m | 39.9&ndash;40.3&deg; | 2&times; 40/8 | SfM-MVS (3.0M) |
| `bennu` | OSIRIS-REx MapCam | 60 | 9.07&ndash;38.31 | 0.62&ndash;2.60 m | 26.1&ndash;59.9&deg; | 3&times; 50/10 | OLA Altimetry v21 (3.15M) |

```text
AsteroidModeling/
├── pcgs/              Lunar-Lambert shading, detached cast shadows, albedo TV, night-side band, NCC
├── extraction/        Multi-view depth consensus Poisson meshing, biharmonic fairing, SfM offset
├── evaluation/        Shared tie-point alignment, Taubin smoothing, 3D mesh & NVS metrics
├── configs/           Conda environment, data requirements & per-campaign flag configs
├── data/              Mission fetchers, SPICE/COLMAP scene builder & exact paper splits
├── licenses/          Upstream 2DGS/3DGS license & file-level provenance (NOTICE.md)
├── scripts/           prepare_data.sh, run_campaign.sh, reproduce_paper.sh, summarize.py
├── benchmark/         6-baseline wrappers, GPU queue, paper tables & publication figure scripts
├── supplementary/     Online 360° movies (Movies S1–S5), CSV tables (Tables S1–S3) & MANIFEST.json
├── docs/              Interactive GitHub Pages project site & FAIR Reproducibility Guide
├── paper/             LaTeX manuscript source (manuscript.tex, refs.bib, tables/, aa.cls)
├── tests/             CPU unit test suite (pytest)
└── train.py, render.py, arguments/, gaussian_renderer/, scene/, utils/, submodules/   (2DGS core)
```

---

## Citation

If you find PCGS or this benchmark useful, please cite our work (also via GitHub's **Cite this repository** button powered by [`CITATION.cff`](CITATION.cff)):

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

---

## Acknowledgements &amp; License

Built upon [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [PGSR](https://github.com/zju3dv/PGSR), and [COLMAP](https://colmap.github.io/), and benchmarked with [RaDe-GS](https://github.com/BaowenZ/RaDe-GS), [GOF](https://github.com/autonomousvision/gaussian-opacity-fields), and [Asteroid-GS](https://github.com/zhangxiaojie1243fei-crypto/Asteroid-GS). Supported by NSFC Grant No. 42388101; archival mission data courtesy of [JAXA DARTS](https://darts.isas.jaxa.jp/), [NASA PDS Small Bodies Node](https://pds-smallbodies.astro.umd.edu/), and [NASA NAIF](https://naif.jpl.nasa.gov/).

| Scope | Paths | License |
|---|---|---|
| **Original PCGS code, extraction, evaluation, data prep, benchmark, docs &amp; supplementary** | `pcgs/`, `extraction/`, `evaluation/`, `data/`, `configs/`, `scripts/`, `benchmark/`, `tests/`, `docs/`, `supplementary/` | [**MIT License**](LICENSE) |
| **Upstream 2DGS / 3DGS files &amp; CUDA submodules** | `train.py`, `render.py`, `arguments/`, `gaussian_renderer/`, `scene/`, `utils/`, `submodules/` | [**Gaussian-Splatting License**](licenses/LICENSE.md) *(non-commercial research)* |

See [`licenses/NOTICE.md`](licenses/NOTICE.md), [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md), and [`.github/SECURITY.md`](.github/SECURITY.md) for provenance, contribution, and security policies.
