<div align="center">

# PCGS: Photometrically Constrained Gaussian Splatting for Sparse-View Asteroid Shape Reconstruction

**Xin-Yu Xiao<sup>1,2</sup> &nbsp;&middot;&nbsp; Fei He<sup>1,2,\*</sup> &nbsp;&middot;&nbsp; Wei Lin<sup>1,2</sup>**

<sup>1</sup>Institute of Geology and Geophysics, Chinese Academy of Sciences &nbsp;&middot;&nbsp;
<sup>2</sup>University of Chinese Academy of Sciences<br>
<sup>\*</sup>Corresponding author: [hefei@mail.iggcas.ac.cn](mailto:hefei@mail.iggcas.ac.cn)

*Submitted to Astronomy &amp; Astrophysics*

[🌐 Project Page](https://xin-yuxiao.github.io/AsteroidModeling/) &nbsp;|&nbsp;
[📄 Paper (A&amp;A)](paper/manuscript.tex) &nbsp;|&nbsp;
[🎬 Supplementary](supplementary/README.md) &nbsp;|&nbsp;
📝 arXiv (coming soon) &nbsp;|&nbsp;
📦 Zenodo Archive (upon publication) &nbsp;|&nbsp;
[🔬 Reproducibility Guide](docs/REPRODUCIBILITY.md)

[![CI](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml/badge.svg)](https://github.com/Xin-YuXiao/AsteroidModeling/actions/workflows/checks.yml)
[![License: MIT + 3DGS](https://img.shields.io/badge/License-MIT%20%2B%203DGS-blue.svg)](#license)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](environment.yml)
[![PyTorch 2.1.2](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C.svg?logo=pytorch&logoColor=white)](environment.yml)
[![CUDA 11.8](https://img.shields.io/badge/CUDA-11.8-76B900.svg?logo=nvidia&logoColor=white)](environment.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg?logo=ruff&logoColor=white)](pyproject.toml)

</div>

![Held-out spacecraft images of Itokawa (10 deg), Ryugu (19 deg), and Bennu (26-60 deg) next to mission reference shape models and reconstructions from PCGS, PGSR, and Asteroid-GS rendered from identical cameras](docs/static/images/teaser.jpg)

<p align="center"><em>Held-out spacecraft views of Itokawa (Hayabusa AMICA, 10&deg;), Ryugu (Hayabusa2 ONC-T, 19&deg;), and Bennu (OSIRIS-REx MapCam, 26&ndash;60&deg;) compared against mission references (SPC, SfM-MVS, OLA laser altimetry) and reconstructions from PCGS, PGSR, and Asteroid-GS rendered from the same cameras.</em></p>

**TL;DR:** **PCGS** reconstructs watertight, sub-metre global shape models of asteroids from **40&ndash;50 sparse spacecraft images** in **~30 min on a single GPU**. Extending [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) (2DGS), PCGS replaces unconstrained view-dependent spherical harmonics with a view-independent scalar albedo shaded by a learned lunar-Lambert law under each image's SPICE Sun vector, protects unlit terrain beyond the terminator, switches priors at 15&deg; phase angle, and extracts closed meshes via reference-free multi-view depth consensus.

### 🔥 News / Updates

- **[2026-11]** Added detached (`stop-gradient`) Sun-view occluder depth in cast-shadow mapping and wide-phase sunlit-consistent depth consensus, cutting Bennu OLA mean error to **0.50 &plusmn; 0.01 m** (watertight across all splits).
- **[2026-11]** Expanded the benchmark to **6 competing baselines** with full 3-split evaluations of **RaDe-GS** and **COLMAP Dense MVS** alongside 2DGS, GOF, PGSR, and Asteroid-GS, plus boulder-scale Appendix B comparisons on Ryugu.
- **[2026-11]** Added the *A&amp;A* supplementary package ([`supplementary/README.md`](supplementary/README.md)) with five 360&deg; turntable movies (Movies S1&ndash;S5) and three machine-readable CSV tables (Tables S1&ndash;S3).
- **[2026-11]** Released the full open-source PCGS training, reference-free mesh extraction, evaluation, data-preparation, and CPU CI verification suite.

---

## Pipeline Architecture

![Overview of PCGS: observing geometry on Ryugu, end-to-end photometrically constrained 2DGS pipeline, and intrinsic decomposition of a held-out ONC-T test view into albedo, lunar-Lambert shading, normals, and residual](docs/static/images/overview.jpg)

```mermaid
flowchart LR
    A["Spacecraft Images<br/>+ SPICE Kernels"] --> B["COLMAP BA<br/>(SPICE-Initialized Poses<br/>&amp; Lit Masks)"]
    B --> C["PCGS Surfel Optimization<br/>Lunar-Lambert Shading<br/>+ Night-Side Band<br/>+ 15° Phase Switch"]
    C --> D["Multi-View Depth Consensus<br/>+ Screened Poisson (d=11)<br/>+ Biharmonic Fairing<br/>+ SfM Tie-Point Offset"]
    D --> E["Watertight Global<br/>Shape Model<br/>(Body-Fixed Frame, km)"]
```

---

## Highlights

- **Photometric rendering under the known Sun.** Each planar surfel carries a view-independent relative scalar albedo (`--sh_degree 0`) shaded by the learned McEwen lunar-Lambert law under each frame's SPICE Sun vector, and for $\alpha \ge 15^\circ$ multiplied by soft cast shadows from a virtual Sun-view depth map with detached occluder depth (`stop-gradient`), slope-scaled bias, and a darkness gate: $\hat{I} = A \cdot \Phi(\mu_0, \mu; L) \cdot V$.
- **Phase-adaptive priors &amp; night-side terminator protection.** A heuristic $15^\circ$ phase switch enables an albedo total-variation prior below $15^\circ$ (separating albedo from weak opposition shading) and detached Sun-view cast shadows at $\alpha \ge 15^\circ$. A directional night-side band of width $w_{\mathrm{night}} = 1.5\,r(1 - \cos\alpha) + 5\text{ px}$ beyond the terminator is excluded from the silhouette loss so unlit hemispheres are never carved away (cutting split-0 Bennu error eightfold from `4.18 m` to `0.51 m`).
- **Reference-free watertight extraction.** Median depths confirmed by at least 3 of 6 neighbouring views within `1.5 m` (restricted to sunlit pixels $\mu_0 > 0$ on wide-phase campaigns such as Bennu) are meshed by depth-11 screened Poisson reconstruction, unsupported regions (`> 2 m` from the TSDF) are smoothly continued via discrete biharmonic fairing, and a scalar normal offset aligns the mesh to SfM tie points. No step uses a reference model.
- **Sub-metre accuracy &amp; volume fidelity across 6 baselines.** Three-split mean vertex errors reach **`0.59 ± 0.02 m`** on Itokawa (10&deg;), **`0.62 ± 0.00 m`** on Ryugu (19&deg;), and **`0.50 ± 0.01 m`** on Bennu (26&ndash;60&deg;, independent OLA laser-altimeter reference) &mdash; and **`0.50–0.75 m`** across all five campaigns (7&deg;&ndash;60&deg;) &mdash; against 6 baselines including **RaDe-GS** and **COLMAP Dense MVS**. Enclosed volumes agree with mission references within **`0.38%`** after shared SfM registration (Bennu `+0.37, +0.38, +0.37%`) and **`-3.35%` to `+1.10%`** at nominal SPICE trajectory scale (within `+1.1%` on Ryugu and Bennu; Bennu `+1.09, +1.10, +1.08%`).
- **Early-rendezvous speed on one GPU.** **`17–47 min`** of training (median `27 min`) plus **`4–10 min`** of mesh extraction per run on a single NVIDIA A100 GPU.

---

## Benchmark Results

Mean &plusmn; sample standard deviation (`ddof=1`) over three random 50/10 splits under the shared reference-free post-processing and evaluation protocol (Table 4 of the manuscript). Lower is better for Mean and RMSE (m); higher is better for F@1m. **Bold** marks the best mean and <u>underline</u> marks the second-best mean per column.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3" align="center">Itokawa (AMICA, 10&deg;; SPC ref.)</th>
      <th colspan="3" align="center">Ryugu (ONC-T, 19&deg;; SfM-MVS ref.)</th>
      <th colspan="3" align="center">Bennu (MapCam, 26&ndash;60&deg;; OLA ref.)</th>
    </tr>
    <tr>
      <th align="right">Mean (m) &darr;</th>
      <th align="right">RMSE (m) &darr;</th>
      <th align="right">F@1m &uarr;</th>
      <th align="right">Mean (m) &darr;</th>
      <th align="right">RMSE (m) &darr;</th>
      <th align="right">F@1m &uarr;</th>
      <th align="right">Mean (m) &darr;</th>
      <th align="right">RMSE (m) &darr;</th>
      <th align="right">F@1m &uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">COLMAP MVS</td>
      <td align="right">0.85 &plusmn; 0.01</td>
      <td align="right">1.49 &plusmn; 0.04</td>
      <td align="right">0.808 &plusmn; 0.003</td>
      <td align="right">1.13 &plusmn; 0.01</td>
      <td align="right">1.76 &plusmn; 0.04</td>
      <td align="right">0.718 &plusmn; 0.003</td>
      <td align="right"><u>0.53</u> &plusmn; 0.01</td>
      <td align="right"><b>0.71</b> &plusmn; 0.05</td>
      <td align="right"><b>0.818</b> &plusmn; 0.021</td>
    </tr>
    <tr>
      <td align="left">2DGS</td>
      <td align="right">6.55 &plusmn; 3.41</td>
      <td align="right">17.96 &plusmn; 11.62</td>
      <td align="right">0.546 &plusmn; 0.035</td>
      <td align="right">2.50 &plusmn; 0.08</td>
      <td align="right">3.80 &plusmn; 0.17</td>
      <td align="right">0.416 &plusmn; 0.010</td>
      <td align="right">26.77 &plusmn; 1.59</td>
      <td align="right">41.64 &plusmn; 2.69</td>
      <td align="right">0.138 &plusmn; 0.023</td>
    </tr>
    <tr>
      <td align="left">GOF</td>
      <td align="right">2.40 &plusmn; 0.12</td>
      <td align="right">4.66 &plusmn; 0.45</td>
      <td align="right">0.362 &plusmn; 0.004</td>
      <td align="right">4.20 &plusmn; 0.08</td>
      <td align="right">5.98 &plusmn; 0.15</td>
      <td align="right">0.162 &plusmn; 0.003</td>
      <td align="center" colspan="3"><em>OOM (&gt;80 GB GPU memory)</em></td>
    </tr>
    <tr>
      <td align="left">RaDe-GS</td>
      <td align="right"><u>0.62</u> &plusmn; 0.01</td>
      <td align="right"><b>0.94</b> &plusmn; 0.03</td>
      <td align="right"><u>0.828</u> &plusmn; 0.003</td>
      <td align="right">3.12 &plusmn; 0.85</td>
      <td align="right">4.19 &plusmn; 1.23</td>
      <td align="right">0.249 &plusmn; 0.050</td>
      <td align="right">1.21 &plusmn; 0.33</td>
      <td align="right">4.76 &plusmn; 1.72</td>
      <td align="right">0.760 &plusmn; 0.038</td>
    </tr>
    <tr>
      <td align="left">PGSR</td>
      <td align="right">0.99 &plusmn; 0.07</td>
      <td align="right">2.83 &plusmn; 0.46</td>
      <td align="right">0.812 &plusmn; 0.001</td>
      <td align="right"><u>0.73</u> &plusmn; 0.01</td>
      <td align="right"><u>1.18</u> &plusmn; 0.04</td>
      <td align="right"><u>0.787</u> &plusmn; 0.005</td>
      <td align="right">3.78 &plusmn; 0.85</td>
      <td align="right">11.26 &plusmn; 3.39</td>
      <td align="right">0.689 &plusmn; 0.049</td>
    </tr>
    <tr>
      <td align="left">Asteroid-GS</td>
      <td align="right">1.01 &plusmn; 0.10</td>
      <td align="right">2.10 &plusmn; 0.41</td>
      <td align="right">0.649 &plusmn; 0.031</td>
      <td align="right">1.27 &plusmn; 0.02</td>
      <td align="right">1.88 &plusmn; 0.03</td>
      <td align="right">0.525 &plusmn; 0.005</td>
      <td align="center" colspan="3">&mdash;</td>
    </tr>
    <tr>
      <td align="left">Asteroid-GS<sup>&dagger;</sup></td>
      <td align="right">0.94 &plusmn; 0.03</td>
      <td align="right">1.82 &plusmn; 0.17</td>
      <td align="right">0.658 &plusmn; 0.008</td>
      <td align="right">1.29 &plusmn; 0.01</td>
      <td align="right">1.98 &plusmn; 0.02</td>
      <td align="right">0.530 &plusmn; 0.004</td>
      <td align="right">3.78 &plusmn; 1.75</td>
      <td align="right">8.69 &plusmn; 5.00</td>
      <td align="right">0.368 &plusmn; 0.035</td>
    </tr>
    <tr>
      <td align="left"><b>PCGS (this work)</b></td>
      <td align="right"><b>0.59</b> &plusmn; 0.02</td>
      <td align="right"><u>1.02</u> &plusmn; 0.15</td>
      <td align="right"><b>0.853</b> &plusmn; 0.005</td>
      <td align="right"><b>0.62</b> &plusmn; 0.00</td>
      <td align="right"><b>0.89</b> &plusmn; 0.01</td>
      <td align="right"><b>0.798</b> &plusmn; 0.000</td>
      <td align="right"><b>0.50</b> &plusmn; 0.01</td>
      <td align="right"><u>0.78</u> &plusmn; 0.02</td>
      <td align="right"><u>0.794</u> &plusmn; 0.010</td>
    </tr>
  </tbody>
</table>

<sub><sup>&dagger;</sup>Asteroid-GS with its default camera-ring scene extent (all other Gaussian-splatting rows use the shared object extent). **Chamfer &amp; PSNR highlights:** PCGS attains the lowest Chamfer distance on Itokawa (**0.59 &plusmn; 0.01 m**) and Ryugu (**0.73 &plusmn; 0.00 m**) and ranks second on Bennu (<u>0.76</u> &plusmn; 0.01 m vs. 0.67 m for COLMAP MVS, while better preserving Bennu boulder surface area: `-12.3 ± 0.3%` vs. `-16.4 ± 0.3%` deficit, guaranteeing closed meshes on every split, and synthesising novel views at a top Bennu test PSNR of **22.7 &plusmn; 0.6 dB**). On Itokawa and Ryugu, novel-view PSNR decouples from 3D geometry: RaDe-GS leads test PSNR (`40.0` / `35.8 dB`) yet leaves open meshes on Itokawa and collapses to `3.12 m` mean / `3.43 m` Chamfer on Ryugu. COLMAP MVS produces geometry only (no NVS).</sub>

<details>
<summary>📊 View full metric &amp; split-level breakdown figure (Fig. 3) and complete Table 4 &amp; Table 6 numbers</summary>

<br>

![Benchmark comparison of shape and novel-view synthesis accuracy across all evaluated methods on Itokawa, Ryugu, and Bennu](docs/static/images/numbers.jpg)

#### Complete Table 4 (including Chamfer, Normal error, and gain-/offset-matched test PSNR)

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

#### Phase-Angle Sweep across All Five Campaigns (Table 6, split 0)

| Method | Ryugu 7&deg; Mean / F@1m | Itokawa 10&deg; Mean / F@1m | Ryugu 19&deg; Mean / F@1m | Ryugu 40&deg; Mean / F@1m | Bennu 26&ndash;60&deg; Mean / F@1m |
|---|---:|---:|---:|---:|---:|
| COLMAP MVS | &mdash; | 0.85 / 0.805 | 1.12 / 0.721 | 1.16 / 0.668 | <u>0.55</u> / **0.837** |
| PGSR | 0.84 / **0.730** | 0.90 / 0.812 | 0.72 / 0.789 | 0.92 / 0.711 | 4.06 / 0.642 |
| Asteroid-GS | 1.45 / 0.491 | 1.10 / 0.621 | 1.29 / 0.519 | 1.25 / 0.527 | 2.85 / 0.408 |
| PCGS w/o phase switch | **0.74** / <u>0.720</u> | 0.68 / 0.841 | <u>0.64</u> / 0.779 | <u>0.68</u> / <u>0.743</u> | 2.44 / 0.606 |
| PCGS w/o night-side band | 0.76 / 0.708 | **0.58** / <u>0.846</u> | **0.62** / <u>0.791</u> | 0.71 / 0.709 | 4.18 / 0.444 |
| **PCGS (this work)** | <u>0.75</u> / 0.712 | <u>0.60</u> / **0.849** | **0.62** / **0.798** | **0.66** / **0.757** | **0.51** / <u>0.788</u> |

<sub>Asteroid-GS uses the shared object extent except on Bennu, where its default camera-ring extent (<sup>&dagger;</sup>) is used. COLMAP MVS was not evaluated on Ryugu at 7&deg; (&mdash;). Across all five campaigns (7&deg;&ndash;60&deg;), PCGS keeps mean errors within `0.50–0.75 m` (first split `0.51–0.75 m`).</sub>

</details>

---

## Table of Contents

- [Pipeline Architecture](#pipeline-architecture)
- [Highlights](#highlights)
- [Benchmark Results](#benchmark-results)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Training, Extraction &amp; Evaluation](#training-extraction--evaluation)
- [Reproducing the Paper &amp; Benchmark](#reproducing-the-paper--benchmark)
- [Repository Layout](#repository-layout)
- [Tests &amp; CI](#tests--ci)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Installation

### Requirements &amp; Tested Environment

| Component | Tested Specification | Notes |
|---|---|---|
| OS | Linux (Ubuntu 22.04) | Shell scripts &amp; CUDA build targets assume Linux |
| GPU | 1&times; NVIDIA A100 (80 GB) | PCGS fits comfortably within 24 GB VRAM (`benchmark/gpu_queue.sh`) |
| CUDA Toolkit | `11.8` | Must match `pytorch-cuda=11.8` when compiling submodules |
| Training Env (`pcgs`) | Python `3.10`, PyTorch `2.1.2` | Pinned in [`environment.yml`](environment.yml) (`mkl=2023.1.0`, `setuptools<70`) |
| Data-Prep Env (`pcgs-data`) | Python `3.11`, `pycolmap`, `spiceypy` | CPU-only; pinned in [`data/requirements.txt`](data/requirements.txt) |
| Disk Space | ~5 GB prepared scenes; ~20 GB full reproduction | 0.8&ndash;1.5 GB per trained run |

### 1. Clone and Build the Training Environment

```bash
git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git && cd AsteroidModeling
# If cloned without --recursive: git submodule update --init --recursive

conda env create -f environment.yml && conda activate pcgs
export CUDA_HOME=/usr/local/cuda-11.8
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
```

### 2. Data-Preparation Environment (CPU Only)

Data preparation uses a separate environment because `pycolmap` and the CUDA 11.8 / PyTorch 2.1 stack pin different NumPy versions:

```bash
conda create -n pcgs-data python=3.11 && conda activate pcgs-data
pip install -r data/requirements.txt
```

---

## Data Preparation

Five public spacecraft image sets across three near-Earth asteroids (Table 1 of the manuscript). Prepared files are stored under `$PCGS_DATA` (default `./datasets`, untracked by Git).

| Image set | Mission / Camera | Dates | Images | Distance (km) | Pixel scale (m/px) | Phase angle | Splits | Reference shape model |
|---|---|---|---:|---:|---:|---:|---|---|
| `ryugu_7deg` | Hayabusa2 ONC-T | 2019 Jan 15 | 60 | 20.18&ndash;20.26 | 2.18&ndash;2.19 | 7.1&ndash;7.3&deg; | 1&times; 50/10 | SfM-MVS (Watanabe et al. 2019, 3.0 M facets) |
| `itokawa` | Hayabusa AMICA | 2005 Sep 29&ndash;Oct 2 | 60 | 7.32&ndash;8.00 | 0.73&ndash;0.79 | 9.3&ndash;10.4&deg; | 3&times; 50/10 | SPC (Gaskell et al. 2008, 3.1 M facets) |
| `ryugu_19deg` | Hayabusa2 ONC-T | 2018 Jul 10 | 60 | 19.90&ndash;20.09 | 2.15&ndash;2.17 | 18.5&ndash;18.7&deg; | 3&times; 50/10 | SfM-MVS (Watanabe et al. 2019, 3.0 M facets) |
| `ryugu_40deg` | Hayabusa2 ONC-T | 2018 Aug 31 | 48 | 21.77&ndash;21.89 | 2.35&ndash;2.36 | 39.9&ndash;40.3&deg; | 2&times; 40/8 | SfM-MVS (Watanabe et al. 2019, 3.0 M facets) |
| `bennu` | OSIRIS-REx MapCam | 2018 Nov 30&ndash;Dec 13 | 60 | 9.07&ndash;38.31 | 0.62&ndash;2.60 | 26.1&ndash;59.9&deg; | 3&times; 50/10 | OLA laser-altimeter global model v21 (3.15 M facets) |

> [!IMPORTANT]
> **Bennu OLA reference (manual download required):** Before running `bash scripts/prepare_data.sh bennu`, manually download the OSIRIS-REx OLA global shape model v21, `g_00880mm_alt_obj_0000n00000_v021.obj` (0.88 m mean facet spacing, km, `IAU_BENNU`), from the NASA PDS Small Bodies Node OSIRIS-REx shape-model archive and place it at `datasets/bennu/shape/g_00880mm_alt_obj_0000n00000_v021.obj`. The archive blocks scripted downloads, and `prepare_data.sh` stops with instructions if the file is absent.

Run data preparation for each campaign:

```bash
conda activate pcgs-data
bash scripts/prepare_data.sh itokawa       # likewise: ryugu_7deg, ryugu_19deg, ryugu_40deg, bennu
```

For each image set, [`scripts/prepare_data.sh`](scripts/prepare_data.sh) fetches archival images and SPICE kernels (`data/fetch_*.sh` from JAXA DARTS, NASA NAIF, and the PDS Small Bodies Image Browser), computes SPICE camera poses and solar vectors, exports 8-bit PNG images and lit masks, runs SPICE-initialized COLMAP SIFT matching and bundle adjustment, aligns camera centres to the body-fixed SPICE frame (km), generates the three random splits, computes the evaluation-only SfM-to-reference transform (`frame_to_ref.json`), and verifies exact frame/split agreement against [`data/lists/`](data/lists/) (`SCENE_OK`). Downloads total ~1.6 GB for Ryugu (less for the other targets); all five prepared scenes occupy ~5 GB.

```text
datasets/<image set>/
  spice/  shape/  fits|raw|frames/     downloaded mission inputs
  ref_mesh_km.ply                      reference shape model (evaluation only)
  scene/                               images/ masks/ sparse/0/ meta.json splits/ frame_to_ref.json
  scene_split{0,1,2}/                  symlinks to scene/{images,masks,sparse} + test_images.txt
```

*Note:* Multi-threaded COLMAP bundle adjustment is not bit-deterministic, so rebuilt scenes can vary at the level of SfM tie-point noise even when frames and splits match `data/lists/` exactly.

---

## Quick Start

Run one split end to end (30k-iteration training, held-out view rendering, watertight mesh extraction, and evaluation):

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0     # <image set> <split 0|1|2> [gpu=0]
python scripts/summarize.py itokawa
```

Outputs are written to `output/itokawa/pcgs_s0/` (or `$PCGS_OUTPUT`):
- `point_cloud/iteration_30000/point_cloud.ply` &amp; `phot.pt` &mdash; trained 2D Gaussian surfels and learned lunar-Lambert parameter $L$.
- `test/ours_30000/` &mdash; held-out test renders and ground-truth frames.
- `mesh_mvpoisson_fairoff.ply` &mdash; watertight PCGS shape model (body-fixed frame, km).
- `table_mesh_mvpoisson_fairoff_sfm_t20.json` &amp; `nvs_table.json` &mdash; 3D shape and novel-view metrics.

Completed stages are automatically skipped, so interrupted runs resume cleanly with the exact same command.

---

## Training, Extraction &amp; Evaluation

### Standalone Training

[`scripts/run_campaign.sh`](scripts/run_campaign.sh) sources identical paper hyperparameters for every campaign from [`configs/`](configs/). To run training directly:

```bash
S=datasets/itokawa/scene_split0
export OBJECT_EXTENT=$(python -c "import numpy as np; p=np.loadtxt('$S/sparse/0/points3D.txt', usecols=(1,2,3), comments='#'); print(round(1.1*np.percentile(np.linalg.norm(p,axis=1),99),5))")

python train.py -s "$S" -m output/itokawa/pcgs_s0 --eval \
  --depth_ratio 1 --lambda_mask 0.05 --sun_shading --sh_degree 0 --lambda_mv 0.15 --mv_mode ncc --pixfix \
  --limb_halfmax --lambda_albedo_tv 0.1 --tv_max_phase 15 --cast_shadows --shadow_slope 1.0 \
  --shadow_gate 0.9 --shadow_min_phase 15 --sil_night
```

`OBJECT_EXTENT` (km) replaces the camera-ring radius that 2DGS uses to scale densification and position learning rates (spacecraft ranges are ~30&times; larger than the asteroid radius). `train.py` exits if PCGS options are passed without `OBJECT_EXTENT`, and defaults all PCGS flags to `off` so plain `train.py` reproduces vanilla 2DGS.

**Key design notes (manuscript Sects. 3.2 &amp; 3.5):**
- **Detached Sun-view occluder depth:** In cast-shadow mapping ([`pcgs/extras.py`](pcgs/extras.py)), the Sun-view occluder depth map $D_\odot$ uses a `stop-gradient` so grazing-shadow updates do not create extrusion spikes on occluders while forward cast shadows and depth gradients through $z_\odot(\mathbf{x}_p)$ remain active.
- **Wide-phase sunlit-consistent extraction:** On wide-phase sequences such as Bennu (26&ndash;60&deg;), depth consensus is restricted to sunlit pixels ($\mu_0 > 0$) so poorly constrained dark-limb surfels do not inject outward artefacts into the Poisson surface.

<details>
<summary>⚙️ Full CLI Flag Reference (verified against <code>arguments/__init__.py</code> &amp; <code>configs/*.sh</code>)</summary>

<br>

| Flag | Description | Default | Paper (`configs/*.sh`) |
|---|---|---:|---:|
| `--sun_shading` | Albedo &times; lunar-Lambert shading under SPICE Sun from `--shading_from_iter` (`3000`) | off | on |
| `--sh_degree` | Spherical-harmonic degree (`0` = view-independent scalar albedo; 2DGS flag) | `3` | `0` |
| `--depth_ratio` | Surfel depth blend (`1` = median termination depth; 2DGS flag) | `0.0` | `1` |
| `--lambda_mask` | Silhouette binary cross-entropy weight | `0.0` | `0.05` |
| `--limb_halfmax` | Refine silhouette target to 50% crossing of blurred limb | off | on |
| `--sil_night` | Zero silhouette weight in directional night-side band beyond terminator | off | on |
| `--lambda_mv`, `--mv_mode` | Plane-warped 7&times;7 multi-view NCC loss weight &amp; mode from `--mv_from_iter` (`7000`) | `0.0`, `ncc` | `0.15`, `ncc` |
| `--lambda_albedo_tv`, `--tv_max_phase` | Isotropic albedo TV weight applied to views with phase `&lt; tv_max_phase` (deg) | `0.0`, `180.0` | `0.1`, `15` |
| `--cast_shadows` | Enable virtual Sun-view cast-shadow map from `--shadow_from_iter` (`3000`) | off | on |
| `--shadow_slope`, `--shadow_gate`, `--shadow_min_phase` | Slope-scaled bias factor, brightness darkness gate, minimum phase angle (deg) | `0.0`, `0.0`, `0.0` | `1.0`, `0.9`, `15` |
| `--shadow_res`, `--shadow_bias_m`, `--shadow_tau_m` | Virtual Sun-view resolution (px), constant depth bias (m), sigmoid edge softness (m) | `1024`, `3.0`, `0.5` | defaults |
| `--pixfix` | Align rasteriser principal point &amp; depth lifting to COLMAP pixel-centre convention | off | on |

</details>

<details>
<summary>🧪 Running Variants &amp; Leave-One-Out Ablations (<code>DROP_FLAGS</code> / <code>EXTRA_FLAGS</code> / <code>TAG</code>)</summary>

<br>

[`scripts/run_campaign.sh`](scripts/run_campaign.sh) supports removing boolean switches with `DROP_FLAGS`, overriding or appending arguments with `EXTRA_FLAGS`, and naming output runs with `TAG`:

```bash
# Without the night-side terminator band (Bennu ablation)
DROP_FLAGS=--sil_night TAG=pcgs_noband bash scripts/run_campaign.sh bennu 0 0

# Without multi-view NCC loss
EXTRA_FLAGS="--lambda_mv 0" TAG=pcgs_nomv bash scripts/run_campaign.sh itokawa 0 0

# Reverting to unconstrained 2DGS spherical harmonics (view-dependent colour)
DROP_FLAGS="--sun_shading --cast_shadows" EXTRA_FLAGS="--sh_degree 3 --lambda_albedo_tv 0" \
  TAG=pcgs_sh3 bash scripts/run_campaign.sh itokawa 0 0
```

</details>

### Mesh Extraction &amp; Decomposition

```bash
M=output/itokawa/pcgs_s0; S=datasets/itokawa/scene_split0   # with OBJECT_EXTENT exported as above
python pcgs/render_views.py -s "$S" -m "$M" --sun_shading   # held-out views -> test/ours_30000/
python extraction/mvfuse.py -s "$S" -m "$M"                 # -> mesh_mvpoisson.ply & mesh_mvtsdf.ply
python extraction/fair_holes.py "$M"                        # -> mesh_mvpoisson_fair.ply
python extraction/offset_to_sfm.py "$S" "$M/mesh_mvpoisson_fair.ply" "$M/mesh_mvpoisson_fairoff.ply"
```

- [`extraction/mvfuse.py`](extraction/mvfuse.py) retains median depths confirmed by &ge;3 of 6 neighbouring training views (`3&deg;&ndash;40&deg;` apart) within `1.5 m` and runs depth-11 screened Poisson meshing (`mesh_mvpoisson.ply`) alongside a 1 m-voxel TSDF (`mesh_mvtsdf.ply`).
- [`extraction/fair_holes.py`](extraction/fair_holes.py) re-solves vertices farther than `2 m` from the TSDF surface (plus two mesh rings) as a discrete biharmonic membrane without altering watertight topology.
- [`extraction/offset_to_sfm.py`](extraction/offset_to_sfm.py) shifts the surface along area-weighted vertex normals by the median signed distance to SfM tie points (reprojection residual &le;1 px).
- **`mesh_mvpoisson_fairoff.ply`** is the closed PCGS shape model (zero boundary edges; &le;5 non-manifold edges out of ~10<sup>7</sup>).
- [`pcgs/decompose.py`](pcgs/decompose.py) exports observed image, rendered prediction, albedo, lunar-Lambert shading $\Phi$, normals, and opacity for diagnostic figures (Fig. 1).

### Shared Evaluation Protocol

Applied identically to PCGS and every baseline:

```bash
SC=datasets/itokawa/scene; MESH="$M/mesh_mvpoisson_fairoff"
python evaluation/align_to_sfm.py "$SC" "$MESH.ply" "${MESH}_sfm.ply"
python evaluation/smooth_mesh.py "${MESH}_sfm.ply" "${MESH}_sfm_t20.ply" 20
python evaluation/eval_mesh.py --rec "${MESH}_sfm_t20.ply" --ref datasets/itokawa/ref_mesh_km.ply \
  --out "$M/table_mesh_mvpoisson_fairoff_sfm_t20.json" --keep-largest \
  --frame-tf "$SC/frame_to_ref.json" --align similarity frame --samples 1000000
python evaluation/nvs_metrics.py --run "$M" --device cuda
```

Neither extraction nor tie-point alignment touches any reference model. Evaluation registers every reconstruction using one shared SfM-to-reference similarity transform per image set (`--align frame`) and computes one-sided vertex errors (Mean, RMSE), symmetric 10<sup>6</sup>-sample surface metrics (Chamfer, F@1m, normal angle), enclosed volume error, and gain-/offset-matched held-out PSNR/SSIM/LPIPS. Pass `EVAL_ALL=1` to `scripts/run_campaign.sh` to additionally evaluate the raw and pre-smoothing meshes (Table 2 of the manuscript).

---

## Reproducing the Paper &amp; Benchmark

Run all 12 PCGS runs reported in the manuscript (3 splits each of `itokawa`, `ryugu_19deg`, `bennu`; splits 0&ndash;1 of `ryugu_40deg`; split 0 of `ryugu_7deg`) on one GPU and print the summary table:

```bash
bash scripts/reproduce_paper.sh 0     # GPU 0; set ALL_SPLITS=1 for all 3 splits on every campaign
python scripts/summarize.py
```

- **Full step-by-step reproduction guide:** See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for environment pinning, expected runtimes, hardware budgets, and verification checklists.
- **Six-baseline benchmark, tables &amp; figures:** See [`benchmark/README.md`](benchmark/README.md) for reproducing COLMAP Dense MVS, 2DGS, GOF, RaDe-GS, PGSR, Asteroid-GS, and Mip-Splatting, running the shared GPU queue (`benchmark/gpu_queue.sh`), and regenerating manuscript tables (`benchmark/paper_tables.py`) and figures (`benchmark/figures/`).
- **Supplementary movies &amp; machine-readable tables:** See [`supplementary/README.md`](supplementary/README.md) for the five *A&amp;A* 360&deg; turntable movies (Movies S1&ndash;S5) and three machine-readable CSV tables (Tables S1&ndash;S3: per-split benchmark metrics, enclosed volumes, and phase-sweep/ablation results) with SHA-256 verification (`supplementary/MANIFEST.json`).

---

## Repository Layout

```text
AsteroidModeling/
  train.py, render.py            2DGS training with PCGS options (all off by default); 2DGS renderer
  arguments/ gaussian_renderer/  2DGS / 3DGS core & CUDA submodules (see NOTICE.md for exact diffs)
  scene/ utils/ submodules/
  pcgs/                          extras.py (lunar-Lambert shading, detached shadow map, albedo TV,
                                 night-side band, NCC, pixfix, depth fusion); render_views.py; decompose.py
  extraction/                    mvfuse.py, fair_holes.py, offset_to_sfm.py
  evaluation/                    align_to_sfm.py, smooth_mesh.py, eval_mesh.py, nvs_metrics.py
  data/                          mission download scripts, SPICE/COLMAP scene builder, lists/ (paper frames & splits)
  configs/                       per-campaign flag files (itokawa, ryugu_7deg, ryugu_19deg, ryugu_40deg, bennu)
  scripts/                       prepare_data.sh, run_campaign.sh, reproduce_paper.sh, summarize.py
  benchmark/                     6-baseline wrappers, GPU job queue, paper_tables.py, figure scripts
  tests/                         CPU unit tests (test_cpu.py)
  paper/                         A&A LaTeX manuscript source (manuscript.tex, refs.bib, tables/, aa.cls, aa.bst)
  supplementary/                 A&A online movies (Movies S1–S5), CSV tables (Tables S1–S3), README & MANIFEST.json
  docs/                          GitHub Pages project site (index.html, static/) & REPRODUCIBILITY.md
```

---

## Tests &amp; CI

CPU unit tests, linting, byte-compilation, and shell syntax checks mirror [`.github/workflows/checks.yml`](.github/workflows/checks.yml):

```bash
ruff check pcgs extraction evaluation data scripts tests benchmark
python -m compileall -q train.py render.py arguments gaussian_renderer scene utils pcgs extraction evaluation data scripts benchmark
for f in scripts/*.sh data/*.sh configs/*.sh benchmark/*.sh benchmark/baselines/*.sh; do bash -n "$f"; done
python -m pytest -q
```

Training requires CUDA and prepared scenes and is intentionally excluded from CPU CI.

---

## Troubleshooting

<details>
<summary>🛠️ Common build and runtime issues (click to expand)</summary>

<br>

- **`undefined symbol: iJIT_NotifyEvent` on `import torch`:** PyTorch 2.1 builds from the `pytorch` channel break with `mkl >= 2024.1`. Keep `mkl=2023.1.0` as pinned in [`environment.yml`](environment.yml).
- **`No module named pkg_resources` when compiling CUDA extensions:** Keep `setuptools<70` (pinned in [`environment.yml`](environment.yml)) because PyTorch 2.1 `cpp_extension` imports `pkg_resources`.
- **Submodule compilation fails or targets the wrong CUDA version:** Export `CUDA_HOME=/usr/local/cuda-11.8` and install with `pip install --no-build-isolation`.
- **`GLIBCXX_... not found` from OpenCV or Open3D:** Prepend the Conda environment's library directory: `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` (`scripts/run_campaign.sh` does this automatically).
- **`Address already in use` when launching parallel runs:** `train.py` opens a GUI viewer port; pass a unique `--port` (`scripts/run_campaign.sh` assigns a random port automatically).
- **Densification explodes or reconstructed surface stays blurry:** Confirm `OBJECT_EXTENT` is exported in km (see [Training](#standalone-training)).

</details>

---

## Citation

If you use PCGS, its evaluation protocol, or the benchmark in your research, please cite our paper (also available via GitHub's **Cite this repository** button powered by [`CITATION.cff`](CITATION.cff)):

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

---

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
