# PCGS benchmark results

Complete geometry and novel-view metrics for PCGS and six baselines, as reported in Table 4, Fig. 3 and Table 6 of the manuscript ([arXiv:2611.39885](https://arxiv.org/abs/2611.39885)). Per-split values are in [`table_S1`](../supplementary/tables/table_S1_per_split_benchmark.csv), enclosed volumes in [`table_S2`](../supplementary/tables/table_S2_enclosed_volumes.csv), and phase and ablation runs in [`table_S3`](../supplementary/tables/table_S3_phase_and_ablations.csv). The evaluation protocol is described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Fig. 3

![All-method benchmark comparison on Itokawa, Ryugu, and Bennu](static/images/numbers.jpg)

## Table 4 (3-split mean &plusmn; SD)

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

## Phase-Angle Sweep across All Five Campaigns (Table 6, split 0 · Mean m / F@1m)

| Method | Ryugu 7&deg; | Itokawa 10&deg; | Ryugu 19&deg; | Ryugu 40&deg; | Bennu 26&ndash;60&deg; |
|---|---:|---:|---:|---:|---:|
| COLMAP MVS | &mdash; | 0.85 / 0.805 | 1.12 / 0.721 | 1.16 / 0.668 | <u>0.55</u> / **0.837** |
| PGSR | 0.84 / **0.730** | 0.90 / 0.812 | 0.72 / 0.789 | 0.92 / 0.711 | 4.06 / 0.642 |
| Asteroid-GS | 1.45 / 0.491 | 1.10 / 0.621 | 1.29 / 0.519 | 1.25 / 0.527 | 2.85 / 0.408 |
| PCGS w/o phase switch | **0.74** / <u>0.720</u> | 0.68 / 0.841 | <u>0.64</u> / 0.779 | <u>0.68</u> / <u>0.743</u> | 2.44 / 0.606 |
| PCGS w/o night-side band | 0.76 / 0.708 | **0.58** / <u>0.846</u> | **0.62** / <u>0.791</u> | 0.71 / 0.709 | 4.18 / 0.444 |
| **PCGS (this work)** | <u>0.75</u> / 0.712 | <u>0.60</u> / **0.849** | **0.62** / **0.798** | **0.66** / **0.757** | **0.51** / <u>0.788</u> |

<sub>Asteroid-GS uses object extent except on Bennu (camera-ring extent<sup>&dagger;</sup>). Across all five campaigns (7&deg;&ndash;60&deg;), PCGS holds mean errors within `0.50–0.75 m` (first split `0.51–0.75 m`).</sub>
