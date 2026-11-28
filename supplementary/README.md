# Supplementary materials

[Project page](https://xin-yuxiao.github.io/AsteroidModeling/) · [Repository](../README.md)

## Movies

| Movie | Content |
|---|---|
| [S1](movies/movie_S1_itokawa_turntable.mp4) | Itokawa: reference, PCGS and signed distance |
| [S2](movies/movie_S2_ryugu_turntable.mp4) | Ryugu (19°): reference, PCGS and signed distance |
| [S3](movies/movie_S3_bennu_turntable.mp4) | Bennu: reference, PCGS and signed distance |
| [S4](movies/movie_S4_bennu_baselines.mp4) | Bennu baseline comparison |
| [S5](movies/movie_S5_ryugu_multiphase.mp4) | Ryugu across three phase angles |

## Tables

| Table | Content |
|---|---|
| [S1](tables/table_S1_per_split_benchmark.csv) | Per-split shape and novel-view metrics |
| [S2](tables/table_S2_enclosed_volumes.csv) | Enclosed volumes and topology |
| [S3](tables/table_S3_phase_and_ablations.csv) | Phase-angle sweep and ablations |

Blank cells indicate unavailable or inapplicable entries. File checksums are recorded in [MANIFEST.json](MANIFEST.json).

## Table schema

### `tables/table_S1_per_split_benchmark.csv`

| Column | Type / Unit | Definition |
|---|---|---|
| `body` | string | Campaign identifier (`itokawa`, `ryugu_19deg`, `ryugu_40deg`, `bennu`). |
| `phase_deg` | string (°) | Nominal solar phase angle or range of the campaign (`10`, `19`, `40`, `26-60`). |
| `reference` | string | Mission reference shape model used for evaluation. |
| `method` | string | Reconstruction method (`COLMAP MVS`, `2DGS`, `GOF`, `RaDe-GS`, `PGSR`, `Asteroid-GS`, `Asteroid-GS†`, `PCGS`). `†` marks Asteroid-GS with its default camera-ring scene extent. GOF exceeded the 80 GB GPU memory limit during tetrahedral meshing on Bennu and is omitted there. |
| `split` | string | Random train/test split (`s0`, `s1`, `s2`; 50/10 images except 40/8 on Ryugu 40°). |
| `mean_m` | float (m) | Mean unsigned vertex-to-reference distance under the shared reference-free post-processing protocol (manuscript Sect. 4.3). |
| `rmse_m` | float (m) | Root-mean-square unsigned vertex-to-reference distance. |
| `std_m` | float (m) | Standard deviation of unsigned vertex-to-reference distances. |
| `chamfer_m` | float (m) | Symmetric Chamfer distance on $10^6$ area-uniform surface samples per mesh. |
| `acc_1m` | float [0, 1] | Area-uniform accuracy fraction $P(1\,\mathrm{m})$ (reconstructed samples within 1 m of reference). |
| `compl_1m` | float [0, 1] | Area-uniform completeness fraction $R(1\,\mathrm{m})$ (reference samples within 1 m of reconstruction). |
| `f_05m`, `f_1m`, `f_2m` | float [0, 1] | Harmonic-mean F-scores at thresholds $\epsilon = 0.5, 1.0, 2.0\,\mathrm{m}$. |
| `normal_deg` | float (°) | Mean acute angle between reconstructed facet normals and nearest reference facet normals. |
| `vol_err_reg_pct` | float (%) | Relative enclosed volume error $(V_{\mathrm{rec}} - V_{\mathrm{ref}})/V_{\mathrm{ref}} \times 100$ after shared SfM-to-reference registration (blank for open meshes). |
| `area_err_pct` | float (%) | Relative surface-area error $(A_{\mathrm{rec}} - A_{\mathrm{ref}})/A_{\mathrm{ref}} \times 100$. |
| `watertight` | bool | Strict 2-manifold edge watertightness (`every unique edge shared by exactly 2 faces`); note closed screened-Poisson meshes with `boundary_edges = 0` and $\le 5$ non-manifold edges among $\sim 10^7$ still define an exact enclosed volume (see `table_S2`). |
| `psnr_raw_db` | float (dB) | Held-out test-view PSNR on raw renders before affine intensity matching (blank for COLMAP MVS). |
| `psnr_matched_db` | float (dB) | Held-out test-view PSNR after per-image linear gain-and-offset matching over the foreground mask. |
| `ssim` | float [0, 1] | Gain- and offset-matched structural similarity index on held-out test views. |
| `lpips` | float | Gain- and offset-matched LPIPS perceptual distance (VGG backbone; lower is better). |

### `tables/table_S2_enclosed_volumes.csv`

| Column | Type / Unit | Definition |
|---|---|---|
| `body`, `phase_deg`, `reference`, `split` | string | Campaign and split identifiers across all 5 PCGS datasets (12 evaluated splits total). |
| `sfm_to_ref_scale` | float | Shared evaluation-only SfM-to-reference similarity scale factor $s$ (Table 5 of manuscript). |
| `ref_volume_km3` | float ($\mathrm{km}^3$) | Reference model enclosed volume ($0.017734$ Itokawa; $0.377427$ Ryugu; $0.061316$ Bennu). |
| `registered_pct` | float (%) | Relative enclosed volume error after applying the shared SfM-to-reference registration. |
| `trajectory_scale_pct` | float (%) | Relative enclosed volume error at nominal SPICE trajectory scale, satisfying $(1 + e_{\mathrm{reg}})/s^3 - 1$. |
| `closed` | bool | Whether the mesh has zero boundary edges (`boundary_edges == 0`), enabling exact divergence-theorem volume integration. |
| `watertight` | bool | Strict manifold watertightness (`boundary_edges == 0` and `nonmanifold_edges == 0`). |
| `boundary_edges` | int | Count of edges incident on exactly one triangle (`0` across all 12 PCGS meshes). |
| `nonmanifold_edges` | int | Count of edges incident on $>2$ triangles (blank where not recorded). |

### `tables/table_S3_phase_and_ablations.csv`

| Column | Type / Unit | Definition |
|---|---|---|
| `study` | string | Experiment block: `phase_sweep` (Table 6), `leave_one_out_ablation` (Table 7), or `phase_switch_diagnostic` (Table A.4). |
| `body`, `phase_deg`, `split` | string | Campaign and split (`s0` throughout). |
| `variant` | string | Method or ablation configuration label matching the manuscript tables. |
| `phase_switch_selected` | bool | For `phase_switch_diagnostic` (Table A.4), `true` marks the prior branch selected by the $15^\circ$ phase switch without the night-side band. |
| `night_side_band_active` | bool | Whether the scaled night-side silhouette exclusion band (Eq. 6) is active (`true`/`false`; blank for non-PCGS baselines). |
| `mean_m`, `rmse_m`, `f_1m`, `normal_deg`, `psnr_matched_db` | float | First-split evaluation metrics (blank where not reported in the corresponding manuscript table). |
| `source_table` | string | Exact manuscript table provenance (`Table 6 (phase.tex)`, `Table 7 (ablation.tex)`, or `Table A.4 (priors.tex)`). |
