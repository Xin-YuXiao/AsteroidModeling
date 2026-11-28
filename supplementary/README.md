# Supplementary Materials — PCGS (*Astronomy & Astrophysics*)

**Manuscript**: *PCGS: Photometrically constrained Gaussian splatting for sparse-view asteroid shape reconstruction*  
**Authors**: Xin-Yu Xiao, Fei He, and Wei Lin  
**Repository**: <https://github.com/Xin-YuXiao/AsteroidModeling>

This directory contains the publication-ready *Astronomy & Astrophysics* (A&A) online movies and machine-readable supplementary data tables prepared for journal submission and Zenodo archival. Across all five spacecraft campaigns spanning solar phase angles $\alpha = 7^\circ$--$60^\circ$, PCGS achieves sub-metre mean surface errors of **0.50–0.75 m** (three-split means **0.59 ± 0.02 m** on Itokawa, **0.62 ± 0.00 m** on Ryugu at 19°, and **0.50 ± 0.01 m** on Bennu against OLA laser altimetry) and closed-mesh enclosed volumes within **0.38%** after shared SfM registration (**3.4%** at nominal SPICE trajectory scale; **1.1%** on Ryugu and Bennu).

---

## 1. Package Inventory

### Online Movies (`movies/`)

All five movies are 120-frame seamless 360° turntables about the body-fixed $+Z$ spin axis (12° viewing elevation, 24 fps, 5.0 s loop), encoded in H.264 (`libx264`, High profile, `yuv420p`, `-movflags +faststart`) and strictly under A&A's 10 MB online-movie size limit.

| ID | File | Resolution | FPS | Duration | Codec / PixFmt | Size (MB) |
|---|---|---:|---:|---:|---|---:|
| Movie S1 | [`movies/movie_S1_itokawa_turntable.mp4`](movies/movie_S1_itokawa_turntable.mp4) | 1500×560 | 24 | 5.0 s | `h264` / `yuv420p` | 1.47 |
| Movie S2 | [`movies/movie_S2_ryugu_turntable.mp4`](movies/movie_S2_ryugu_turntable.mp4) | 1500×560 | 24 | 5.0 s | `h264` / `yuv420p` | 3.77 |
| Movie S3 | [`movies/movie_S3_bennu_turntable.mp4`](movies/movie_S3_bennu_turntable.mp4) | 1500×560 | 24 | 5.0 s | `h264` / `yuv420p` | 4.86 |
| Movie S4 | [`movies/movie_S4_bennu_baselines.mp4`](movies/movie_S4_bennu_baselines.mp4) | 1760×520 | 24 | 5.0 s | `h264` / `yuv420p` | 4.39 |
| Movie S5 | [`movies/movie_S5_ryugu_multiphase.mp4`](movies/movie_S5_ryugu_multiphase.mp4) | 1760×520 | 24 | 5.0 s | `h264` / `yuv420p` | 3.25 |

### Machine-Readable Data Tables (`tables/`)

All tables are UTF-8 CSV files with LF line endings generated programmatically from verified evaluation logs and manuscript tables (blank cells denote unavailable or inapplicable entries, such as novel-view synthesis metrics for geometry-only COLMAP MVS, enclosed volumes for open meshes, or extended per-split columns not archived locally for legacy baseline runs whose three-split means $\pm$ sample SDs appear in manuscript Tables 4, A.1, and A.2).

| ID | File | Rows | Columns | Description |
|---|---|---:|---:|---|
| Table S1 | [`tables/table_S1_per_split_benchmark.csv`](tables/table_S1_per_split_benchmark.csv) | 72 | 22 | Complete per-split (s0, s1, s2) shape and novel-view synthesis metrics across all 8 benchmarked method configurations (6 baselines — COLMAP MVS, 2DGS, GOF, RaDe-GS, PGSR, and Asteroid-GS under both object and camera-ring extents — plus PCGS) on Itokawa (10°), Ryugu (19° and 40°), and Bennu (26–60°). |
| Table S2 | [`tables/table_S2_enclosed_volumes.csv`](tables/table_S2_enclosed_volumes.csv) | 12 | 12 | Per-split enclosed volume errors (registered and nominal SPICE trajectory scale), shared SfM-to-reference similarity scale factors, reference volumes, closure, and edge-manifold diagnostics across all five PCGS campaigns. |
| Table S3 | [`tables/table_S3_phase_and_ablations.csv`](tables/table_S3_phase_and_ablations.csv) | 74 | 13 | First-split (s0) phase-angle sweep (manuscript Table 6), leave-one-out ablation study (manuscript Table 7), and phase-switch diagnostic without the night-side band (manuscript Table A.4). |

---

## 2. Ready-to-Paste A&A Online Movie Captions

The following captions follow *Astronomy & Astrophysics* online-movie conventions and can be pasted directly into the manuscript or A&A editorial submission portal.

- **Movie S1 (`movie_S1_itokawa_turntable.mp4`)**: Three-panel 360° turntable about the body-fixed +Z spin axis (12° viewing elevation, 120 frames, 24 fps, 5.0 s seamless loop) of the first-split PCGS reconstruction of (25143) Itokawa from 50 Hayabusa AMICA images (solar phase angle α = 10°). Left: 3.1-million-facet stereophotoclinometry (SPC) reference shape model (Gaskell et al. 2008) with 100 m scale bar. Centre: watertight PCGS reconstruction (this work) under identical raking illumination. Right: signed surface distance d (m; RdBu_r colour scale clamped to ±3 m, blue inside and red outside the reference). PCGS achieves 0.60 m mean unsigned distance, 1.07 m RMSE, F@1m = 0.849, and −0.19% registered enclosed volume error.

- **Movie S2 (`movie_S2_ryugu_turntable.mp4`)**: Three-panel 360° turntable about the body-fixed +Z spin axis (12° viewing elevation, 120 frames, 24 fps, 5.0 s seamless loop) of the first-split PCGS reconstruction of (162173) Ryugu from 50 Hayabusa2 ONC-T Box-A images (2018 July 10, α = 19°). Left: 3.0-million-facet SfM-MVS mission reference shape model (Watanabe et al. 2019) with 200 m scale bar. Centre: watertight PCGS reconstruction (this work). Right: signed surface distance d (m; ±3 m RdBu_r colour scale). PCGS achieves 0.62 m mean unsigned distance, 0.89 m RMSE, F@1m = 0.798, and +0.01% registered enclosed volume error.

- **Movie S3 (`movie_S3_bennu_turntable.mp4`)**: Three-panel 360° turntable about the body-fixed +Z spin axis (12° viewing elevation, 120 frames, 24 fps, 5.0 s seamless loop) of the first-split PCGS reconstruction of (101955) Bennu from 50 OSIRIS-REx MapCam images spanning wide phase angles (α = 26°–60°). Left: image-independent 3.15-million-facet OSIRIS-REx Laser Altimeter (OLA v21) reference model (Seabrook et al. 2022) with 100 m scale bar. Centre: watertight PCGS reconstruction (this work; detached Sun-view depth and sunlit-consistent depth-consensus meshing). Right: signed surface distance d (m; ±3 m RdBu_r colour scale). On split 0, PCGS reaches 0.51 m mean unsigned distance (three-split mean 0.50 ± 0.01 m), 0.81 m RMSE, only 0.7% of vertices beyond |d| > 3 m, and +0.37% registered enclosed volume error.

- **Movie S4 (`movie_S4_bennu_baselines.mp4`)**: Four-panel 360° turntable about the body-fixed +Z spin axis (12° viewing elevation, 120 frames, 24 fps, 5.0 s seamless loop) comparing first-split global shape models of (101955) Bennu (MapCam, α = 26°–60°) at identical metric scale (100 m scale bar). From left to right: OLA v21 laser-altimeter reference, PCGS (this work; 0.51 m mean |d| on split 0, three-split mean 0.50 ± 0.01 m), PGSR (3.57 m mean |d| on the displayed mesh; 4.06 m under the post-processed largest-component benchmark protocol in Table 6 / Table S1 and 3.78 ± 0.85 m over three splits, exhibiting dark-side holes and outward floaters), and Asteroid-GS† with camera-ring scene extent (3.36 m on the displayed mesh; 2.85 m under the post-processed benchmark protocol in Table 6 / Table S1 and 3.78 ± 1.75 m over three splits, showing inward dark-hemisphere recession).

- **Movie S5 (`movie_S5_ryugu_multiphase.mp4`)**: Four-panel 360° turntable about the body-fixed +Z spin axis (12° viewing elevation, 120 frames, 24 fps, 5.0 s seamless loop) demonstrating independent cross-epoch PCGS reconstructions of (162173) Ryugu from three Hayabusa2 ONC-T hovering campaigns months apart (200 m scale bar). From left to right: SfM-MVS mission reference (Watanabe et al. 2019), PCGS at α = 7° (2019 January 15; 0.75 m mean |d|), PCGS at α = 19° (2018 July 10; 0.62 m mean |d|), and PCGS at α = 40° (2018 August 31; 0.66 m mean |d|). Across all three illumination regimes, global topography and boulder relief remain consistent and registered enclosed volumes agree within ≤ 0.10%.

---

## 3. CSV Column Schema Dictionary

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
| `nonmanifold_edges` | int | Count of edges incident on $>2$ triangles (verified $\le 5$ among $\sim 10^7$ edges; exact counts recorded where meshes are archived locally). |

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

---

## 4. A&A Editorial & Zenodo Archival Checklist

- **A&A Online Movies (Submission / Revision Portal)**:
  - [ ] Upload `movies/movie_S1_itokawa_turntable.mp4` through `movies/movie_S5_ryugu_multiphase.mp4` as *Online Movies* in the A&A editorial system (all verified H.264 `yuv420p`, `faststart`, $< 10\,\mathrm{MB}$).
  - [ ] Paste the captions from Section 2 into the online-movie caption fields (or appendix movie list) and verify that cross-references in the text match `Movie S1`–`Movie S5`.
- **CDS / VizieR Machine-Readable Tables (Optional upon Acceptance)**:
  - [ ] Submit `tables/table_S1_per_split_benchmark.csv`, `tables/table_S2_enclosed_volumes.csv`, and `tables/table_S3_phase_and_ablations.csv` to CDS if requested by the A&A language/production editor.
- **Zenodo Archival Deposit (Upon Acceptance)**:
  - [ ] Create a Zenodo release linked to the tagged GitHub repository (`Xin-YuXiao/AsteroidModeling`) containing:
    - This entire `supplementary/` package (`movies/`, `tables/`, `README.md`, `MANIFEST.json`);
    - Frame lists, train/test splits (`data/lists/`), bundle-adjusted COLMAP poses, foreground masks, and reconstructed PCGS meshes (`.ply`);
    - Verify all checksums against `MANIFEST.json` (`sha256sum -c` / Python check) before minting the permanent DOI and inserting the DOI into the manuscript *Data availability* section.
