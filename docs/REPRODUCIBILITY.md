# PCGS Reproducibility Guide (FAIR / *Astronomy & Astrophysics*)

This guide documents the exact hardware, software environments, pinned commits, archival data provenance, resource
budgets, non-determinism expectations, and verification steps required to reproduce the results in:

> **PCGS: Photometrically constrained Gaussian splatting for sparse-view asteroid shape reconstruction**  
> Xin-Yu Xiao, Fei He\*, and Wei Lin (*Astronomy & Astrophysics*, submitted 2026)  
> \*Corresponding author: `hefei@mail.iggcas.ac.cn`


[Project overview and Quick Start](../README.md) · [Technical reference](TECHNICAL_REFERENCE.md) · [Benchmark protocol](../benchmark/README.md) · [Supplementary materials](../supplementary/README.md)

---

## 1. Hardware and Software Stack

### Compute Environment
- **GPU**: Single NVIDIA A100 (80 GB VRAM), Linux (x86_64)
- **CUDA Toolkit**: `11.8` (`CUDA_HOME=/usr/local/cuda-11.8`, matching `pytorch-cuda=11.8`)

### Conda Environments
1. **Training, Mesh Extraction, and Evaluation (`environment.yml`)**
   - Python `3.10`, PyTorch `2.1.2`, torchvision `0.16.2`, `pytorch-cuda=11.8`, `mkl=2023.1.0` (pinned to avoid
     `iJIT_NotifyEvent` linker errors in PyTorch 2.1), `setuptools<70` (required by `torch.utils.cpp_extension`).
   - Core packages: `numpy==1.26.4`, `scipy==1.15.3`, `open3d==0.18.0`, `trimesh==5.2.0`, `rtree==1.4.1`,
     `plyfile==1.1.3`, `opencv-python-headless==4.11.0.86`, `scikit-image==0.25.2`, `lpips==0.1.4`,
     `matplotlib==3.10.9`.
   ```bash
   git clone --recursive https://github.com/Xin-YuXiao/AsteroidModeling.git && cd AsteroidModeling
   conda env create -f environment.yml && conda activate pcgs
   export CUDA_HOME=/usr/local/cuda-11.8
   pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
   ```
2. **Data Preparation (`data/requirements.txt`, CPU-only)**
   - Separate environment because `pycolmap==4.2.1` pins NumPy 2.x while the CUDA 11.8 / PyTorch 2.1 stack requires
     NumPy 1.26.
   - Packages: Python `3.11`, `pycolmap==4.2.1`, `spiceypy==8.3.0`, `astropy==8.0.2`, `numpy==2.4.6`,
     `scipy==1.17.1`, `opencv-python-headless==5.0.0.93`, `open3d==0.18.0`, `trimesh==5.2.0`, `rtree==1.4.1`.
   ```bash
   conda create -n pcgs-data python=3.11 && conda activate pcgs-data
   pip install -r data/requirements.txt
   ```

### Pinned Git Submodules
| Submodule path | Upstream repository | Pinned commit |
|---|---|---|
| `submodules/diff-surfel-rasterization` | `https://github.com/hbb1/diff-surfel-rasterization.git` | `e0ed020` (`e0ed0207b3e0669960cfad70852200a4a5847f61`) |
| `submodules/simple-knn` | `https://gitlab.inria.fr/bkerbl/simple-knn.git` | `f155ec0` (`f155ec04131cb579f53443a06879d37115f4612f`) |

### Pinned Benchmark Baselines (`benchmark/`)
All baselines are run on identical training splits, refined COLMAP camera poses, sunlit masks, and reference-free
post-processing (`evaluation/align_to_sfm.py` + 20-iteration Taubin smoothing + largest connected component). All
Gaussian-splatting rows use the shared object extent (`1.1 ×` 99th-percentile SfM tie-point radius), except
Asteroid-GS$^\dagger$ which retains its default camera-ring extent.

| Method | Upstream repository | Pinned commit | Surface extraction / notes |
|---|---|---|---|
| **PCGS (this work)** | `Xin-YuXiao/AsteroidModeling` | This repository | Multi-view depth consensus + screened Poisson (`d=11`) + biharmonic fairing + SfM normal offset (`mesh_mvpoisson_fairoff.ply`) |
| **COLMAP Dense MVS** | [COLMAP](https://colmap.github.io/) | System / conda COLMAP (PatchMatch + Stereo Fusion + Poisson) | Geometric PatchMatch stereo + stereo fusion + depth-10 screened Poisson meshing; purely geometric (no NVS) |
| **2DGS** | `hbb1/2d-gaussian-splatting` | `f3e3b9f` | Object-bounded TSDF fusion (`mesh_obj.ply`) |
| **GOF** | `autonomousvision/gaussian-opacity-fields` | `5245b20` | Tetrahedral marching (`mesh_gof.ply`); exceeds 80 GB VRAM on Bennu |
| **PGSR** | `zju3dv/PGSR` | `de24f1a` | Masked TSDF fusion (`mesh_pgsr.ply`) |
| **RaDe-GS** | `BaowenZ/RaDe-GS` | `d72f207` | Expected-depth TSDF fusion (non-watertight across all splits) |
| **Asteroid-GS / Asteroid-GS$^\dagger$** | `zhangxiaojie1243fei-crypto/Asteroid-GS` | `6ce62c1` | Released meshing (`mesh_ags.ply`); $^\dagger$ uses default camera-ring extent |
| **Mip-Splatting** | `autonomousvision/mip-splatting` | `dda02ab` | TSDF depth fusion (`mesh_tsdf.ply`; Itokawa split-0 NVS reference only) |

---

## 2. Dataset Provenance and Preparation

All spacecraft images, SPICE kernels, and mission shape models are public archival products; no mission data are
redistributed in this repository. Exact frame lists and train/test splits are tracked under `data/lists/`.

| Campaign key | Body & instrument | Observation dates (UTC) | Frames (train/test) | Phase angle | Reference shape model | Public archive |
|---|---|---|---|---|---|---|
| `ryugu_7deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2019 Jan 15 | 60 (1 × 50/10) | 7.1–7.3° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `itokawa` | Itokawa · Hayabusa AMICA (v-band DN) | 2005 Sep 29 – Oct 2 | 60 (3 × 50/10) | 9.3–10.4° | SPC, Gaskell et al. (2008), 3.1M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa/) |
| `ryugu_19deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2018 Jul 10 | 60 (3 × 50/10) | 18.5–18.7° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `ryugu_40deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2018 Aug 31 | 48 (2 × 40/8) | 39.9–40.3° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `bennu` | Bennu · OSIRIS-REx MapCam (pan L2 *I/F*) | 2018 Nov 30 – Dec 13 | 60 (3 × 50/10) | 26.1–59.9° | OLA v21 laser altimetry, Seabrook et al. (2022), 3.15M facets | [NASA PDS SBN / SBIB](https://sbib.psi.edu/) |

### Mandatory Manual Step: Bennu OLA v21 Laser-Altimeter Reference
The NASA PDS Small Bodies Node OSIRIS-REx shape-model archive does not permit automated scripted downloads for the OLA
v21 global model. Before running `prepare_data.sh bennu`, manually download:
- File: `g_00880mm_alt_obj_0000n00000_v021.obj` (0.88 m mean edge length, km, `IAU_BENNU` body-fixed frame)
- Destination path: `datasets/bennu/shape/g_00880mm_alt_obj_0000n00000_v021.obj` (or `$PCGS_DATA/bennu/shape/`)

`scripts/prepare_data.sh bennu` verifies this file's presence and exits with an informative message if missing.

### Preparing All Five Campaigns
```bash
conda activate pcgs-data
for c in itokawa ryugu_7deg ryugu_19deg ryugu_40deg bennu; do
  bash scripts/prepare_data.sh "$c"
done
```
Each invocation downloads the archival frames and NAIF SPICE kernels, computes SPICE poses and solar vectors, runs
COLMAP SIFT matching and bundle adjustment (fixed pinhole intrinsics, SPICE-aligned metric body-fixed frame), builds
sunlit foreground masks and evaluation-only `frame_to_ref.json` transforms, checks exact parity against `data/lists/`,
and prints `SCENE_OK`.

---

## 3. Disk and Wall-Clock Budgets

| Resource | Per-split / per-campaign cost | Full 12-run paper reproduction |
|---|---|---|
| Raw downloads + prepared scenes (`$PCGS_DATA`) | ≤ 1.6 GB download (Ryugu largest) | ~5 GB total for all 5 prepared scenes |
| PCGS outputs (`$PCGS_OUTPUT`) | 0.8–1.5 GB per split | ~15 GB outputs (**~20 GB total disk** incl. datasets) |
| PCGS training (30 000 iterations, 1 × A100 80 GB) | **17–47 min** (median 27 min) | ~5.5–8 GPU-hours |
| Watertight mesh extraction (`mvfuse`, `fair_holes`, `offset_to_sfm`) | **4–10 min** per split | ~1–1.5 hours |
| Shape + NVS evaluation (10⁶ uniform samples + LPIPS) | ~8–10 min per split | ~1.5–2 hours |

*Note:* Baseline comparisons (`benchmark/`) require additional storage for cloned baseline repositories, isolated
conda/venv environments, and per-method checkpoints. On Bennu, GOF tetrahedral meshing exceeds 80 GB VRAM on a single
A100.

---

## 4. Non-Determinism Expectations

Two upstream components are inherently non-deterministic at the floating-point bit level:
1. **Multi-threaded COLMAP SIFT/bundle adjustment** during scene rebuilding (`prepare_data.sh`), which introduces tiny
   sub-pixel pose and tie-point variations even on identical frame lists.
2. **CUDA atomic operations** inside the differentiable 2D surfel rasteriser (`submodules/diff-surfel-rasterization`)
   during backward passes.

Consequently, newly rebuilt scenes and retrained PCGS checkpoints will not produce bit-identical meshes, but
reconstructed geometric metrics and enclosed volumes are expected to match the published values within the
**split-to-split sample standard deviations (`ddof=1`) reported in Table 4 (`paper/tables/main.tex`)**:
- **Itokawa (10°)**: Mean `0.59 ± 0.02 m`, RMSE `1.02 ± 0.15 m`, Chamfer `0.59 ± 0.01 m`, F@1 m `0.853 ± 0.005`, Normal `14.7 ± 0.2°`, PSNR `36.5 ± 0.5 dB`
- **Ryugu (19°)**: Mean `0.62 ± 0.00 m`, RMSE `0.89 ± 0.01 m`, Chamfer `0.73 ± 0.00 m`, F@1 m `0.798 ± 0.000`, Normal `12.1 ± 0.0°`, PSNR `31.3 ± 0.1 dB`
- **Bennu (26–60°)**: Mean `0.50 ± 0.01 m`, RMSE `0.78 ± 0.02 m`, Chamfer `0.76 ± 0.01 m`, F@1 m `0.794 ± 0.010`, Normal `31.6 ± 0.3°`, PSNR `22.7 ± 0.6 dB`, surface-area deficit `−12.3 ± 0.3%` (vs. `−16.4 ± 0.3%` for COLMAP MVS)
- **Across all five campaigns (7°–60°)**: mean error `0.50–0.75 m` (including Ryugu 7° `0.75 m` and Ryugu 40° `0.66 m`; `0.50–0.62 m` across the three main 3-split benchmarks)
- **Enclosed volume error**: within `0.38%` registered across all five campaigns (Bennu `+0.37, +0.38, +0.37%`), and `−3.35%` to `+1.10%` at nominal SPICE trajectory scale (within `−3.4%` on Itokawa and `+1.1%` on Ryugu and Bennu; Bennu `+1.09, +1.10, +1.08%`).

---

## 5. One-Command Reproduction and Verification Checklist

### Reproduce All 12 Paper Runs (PCGS)
```bash
conda activate pcgs
bash scripts/reproduce_paper.sh 0          # 12 splits of the paper on GPU 0 (ALL_SPLITS=1 for all 15 splits)
```
Single-split execution (resumable; completed steps are automatically skipped):
```bash
bash scripts/run_campaign.sh ryugu_19deg 0 0
```

### Verification Checklist
Run the full code, summary, and table verification pipeline:
```bash
# 1. CPU unit tests (lunar-Lambert shading, night-side band, limb, mesh volume)
python -m pytest

# 2. Static linting across all Python modules
ruff check pcgs extraction evaluation data scripts tests benchmark

# 3. Aggregate mean ± SD across reproduced splits
python scripts/summarize.py

# 4. Regenerate manuscript LaTeX tables directly from evaluation JSONs (full benchmark)
python benchmark/figures/collect_metrics.py
python benchmark/paper_tables.py logs/all_metrics.json paper/tables
```

- [ ] `scripts/prepare_data.sh <campaign>` prints `SCENE_OK` for all five campaigns.
- [ ] `python -m pytest` passes with zero failures.
- [ ] `ruff check pcgs extraction evaluation data scripts tests benchmark` reports zero lint errors.
- [ ] Every PCGS mesh (`mesh_mvpoisson_fairoff.ply`) reports zero boundary edges (watertight) and finite enclosed volume.
- [ ] `scripts/summarize.py` matches Table 4 (`paper/tables/main.tex`) within reported split-to-split scatter.

---

## 6. Zenodo Permanent Archive Manifest

Upon publication in *Astronomy & Astrophysics*, a permanent FAIR archive will be deposited on **Zenodo** containing:
1. **`lists/`**: Exact frame lists and train/test split indices for all five campaigns (`itokawa`, `ryugu_7deg`,
   `ryugu_19deg`, `ryugu_40deg`, `bennu`).
2. **`scenes_metadata/`**: Refined COLMAP sparse models (`cameras.txt`, `images.txt`, `points3D.txt`), per-image SPICE
   geometry (`meta.json`), sunlit foreground masks (`masks/`), and evaluation-only `frame_to_ref.json` similarity
   transforms (no copyrighted or mission-restricted raw files redistributed).
3. **`meshes/`**: Final watertight PCGS shape models (`mesh_mvpoisson_fairoff.ply`, body-fixed frame in km) and
   post-processed evaluation meshes (`*_sfm_t20.ply`) for every evaluated split across all five campaigns.
4. **`metrics/`**: Complete per-split evaluation JSONs (`table_*.json`, `nvs_table.json`) and aggregated
   `all_metrics.json` used by `benchmark/paper_tables.py` to generate every LaTeX table in the paper.
5. **`supplementary/`**: Publication-ready *A&A* online turntable movies (`Movies S1–S5`), machine-readable CSV tables (`Tables S1–S3`), and SHA-256 verification manifest ([`../supplementary/README.md`](../supplementary/README.md)).
6. **`code/`**: Tagged release tarball of `Xin-YuXiao/AsteroidModeling` corresponding to the published manuscript.
