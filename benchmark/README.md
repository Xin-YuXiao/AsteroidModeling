# Benchmark

This directory reproduces the comparison in the paper. PCGS, the five surface-oriented Gaussian-splatting baselines, and
classical COLMAP dense multi-view stereo (MVS) are run on the exact same training images, bundle-adjusted cameras, lit
masks, and train/test splits. Every mesh goes through the same reference-free post-processing and is evaluated with the
same protocol. This directory also produces the tables and figures of the manuscript (`paper/`).

PCGS itself, the evaluation, and the data preparation live at the repository root (`train.py`, `pcgs/`, `extraction/`,
`evaluation/`, `data/`). This directory adds the baseline wrappers, job-queue orchestration, and publication scripts.

## Contents

```text
benchmark/
  run_method.sh        train one method on one split, render the held-out views, extract its mesh
  run_job.sh           run_method.sh + shared SfM alignment + Taubin smoothing (PCGS) + shape and image metrics
  gpu_queue.sh         run a job list one run at a time on an idle GPU, with RAM / VRAM watchdog and core pinning
  usage_monitor.sh     resource use of this project's processes against caps (for long unattended runs)
  link_datasets.sh     link the prepared image sets (datasets/) to the scene names used here (data/img/)
  env.example.sh       machine-specific settings; copy to env.local.sh
  baselines/           environment setup, split and scene-extent patches, TSDF extraction for the baselines
  jobs/                job list of every experiment reported in the paper (paper.txt)
  paper_tables.py      LaTeX tables of the manuscript from logs/all_metrics.json
  figures/             metrics collection and the figures of the manuscript and the project page
```

## Methods

| Key | Method | Code | Commit / Version | Mesh evaluated |
|---|---|---|---|---|
| `pcgs` | PCGS (this work) | this repository | | `mesh_mvpoisson_fairoff` |
| `colmap_mvs` | COLMAP Dense MVS (Sch&ouml;nberger et al. 2016) | [colmap/colmap](https://github.com/colmap/colmap) | COLMAP CLI | PatchMatch stereo + stereo fusion + depth-10 screened Poisson (geometry only; no NVS) |
| `2dgs` | 2DGS (Huang et al. 2024) | [hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting) | `f3e3b9f` | `mesh_obj` |
| `gof` | GOF (Yu et al. 2024) | [autonomousvision/gaussian-opacity-fields](https://github.com/autonomousvision/gaussian-opacity-fields) | `5245b20` | `mesh_gof` |
| `rade` | RaDe-GS (Zhang et al. 2024) | [BaowenZ/RaDe-GS](https://github.com/BaowenZ/RaDe-GS) | `d72f207` | `mesh_rade` (expected-depth TSDF fusion via `baselines/gs_tsdf.py`) |
| `pgsr` | PGSR (Chen et al. 2024) | [zju3dv/PGSR](https://github.com/zju3dv/PGSR) | `de24f1a` | `mesh_pgsr` |
| `ags` | Asteroid-GS (Zhang et al. 2025) | [zhangxiaojie1243fei-crypto/Asteroid-GS](https://github.com/zhangxiaojie1243fei-crypto/Asteroid-GS) | `6ce62c1` | `mesh_ags` |
| `mip` | Mip-Splatting (Yu et al. 2024) | [autonomousvision/mip-splatting](https://github.com/autonomousvision/mip-splatting) | `dda02ab` | `mesh_tsdf` (Itokawa split 0 image-fidelity reference; Tables A.1&ndash;A.2) |

All six primary baselines (`colmap_mvs`, `2dgs`, `gof`, `rade`, `pgsr`, `ags`) are reported in Table 4 of the
manuscript, and `mip` is reported on Itokawa split 0 in Appendix Tables A.1&ndash;A.2. `run_method.sh` additionally
supports 3DGS (`3dgs`, `graphdeco-inria/gaussian-splatting` `54c035f`) and SuGaR (`sugar`, `Anttwo/SuGaR` `7c10c4a`),
which were set up during development and are not reported in the manuscript. Each Gaussian-splatting baseline uses its
authors' recommended extraction; methods without one at asteroid scale (or using DTU-scale TSDF bounds, as in RaDe-GS)
use the shared TSDF wrapper [`baselines/gs_tsdf.py`](baselines/gs_tsdf.py). COLMAP Dense MVS runs PatchMatch stereo
(`patch_match_stereo`), geometric stereo fusion (`stereo_fusion`), and depth-10 screened Poisson meshing
(`poisson_mesher`) directly on each split's refined training-only COLMAP model, followed by the shared post-processing
and evaluation scripts (`evaluation/align_to_sfm.py`, `evaluation/smooth_mesh.py`, `evaluation/eval_mesh.py`).

## Setup

1. Prepare the image sets with `scripts/prepare_data.sh` (see repository [README](../README.md)), then link them to the
   scene names used here:

   ```bash
   bash benchmark/link_datasets.sh     # data/img/{itokawa,ryugu_lp,ryugu,ryugu_b2,bennu} -> datasets/...
   ```

   | Scene name | Image set |
   |---|---|
   | `itokawa` | `itokawa` (10&deg;) |
   | `ryugu_lp` | `ryugu_7deg` |
   | `ryugu` | `ryugu_19deg` |
   | `ryugu_b2` | `ryugu_40deg` |
   | `bennu` | `bennu` |

2. Machine settings: `cp benchmark/env.example.sh benchmark/env.local.sh` and set `BENCH_PREFIX`, the prefix of the
   conda installation and baseline venvs, and, if needed, the interpreters `PY_GS`, `PY_AGS`, `PY_PGSR`, and `PY_RADE`.

3. Baselines, cloned into `repos/` at the commits above:

   ```bash
   bash benchmark/baselines/img_env_setup.sh            # conda envs gs (2DGS, GOF, PCGS) and gsast (Asteroid-GS)
   python benchmark/baselines/img_patch_splits.py       # fixed splits and object extent for 2DGS, GOF, Asteroid-GS
   python benchmark/baselines/patch_pgsr.py             # the same for PGSR (env pgsr, installed per its README)
   bash benchmark/baselines/setup_new_baselines.sh      # venvs for 3DGS, Mip-Splatting, RaDe-GS, SuGaR
   ```

   The patches change only how the scenes are read (the fixed splits, the COLMAP model, and the object extent of
   Sect. 4.4 of the paper). The training and meshing code of the baselines is left untouched.

## Running

One run, end to end:

```bash
bash benchmark/run_job.sh <method> <scene> <split> <gpu> [variant|-] [extra training flags]
bash benchmark/run_job.sh pgsr itokawa 0 0
bash benchmark/run_job.sh rade itokawa 0 0
```

Outputs go to `results/img/<scene>/<method>[-<variant>]_s<split>/`: the model, held-out renders, meshes,
`table_<mesh>_sfm[_t20].json` (shape metrics), and `nvs_table.json` (image metrics). Steps whose outputs exist are
skipped, so an interrupted run can be restarted. Variants named `*camext*` keep the camera-ring scene extent of the
original code (Asteroid-GS&dagger; in the paper).

A job list runs one run at a time on one idle GPU. Several queues can share a node, one card each:

```bash
GPUS="2" CORES=24-29 setsid nohup bash benchmark/gpu_queue.sh benchmark/jobs/paper.txt \
    > logs/queue_main.log 2>&1 < /dev/null &
MAX_GPUS=2 bash benchmark/usage_monitor.sh          # one line per interval, immediately if a cap is exceeded
```

`gpu_queue.sh` waits for a card with less than 500 MiB in use and no load, pins the run to `CORES` at low priority,
and stops it if its resident memory exceeds `MAX_GB` (32) or its GPU memory exceeds `MAX_VRAM_GB` (24).

### Run tags of the paper

| Tag | In the paper |
|---|---|
| `pcgs-v18n` | PCGS, the final model (`configs/*.sh`) |
| `pcgs-v18` | PCGS without the night-side band |
| `pcgs-v10` | PCGS without the phase-dependent priors and without the night-side band |
| `pcgs-v18n-<x>` | leave-one-out ablations: `noshade`, `nomv`, `nomask`, `nopix`, `noprior`, and `sh3` (view-dependent colour) |
| `ags` / `ags-camext` | Asteroid-GS with the shared object extent / with the default camera-ring scene extent (Asteroid-GS&dagger;) |
| `rade` | RaDe-GS with shared object extent and expected-depth TSDF extraction (`mesh_rade`) |
| `colmap_mvs` | COLMAP Dense MVS (PatchMatch stereo + stereo fusion + depth-10 screened Poisson) |

[`jobs/paper.txt`](jobs/paper.txt) lists the Gaussian-splatting runs and ablation flags of the paper.

## Tables and figures

```bash
python benchmark/figures/collect_metrics.py                       # results/img -> logs/all_metrics.json
python benchmark/paper_tables.py logs/all_metrics.json paper/tables
```

`paper_tables.py` reads metrics from the evaluation JSONs rather than typing numbers by hand. The figures of the
18-page A&amp;A manuscript (`paper/manuscript.tex`) correspond to the scripts and panels below (render panels are
computed on CPU via Open3D/Embree ray casting from the meshes in `results/`):

| Manuscript Figure | File Stem | Script / Inputs |
|---|---|---|
| Fig. 1 &mdash; Overview of PCGS &amp; intrinsic decomposition | `fig1_overview` | `figures/nc_fig_overview.py` (decomposition by `pcgs/decompose.py`) |
| Fig. 2 &mdash; Representative test views of the five campaigns | `fig_campaigns` | `figures/aa_figs.py campaigns` |
| Fig. 3 &mdash; Benchmark accuracy comparison (all methods, 3 splits) | `fig3_numbers` | `figures/nc_fig_numbers.py` |
| Fig. 4 &mdash; Reconstructed global shapes, close-ups &amp; error maps | `fig2_reconstruction` | `figures/nc_fig_recon.py` (panels by `figures/aa_render.py`) |
| Fig. 5 &mdash; Cumulative error distributions &amp; latitudinal profiles | `figS1_curves` | `figures/nc_fig_quant.py` (profiles by `figures/dist_profiles.py`) |
| Fig. 6 &mdash; Global completeness distance maps (Mollweide) | `fig_maps` | `figures/nc_fig_maps.py` (maps by `figures/err_maps.py`) |
| Fig. 7 &mdash; Cross-phase consistency on Ryugu (7&deg;, 19&deg;, 40&deg;) | `fig_ryugu_phase` | `figures/aa_figs.py ryugu_phase` (panels by `figures/aa_render2.py`) |
| Fig. 8 &mdash; Novel-view synthesis vs. 3D shape fidelity | `fig4_photometry` | `figures/nc_fig_nvs.py` |
| Fig. 9 &mdash; Night-side band at high phase angles | `fig_night` | `figures/aa_figs.py night` (panels by `figures/aa_render2.py`) |
| Fig. 10 &mdash; Effect of the phase switch without terminator masking | `fig5_priors` | `figures/nc_fig_steps.py` |
| Fig. B.1 &mdash; Local boulder-scale comparisons on Ryugu (18.5&deg;) | `figS4_detail_ryugu19` | Appendix B multi-region composite (split-0 PCGS vs. SfM-MVS reference &amp; lunar-Lambert renders) |
| Fig. B.2 &mdash; Local boulder-scale comparisons on Ryugu (39.9&deg;) | `fig6_detail_ryugu40` | Appendix B multi-region composite (split-0 PCGS vs. SfM-MVS reference &amp; lunar-Lambert renders) |
| Project-page lunar-Lambert trend &amp; turntable videos | `lambert.jpg`, `*.mp4` | `figures/aa_figs.py lambert`, `figures/aa_turntable.py` |

Machine-readable CSV exports of all per-split benchmark metrics, enclosed volumes, and phase-sweep/ablation tables (Tables S1&ndash;S3) alongside the five *A&amp;A* 360&deg; turntable movies (Movies S1&ndash;S5) are packaged in [`../supplementary/README.md`](../supplementary/README.md).
